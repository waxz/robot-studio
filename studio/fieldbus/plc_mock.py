"""A PLC as a TCP client of the simulation's fieldbus (studio/fieldbus/gateway.py): it computes the line's channel
from the project file, as a PLC project would have it, checks it against the simulation's (LAYOUT_CHECK), then each
cycle reads the input image, runs a program and writes the output image.

    ~/.venv-studio/bin/python -m studio.fieldbus.plc_mock examples/conveyor_line --port 5001 [--program my_plc.py]
    (or in a project's controllers: {use: "studio:plc_mock", type: external, args: "--program my_plc.py"})

A program file has step(plc) (and reset(plc)): plc.inputs[device][field] (the feedback, read only),
plc.outputs[device][field] (the commands, kept from cycle to cycle like a PLC's output image), plc.memory, plc.t
(simulated s), plc.log(...). Without one, the outputs hold what the line is doing (the first image is taken from the
feedback and the project's speeds, so connecting changes nothing).

--scan 0 (the default) answers each input image as it comes; --scan 0.01 runs a cycle every 10 ms of wall time on the
newest inputs, as a PLC's own cycle. --print-layout prints the offset tables and exits.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

from studio.fieldbus import tcp
from studio.fieldbus.devices import CONVEYOR_KINDS, Channel, channel_of_project


class Plc:
    def __init__(self, channel: Channel, speeds: dict[str, float]):
        self.channel = channel
        self.inputs: dict = {}
        self.outputs: dict | None = None
        self.memory: dict = {}
        self.t = 0.0
        self._speeds = speeds

    def log(self, *text) -> None:
        print(f"{self.t:9.2f} INFO  " + " ".join(str(x) for x in text), flush=True)

    def hold(self) -> dict:
        """The outputs that keep the line as it is (from the first inputs)."""
        out = {}
        for d, k, _info in self.channel.devices:
            fb = self.inputs.get(d, {})
            n = k.name
            if n in ("Conveyor", "Diverter", "Elevator"):
                out[d] = {"run": fb.get("running", True), "speed": fb.get("speed_set") if fb.get("running") else self._speeds.get(d, 0.5)}
            if n == "Diverter":
                out[d]["push"] = fb.get("pushed", False)
            elif n == "Elevator":
                out[d]["level"] = int(round(fb.get("level_set", 0)))
            elif n == "WheelSorter":
                out[d] = {"run": fb.get("running", True), "wheel_speed": self._speeds.get(d, 0.5),  # (the feedback is
                          "steer": list(fb.get("steer_set", []))}                                # 0 while it starts)
            elif n in ("Source", "Pallet"):
                out[d] = {"on": fb.get("on", True)}
            elif n == "Chute":
                out[d] = {"empty": False}
        return out


def load_program(path: Path | None):
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location(f"plc_program_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "step", None)):
        raise SystemExit(f"{path}: no step(plc) function")
    return mod


def run(project_path: Path, host: str, port: int, node: int, program: Path | None, scan: float, endian: str,
        seconds: float = 0.0, quiet: bool = False) -> dict:
    from studio.project import load_project

    project = load_project(project_path)
    chan = channel_of_project(project, endian)
    speeds = {e.id: float(e.resolved().get("speed", 0.5)) for e in project.elements
              if getattr(e, "kind", "") in (*CONVEYOR_KINDS, "diverter", "elevator", "wheel_sorter")}
    plc = Plc(chan, speeds)
    mod = load_program(program)
    say = (lambda *a: None) if quiet else (lambda *a: print("[plc]", *a, flush=True))
    cli = tcp.TcpClient(host, port, endian=endian)
    stats = {"cycles": 0, "images": 0, "check": None, "texts": []}
    say(f"{project_path.name}: {len(chan.devices)} devices, inputs {chan.inputs.size} B ({chan.inputs.fingerprint:08X}), "
        f"outputs {chan.outputs.size} B ({chan.outputs.fingerprint:08X}); connecting to {host}:{port}")
    end = time.monotonic() + seconds if seconds > 0 else None
    connects, last_t, latest, asked = 0, None, None, 0.0
    next_cycle = time.monotonic()
    try:
        while end is None or time.monotonic() < end:
            now = time.monotonic()
            if cli.connected and (cli.connects != connects or (stats["check"] in (None, 2) and now - asked > 1.0)):
                connects, asked = cli.connects, now  # asked again until the simulation has its layout
                cli.send(tcp.check_payload(chan, endian), tcp.LAYOUT_CHECK, node, latest=False)
            f = cli.recv(timeout=0.2 if scan <= 0 else max(0.0, next_cycle - time.monotonic()))
            while f is not None:  # all that came: the newest image wins
                if f.type == tcp.IO and len(f.payload) == chan.inputs.size:
                    latest = f.payload
                    stats["images"] += 1
                elif f.type == tcp.LAYOUT_CHECK:
                    vals, verdict = tcp.read_check(f.payload, endian)
                    if verdict != stats["check"]:
                        say("layout check: " + ("ok" if verdict == 1 else "the simulation has no layout yet" if verdict == 2 else
                            f"MISMATCH: the simulation has inputs {vals[0]:08X}/{vals[1]} B, outputs {vals[2]:08X}/{vals[3]} B"))
                    stats["check"] = verdict
                elif f.type == tcp.TEXT:
                    stats["texts"].append(f.payload.decode(errors="replace"))
                    say("gateway:", stats["texts"][-1])
                f = cli.recv(0.0)
            if scan > 0:
                if time.monotonic() < next_cycle:
                    continue
                next_cycle += scan
                if next_cycle < time.monotonic():
                    next_cycle = time.monotonic() + scan
            if latest is None or stats["check"] == 0:  # a layout that differs: no outputs written
                continue
            raw, latest = latest, (latest if scan > 0 else None)
            plc.inputs = chan.inputs.unpack(raw)
            t_ns = plc.inputs["clock"]["t_ns"]
            plc.t = t_ns * 1e-9
            if last_t is not None and t_ns < last_t:  # the simulation started over
                plc.memory.clear()
                plc.outputs = None
            last_t = t_ns
            if plc.outputs is None:
                plc.outputs = plc.hold()
                if mod is not None and hasattr(mod, "reset"):
                    mod.reset(plc)
            if mod is not None:
                mod.step(plc)
            plc.outputs["clock"] = {"ack_ns": t_ns, "scan": plc.inputs["clock"]["scan"]}
            cli.send(chan.outputs.pack(plc.outputs), tcp.IO, node)
            stats["cycles"] += 1
    except KeyboardInterrupt:
        pass
    finally:
        cli.close()
    stats["memory"] = plc.memory
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", help="the project (folder or project.yaml): the line's channel")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--node", type=int, default=1, help="this PLC's node id (1 byte)")
    ap.add_argument("--program", help="a file with step(plc)")
    ap.add_argument("--scan", type=float, default=0.0, help="s of wall time per cycle; 0: answer each input image")
    ap.add_argument("--big-endian", action="store_true")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this many s (0: run on)")
    ap.add_argument("--print-layout", action="store_true", help="print the channel's offset tables and exit")
    a = ap.parse_args(argv)
    path = Path(a.project).expanduser()
    path = path / "project.yaml" if path.is_dir() else path
    endian = "BE" if a.big_endian else "LE"
    if a.print_layout:
        from studio.project import load_project

        ch = channel_of_project(load_project(path), endian)
        print(ch.inputs.table("inputs (simulation -> PLC):"))
        print()
        print(ch.outputs.table("outputs (PLC -> simulation):"))
        return 0
    prog = Path(a.program).expanduser() if a.program else None
    if prog is not None and not prog.is_absolute() and not prog.exists():
        prog = path.parent / prog  # beside the project

    run(path, a.host, a.port, a.node, prog, a.scan, endian, a.seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
