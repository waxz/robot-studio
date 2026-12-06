"""A PLC as a TCP client of one channel of the simulation's fieldbus (studio/fieldbus/gateway.py): its port and its
two images come from the channel's config, as a PLC project has its I/O table; it checks them against the gateway's
(LAYOUT_CHECK), then each cycle reads the input image, runs a program and writes the output image. It needs only
studio/fieldbus/tcp.py (and PyYAML for a YAML config), as a PLC or a robot cell of your own would.

    ~/.venv-studio/bin/python -m studio.fieldbus.plc_mock --config examples/fieldbus_line/fieldbus.yaml --channel plc \\
        --program examples/fieldbus_line/plc.py
    (or in a project's controllers: {use: "studio:plc_mock", type: external,
                                     args: "--config fieldbus.yaml --channel plc --program plc.py"})

Without --config: the gateway's layouts (LAYOUT_JSON) on --host/--port, whatever they are.

A program file has step(plc) (and reset(plc)): plc.inputs[device][field] (the input image, read only),
plc.outputs[device][field] (the output image, kept from cycle to cycle like a PLC's), plc.memory, plc.t (the channel's
clock/t_ns in s, else wall time), plc.log(...). The first output image is the gateway's HOLD answer: what the line is
doing, so connecting changes nothing; without a program the outputs stay so. A channel with clock/ack_ns and
clock/scan among its outputs gets the inputs' clock copied back (the simulator measures the round trip).

--scan 0 (the default) answers each input image as it comes; --scan 0.01 runs a cycle every 10 ms of wall time on the
newest inputs, as a PLC's own cycle. --print-layout prints the channel's offset tables and exits.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

from studio.fieldbus import tcp


class Plc:
    def __init__(self, inputs: tcp.Layout, outputs: tcp.Layout):
        self.layouts = (inputs, outputs)
        self.inputs: dict = {}
        self.outputs: dict | None = None
        self.memory: dict = {}
        self.t = 0.0

    def log(self, *text) -> None:
        print(f"{self.t:9.2f} INFO  " + " ".join(str(x) for x in text), flush=True)


def load_program(path: Path | None):
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location(f"plc_program_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "step", None)):
        raise SystemExit(f"{path}: no step(plc) function")
    return mod


def _ask_layouts(cli: tcp.TcpClient, node: int, seconds: float) -> tcp.ChannelSpec | None:
    """The gateway's layouts (LAYOUT_JSON), for a client without a config."""
    end = time.monotonic() + seconds if seconds > 0 else None
    asked = 0.0
    while end is None or time.monotonic() < end:
        if cli.connected and time.monotonic() - asked > 1.0:
            asked = time.monotonic()
            cli.send(b"", tcp.LAYOUT_JSON, node, latest=False)
        f = cli.recv(0.2)
        if f is not None and f.type == tcp.LAYOUT_JSON:
            doc = json.loads(f.payload or b"{}")
            if doc.get("inputs"):
                ins, outs = tcp.Layout.from_description(doc["inputs"]), tcp.Layout.from_description(doc["outputs"])
                return tcp.ChannelSpec(doc.get("name", "line"), cli.port, ins, outs, node=node, endian=ins.endian)
    return None


def run(chan: tcp.ChannelSpec | None, host: str, port: int, node: int | None, program: Path | None, scan: float,
        seconds: float = 0.0, quiet: bool = False, endian: str = "LE") -> dict:
    """Runs the PLC on a channel (None: the gateway's layouts at host:port)."""
    mod = load_program(program)
    say = (lambda *a: None) if quiet else (lambda *a: print("[plc]", *a, flush=True))
    if chan is not None:
        host, port, node, endian = chan.host, chan.port, chan.node if node is None else node, chan.endian
    node = 1 if node is None else node
    cli = tcp.TcpClient(host, port, endian=endian)
    stats = {"cycles": 0, "images": 0, "check": None, "texts": []}
    start = time.monotonic()
    end = start + seconds if seconds > 0 else None
    try:
        if chan is None:
            say(f"connecting to {host}:{port}; the layouts from the gateway")
            chan = _ask_layouts(cli, node, seconds)
            if chan is None:
                return stats
        ins, outs = chan.inputs, chan.outputs
        say(f"channel {chan.name}: inputs {ins.size} B ({ins.fingerprint:08X}), outputs {outs.size} B "
            f"({outs.fingerprint:08X}); connecting to {host}:{port} as node {node}")
        out_paths = {f.path for f in outs.fields}
        has_t = "clock/t_ns" in {f.path for f in ins.fields}
        acks = ("clock/ack_ns" in out_paths, "clock/scan" in out_paths)
        plc = Plc(ins, outs)
        connects, last_t, latest, asked, hold_asked = 0, None, None, 0.0, 0.0
        next_cycle = time.monotonic()
        while end is None or time.monotonic() < end:
            now = time.monotonic()
            if cli.connected and (cli.connects != connects or (stats["check"] in (None, 2) and now - asked > 1.0)):
                if cli.connects != connects:
                    plc.outputs = None  # a new connection: the line as it is now
                connects, asked = cli.connects, now  # asked again until the gateway has the layout
                cli.send(tcp.check_payload(chan, endian), tcp.LAYOUT_CHECK, node, latest=False)
            f = cli.recv(timeout=0.2 if scan <= 0 else max(0.0, next_cycle - time.monotonic()))
            while f is not None:  # all that came: the newest image wins
                if f.type == tcp.IO and len(f.payload) == ins.size:
                    latest = f.payload
                    stats["images"] += 1
                elif f.type == tcp.HOLD and len(f.payload) == outs.size and plc.outputs is None:
                    plc.outputs = outs.unpack(f.payload)
                    if mod is not None and hasattr(mod, "reset"):
                        mod.reset(plc)
                elif f.type == tcp.LAYOUT_CHECK:
                    vals, verdict = tcp.read_check(f.payload, endian)
                    if verdict != stats["check"]:
                        say("layout check: " + ("ok" if verdict == 1 else "the gateway has no layout yet" if verdict == 2 else
                            f"MISMATCH: the gateway has inputs {vals[0]:08X}/{vals[1]} B, outputs {vals[2]:08X}/{vals[3]} B"))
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
            if latest is None or stats["check"] != 1:  # a layout that differs (or none yet): no outputs written
                continue
            raw, latest = latest, (latest if scan > 0 else None)
            plc.inputs = ins.unpack(raw)
            t_ns = plc.inputs["clock"]["t_ns"] if has_t else int((time.monotonic() - start) * 1e9)
            plc.t = t_ns * 1e-9
            if last_t is not None and t_ns < last_t:  # the simulation started over
                plc.memory.clear()
                plc.outputs = None
            last_t = t_ns
            if plc.outputs is None:  # the first outputs: what the line is doing (the gateway's HOLD)
                if time.monotonic() - hold_asked > 0.5:
                    hold_asked = time.monotonic()
                    cli.send(b"", tcp.HOLD, node, latest=False)
                continue
            if mod is not None:
                mod.step(plc)
            if acks[0]:
                plc.outputs["clock"]["ack_ns"] = t_ns
            if acks[1] and has_t:
                plc.outputs["clock"]["scan"] = plc.inputs["clock"].get("scan", 0)
            cli.send(outs.pack(plc.outputs), tcp.IO, node)
            stats["cycles"] += 1
        stats["memory"] = plc.memory
    except KeyboardInterrupt:
        pass
    finally:
        cli.close()
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", nargs="?", help="a folder (or a file in it) that a relative --config and --program are in")
    ap.add_argument("--config", help="the channels' config (studio/fieldbus/tcp.py: the format)")
    ap.add_argument("--channel", help="this PLC's channel in the config (its name; the only one if omitted)")
    ap.add_argument("--host", default="127.0.0.1", help="without --config: the gateway's address")
    ap.add_argument("--port", type=int, default=5001, help="without --config: the gateway's port")
    ap.add_argument("--node", type=int, help="this PLC's node id (1 byte; default the channel's, else 1)")
    ap.add_argument("--program", help="a file with step(plc)")
    ap.add_argument("--scan", type=float, default=0.0, help="s of wall time per cycle; 0: answer each input image")
    ap.add_argument("--big-endian", action="store_true", help="without --config: the gateway's byte order")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this many s (0: run on)")
    ap.add_argument("--print-layout", action="store_true", help="print the channel's offset tables and exit")
    a = ap.parse_args(argv)
    base = None
    if a.project:
        base = Path(a.project).expanduser()
        base = base if base.is_dir() else base.parent

    def beside(name: str) -> Path:
        p = Path(name).expanduser()
        return p if p.is_absolute() or base is None or p.exists() else base / p

    chan = tcp.channel(beside(a.config), a.channel) if a.config else None
    if a.print_layout:
        if chan is None:
            ap.error("--print-layout needs --config")
        print(chan.inputs.table(f"channel {chan.name} (port {chan.port}) inputs (simulation -> PLC):"))
        print()
        print(chan.outputs.table("outputs (PLC -> simulation):"))
        return 0
    prog = beside(a.program) if a.program else None
    run(chan, a.host, a.port, a.node, prog, a.scan, a.seconds, endian="BE" if a.big_endian else "LE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
