"""Runs a controller file (step(io)) as an external controller: a process of its own, as a PLC beside the simulation.

    ~/.venv-studio/bin/python -m studio.external_controller examples/pallet_line/plc.py --project examples/pallet_line

The studio starts it for an entry `{use: plc.py, type: external}` (studio/external.py). The file is written as an
inner controller is, with the same io (studio/workers/controls.py), but its io reaches the simulation through the
IO bridge (the inner controller studio:io_bridge.py, which the project must run) and the robots through their robot
programs, over fastmq shared memory (studio/robot_link.py):

  - each scan (4 ms of simulated time by default) the bridge sends the inputs (a binary frame, studio/bridge_codec.py,
    or JSON); step(io) runs on them (a PLC scan); its commands and notes go back;
  - io.robot(id).request("pick" | "place" | "home" | "stop", ...) sends a task to that robot's program; done(),
    failed(), status follow it (the program's status topic);
  - io.element(id), io.to_world(id, local): the project file's geometry;
  - io.log / io.info / io.warn / io.error print "<t> <LEVEL> <text>": the studio shows them in its log, by level.

The simulated time going backwards (a reset, a rebuild) starts it over: io.memory cleared, reset(io) if it has one.
An error in step() stops the process (exit 1), with the traceback in the log.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import traceback
from pathlib import Path

import numpy as np

LEVELS = ("debug", "info", "warn", "error")


def _rot(rpy_deg) -> np.ndarray:
    r, p, y = np.radians(rpy_deg)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


class RemoteRobot:
    """io.robot(id) in an external controller: tasks to its program, its status back; its joints, tool and gripper as
    the bridge reports them."""

    def __init__(self, io: "ExternalIO", rid: str):
        from studio import robot_link as rl

        self._io, self.id = io, rid
        self._task = rl.Writer(rl.topic(rid, "task"))
        self._status = rl.Reader(rl.topic(rid, "status"))
        self._st: dict = {}
        self._next = int(time.time() * 1000) % 1_000_000 * 1000  # ids unlikely to repeat across restarts

    def _poll(self) -> None:
        for st in self._status.drain():
            self._st = st

    def _sim(self) -> dict:
        return (self._io._inputs.get("robots") or {}).get(self.id, {})

    @property
    def connected(self) -> bool:
        """Its program is running (its status topic is alive and it has spoken)."""
        return self._status.connected and bool(self._st)

    @property
    def status(self) -> dict:
        return dict(self._st)

    @property
    def idle(self) -> bool:
        return self.connected and self._st.get("state") in ("idle", "done", "error") and not self._st.get("queue")

    @property
    def joints(self) -> dict:
        return dict(self._sim().get("joints") or {})

    @property
    def tool(self) -> dict:
        return dict(self._sim().get("tool") or {})

    @property
    def holding(self) -> bool:
        return bool(self._sim().get("holding"))

    def request(self, op: str, **args) -> int:
        self._next += 1
        self._task.send({"id": self._next, "op": op, **args})
        return self._next

    def done(self, tid: int) -> bool:
        return self._st.get("id") == tid and self._st.get("state") == "done"

    def failed(self, tid: int) -> bool:
        return self._st.get("id") == tid and self._st.get("state") == "error"

    def close(self) -> None:
        self._task.close()
        self._status.close()


class ExternalIO:
    """The io of an inner controller (studio/workers/flow.py, ControllerIO), over the IO bridge."""

    def __init__(self, project: Path | None, params: dict | None = None):
        self.memory: dict = {}
        self.params: dict = dict(params or {})
        self._inputs: dict = {}
        self._cmds: list[dict] = []
        self._notes: dict = {}
        self._queue: list = []
        self._edges_seen: dict = {}
        self._robots: dict[str, RemoteRobot] = {}
        self._elements: dict = {}
        if project is not None:
            from studio.project import load_project

            proj = load_project(project)
            self._elements = {e.id: e.model_dump(mode="json") for e in proj.elements}

    # ---- the scan --------------------------------------------------------------------------------------------------
    def _begin(self, inputs: dict) -> None:
        self._inputs = inputs
        self._cmds, self._notes = [], {}
        for r in self._robots.values():
            r._poll()

    def _due(self) -> None:
        due = [q for q in self._queue if q[0] <= self.t]
        self._queue = [q for q in self._queue if q[0] > self.t]
        for _, eid, cmd in sorted(due, key=lambda q: q[0]):
            self.command(eid, **cmd)

    def _reset(self) -> None:
        self.memory.clear()
        self._queue.clear()
        self._edges_seen.clear()

    # ---- what a controller reads ---------------------------------------------------------------------------------------
    @property
    def t(self) -> float:
        return float(self._inputs.get("t", 0.0))

    def _unit(self, eid: str) -> dict:
        u = (self._inputs.get("units") or {}).get(eid)
        if u is None:
            raise KeyError(f"no conveyor, source, chute or sensor '{eid}' in the bridge's inputs")
        return u

    def state(self, eid: str) -> dict:
        return dict(self._unit(eid))

    def ids(self, *kinds: str) -> list[str]:
        lay = getattr(self._inputs, "layout", None)
        if lay is not None:  # a binary frame: the kinds are in its layout
            return [k for k, kind in lay.kinds.items() if not kinds or kind in kinds]
        return [k for k, u in (self._inputs.get("units") or {}).items() if not kinds or u.get("kind") in kinds]

    def blocked(self, sensor: str) -> bool:
        return bool(self._unit(sensor).get("blocked"))

    def new_edges(self, sensor: str) -> int:
        edges = int(self._unit(sensor).get("edges", 0))
        n = edges - self._edges_seen.get(sensor, 0)
        self._edges_seen[sensor] = edges
        return max(0, n)

    def measured(self, sensor: str) -> dict | None:
        return self._unit(sensor).get("measured")

    def parcels_on(self, eid: str) -> list[list[float]]:
        if hasattr(self._inputs, "parcels_on"):  # a binary frame
            return self._inputs.parcels_on(eid).tolist()
        return list((self._inputs.get("parcels_on") or {}).get(eid, []))

    def pallet(self, eid: str) -> list[dict]:
        return list((self._inputs.get("pallets") or {}).get(eid, []))

    def robots(self) -> list[str]:
        return list(self._inputs.get("robots") or {})

    def robot(self, rid: str) -> RemoteRobot:
        if rid not in self._robots:
            self._robots[rid] = RemoteRobot(self, rid)
            self._robots[rid]._poll()
        return self._robots[rid]

    def element(self, eid: str) -> dict:
        el = self._elements.get(eid)
        if el is None:
            raise KeyError(f"no element '{eid}' in the project")
        params = {}
        if el.get("type") == "generator":
            from studio.workers.shapes import GENERATOR_DEFAULTS

            params = {**GENERATOR_DEFAULTS.get(el["kind"], {}), **(el.get("params") or {})}
        pose = el.get("pose") or {}
        return {"type": el.get("type"), "kind": el.get("kind"), "pos": list(pose.get("pos", [0, 0, 0])),
                "yaw_deg": float((pose.get("rpy_deg") or [0, 0, 0])[2]), "params": params}

    def to_world(self, eid: str, local) -> list[float]:
        el = self._elements.get(eid)
        if el is None:
            raise KeyError(f"no element '{eid}' in the project")
        pose = el.get("pose") or {}
        return (np.asarray(pose.get("pos", [0, 0, 0]), float) + _rot(pose.get("rpy_deg", [0, 0, 0])) @ np.asarray(local, float)).tolist()

    # ---- what a controller does --------------------------------------------------------------------------------------
    def command(self, eid: str, **cmd) -> None:
        self._cmds.append({"element": eid, **cmd})

    def later(self, seconds: float, eid: str, **cmd) -> None:
        self._queue.append((self.t + float(seconds), eid, cmd))

    def note(self, eid: str, **values) -> None:
        self._notes.setdefault(eid, {}).update(values)

    def log(self, *text, level: str = "info") -> None:
        level = level if level in LEVELS else "info"
        print(f"{self.t:9.2f} {level.upper():5s} " + " ".join(str(x) for x in text), flush=True)

    def debug(self, *text) -> None:
        self.log(*text, level="debug")

    def info(self, *text) -> None:
        self.log(*text, level="info")

    def warn(self, *text) -> None:
        self.log(*text, level="warn")

    def error(self, *text) -> None:
        self.log(*text, level="error")

    def close(self) -> None:
        for r in self._robots.values():
            r.close()


def load(path: Path):
    spec = importlib.util.spec_from_file_location(f"external_controller_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "step", None)):
        raise SystemExit(f"{path}: no step(io) function")
    return mod


def run(file: Path, project: Path | None, params: dict | None = None, once_connected=None) -> None:
    from studio import robot_link as rl

    mod = load(file)
    io = ExternalIO(project, params)
    from studio.bridge_codec import Decoder

    inputs_r = rl.Reader(rl.topic(rl.BRIDGE, "inputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY, raw=True)
    dec = Decoder()
    outputs_w = rl.Writer(rl.topic(rl.BRIDGE, "outputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY)
    print(f"{file.name}: waiting for the simulation (the project needs the inner controller studio:io_bridge.py)",
          flush=True)
    last_t, told = None, False
    try:
        while True:
            inp = None
            for raw in inputs_r.drain() or [inputs_r.receive(timeout=0.1)]:  # all, in order: layouts on the way
                if raw is not None:
                    inp = dec.feed(raw) or inp
            if inp is None:
                continue
            if not told:
                print(f"{file.name}: connected to the simulation", flush=True)
                told = True
            t = float(inp.get("t", 0.0))
            if last_t is not None and t < last_t - 1e-9:  # the simulation started over
                io._reset()
                if hasattr(mod, "reset"):
                    io._begin(inp)
                    mod.reset(io)
            last_t = t
            io._begin(inp)
            io._due()
            try:
                mod.step(io)
            except Exception:
                print(f"{t:9.2f} ERROR step() failed:\n" + traceback.format_exc(limit=6), flush=True)
                raise SystemExit(1)
            outputs_w.send({"t": t, "ack": t, "commands": io._cmds, "notes": io._notes})
    finally:
        io.close()
        inputs_r.close()
        outputs_w.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file", help="the controller file (step(io))")
    ap.add_argument("--project", help="the project (folder or project.yaml): io.element, io.to_world")
    ap.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="io.params (repeatable)")
    a = ap.parse_args(argv)
    project = None
    if a.project:
        project = Path(a.project).expanduser()
        project = project / "project.yaml" if project.is_dir() else project
    params = {}
    for kv in a.param:
        k, _, v = kv.partition("=")
        try:
            params[k] = float(v)
        except ValueError:
            params[k] = v
    try:
        run(Path(a.file).expanduser().resolve(), project, params)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
