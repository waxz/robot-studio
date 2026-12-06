"""A PLC beside the simulation, timed: play a project in the real app (headless, locked to the wall clock) with the IO
bridge and a small PLC program as an external process, and report how its scans line up with the simulated time and
how long a sensor change takes to come back as a command.

The PLC watches the project's first ir_sensor: at each new edge it writes the edge count as a note on that sensor
(a command through the bridge). The note comes back in a later scan's inputs, so the round trip in simulated time is
(first inputs showing the note) - (first inputs showing the edge): the bridge sends, the PLC answers, the bridge
applies it at its next scan and sends it in the one after. The sensor itself is read every scan, so add up to one
scan for when in its scan the parcel arrived.

    ~/.venv-studio/bin/python tools/bench_plc.py                       (examples/long_line, 1x and 4x, 20 s each after
                                                                       60 s of filling the line)
    ~/.venv-studio/bin/python tools/bench_plc.py examples/pallet_line --speeds 1 --seconds 30 --json out.json

Per speed: the simulated/wall slope, the worker's time per frame (traction and motors, MuJoCo's steps, the scans),
the PLC's scan spacing in simulated and wall time, how late each scan ran after its inputs were due on the wall
clock, and the round trip. The project is copied to a temporary folder (with the folders beside it, for lib://).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio.app import StudioApp  # noqa: E402
from studio.config import AppConfig, SimulatorConfig  # noqa: E402
from studio.project import ControllerRef, load_project, save_project  # noqa: E402

PLC = '''
import time
EYE = {eye!r}
_log = open({log!r}, "a", buffering=1)


def step(io):
    t0 = time.monotonic()
    st = io.state(EYE)
    e = int(st["edges"])
    if e != io.memory.get("e"):
        io.memory["e"] = e
        io.note(EYE, ack=e)
    _log.write(f"{{t0:.6f}} {{io.t:.6f}} {{e}} {{int((st.get('notes') or {{}}).get('ack', -1))}} {{time.monotonic() - t0:.6f}}\\n")
'''


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _q(a) -> str:
    a = np.asarray(a, float)
    return f"p50 {np.percentile(a, 50):.2f} / p99 {np.percentile(a, 99):.2f} / max {a.max():.2f}" if len(a) else "-"


def run(src: Path, speed: float, seconds: float, scan: float | None, python: str, root: Path, warmup: float) -> dict:
    work = root / f"x{speed:g}"
    work.mkdir()
    for sib in src.parent.parent.iterdir():  # lib:// looks beside the project's folder
        if sib.is_dir() and sib != src.parent:
            (work / sib.name).symlink_to(sib.resolve())
    proj_dir = work / src.parent.name
    shutil.copytree(src.parent, proj_dir)
    path = proj_dir / src.name
    project = load_project(path)
    eye = next(e.id for e in project.elements if getattr(e, "kind", None) == "ir_sensor")
    log = work / "scans.txt"
    (proj_dir / "plc_bench.py").write_text(PLC.format(eye=eye, log=str(log)))
    ctrls = [c for c in project.controllers if c.type != "external" and c.use != "studio:io_bridge.py"]
    ctrls += [ControllerRef(use="studio:io_bridge.py"), ControllerRef(use="plc_bench.py", type="external")]
    upd = {"controllers": ctrls}
    if scan:
        upd["physics"] = project.physics.model_copy(update={"mujoco": project.physics.mujoco.model_copy(update={"scan": scan})})
    save_project(project.model_copy(update=upd), path)

    os.environ["STUDIO_LINK_NS"] = f"bench{os.getpid()}x{int(speed * 10)}"
    cfg = AppConfig(simulators={"mujoco": SimulatorConfig(python=str(Path(python).expanduser())), "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False)
    app.external.ask = False
    frames = []
    orig = app.step_physics

    def timed(*a, **k):
        r = orig(*a, **k)
        frames.append((time.monotonic(), float(app.sim["time"]), r["timing"]))
        return r

    app.step_physics = timed
    try:
        app.start()
        t0 = time.monotonic()
        while not any(p["state"] == "running" for p in app.external.state()["procs"].values()) and time.monotonic() - t0 < 30:
            time.sleep(0.1)
        time.sleep(2.0)  # the PLC attached
        if warmup > 0:  # the line filled first, as fast as it goes (a long line takes a minute to fill)
            app.set_sim(realtime=0.0)
            app.play()
            while app.sim["time"] < warmup:
                time.sleep(0.05)
            app.pause()
            frames.clear()
        app.set_sim(realtime=speed)
        app.play()
        time.sleep(seconds)
        sim = dict(app.sim)
        app.pause()
        units = (app.flow or {}).get("units", {})
        sim["parcels"] = sum(u.get("active", 0) for u in units.values() if u.get("kind") in ("source", "pallet"))
    finally:
        app.close()
        import fastmq

        from studio import robot_link as rl
        for k in ("inputs", "outputs"):
            fastmq.unlink(rl.topic(rl.BRIDGE, k))
    return analyse(frames, np.loadtxt(log, ndmin=2) if log.exists() else np.zeros((0, 5)), sim, speed)


def analyse(frames: list, S: np.ndarray, sim: dict, speed: float) -> dict:
    F = np.array([f[:2] for f in frames])
    T = [f[2] for f in frames]
    out = {"speed": speed, "actual": sim.get("actual"), "slips": sim.get("slips"), "frames": len(F),
           "parcels": sim.get("parcels")}
    if len(F) < 10 or len(S) < 10:
        return out
    w, s = F[:, 0] - F[0, 0], F[:, 1] - F[0, 1]
    out["slope"] = float(np.polyfit(w, s, 1)[0])
    busy = {k: [t[k] for t in T[5:]] for k in ("flow_ms", "physics_ms", "after_ms", "state_ms")}
    out["frame_ms"] = {k: float(np.median(v)) for k, v in busy.items()}
    out["frame_ms"]["total"] = float(np.median(np.sum([busy[k] for k in busy], axis=0)))
    out["steps"] = float(np.median([t["steps"] for t in T[5:]]))
    out["scans"] = float(np.median([t["scans"] for t in T[5:]]))
    sw, st, e, ack = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    keep = (st > F[5, 1]) & (st < F[-2, 1])
    sw, st, e, ack = sw[keep], st[keep], e[keep], ack[keep]
    a, b = np.polyfit(F[:, 1], F[:, 0], 1)  # the wall time each simulated time was due
    late = (sw - (a * st + b)) * 1e3
    gaps, gw = np.diff(st) * 1e3, np.diff(sw) * 1e3
    rt, rtw = [], []  # round trip per edge: inputs showing the edge -> inputs showing the PLC's note for it
    for n in np.unique(e[e > e[0]]):
        i, j = np.argmax(e >= n), np.argmax(ack >= n)
        if ack[j] >= n and j >= i:
            rt.append((st[j] - st[i]) * 1e3)
            rtw.append((sw[j] - sw[i]) * 1e3)
    out.update(plc_scans=int(len(st)), spacing_sim=_q(gaps), spacing_wall=_q(gw), late_ms=_q(late),
               edges=len(rt), round_trip_sim_ms=_q(rt), round_trip_wall_ms=_q(rtw))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", nargs="?", default=str(Path(__file__).resolve().parents[1] / "examples" / "long_line"))
    ap.add_argument("--speeds", default="1,4", help="comma-separated speeds (x real time)")
    ap.add_argument("--seconds", type=float, default=20.0, help="wall seconds of play per speed")
    ap.add_argument("--scan", type=float, help="physics.mujoco.scan to use (default: the project's)")
    ap.add_argument("--warmup", type=float, default=60.0, help="simulated seconds run first, as fast as it goes")
    ap.add_argument("--python", default=os.environ.get("STUDIO_TEST_MUJOCO_PYTHON", "~/.venv-robot/bin/python"))
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args()
    src = Path(args.project).expanduser().resolve()
    src = src / "project.yaml" if src.is_dir() else src
    results = []
    with tempfile.TemporaryDirectory(prefix="bench_plc_") as tmp:
        for speed in [float(x) for x in args.speeds.split(",")]:
            r = run(src, speed, args.seconds, args.scan, args.python, Path(tmp), args.warmup)
            results.append(r)
            print(f"== {src.parent.name} at {speed:g}x: actual {r.get('actual')}, slips {r.get('slips')}, "
                  f"slope {r.get('slope', float('nan')):.4f}, {r.get('parcels')} parcels out")
            if "frame_ms" in r:
                f = r["frame_ms"]
                print(f"   worker per frame (median): {f['total']:.2f} ms = traction+motors {f['flow_ms']:.2f}, "
                      f"physics {f['physics_ms']:.2f}, scans {f['after_ms']:.2f}, state {f['state_ms']:.2f}; "
                      f"{r['steps']:.0f} steps, {r['scans']:.0f} scans")
                print(f"   PLC scans {r['plc_scans']}: spacing sim ms {r['spacing_sim']}; wall ms {r['spacing_wall']}")
                print(f"   PLC scan after its inputs were due (wall ms): {r['late_ms']}")
                print(f"   round trip, edge -> PLC -> command seen ({r['edges']} edges): sim ms {r['round_trip_sim_ms']}; "
                      f"wall ms {r['round_trip_wall_ms']}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
