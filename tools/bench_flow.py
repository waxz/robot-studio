"""The material flow's real-time performance, without a browser: build a project in the MuJoCo worker, step it frame
by frame as the app does (1/30 s of simulated time per frame), and report every few simulated seconds how many
parcels are out, the real-time factor (simulated seconds per wall second; 1.0 is real time) and where a frame's time
goes (the worker's own timing: traction and motors, MuJoCo's steps, the per-frame flow, the state sent back, the
transfer to the app).

    ~/.venv-studio/bin/python tools/bench_flow.py examples/long_line --seconds 120
    ~/.venv-studio/bin/python tools/bench_flow.py examples/merge_demo --seconds 60 --json out.json

The app adds its own cost on top (viser pose updates: every moving body, every frame), which this leaves out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio import library as lib  # noqa: E402
from studio.project import load_project, worker_payload  # noqa: E402
from studio.worker_client import WorkerClient  # noqa: E402

FRAME = 1 / 30


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", help="project.yaml or its folder")
    ap.add_argument("--seconds", type=float, default=60.0, help="simulated seconds to run")
    ap.add_argument("--report", type=float, default=5.0, help="a line every this many simulated seconds")
    ap.add_argument("--python", default=os.environ.get("STUDIO_TEST_MUJOCO_PYTHON", "~/.venv-robot/bin/python"),
                    help="the MuJoCo venv's Python")
    ap.add_argument("--json", help="write the rows here")
    args = ap.parse_args()

    path = Path(args.project).expanduser()
    path = path / "project.yaml" if path.is_dir() else path
    project = load_project(path).model_copy(update={"simulator": "mujoco"})
    warnings: list = []
    payload = worker_payload(project, path.parent, warnings=warnings, library=lib.library_dirs(project_dir=path.parent))
    rows = []
    with WorkerClient("mujoco", Path(args.python).expanduser()) as w:
        t0 = time.perf_counter()
        scene = w.request({"op": "build", "project": payload}, timeout=600)["scene"]
        build_s = time.perf_counter() - t0
        dt = float((scene.get("physics") or {}).get("timestep", 0.002))
        n = max(1, round(FRAME / dt))
        print(f"{project.name}: {len(scene['bodies'])} bodies, built in {build_s:.1f} s; timestep {dt * 1000:.1f} ms, "
              f"{n} steps a frame")
        print(f"{'sim s':>6} {'parcels':>7} {'RT x':>6} {'frame ms':>8} {'traction':>8} {'mujoco':>7} {'flow':>6} "
              f"{'state':>6} {'xfer':>6} {'contacts':>8}")
        acc = {"wall": 0.0, "flow": 0.0, "phys": 0.0, "after": 0.0, "state": 0.0, "frames": 0, "ncon": 0}
        sim, next_report = 0.0, args.report
        while sim < args.seconds:
            t = time.perf_counter()
            r = w.request({"op": "step", "n": n, "hold": None})
            wall = time.perf_counter() - t
            tm = r.get("timing") or {}
            acc["wall"] += wall
            acc["flow"] += tm.get("flow_ms", 0) / 1e3
            acc["phys"] += tm.get("physics_ms", 0) / 1e3
            acc["after"] += tm.get("after_ms", 0) / 1e3
            acc["state"] += tm.get("state_ms", 0) / 1e3
            acc["ncon"] = tm.get("ncon", 0)
            acc["frames"] += 1
            sim = float(r["time"])
            if r.get("unstable"):
                print(f"{sim:6.1f}  unstable: MuJoCo reset the state")
            if sim >= next_report:
                k = acc["frames"]
                inside = acc["flow"] + acc["phys"] + acc["after"] + acc["state"]
                row = {"sim_s": round(sim, 2), "parcels": (r.get("flow") or {}).get("parcels", 0),
                       "realtime_x": round(k * FRAME / acc["wall"], 3), "frame_ms": round(1e3 * acc["wall"] / k, 2),
                       "traction_ms": round(1e3 * acc["flow"] / k, 2), "mujoco_ms": round(1e3 * acc["phys"] / k, 2),
                       "flow_ms": round(1e3 * acc["after"] / k, 2), "state_ms": round(1e3 * acc["state"] / k, 2),
                       "transfer_ms": round(1e3 * (acc["wall"] - inside) / k, 2), "contacts": acc["ncon"]}
                rows.append(row)
                print(f"{row['sim_s']:6.1f} {row['parcels']:7d} {row['realtime_x']:6.2f} {row['frame_ms']:8.1f} "
                      f"{row['traction_ms']:8.1f} {row['mujoco_ms']:7.1f} {row['flow_ms']:6.1f} {row['state_ms']:6.1f} "
                      f"{row['transfer_ms']:6.1f} {row['contacts']:8d}")
                acc = {key: 0 if key != "ncon" else acc["ncon"] for key in acc}
                next_report += args.report
        lost = None
        units = (r.get("flow") or {}).get("units", {})
        if units:
            lost = {u: s.get("edges") for u, s in units.items() if s.get("kind") == "ir_sensor"}
        print(f"budget: a frame must take under {FRAME * 1000:.1f} ms for real time" + (f" · sensors: {lost}" if lost else ""))
    if args.json:
        Path(args.json).write_text(json.dumps({"project": project.name, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
