"""Run by tests/test_flow.py with the MuJoCo venv's Python: the flow's C kernel (flowkern.c) against its numpy code on
a project, state by state. Prints one JSON line."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("STUDIO_LINK_NS", f"kcheck{os.getpid()}")

import numpy as np  # noqa: E402

from studio import library as lib  # noqa: E402
from studio.project import load_project, worker_payload  # noqa: E402
from studio.workers.mujoco_worker import MujocoWorker  # noqa: E402

path = Path(sys.argv[1])
frames = int(sys.argv[2])
w = MujocoWorker()
w.build(worker_payload(load_project(path), path.parent, library=lib.library_dirs(project_dir=path.parent)))
f, d = w.flow, w.d
dt = float(w.m.opt.timestep)
out = {"kernel": f._ck is not None, "states": 0, "fallbacks": 0, "dqvel": 0.0, "dxfrc": 0.0, "touch": 0, "parcels_on": 0.0}
conv = [u.id for u in f.order if u.kind in ("belt", "roller", "curved_belt", "curved_roller", "polygon_belt")]
for frame in range(frames):
    w.step(8)
    if frame % 10 or f._ck is None:
        continue
    q0, x0 = d.qvel.copy(), d.xfrc_applied.copy()
    if not f._traction_c(dt):
        out["fallbacks"] += 1
        continue
    qc, xc = d.qvel.copy(), d.xfrc_applied.copy()
    tc = [set(u.touch) for u in f.order]
    texts = f.io._parcels_on_json(conv)
    arrays = [f.io._parcels_on_array(c) for c in conv]
    out["parcels_on"] = max([out["parcels_on"]] + [float(np.abs(np.array(json.loads(t)).reshape(-1, 3) - a).max())
                                                  for t, a in zip(texts, arrays) if len(a)])
    d.qvel[:], d.xfrc_applied[:] = q0, x0
    ck, f._ck = f._ck, None
    f._groups_key = b""
    f._traction(dt)
    f._ck = ck
    out["dqvel"] = max(out["dqvel"], float(np.abs(d.qvel - qc).max()))
    out["dxfrc"] = max(out["dxfrc"], float(np.abs(d.xfrc_applied - xc).max()))
    out["touch"] += sum(a != set(u.touch) for a, u in zip(tc, f.order))
    out["states"] += 1
out["parcels"] = int(f.p_active.sum())
print(json.dumps(out))
