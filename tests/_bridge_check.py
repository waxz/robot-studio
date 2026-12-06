"""Run by tests/test_flow.py with the MuJoCo venv's Python: the IO bridge's binary inputs (studio/bridge_codec.py)
decoded against its JSON inputs on a project, scan after scan, and what each costs. Prints one JSON line."""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("STUDIO_LINK_NS", f"bcheck{os.getpid()}")

from studio import library as lib  # noqa: E402
from studio.bridge_codec import Decoder  # noqa: E402
from studio.controllers import io_bridge  # noqa: E402
from studio.project import load_project, worker_payload  # noqa: E402
from studio.workers.mujoco_worker import MujocoWorker  # noqa: E402


class IO:
    """The bridge's io: the flow's, with a memory of its own."""

    def __init__(self, io):
        self._io, self.memory, self.params = io, {}, {}

    def __getattr__(self, k):
        return getattr(self._io, k)


def diff(a, b, path="") -> list:
    """Where JSON (a, rounded to 4 decimals) and binary (b) differ beyond the rounding."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}: keys {sorted(set(a) ^ set(b))}"]
        return [x for k in a for x in diff(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: {len(a)} vs {len(b)} items"]
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in diff(u, v, f"{path}/{i}")]
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)):
        return [] if a == b and type(a) is type(b) else [f"{path}: {a!r} vs {b!r}"]
    return [] if isinstance(b, (int, float)) and abs(a - b) <= 0.5e-4 + 1e-9 else [f"{path}: {a!r} vs {b!r}"]


path = Path(sys.argv[1])
frames = int(sys.argv[2])
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # compare from this frame on (a line filled first)
w = MujocoWorker()
w.build(worker_payload(load_project(path), path.parent, library=lib.library_dirs(project_dir=path.parent)))
f = w.flow
io = IO(f.io)
dec = Decoder()
out = {"scans": 0, "diffs": [], "layouts": 0, "json_bytes": 0, "bin_bytes": 0, "parcel_rows": 0,
       "us": {"json_encode": 0.0, "bin_encode": 0.0, "json_decode": 0.0, "bin_decode_one": 0.0, "bin_decode_all": 0.0}}
for frame in range(frames):
    w.step(8)
    if frame % 5 or frame < start:
        continue
    t0 = time.perf_counter()
    js = io_bridge._encode(io_bridge._parts(io))
    t1 = time.perf_counter()
    changed, raw = io_bridge._frame(io)
    t2 = time.perf_counter()
    if changed:
        out["layouts"] += 1
        dec.feed(io.memory["enc"].layout)
    t3 = time.perf_counter()
    J = json.loads(js)
    t4 = time.perf_counter()
    fr = dec.feed(raw)
    some = next(iter(fr.layout.kinds))
    fr.get("units")[some]
    t5 = time.perf_counter()
    B = dec.feed(raw).to_dict()
    t6 = time.perf_counter()
    out["diffs"] += diff(J, B)[:5]
    out["scans"] += 1
    out["json_bytes"] = max(out["json_bytes"], len(js))
    out["bin_bytes"] = max(out["bin_bytes"], len(raw))
    out["parcel_rows"] = max(out["parcel_rows"], len(fr.rows))
    for k, dt in (("json_encode", t1 - t0), ("bin_encode", t2 - t1), ("json_decode", t4 - t3),
                  ("bin_decode_one", t5 - t4), ("bin_decode_all", t6 - t5)):
        out["us"][k] += 1e6 * dt
out["us"] = {k: round(v / max(1, out["scans"]), 1) for k, v in out["us"].items()}
out["diffs"] = out["diffs"][:10]
out["layout_bytes"] = len(io.memory["enc"].layout)
print(json.dumps(out))
