"""Props and generated shapes as plain primitives, the same for every worker (numpy only).

    expand(element) -> [{"name", "type": box|sphere|cylinder|capsule, "size": [3], "pos": [3], "quat": [4] (w, x, y, z),
                         "rgba": [4], "dynamic": bool, "mass": float, "friction": float}]

Sizes follow the project file: box full extents; sphere (radius, -, -); cylinder and capsule (radius, length, -) along
the shape's z. Positions and orientations are in the world.
"""

from __future__ import annotations

import numpy as np

GENERATOR_DEFAULTS = {
    "stairs": {"steps": 6, "rise": 0.15, "run": 0.30, "width": 1.5},
    "ramp": {"length": 2.0, "width": 1.5, "angle_deg": 15.0, "thickness": 0.05},
    "wall": {"length": 2.0, "height": 1.0, "thickness": 0.1},
}


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _quat_rot(q, v):
    w, x, y, z = q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return r @ np.asarray(v, float)


def rpy_quat(rpy_deg) -> list[float]:
    """Roll, pitch, yaw in degrees (fixed X, then Y, then Z) -> (w, x, y, z)."""
    r, p, y = np.radians(rpy_deg) / 2
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy]


def _local_boxes(kind: str, p: dict) -> list[tuple[list, list, list]]:
    """(full extents, centre, quat) of a generator's boxes in its own frame."""
    if kind == "stairs":
        n, rise, run, width = int(p["steps"]), p["rise"], p["run"], p["width"]
        return [([run, width, rise * (i + 1)], [run * (i + 0.5), 0, rise * (i + 1) / 2], [1, 0, 0, 0])
                for i in range(max(1, n))]
    if kind == "ramp":
        length, width, t = p["length"], p["width"], p["thickness"]
        a = np.radians(p["angle_deg"])
        q = rpy_quat([0, -p["angle_deg"], 0])  # rises along +x
        centre = [length / 2 * np.cos(a) + t / 2 * np.sin(a), 0, length / 2 * np.sin(a) - t / 2 * np.cos(a)]
        return [([length, width, t], centre, q)]
    if kind == "wall":
        return [([p["length"], p["thickness"], p["height"]], [p["length"] / 2, 0, p["height"] / 2], [1, 0, 0, 0])]
    raise ValueError(f"unknown generator '{kind}'")


def expand(el: dict) -> list[dict]:
    pose = el.get("pose") or {}
    pos, quat = np.asarray(pose.get("pos", [0, 0, 0]), float), rpy_quat(pose.get("rpy_deg", [0, 0, 0]))
    rgba = [*el.get("color", [0.6, 0.6, 0.6]), 1.0]
    if el["type"] == "prop":
        return [{"name": f"{el['id']}/{el['shape']}", "type": el["shape"], "size": list(el["size"]),
                 "pos": pos.tolist(), "quat": [float(x) for x in quat], "rgba": rgba, "dynamic": bool(el.get("dynamic")),
                 "mass": float(el.get("mass", 1.0)), "friction": float(el.get("friction", 0.8))}]
    if el["type"] == "generator":
        params = {**GENERATOR_DEFAULTS[el["kind"]], **(el.get("params") or {})}
        out = []
        for k, (size, centre, q) in enumerate(_local_boxes(el["kind"], params)):
            out.append({"name": f"{el['id']}/{el['kind']}{k}", "type": "box", "size": size,
                        "pos": (pos + _quat_rot(quat, centre)).tolist(),
                        "quat": [float(x) for x in _quat_mul(quat, q)], "rgba": rgba,
                        "dynamic": False, "mass": 1.0, "friction": float(el.get("friction", 0.8))})
        return out
    return []
