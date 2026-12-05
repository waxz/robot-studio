"""Props, generated shapes and a layout's walls as plain primitives, the same for every worker (numpy only).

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
    """(full extents, centre, quat) of a terrain generator's boxes in its own frame."""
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


# ---- equipment ------------------------------------------------------------------------------------------------------
# Material-handling equipment from a few numbers, as plc_simulator draws it (its heights.py, equipment_geometry.py):
# the frame at the start of the conveyor on the floor, travel along +x, the belt or roller top at `height` (0.75 m,
# a conveyor's working height). Static geometry: parts sit where the numbers put them (a pusher's `stroke`, an
# elevator's `platform`, a wheel sorter's `steer_deg`), nothing moves by itself yet.
FRAME, BELT, ROLLER, LEG, ACCENT, DARK = ((0.55, 0.60, 0.66), (0.14, 0.15, 0.17), (0.76, 0.78, 0.81),
                                          (0.42, 0.45, 0.50), (0.96, 0.55, 0.15), (0.30, 0.32, 0.36))
MAX_ROLLERS = 200
Y_AXIS = rpy_quat([90, 0, 0])  # a cylinder's length (its z) along y


def _box(size, centre, rgba=None, q=(1.0, 0.0, 0.0, 0.0), name="part"):
    return {"type": "box", "size": [float(v) for v in size], "centre": [float(v) for v in centre], "quat": list(q),
            "rgba": rgba, "name": name}


def _cyl(radius, length, centre, q=Y_AXIS, rgba=None, name="roller"):
    return {"type": "cylinder", "size": [float(radius), float(length), 0.0], "centre": [float(v) for v in centre],
            "quat": [float(v) for v in q], "rgba": rgba, "name": name}


def _legs(x0: float, x1: float, half_w: float, top: float, pitch: float) -> list[dict]:
    """Stands under a conveyor from x0 to x1: a pair of legs every `pitch`, the first and last near the ends."""
    n = max(2, int(np.ceil((x1 - x0 - 0.2) / max(pitch, 0.3))) + 1)
    out = []
    for x in np.linspace(x0 + 0.1, x1 - 0.1, n):
        for y in (-half_w, half_w):
            out.append(_box([0.05, 0.05, top], [x, y, top / 2], LEG, name="leg"))
        out.append(_box([0.04, 2 * half_w, 0.04], [x, 0, 0.15], LEG, name="brace"))
    return out


def _belt_section(length, width, height, frame_h, leg_pitch, drum_d, frame=None) -> list[dict]:
    r = drum_d / 2
    hw = width / 2 + 0.03
    parts = [_box([max(length - drum_d, 0.01), width, 0.012], [length / 2, 0, height - 0.006], BELT, name="belt")]
    parts += [_cyl(r, width, [x, 0, height - r], name="drum") for x in (r, length - r)]
    parts += [_box([length, 0.04, frame_h], [length / 2, y, height + 0.02 - frame_h / 2], frame, name="frame")
              for y in (-hw, hw)]
    return parts + _legs(0, length, hw, height + 0.02 - frame_h, leg_pitch)


def _equipment(kind: str, p: dict) -> list[dict]:
    if kind == "belt":
        return _belt_section(p["length"], p["width"], p["height"], p["frame"], p["leg_pitch"], p["drum_d"])
    if kind == "roller":
        length, width, height, r = p["length"], p["width"], p["height"], p["roller_d"] / 2
        n = int(min(MAX_ROLLERS, max(1, np.floor(length / max(p["pitch"], 2 * r + 0.002)))))
        parts = [_cyl(r, width, [(i + 0.5) * length / n, 0, height - r], rgba=ROLLER) for i in range(n)]
        hw = width / 2 + 0.03
        parts += [_box([length, 0.04, p["frame"]], [length / 2, y, height + 0.01 - p["frame"] / 2], name="frame")
                  for y in (-hw, hw)]
        return parts + _legs(0, length, hw, height + 0.01 - p["frame"], p["leg_pitch"])
    if kind == "diverter":  # a paddle pusher over a belt section (equipment_geometry.pusher_parts)
        length, width, height = p["length"], p["width"], p["height"]
        parts = _belt_section(length, width, height, 0.12, 10.0, 0.1)
        side = -1.0 if p["side"] >= 0 else 1.0  # side +1: pushes to the left (+y), so it stands on the right
        edge = side * (width / 2 + 0.05)
        travel = width * 0.85
        stroke = float(np.clip(p["stroke"], 0, 1))
        plate_len = length * 0.8
        plate_y = edge - side * travel * stroke
        body_len = travel + 0.12
        body_y = edge + side * (0.08 + body_len / 2)
        z = height + 0.02 + 0.09
        parts.append(_box([0.22, body_len, 0.12], [length / 2, body_y, z], DARK, name="cylinder_body"))
        parts.append(_box([0.06, 0.06, z], [length / 2, body_y + side * body_len / 2, z / 2], LEG, name="post"))
        parts.append(_box([plate_len, 0.04, 0.16], [length / 2, plate_y, z], ACCENT, name="plate"))
        for dx in (-0.3 * plate_len, 0.3 * plate_len):  # guide rods from the body to the plate
            y0, y1 = plate_y, body_y - side * body_len / 2
            parts.append(_cyl(0.012, abs(y1 - y0) + 0.02, [length / 2 + dx, (y0 + y1) / 2, z], rgba=ROLLER, name="rod"))
        return parts
    if kind == "wheel_sorter":  # pop-up steerable wheels in a deck: rows across the travel
        length, width, height = p["length"], p["width"], p["height"]
        rows, cols = max(1, int(p["rows"])), max(1, int(p["columns"]))
        steer = rpy_quat([0, 0, p["steer_deg"]])
        q = _quat_mul(steer, Y_AXIS)  # each wheel's axle across the travel, turned by the steer angle
        wr = 0.035
        parts = []
        for i in range(rows):
            for j in range(cols):
                x = (i + 0.5) * length / rows
                y = (j + 0.5) * width / cols - width / 2
                parts.append(_cyl(wr, 0.022, [x, y, height - wr + 0.008], q=q, rgba=DARK, name="wheel"))
        parts.append(_box([length, width, 0.03], [length / 2, 0, height - 0.06], LEG, name="deck"))
        hw = width / 2 + 0.03
        parts += [_box([length, 0.04, 0.12], [length / 2, y, height + 0.02 - 0.06], name="frame") for y in (-hw, hw)]
        return parts + _legs(0, length, hw, height - 0.08, 10.0)
    if kind == "elevator":  # a vertical lift: four masts, a carriage with a roller deck at `platform` (levels)
        length, width = p["length"], p["width"]
        levels = max(2, int(p["levels"]))
        top = p["height"] + (levels - 1) * p["level_height"]
        z = p["height"] + float(np.clip(p["platform"], 0, levels - 1)) * p["level_height"]
        mast = top + 0.5
        parts = [_box([0.1, 0.1, mast], [x, y, mast / 2], name="mast")
                 for x in (-0.06, length + 0.06) for y in (-width / 2 - 0.06, width / 2 + 0.06)]
        parts += [_box([length + 0.22, 0.08, 0.08], [length / 2, y, mast - 0.04], name="beam") for y in (-width / 2 - 0.06, width / 2 + 0.06)]
        parts.append(_box([length, width, 0.06], [length / 2, 0, z - 0.11], DARK, name="carriage"))
        n = int(min(MAX_ROLLERS, max(1, np.floor(length / 0.1))))
        r = 0.025
        parts += [_cyl(r, width - 0.06, [(i + 0.5) * length / n, 0, z - r], rgba=ROLLER) for i in range(n)]
        parts += [_box([0.06, 0.05, 0.25], [x, y, z - 0.05], LEG, name="guide")
                  for x in (0.02, length - 0.02) for y in (-width / 2 - 0.01, width / 2 + 0.01)]
        for k in range(levels):  # a level mark on a mast: where the conveyors meet it
            parts.append(_box([0.02, 0.12, 0.02], [-0.12, -width / 2 - 0.06, p["height"] + k * p["level_height"]], ACCENT, name="level"))
        return parts
    raise ValueError(f"unknown generator '{kind}'")


TERRAIN = ("stairs", "ramp", "wall")
EQUIPMENT_DEFAULTS = {
    "belt": {"length": 3.0, "width": 0.6, "height": 0.75, "frame": 0.12, "leg_pitch": 1.5, "drum_d": 0.1},
    "roller": {"length": 3.0, "width": 0.6, "height": 0.75, "roller_d": 0.05, "pitch": 0.1, "frame": 0.12,
               "leg_pitch": 1.5},
    "diverter": {"length": 1.0, "width": 0.6, "height": 0.75, "stroke": 0.0, "side": 1.0},
    "wheel_sorter": {"length": 1.0, "width": 0.6, "height": 0.75, "rows": 6, "columns": 5, "steer_deg": 0.0},
    "elevator": {"length": 1.4, "width": 1.0, "height": 0.75, "levels": 2, "level_height": 1.0, "platform": 0.0},
}
GENERATOR_DEFAULTS.update(EQUIPMENT_DEFAULTS)


def _parts(kind: str, p: dict) -> list[dict]:
    if kind in TERRAIN:
        return [{"type": "box", "size": size, "centre": centre, "quat": q, "rgba": None, "name": kind}
                for size, centre, q in _local_boxes(kind, p)]
    return _equipment(kind, p)


def expand(el: dict) -> list[dict]:
    pose = el.get("pose") or {}
    pos, quat = np.asarray(pose.get("pos", [0, 0, 0]), float), rpy_quat(pose.get("rpy_deg", [0, 0, 0]))
    rgba = [*(el.get("color") or [0.6, 0.6, 0.6]), 1.0]
    if el["type"] == "prop":
        return [{"name": f"{el['id']}/{el['shape']}", "type": el["shape"], "size": list(el["size"]),
                 "pos": pos.tolist(), "quat": [float(x) for x in quat], "rgba": rgba, "dynamic": bool(el.get("dynamic")),
                 "mass": float(el.get("mass", 1.0)), "friction": float(el.get("friction", 0.8))}]
    if el["type"] in ("generator", "layout"):
        if el["type"] == "layout":  # walls from a drawing, made by the studio (studio.cad.dxf.walls)
            rgba = [*el.get("wall_color", [0.8, 0.8, 0.82]), 1.0]
            parts = [{"type": "box", "size": size, "centre": centre, "quat": q, "rgba": None, "name": "wall"}
                     for size, centre, q in el.get("boxes") or []]
        else:
            parts = _parts(el["kind"], {**GENERATOR_DEFAULTS[el["kind"]], **(el.get("params") or {})})
        out = []
        for k, part in enumerate(parts):  # the element's colour where a part has none (a conveyor's frame)
            out.append({"name": f"{el['id']}/{part['name']}{k}", "type": part["type"], "size": part["size"],
                        "pos": (pos + _quat_rot(quat, part["centre"])).tolist(),
                        "quat": [float(x) for x in _quat_mul(quat, part["quat"])],
                        "rgba": [*part["rgba"], 1.0] if part["rgba"] else rgba,
                        "dynamic": False, "mass": 1.0, "friction": float(el.get("friction", 0.8))})
        return out
    return []
