"""Props, generated shapes and a layout's walls as plain primitives, the same for every worker (numpy only).

    expand(element) -> [{"name", "type": box|sphere|cylinder|capsule, "size": [3], "pos": [3], "quat": [4] (w, x, y, z),
                         "rgba": [4], "dynamic": bool, "mass": float, "friction": float}]

Sizes follow the project file: box full extents; sphere (radius, -, -); cylinder and capsule (radius, length, -) along
the shape's z. Positions and orientations are in the world.
"""

from __future__ import annotations

import numpy as np

# the generator kinds the material flow drives (studio/workers/flow.py; MuJoCo only)
CONVEYORS = {"belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter", "elevator"}
FLOW_KINDS = CONVEYORS | {"source", "pallet", "chute", "ir_sensor", "laser_banner", "control_panel"}

GENERATOR_DEFAULTS = {
    "stairs": {"steps": 6, "rise": 0.15, "run": 0.30, "width": 1.5},
    "ramp": {"length": 2.0, "width": 1.5, "angle_deg": 15.0, "thickness": 0.05},
    "wall": {"length": 2.0, "height": 1.0, "thickness": 0.1},
    # a wall along an arc: the origin is the circle's centre (as a curved conveyor's); start_deg -> end_deg
    "curved_wall": {"radius": 1.0, "start_deg": 0.0, "end_deg": 90.0, "height": 1.0, "thickness": 0.1},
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
    if kind == "curved_wall":  # chords of at most 5 degrees, a little long so the joints close
        r, h, t = float(p["radius"]), float(p["height"]), float(p["thickness"])
        a0, a1 = np.radians(float(p["start_deg"])), np.radians(float(p["end_deg"]))
        sweep = a1 - a0 if abs(a1 - a0) > 1e-9 else np.pi / 2
        n = max(1, int(np.ceil(abs(np.degrees(sweep)) / 5)))
        da = sweep / n
        out = []
        for k in range(n):
            a = a0 + da * (k + 0.5)
            out.append(([2 * r * abs(np.sin(da / 2)) + t * 0.5, t, h], [r * np.cos(a), r * np.sin(a), h / 2],
                        rpy_quat([0, 0, np.degrees(a) + 90])))
        return out
    raise ValueError(f"unknown generator '{kind}'")


# ---- equipment ------------------------------------------------------------------------------------------------------
# Material-handling equipment from a few numbers, as plc_simulator draws it (its heights.py, equipment_geometry.py):
# the frame at the start of the conveyor on the floor, travel along +x, the belt or roller top at `height` (0.75 m,
# a conveyor's working height); a curved conveyor's origin is the centre of its circle. Each part says what it is for
# the material flow (studio/workers/flow.py, MuJoCo): role "surface" carries parcels, a `group` moves together
# (a pusher's plate, an elevator's carriage, each sorter wheel), `collide` False is drawn only (a source's area).
FRAME, BELT, ROLLER, LEG, ACCENT, DARK = ((0.55, 0.60, 0.66), (0.14, 0.15, 0.17), (0.76, 0.78, 0.81),
                                          (0.42, 0.45, 0.50), (0.96, 0.55, 0.15), (0.30, 0.32, 0.36))
MAX_ROLLERS = 200
BELT_T = 0.05  # the belt as a slab this thick (its top at `height`): thin boxes make MuJoCo box contacts jump
Y_AXIS = rpy_quat([90, 0, 0])  # a cylinder's length (its z) along y
X_AXIS = rpy_quat([0, 90, 0])  # ... along x


def _box(size, centre, rgba=None, q=(1.0, 0.0, 0.0, 0.0), name="part", **tags):
    return {"type": "box", "size": [float(v) for v in size], "centre": [float(v) for v in centre],
            "quat": [float(v) for v in q], "rgba": rgba, "name": name, **tags}


def _cyl(radius, length, centre, q=Y_AXIS, rgba=None, name="roller", **tags):
    return {"type": "cylinder", "size": [float(radius), float(length), 0.0], "centre": [float(v) for v in centre],
            "quat": [float(v) for v in q], "rgba": rgba, "name": name, **tags}


def _legs(x0: float, x1: float, half_w: float, top: float, pitch: float) -> list[dict]:
    """Stands under a conveyor from x0 to x1: a pair of legs every `pitch`, the first and last near the ends."""
    n = max(2, int(np.ceil((x1 - x0 - 0.2) / max(pitch, 0.3))) + 1)
    out = []
    for x in np.linspace(x0 + 0.1, x1 - 0.1, n):
        for y in (-half_w, half_w):
            out.append(_box([0.05, 0.05, top], [x, y, top / 2], LEG, name="leg"))
        out.append(_box([0.04, 2 * half_w, 0.04], [x, 0, 0.15], LEG, name="brace"))
    return out


def _open(p: dict) -> set:
    """The sides without a frame, so parcels can leave there: "left" is +y (left of the travel)."""
    return {"none": set(), "left": {1}, "right": {-1}, "both": {1, -1}}.get(str(p.get("open_side", "none")), set())


def _openings(p: dict) -> dict[int, list[tuple[float, float]]]:
    """Gaps in the side frames, where conveyors merge in or parcels leave: "left:1.6-2.4, right:2.6-3.4" (metres
    along the conveyor from its start; left is +y)."""
    out: dict[int, list[tuple[float, float]]] = {1: [], -1: []}
    for item in str(p.get("openings") or "").replace(";", ",").split(","):
        side, _, span = item.strip().partition(":")
        a, _, b = span.partition("-")
        try:
            out[{"left": 1, "right": -1}[side.strip()]].append((float(a), float(b)))
        except (KeyError, ValueError):
            continue
    return out


def _frame_pieces(length: float, gaps: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """[0, length] without the gaps: where a side frame stands."""
    pieces, x = [], 0.0
    for a, b in sorted((max(0.0, min(a, b)), min(length, max(a, b))) for a, b in gaps):
        if a > x + 0.02:
            pieces.append((x, a))
        x = max(x, b)
    if length > x + 0.02:
        pieces.append((x, length))
    return pieces


def _side_frames(length, hw, top, frame_h, frame, p, open_sides=()) -> list[dict]:
    """The two side frames, without the open sides and the openings."""
    gaps = _openings(p)
    out = []
    for y in (-hw, hw):
        side = int(np.sign(y))
        if side in open_sides:
            continue
        for a, b in _frame_pieces(length, gaps[side]):
            out.append(_box([b - a, 0.04, frame_h], [(a + b) / 2, y, top - frame_h / 2], frame, name="frame"))
    return out


def _belt_section(length, width, height, frame_h, leg_pitch, drum_d, frame=None, open_sides=(), p=None) -> list[dict]:
    r = drum_d / 2
    hw = width / 2 + 0.03
    # the slab runs the full length (no seam where conveyors meet); the drums sit just under it
    parts = [_box([length, width, BELT_T], [length / 2, 0, height - BELT_T / 2], BELT, name="belt", role="surface")]
    parts += [_cyl(r, width, [x, 0, height - r - 0.004], name="drum") for x in (r, length - r)]
    parts += _side_frames(length, hw, height + 0.02, frame_h, frame, p or {}, open_sides)
    # an open side keeps a frame rail below the belt (no bump for a parcel leaving there)
    parts += [_box([length, 0.04, frame_h], [length / 2, y, height - BELT_T - frame_h / 2], frame, name="frame")
              for y in (-hw, hw) if np.sign(y) in open_sides]
    return parts + _legs(0, length, hw, height + 0.02 - frame_h, leg_pitch)


def parse_outline(text) -> list[tuple[float, float]]:
    """A polygon belt's outline: "x,y x,y x,y ..." (metres, its own frame), at least three corners."""
    pts = []
    for item in str(text).replace(";", " ").split():
        x, _, y = item.partition(",")
        pts.append((float(x), float(y)))
    if len(pts) < 3:
        raise ValueError(f"an outline needs 3 corners or more: '{text}'")
    return pts


def _area(poly) -> float:
    a = np.asarray(poly, float)
    return 0.5 * float(np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1]))


def _is_convex(poly) -> bool:
    a = np.asarray(poly, float)
    d1, d2 = np.roll(a, -1, 0) - a, np.roll(a, -2, 0) - np.roll(a, -1, 0)
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    return bool(np.all(cross >= -1e-12) or np.all(cross <= 1e-12))


def triangulate(poly) -> list[tuple[int, int, int]]:
    """Ear clipping: the triangles (corner indices) of a simple polygon, counter-clockwise."""
    idx = list(range(len(poly)))
    if _area(poly) < 0:
        idx.reverse()
    a = np.asarray(poly, float)
    out = []

    def inside(p, t):
        (x1, y1), (x2, y2), (x3, y3) = t
        d = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        if abs(d) < 1e-15:
            return False
        l1 = ((y2 - y3) * (p[0] - x3) + (x3 - x2) * (p[1] - y3)) / d
        l2 = ((y3 - y1) * (p[0] - x3) + (x1 - x3) * (p[1] - y3)) / d
        return l1 > 1e-9 and l2 > 1e-9 and 1 - l1 - l2 > 1e-9

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            p0, p1, p2 = a[i0], a[i1], a[i2]
            if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) <= 1e-12:
                continue  # a reflex corner
            if any(inside(a[j], (p0, p1, p2)) for j in idx if j not in (i0, i1, i2)):
                continue
            out.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            break
    if len(idx) == 3:
        out.append(tuple(idx))
    return out


def prism_mesh(verts, thickness: float) -> tuple[np.ndarray, np.ndarray]:
    """A flat polygon slab: vertices (2n, 3) and triangles, centred on z = 0 (from -thickness/2 to +thickness/2)."""
    v = np.asarray(verts, float)
    if _area(v) < 0:
        v = v[::-1]
    n = len(v)
    h = thickness / 2
    pts = np.vstack([np.c_[v, np.full(n, -h)], np.c_[v, np.full(n, h)]])
    faces = []
    for i0, i1, i2 in triangulate(v):
        faces += [(n + i0, n + i1, n + i2), (i2, i1, i0)]  # top up, bottom down
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, j, n + j), (i, n + j, n + i)]
    return pts, np.asarray(faces, np.int64)


def _prism(verts, thickness, centre, rgba=None, name="slab", **tags) -> dict:
    return {"type": "prism", "size": [float(thickness), 0.0, 0.0], "verts": [[float(x), float(y)] for x, y in verts],
            "centre": [float(c) for c in centre], "quat": [1.0, 0.0, 0.0, 0.0], "rgba": rgba, "name": name, **tags}


def _polygon_belt(p: dict) -> list[dict]:
    """A belt of any outline (a merge piece, a wedge after a sorter): the slab (one convex piece, or triangles), guide
    rails `frame` high above the belt on the edges listed in `frame_edges` (edge i runs from corner i to corner i + 1),
    legs at the corners."""
    poly = parse_outline(p["outline"])
    h = p["height"]
    pieces = [poly] if _is_convex(poly) else [[poly[i] for i in t] for t in triangulate(poly)]
    parts = [_prism(piece, BELT_T, [0, 0, h - BELT_T / 2], BELT, name="belt", role="surface") for piece in pieces]
    ccw = _area(poly) > 0
    a = np.asarray(poly, float)
    for item in str(p.get("frame_edges") or "").replace(";", ",").split(","):
        if not item.strip():
            continue
        i = int(item) % len(poly)
        p0, p1 = a[i], a[(i + 1) % len(poly)]
        e = p1 - p0
        length = float(np.hypot(*e))
        if length < 0.02:
            continue
        out = np.array([e[1], -e[0]]) / length * (1 if ccw else -1)  # outwards
        mid = (p0 + p1) / 2 + out * 0.02
        rail = p["frame"] + BELT_T  # a guide rail: from under the slab up to `frame` above the belt
        parts.append(_box([length, 0.04, rail], [mid[0], mid[1], h - BELT_T + rail / 2],
                          q=rpy_quat([0, 0, np.degrees(np.arctan2(e[1], e[0]))]), name="frame"))
    c = a.mean(axis=0)
    top = h - BELT_T
    for v in a:  # a leg under each corner, a little inside
        q = v + (c - v) / max(np.linalg.norm(c - v), 1e-9) * 0.08
        parts.append(_box([0.05, 0.05, top], [q[0], q[1], top / 2], LEG, name="leg"))
    return parts


def arc_sweep(p: dict) -> tuple[float, float, float]:
    """A curved conveyor's start angle, signed sweep (rad; + counter-clockwise) and travel sign."""
    a0, a1 = np.radians(p["start_deg"]), np.radians(p["end_deg"])
    sweep = a1 - a0 if abs(a1 - a0) > 1e-9 else np.pi / 2
    return float(a0), float(sweep), 1.0 if sweep > 0 else -1.0


def _curved(p: dict, rollers: bool) -> list[dict]:
    """A curved belt (arc segments) or curved roller conveyor (rollers along the radii), origin at the centre."""
    rc, w, h = max(p["radius"], p["width"] / 2 + 0.05), p["width"], p["height"]
    a0, sweep, _ = arc_sweep(p)
    r_in, r_out = rc - w / 2, rc + w / 2
    parts = []
    # rollers and belt carry the same way: the belt's segments are the surface; with rollers they are not drawn
    nseg = max(2, int(np.ceil(abs(np.degrees(sweep)) / 5)))
    da = sweep / nseg
    for k in range(nseg):
        a = a0 + da * (k + 0.5)
        chord = 2 * r_out * abs(np.sin(da / 2)) * 1.04
        parts.append(_box([chord, w, BELT_T], [rc * np.cos(a), rc * np.sin(a), h - BELT_T / 2], BELT,
                          q=rpy_quat([0, 0, np.degrees(a) + 90]), name="belt", role="surface", draw=not rollers))
    if rollers:
        n = int(min(MAX_ROLLERS, max(2, abs(sweep) * rc / max(p["pitch"], p["roller_d"] + 0.002))))
        r = p["roller_d"] / 2
        for k in range(n):
            a = a0 + sweep * (k + 0.5) / n
            parts.append(_cyl(r, w, [rc * np.cos(a), rc * np.sin(a), h - r], q=_quat_mul(rpy_quat([0, 0, np.degrees(a)]), X_AXIS),
                              rgba=ROLLER, name="roller", collide=False))
    n = max(2, int(np.ceil(abs(np.degrees(sweep)) / 5)))
    da = sweep / n
    for rr in (r_in - 0.03, r_out + 0.03):  # side frames
        for k in range(n):
            a = a0 + da * (k + 0.5)
            parts.append(_box([2 * rr * abs(np.sin(da / 2)) * 1.02, 0.04, p["frame"]],
                              [rr * np.cos(a), rr * np.sin(a), h + 0.02 - p["frame"] / 2], q=rpy_quat([0, 0, np.degrees(a) + 90]),
                              name="frame"))
    legs = max(2, int(np.ceil(abs(sweep) * rc / max(p["leg_pitch"], 0.3))) + 1)
    top = h + 0.02 - p["frame"]
    for a in np.linspace(a0 + 0.1 / rc * np.sign(sweep), a0 + sweep - 0.1 / rc * np.sign(sweep), legs):
        for rr in (r_in - 0.03, r_out + 0.03):
            parts.append(_box([0.05, 0.05, top], [rr * np.cos(a), rr * np.sin(a), top / 2], LEG, name="leg"))
    return parts


def pusher_geometry(p: dict) -> dict:
    """A diverter's pusher: which side it stands on, its travel, and the plate's y at a stroke (0 home .. 1 across).
    `reach`: where a full stroke leaves the plate, m past the belt's far edge (0: at the edge, so a parcel is pushed
    all the way off; negative: short of it, as the old pusher that stopped at 85 % of the width)."""
    width = p["width"]
    side = -1.0 if p["side"] >= 0 else 1.0  # side +1: pushes to the left (+y), so it stands on the right
    edge = side * (width / 2 + 0.05)
    travel = max(0.1, width + 0.05 + float(p.get("reach", 0.0)))
    return {"side": side, "edge": edge, "travel": travel, "plate_y": lambda s: edge - side * travel * float(np.clip(s, 0, 1))}


def _equipment(kind: str, p: dict) -> list[dict]:
    if kind == "belt":
        return _belt_section(p["length"], p["width"], p["height"], p["frame"], p["leg_pitch"], p["drum_d"],
                             open_sides=_open(p), p=p)
    if kind == "roller":
        length, width, height, r = p["length"], p["width"], p["height"], p["roller_d"] / 2
        n = int(min(MAX_ROLLERS, max(1, np.floor(length / max(p["pitch"], 2 * r + 0.002)))))
        # the same physics as a belt: one flat surface (not drawn) carries; the rollers are what is drawn
        parts = [_box([length, width, BELT_T], [length / 2, 0, height - BELT_T / 2], BELT, name="surface", role="surface",
                      draw=False)]
        parts += [_cyl(r, width, [(i + 0.5) * length / n, 0, height - r], rgba=ROLLER, name="roller", collide=False)
                  for i in range(n)]
        hw = width / 2 + 0.03
        parts += _side_frames(length, hw, height + 0.01, p["frame"], None, p, _open(p))
        return parts + _legs(0, length, hw, height + 0.01 - p["frame"], p["leg_pitch"])
    if kind in ("curved_belt", "curved_roller"):
        return _curved(p, rollers=kind == "curved_roller")
    if kind == "polygon_belt":
        return _polygon_belt(p)
    if kind == "diverter":  # a paddle pusher over a belt section (equipment_geometry.pusher_parts)
        length, width, height = p["length"], p["width"], p["height"]
        g = pusher_geometry(p)
        parts = _belt_section(length, width, height, 0.12, 10.0, 0.1, open_sides={-g["side"]})  # it pushes out there
        side, edge, travel = g["side"], g["edge"], g["travel"]
        plate_len = length * 0.8
        plate_y = g["plate_y"](p["stroke"])
        body_len = travel + 0.12
        body_y = edge + side * (0.08 + body_len / 2)
        z = height + 0.02 + 0.09
        parts.append(_box([0.22, body_len, 0.12], [length / 2, body_y, z], DARK, name="cylinder_body"))
        parts.append(_box([0.06, 0.06, z], [length / 2, body_y + side * body_len / 2, z / 2], LEG, name="post"))
        parts.append(_box([plate_len, 0.04, 0.16], [length / 2, plate_y, z], ACCENT, name="plate", group="plate"))
        for dx in (-0.3 * plate_len, 0.3 * plate_len):  # guide rods from the plate back through the body
            parts.append(_cyl(0.012, body_len, [length / 2 + dx, plate_y + side * body_len / 2, z], rgba=ROLLER, name="rod",
                              group="plate", collide=False))
        return parts
    if kind == "wheel_sorter":  # pop-up steerable wheels in a deck: rows across the travel, a steer motor per row
        length, width, height = p["length"], p["width"], p["height"]
        rows, cols = max(1, int(p["rows"])), max(1, int(p["columns"]))
        q = _quat_mul(rpy_quat([0, 0, p["steer_deg"]]), Y_AXIS)  # each wheel's axle across the travel, steered
        wr = 0.035
        parts = []
        for i in range(rows):
            for j in range(cols):
                x = (i + 0.5) * length / rows
                y = (j + 0.5) * width / cols - width / 2
                parts.append(_cyl(wr, 0.022, [x, y, height - wr + 0.008], q=q, rgba=DARK, name="wheel",
                                  role="surface", group=f"wheel:{i}:{j}"))
        parts.append(_box([length, width, 0.03], [length / 2, 0, height - 0.06], LEG, name="deck"))
        hw = width / 2 + 0.03
        parts += [_box([length, 0.04, 0.12], [length / 2, y, height + 0.02 - 0.06], name="frame") for y in (-hw, hw)
                  if np.sign(y) not in _open(p)]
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
        parts.append(_box([length, width, 0.06], [length / 2, 0, z - 0.11], DARK, name="carriage", group="carriage"))
        n = int(min(MAX_ROLLERS, max(1, np.floor(length / 0.1))))
        r = 0.025
        parts.append(_box([length, width - 0.06, BELT_T], [length / 2, 0, z - BELT_T / 2], BELT, name="surface",
                          role="surface", group="carriage", draw=False))  # carries as a belt does; the rollers are drawn
        parts += [_cyl(r, width - 0.06, [(i + 0.5) * length / n, 0, z - r], rgba=ROLLER, name="roller", group="carriage",
                       collide=False) for i in range(n)]
        parts += [_box([0.06, 0.05, 0.25], [x, y, z - 0.05], LEG, name="guide", group="carriage")
                  for x in (0.02, length - 0.02) for y in (-width / 2 - 0.01, width / 2 + 0.01)]
        # side rails on the deck, so a parcel stays on while it travels
        parts += [_box([length, 0.02, 0.06], [length / 2, y, z + 0.02], LEG, name="rail", group="carriage")
                  for y in (-width / 2 + 0.01, width / 2 - 0.01)]
        for k in range(levels):  # a level mark on a mast: where the conveyors meet it
            parts.append(_box([0.02, 0.12, 0.02], [-0.12, -width / 2 - 0.06, p["height"] + k * p["level_height"]], ACCENT,
                              name="level", collide=False))
        return parts
    if kind == "pallet":  # a loaded pallet: the boxes stacked on it (studio/workers/flow.py), a robot picks them
        return pallet_parts(p["length"], p["width"], 0.0, p["pallet_height"])
    if kind == "source":  # where parcels appear: its area, drawn only (MuJoCo spawns parcels into it)
        return [_box([p["length"], p["width"], 0.004], [p["length"] / 2, 0, p["height"] + 0.002], (0.20, 0.75, 0.40, 0.35),
                     name="area", collide=False),
                _box([0.04, 0.04, p["height"] + p["max_height"] + 0.3], [0, -p["width"] / 2 - 0.05, (p["height"] + p["max_height"] + 0.3) / 2],
                     (0.20, 0.75, 0.40), name="post", collide=False)]
    if kind == "chute":  # a bin: parcels counted as they land (mode delete: removed; keep: they pile up)
        length, width, h, wall = p["length"], p["width"], p["height"], p["wall"]
        color = (0.86, 0.36, 0.30) if p.get("mode") == "delete" else (0.36, 0.55, 0.86)
        t = 0.03
        parts = [_box([length, width, t], [length / 2, 0, h + t / 2], color, name="floor")]
        slide, gap = p["slide"], chute_open_side(p)  # walls: none at 0 height (a table); an open side to pick from
        if wall > 0.001:
            parts += [_box([length, t, wall], [length / 2, y, h + wall / 2], color, name="wall")
                      for y, side in ((-width / 2, "right"), (width / 2, "left")) if side != gap]
            parts += [_box([t, width, wall], [x, 0, h + wall / 2], color, name="wall")
                      for x, side in ((0, "entry"), (length, "far")) if side != gap and not (x == 0 and slide > 0)]
        if slide > 0:  # a slide from the conveyor's height down into the bin, on its -x side: no drop, no bump
            top, bottom = p["entry_height"] - 0.02, h + t + (p["pallet_height"] if chute_stacks(p) else 0.0)  # onto the pallet
            rise = max(top - bottom, 0.0)
            run = slide
            ang = np.degrees(np.arctan2(rise, run))
            plen = float(np.hypot(run, rise)) + 0.04
            cz = (top + bottom) / 2 - 0.015 / np.cos(np.radians(ang))
            q = rpy_quat([0, ang, 0])  # falls along +x
            parts.append(_box([plen, width, 0.015], [-run / 2, 0, cz], LEG, q=q, name="slide", friction=0.15))
            for y in (-width / 2, width / 2):  # low side rails
                parts.append(_box([plen, t, 0.12], [-run / 2, y, cz + 0.06], color, q=q, name="rail"))
            parts += [_box([0.04, 0.04, top - 0.02], [-run + 0.03, y, (top - 0.02) / 2], LEG, name="leg")
                      for y in (-width / 2 + 0.03, width / 2 - 0.03)]
        if h > 0.01:  # stands under a raised bin
            parts += [_box([0.05, 0.05, h], [x, y, h / 2], LEG, name="leg") for x in (0.05, length - 0.05)
                      for y in (-width / 2 + 0.05, width / 2 - 0.05)]
        if chute_stacks(p):  # a pallet on the bin's floor: the parcels are stacked on it as they arrive
            parts += [{**x, "centre": [x["centre"][0] + t, x["centre"][1], x["centre"][2]]}
                      for x in pallet_parts(length - 2 * t, width - 2 * t, h + t, p["pallet_height"])]
        return parts
    if kind == "laser_banner" and p["mount"] == "top":  # a light curtain looking down, in the gap between conveyors
        span, top, bottom = p["span"], p["beam_top"], p["beam_bottom"]
        parts = [_box([0.03, 0.03, top + 0.1], [0, y, (top + 0.1) / 2], LEG, name="post", collide=False)
                 for y in (-span / 2 - 0.06, span / 2 + 0.06)]
        parts.append(_box([0.05, span + 0.16, 0.05], [0, 0, top + 0.035], ACCENT, name="emitter", collide=False))
        parts.append(_box([0.03, span + 0.04, 0.02], [0, 0, bottom - 0.015], DARK, name="receiver", collide=False))
        return parts
    if kind in ("ir_sensor", "laser_banner"):  # an emitter and a reflector beside the belt; the beams are drawn live
        span = p["span"]
        top = p["beam_height"] if kind == "ir_sensor" else p["beam_top"]
        parts = []
        for y, color in ((-span / 2 - 0.03, ACCENT), (span / 2 + 0.03, DARK)):
            parts.append(_box([0.03, 0.03, top + 0.05], [0, y, (top + 0.05) / 2], LEG, name="post", collide=False))
            if kind == "ir_sensor":
                parts.append(_box([0.05, 0.04, 0.06], [0, y, top], color, name="head", collide=False))
            else:
                bottom = p["beam_bottom"]
                parts.append(_box([0.05, 0.04, top - bottom + 0.06], [0, y, (top + bottom) / 2], color, name="head", collide=False))
        return parts
    if kind == "control_panel":  # a post and a tilted face: lamps above, push buttons below (live: studio/app.py)
        lay = panel_layout(p)
        h, q, (fw, fh) = p["height"], lay["quat"], lay["face"]
        parts = [_box([0.06, 0.06, h - 0.05], [0, 0, (h - 0.05) / 2], LEG, name="post"),
                 _box([0.3, 0.3, 0.02], [0, 0, 0.01], LEG, name="foot"),
                 _box([PANEL_DEPTH, fw, fh], lay["centre"], DARK, q=q, name="housing")]
        for item in lay["buttons"]:
            parts.append(_box([0.012, 2 * PANEL_BUTTON_R + 0.012, 2 * PANEL_BUTTON_R + 0.012], item["base"], LEG, q=q,
                              name="bezel", collide=False))
            parts.append(_cyl(PANEL_BUTTON_R, 0.016, item["pos"], q=lay["cap_quat"], rgba=PANEL_COLORS[item["color"]],
                              name=f"button_{item['name']}", collide=False))
        for item in lay["leds"]:
            dim = tuple(0.35 * c + 0.1 for c in PANEL_COLORS[item["color"]])  # off; lit: drawn live
            parts.append(_cyl(PANEL_LED_R, 0.012, item["pos"], q=lay["cap_quat"], rgba=dim, name=f"led_{item['name']}",
                              collide=False))
        return parts
    raise ValueError(f"unknown generator '{kind}'")


PALLET = (0.72, 0.56, 0.36)


def pallet_parts(length: float, width: float, z0: float, height: float) -> list[dict]:
    """A wooden pallet from x = 0 to length, centred on y, standing at z0: deck boards on nine blocks on three runners."""
    deck, runner = 0.022, 0.022
    block = max(height - deck - runner, 0.02)
    parts = []
    n = max(3, int(round(length / 0.2)))  # top boards across the length
    bw = length / n * 0.75
    for i in range(n):
        x = (i + 0.5) * length / n
        parts.append(_box([bw, width, deck], [x, 0, z0 + height - deck / 2], PALLET, name="deck"))
    for x in (0.05, length / 2, length - 0.05):
        for y in (-width / 2 + 0.05, 0.0, width / 2 - 0.05):
            parts.append(_box([0.1, 0.1, block], [x, y, z0 + runner + block / 2], (0.62, 0.47, 0.30), name="block"))
    for y in (-width / 2 + 0.05, 0.0, width / 2 - 0.05):
        parts.append(_box([length, 0.1, runner], [length / 2, y, z0 + runner / 2], PALLET, name="runner"))
    return parts


def chute_stacks(p: dict) -> bool:
    """A chute that keeps its parcels and stacks them on a pallet (no robot: they are placed in rows and layers)."""
    return p.get("mode") == "keep" and p.get("stack") == "pallet"


def pallet_grid(p: dict) -> list[list[float]]:
    """A full pallet's boxes: their centres in the pallet's frame (origin at its start, on the floor), bottom layer
    first. Columns along x, rows along y, a 1 cm gap; every other layer turned 90 degrees when as many fit."""
    L, W, bl, bw, bh = p["length"], p["width"], p["box_length"], p["box_width"], p["box_height"]
    gap = 0.01
    out = []
    for k in range(max(1, int(p["layers"]))):
        a, b = (bl, bw)
        fit = lambda a, b: int((L + gap) // (a + gap)) * int((W + gap) // (b + gap))  # noqa: E731
        turn = k % 2 == 1 and fit(bw, bl) == fit(bl, bw)
        if turn:
            a, b = bw, bl
        nx, ny = max(1, int((L + gap) // (a + gap))), max(1, int((W + gap) // (b + gap)))
        x0 = (L - (nx * a + (nx - 1) * gap)) / 2 + a / 2
        y0 = -(ny * b + (ny - 1) * gap) / 2 + b / 2
        z = p["pallet_height"] + k * bh + bh / 2 + 0.002
        for i in range(nx):
            for j in range(ny):
                out.append([x0 + i * (a + gap), y0 + j * (b + gap), z, 90.0 if turn else 0.0])
    return out


BANNER_BEAMS = (16, 24, 32)  # a laser banner's beams: whole bytes of its beam bits on the fieldbus


def banner_beams(n) -> int:
    """A laser banner's beam count: 16, 24 or 32 (another number: the next of these, at most 32)."""
    n = int(round(float(n)))
    return next((b for b in BANNER_BEAMS if b >= n), BANNER_BEAMS[-1])


CHUTE_SIDES = ("none", "entry", "far", "left", "right")  # entry: x = 0 (the slide's side); left: +y


def chute_open_side(p: dict) -> str:
    """A chute's side without a wall (to pick parcels from): none, entry (x = 0), far (x = length), left (+y), right."""
    s = str(p.get("open_side", "none"))
    return s if s in CHUTE_SIDES else "none"


def chute_catch_height(p: dict) -> float:
    """How high above its floor a chute counts a parcel as in it: its walls, at least a parcel's height (a chute
    without walls is a table)."""
    return max(float(p["wall"]), 0.4)


def sensor_beams(kind: str, p: dict) -> list[tuple[list, list]]:
    """A sensor's beams in its element's frame: [(start, end)], across the belt (along y)."""
    span = p["span"]
    if kind == "laser_banner" and p["mount"] == "top":  # vertical beams across the belt: a parcel's width and length
        n = banner_beams(p["beams"])
        return [([0.0, float(y), p["beam_top"]], [0.0, float(y), p["beam_bottom"]]) for y in np.linspace(-span / 2, span / 2, n)]
    if kind == "ir_sensor":
        zs = [p["beam_height"]]
    else:
        zs = list(np.linspace(p["beam_bottom"], p["beam_top"], banner_beams(p["beams"])))
    return [([0.0, -span / 2, float(z)], [0.0, span / 2, float(z)]) for z in zs]


# ---- an operator's control panel: push buttons (in) and lamps (out), named in its params -------------------------
PANEL_COLORS = {"green": (0.13, 0.70, 0.30), "red": (0.86, 0.15, 0.15), "yellow": (0.96, 0.80, 0.10),
                "amber": (0.98, 0.60, 0.05), "blue": (0.15, 0.40, 0.90), "white": (0.93, 0.93, 0.93),
                "black": (0.08, 0.08, 0.09), "gray": (0.55, 0.57, 0.60)}
PANEL_DEPTH, PANEL_PITCH, PANEL_BUTTON_R, PANEL_LED_R = 0.06, 0.09, 0.022, 0.014


def panel_items(text: str, what: str = "button") -> list[tuple[str, str]]:
    """ "start:green, stop:red, reset" -> [("start", "green"), ("stop", "red"), ("reset", "green")]: names (letters,
    digits and _, starting with a letter; each once), each with a colour of PANEL_COLORS (green when left out)."""
    out, seen = [], set()
    for item in str(text or "").replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        name, _, color = (x.strip() for x in item.partition(":"))
        color = (color or "green").lower()
        if not (name[:1].isalpha() and name.replace("_", "a").isalnum()):
            raise ValueError(f"a {what}'s name is letters, digits and _ (starting with a letter), not {name!r}")
        if name.lower() in seen:
            raise ValueError(f"two {what}s named {name!r}")
        if color not in PANEL_COLORS:
            raise ValueError(f"{what} {name}: colour {color!r} is not one of {', '.join(PANEL_COLORS)}")
        seen.add(name.lower())
        out.append((name, color))
    return out


def panel_layout(p: dict) -> dict:
    """Where a control panel's lamps and buttons are, in its element's frame: a face tilted back by tilt_deg at
    `height`, facing +x (the operator stands at +x); lamps in rows on top, then buttons, `columns` to a row."""
    buttons, leds = panel_items(p["buttons"]), panel_items(p["leds"], "lamp")
    cols = max(1, int(p["columns"]))
    rows_l, rows_b = -(-len(leds) // cols), -(-len(buttons) // cols)
    wide = max(1, min(cols, max(len(buttons), len(leds), 1)))
    fw, fh = wide * PANEL_PITCH + 0.06, max(1, rows_l + rows_b) * PANEL_PITCH + 0.06
    tilt = float(p["tilt_deg"])
    q = rpy_quat([0, -tilt, 0])  # the face's normal (x) tilted up
    n, up, side = _quat_rot(q, [1, 0, 0]), _quat_rot(q, [0, 0, 1]), np.array([0.0, 1.0, 0.0])
    centre = np.array([0.0, 0.0, float(p["height"])])
    rows = [("led", leds[i:i + cols]) for i in range(0, len(leds), cols)] + \
           [("button", buttons[i:i + cols]) for i in range(0, len(buttons), cols)]
    out: dict = {"buttons": [], "leds": [], "face": (fw, fh), "centre": centre.tolist(), "quat": q,
                 "cap_quat": _quat_mul(q, X_AXIS), "normal": n.tolist()}
    for r, (what, items) in enumerate(rows):
        z = fh / 2 - 0.03 - (r + 0.5) * PANEL_PITCH
        for c, (name, color) in enumerate(items):
            y = -(len(items) - 1) * PANEL_PITCH / 2 + c * PANEL_PITCH  # centred; the first one on the left (-y)
            on_face = centre + side * y + up * z
            front = on_face + n * (PANEL_DEPTH / 2)
            item = {"name": name, "color": color, "pos": (front + n * 0.008).tolist(), "base": (front + n * 0.002).tolist()}
            out["leds" if what == "led" else "buttons"].append(item)
    return out


TERRAIN = ("stairs", "ramp", "wall", "curved_wall")
# Numbers: metres, m/s, m/s², degrees, seconds, kg. `speed` is a motor's set speed when the simulation starts
# (negative: reverse); the motors are changed live with commands (studio/workers/flow.py).
EQUIPMENT_DEFAULTS = {
    "belt": {"length": 3.0, "width": 0.6, "height": 0.75, "frame": 0.12, "leg_pitch": 1.5, "drum_d": 0.1,
             "speed": 0.5, "accel": 1.0, "open_side": "none", "openings": "", "traction": "project", "catch_up": 0.1},
    "roller": {"length": 3.0, "width": 0.6, "height": 0.75, "roller_d": 0.05, "pitch": 0.1, "frame": 0.12,
               "leg_pitch": 1.5, "speed": 0.5, "accel": 1.0, "open_side": "none", "openings": "", "traction": "project", "catch_up": 0.1},
    "curved_belt": {"radius": 1.0, "width": 0.6, "start_deg": 0.0, "end_deg": 90.0, "height": 0.75, "frame": 0.12,
                    "leg_pitch": 1.5, "speed": 0.5, "accel": 1.0, "traction": "project", "catch_up": 0.1},
    "curved_roller": {"radius": 1.0, "width": 0.6, "start_deg": 0.0, "end_deg": 90.0, "height": 0.75, "roller_d": 0.05,
                      "pitch": 0.1, "frame": 0.12, "leg_pitch": 1.5, "speed": 0.5, "accel": 1.0, "traction": "project", "catch_up": 0.1},
    "polygon_belt": {"outline": "0,-0.3 1,-0.3 1,0.3 0,0.3", "travel_deg": 0.0, "height": 0.75, "frame": 0.12,
                     "frame_edges": "", "speed": 0.5, "accel": 1.0, "traction": "project", "catch_up": 0.1},
    "diverter": {"length": 1.0, "width": 0.6, "height": 0.75, "stroke": 0.0, "side": 1.0, "speed": 0.5, "accel": 1.0,
                 "push_speed": 1.0, "reach": 0.0, "traction": "project", "catch_up": 0.1},
    "wheel_sorter": {"length": 1.0, "width": 0.6, "height": 0.75, "rows": 6, "columns": 5, "steer_deg": 0.0,
                     "steer_rate": 180.0, "speed": 0.5, "accel": 2.0, "open_side": "none", "traction": "project", "catch_up": 0.1},
    "elevator": {"length": 1.4, "width": 1.0, "height": 0.75, "levels": 2, "level_height": 1.0, "platform": 0.0,
                 "lift_speed": 0.5, "speed": 0.5, "accel": 1.0, "traction": "project", "catch_up": 0.1},
    "source": {"length": 0.8, "width": 0.6, "height": 0.75, "interval": 2.0, "jitter": 0.5, "min_length": 0.2,
               "max_length": 0.5, "min_width": 0.15, "max_width": 0.4, "min_height": 0.1, "max_height": 0.3,
               "min_mass": 0.5, "max_mass": 5.0, "yaw_jitter_deg": 10.0, "pool": 20, "seed": 1},
    "chute": {"length": 1.0, "width": 0.8, "height": 0.0, "wall": 0.4, "open_side": "none", "capacity": 10, "mode": "delete", "slide": 0.0,
              "entry_height": 0.75, "stack": "none", "pallet_height": 0.144, "stack_height": 1.2},
    # a loaded pallet (a depalletizing source): boxes in layers, until a robot's gripper takes them (a controller
    # asks the robot's program: io.pallet, io.robot). An empty pallet is replaced after `refill` seconds (0: only by
    # command). `spare`: parcels beyond one pallet's, out on the line at once.
    "pallet": {"length": 1.2, "width": 0.8, "pallet_height": 0.144, "box_length": 0.39, "box_width": 0.26,
               "box_height": 0.25, "layers": 3, "mass": 5.0, "refill": 5.0, "spare": 24},
    "ir_sensor": {"span": 0.9, "beam_height": 0.85},
    "laser_banner": {"span": 0.9, "beams": 16, "beam_bottom": 0.8, "beam_top": 1.1, "mount": "side"},
    # an operator's panel: push buttons (the PLC's inputs) and lamps (its outputs), "name:colour" each, any number;
    # press_time: s a click in the 3D view holds a button down
    "control_panel": {"buttons": "start:green, stop:red, reset:yellow", "leds": "running:green, fault:red",
                      "columns": 4, "height": 1.1, "tilt_deg": 30.0, "press_time": 0.5},
}
# parameters that are words: a choice of values, or (None) free text such as another element's id
_SIDES = ["none", "left", "right", "both"]  # an open side has no frame: parcels merge in or leave there
GENERATOR_CHOICES = {"chute": {"mode": ["delete", "keep"], "stack": ["none", "pallet"], "open_side": list(CHUTE_SIDES)}, "wheel_sorter": {"open_side": _SIDES},
                     "belt": {"open_side": _SIDES, "openings": None}, "roller": {"open_side": _SIDES, "openings": None},
                     "polygon_belt": {"outline": None, "frame_edges": None},
                     "laser_banner": {"mount": ["side", "top"], "beams": list(BANNER_BEAMS)},
                     "control_panel": {"buttons": None, "leds": None}}
# how a conveyor carries (studio/workers/flow.py): the project's choice, or its own
TRACTIONS = ["project", "kinematic", "friction"]
for _k in ("belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter", "elevator"):
    GENERATOR_CHOICES.setdefault(_k, {})["traction"] = TRACTIONS
GENERATOR_DEFAULTS.update(EQUIPMENT_DEFAULTS)


def _parts(kind: str, p: dict) -> list[dict]:
    if kind in TERRAIN:
        return [{"type": "box", "size": size, "centre": centre, "quat": q, "rgba": None, "name": kind}
                for size, centre, q in _local_boxes(kind, p)]
    return _equipment(kind, p)


CONVEYOR_KINDS = ("belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter", "elevator")


def footprint(el: dict) -> list[np.ndarray]:
    """A conveyor's carrying surface on the floor: convex polygons (world x, y), for trimming its neighbours' frames."""
    if el.get("type") != "generator" or el.get("kind") not in CONVEYOR_KINDS:
        return []
    p = {**GENERATOR_DEFAULTS[el["kind"]], **(el.get("params") or {})}
    pose = el.get("pose") or {}
    x, y = (pose.get("pos") or [0, 0, 0])[:2]
    yaw = np.radians((pose.get("rpy_deg") or [0, 0, 0])[2])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    world = lambda pts: np.asarray(pts, float) @ R.T + [x, y]  # noqa: E731
    kind = el["kind"]
    if kind in ("curved_belt", "curved_roller"):
        rc, w = max(p["radius"], p["width"] / 2 + 0.05), p["width"]
        a0, sweep, _ = arc_sweep(p)
        n = max(2, int(np.ceil(abs(np.degrees(sweep)) / 5)))
        out = []
        for k in range(n):
            a, b = a0 + sweep * k / n, a0 + sweep * (k + 1) / n
            out.append(world([[r * np.cos(t), r * np.sin(t)] for r, t in ((rc - w / 2, a), (rc + w / 2, a), (rc + w / 2, b), (rc - w / 2, b))]))
        return out
    if kind == "polygon_belt":
        poly = parse_outline(p["outline"])
        pieces = [poly] if _is_convex(poly) else [[poly[i] for i in t] for t in triangulate(poly)]
        return [world(piece) for piece in pieces]
    L, W = p["length"], p["width"]
    return [world([[0, -W / 2], [L, -W / 2], [L, W / 2], [0, W / 2]])]


def _inside_interval(p0, p1, poly, shrink: float = 0.004):
    """The part [t0, t1] of segment p0 -> p1 inside a convex polygon (Cyrus-Beck), or None; the polygon shrunk a
    little, so conveyors that only touch do not cut each other's frames."""
    poly = np.asarray(poly, float)
    if _area(poly) < 0:
        poly = poly[::-1]
    d = p1 - p0
    t0, t1 = 0.0, 1.0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        n = np.array([e[1], -e[0]]) / max(np.linalg.norm(e), 1e-12)  # outward (counter-clockwise polygon)
        num = shrink - (p0 - a) @ n
        den = d @ n
        if abs(den) < 1e-12:
            if num < 0:
                return None
            continue
        t = num / den
        if den < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return None
    return (t0, t1)


def _trim_frame(part: dict, cuts: list) -> list[dict]:
    """A side frame (a box, world pose) without the stretches standing over another conveyor's surface."""
    q = part["quat"]
    axis = _quat_rot(q, [1.0, 0.0, 0.0])[:2]
    half = part["size"][0] / 2
    c = np.asarray(part["pos"][:2], float)
    p0, p1 = c - axis * half, c + axis * half
    gaps = []
    for poly in cuts:
        iv = _inside_interval(p0, p1, poly)
        if iv is not None:
            gaps.append(iv)
    if not gaps:
        return [part]
    keep, t = [], 0.0
    for a, b in sorted(gaps):
        if a > t:
            keep.append((t, a))
        t = max(t, b)
    if t < 1.0:
        keep.append((t, 1.0))
    out = []
    for k, (a, b) in enumerate(keep):
        length = (b - a) * 2 * half
        if length < 0.02:
            continue
        mid = p0 + (p1 - p0) * (a + b) / 2
        out.append({**part, "name": f"{part['name']}_{k}", "size": [length, *part["size"][1:]],
                    "pos": [float(mid[0]), float(mid[1]), part["pos"][2]]})
    return out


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
        # a part set to 0 (a wall, a rail) is left out: MuJoCo refuses a box with a size of 0
        parts = [q for q in parts if q["type"] != "box" or min(q["size"]) > 1e-6]
        out = []
        for k, part in enumerate(parts):  # the element's colour where a part has none (a conveyor's frame)
            c = part["rgba"]
            out.append({"name": f"{el['id']}/{part['name']}{k}", "type": part["type"], "size": part["size"],
                        "pos": (pos + _quat_rot(quat, part["centre"])).tolist(),
                        "quat": [float(x) for x in _quat_mul(quat, part["quat"])],
                        "rgba": ([*c, 1.0] if len(c) == 3 else list(c)) if c else rgba,
                        "dynamic": False, "mass": 1.0, "friction": float(part.get("friction", el.get("friction", 0.8))),
                        "role": part.get("role"), "group": part.get("group"), "collide": part.get("collide", True),
                        "draw": part.get("draw", True),
                        **({"verts": part["verts"]} if "verts" in part else {}),
                        "local": {"pos": part["centre"], "quat": part["quat"]}})
        cuts = el.get("cuts") or []  # other conveyors' surfaces (studio.project.worker_payload): trim frames over them
        if cuts:
            out = [q for part in out for q in (_trim_frame(part, cuts) if part["name"].split("/")[-1].startswith("frame")
                                                and part["type"] == "box" else [part])]
        return out
    return []
