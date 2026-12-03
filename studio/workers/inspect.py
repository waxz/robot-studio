"""Physical-property checks shared by every worker: inertia, mass against geometry and material, symmetry.

Runs inside a simulator's venv (numpy, trimesh). A worker gathers, at the current pose and in world coordinates:
- bodies: [{"index", "name", "element", "group", "parent" (index), "mass", "com": [3], "inertia": 3x3 about the CoM}]
- shapes: [{"body", "mesh": trimesh}] the collision geometry (it describes volume; visual meshes are often open
  shells), else the visual geometry
- roots: {element: 4x4 world transform of the robot's root body}
and calls `analyze`. Everything is reported, nothing is changed.

Checks:
- per link: inertia positive and physically possible (triangle inequality of principal moments); placeholder masses
  (<= 1 g on a link with geometry); geometry without mass;
- per rigid part (links welded together, i.e. what moves as one piece): mass against the convex-hull volume of its
  geometry -> density and the nearest common material; inertia against a uniform solid of the same shape and mass;
  centre of mass inside the geometry's bounding box. Hull volumes over-estimate, so densities are lower bounds;
- per robot: mirrored pairs found by name (LF/RF, LH/RH, left/right, _l/_r ...): mass, principal moments, and the
  centre of mass mirrored across the robot's x-z plane (in the root frame, at the current pose).
"""

from __future__ import annotations

import re

import numpy as np

MATERIALS = [  # kg/m^3, typical
    ("hollow / foam", 150), ("wood", 600), ("plastic", 1150), ("carbon fibre", 1600), ("magnesium", 1800),
    ("aluminium", 2700), ("titanium", 4500), ("steel", 7850), ("brass", 8700), ("tungsten", 19300),
]
PLACEHOLDER_MASS = 1e-3  # kg
MIRROR_SWAPS = [  # (pattern, replacement), both directions listed
    (r"(^|[_/])L([FHM]?)(_|$)", r"\1R\2\3"), (r"(^|[_/])R([FHM]?)(_|$)", r"\1L\2\3"),
    (r"left", "right"), (r"right", "left"), (r"Left", "Right"), (r"Right", "Left"), (r"LEFT", "RIGHT"),
    (r"RIGHT", "LEFT"), (r"_l($|_)", r"_r\1"), (r"_r($|_)", r"_l\1"), (r"(^|_)l_", r"\1r_"), (r"(^|_)r_", r"\1l_"),
]


def _issue(severity: str, message: str, element=None, body=None) -> dict:
    return {"severity": severity, "message": message, "element": element, "body": body}


def nearest_material(density: float) -> str:
    if density <= 0:
        return "-"
    return min(MATERIALS, key=lambda m: abs(np.log(density / m[1])))[0]


def principal(inertia: np.ndarray) -> np.ndarray:
    return np.sort(np.linalg.eigvalsh(0.5 * (inertia + inertia.T)))


def _hull(meshes):
    import trimesh

    pts = np.vstack([m.vertices for m in meshes]) if meshes else np.zeros((0, 3))
    if len(pts) < 4:
        return None
    try:
        return trimesh.convex.convex_hull(pts)
    except Exception:
        return None


def _volume(meshes) -> float:
    """Sum of each shape's convex-hull volume (overlaps count twice: a slight over-estimate)."""
    total = 0.0
    for m in meshes:
        h = _hull([m])
        if h is not None:
            total += abs(float(h.volume))
    return total


def _solid_inertia(meshes, mass: float, com: np.ndarray) -> np.ndarray | None:
    """Inertia of the shapes' hulls filled uniformly to `mass`, about `com`."""
    parts = [h for h in (_hull([m]) for m in meshes) if h is not None and h.volume > 1e-12]
    if not parts or mass <= 0:
        return None
    vol = sum(abs(p.volume) for p in parts)
    rho = mass / vol
    total = np.zeros((3, 3))
    for p in parts:
        m = rho * abs(p.volume)
        i_c = p.moment_inertia * rho  # trimesh: about the part's centre of mass, density 1
        d = p.center_mass - com
        total += i_c + m * (d @ d * np.eye(3) - np.outer(d, d))
    return total


def mirror_name(name: str) -> str | None:
    for pat, rep in MIRROR_SWAPS:
        new, n = re.subn(pat, rep, name)
        if n and new != name:
            return new
    return None


def analyze(bodies: list[dict], shapes: list[dict], roots: dict) -> dict:
    by_index = {b["index"]: b for b in bodies}
    meshes: dict[int, list] = {}
    for s in shapes:
        meshes.setdefault(s["body"], []).append(s["mesh"])
    issues: list[dict] = []

    # ---- links -----------------------------------------------------------------------------------------------------
    link_rows = {}
    for b in bodies:
        m, I = b["mass"], np.asarray(b["inertia"], float)
        p = principal(I)
        row = {"mass": m, "principal": p.tolist(), "issues": []}
        has_geom = bool(meshes.get(b["index"]))
        if m < 0:
            row["issues"].append(_issue("error", "negative mass", b["element"], b["index"]))
        if m > PLACEHOLDER_MASS:
            if p[0] <= 0:
                row["issues"].append(_issue("error", f"inertia not positive (principal {p[0]:.3g})", b["element"],
                                            b["index"]))
            elif p[0] + p[1] < p[2] * (1 - 1e-6):
                row["issues"].append(_issue("error", f"impossible inertia: {p[0]:.3g} + {p[1]:.3g} < {p[2]:.3g} "
                                                     f"(triangle inequality)", b["element"], b["index"]))
        if 0 < m <= PLACEHOLDER_MASS and has_geom:
            row["issues"].append(_issue("info", f"placeholder mass {m * 1000:.2g} g on a link with geometry "
                                                f"(its mass is probably on a welded neighbour)", b["element"],
                                        b["index"]))
        link_rows[b["index"]] = row
        issues += row["issues"]

    # ---- rigid parts -------------------------------------------------------------------------------------------------
    groups: dict[tuple, list[dict]] = {}
    for b in bodies:
        groups.setdefault((b["element"], b["group"]), []).append(b)
    part_rows = []
    for (element, gid), members in groups.items():
        mass = sum(b["mass"] for b in members)
        geo = [m for b in members for m in meshes.get(b["index"], [])]
        names = [b["name"] for b in members]
        inside = {b["index"] for b in members}
        tops = [b for b in members if b.get("parent") not in inside]  # the link its joint moves
        main = tops[0] if tops else max(members, key=lambda b: (b["mass"], -b["index"]))
        row = {"element": element, "body": main["index"], "name": main["name"], "links": names, "mass": mass,
               "issues": []}
        if mass <= 0:
            if geo:
                row["issues"].append(_issue("warning", "geometry but no mass", element, main["index"]))
            part_rows.append(row)
            issues += row["issues"]
            continue
        com = sum(b["mass"] * np.asarray(b["com"], float) for b in members) / mass
        inertia = np.zeros((3, 3))
        for b in members:
            d = np.asarray(b["com"], float) - com
            inertia += np.asarray(b["inertia"], float) + b["mass"] * (d @ d * np.eye(3) - np.outer(d, d))
        p = principal(inertia)
        row.update(com=com.tolist(), principal=p.tolist())
        if geo:
            vol = _volume(geo)
            row["volume"] = vol
            if vol > 1e-9:
                rho = mass / vol
                row.update(density=rho, material=nearest_material(rho))
                if rho < 200:
                    row["issues"].append(_issue("warning", f"{rho:.0f} kg/m³: very light for its size (hollow, or "
                                                           f"mass missing?)", element, main["index"]))
                elif rho > 12000:
                    row["issues"].append(_issue("warning", f"{rho:.0f} kg/m³: denser than steel (mass too high, or "
                                                           f"geometry too small?)", element, main["index"]))
            solid = _solid_inertia(geo, mass, com)
            if solid is not None:
                ps = principal(solid)
                ratio = p / np.maximum(ps, 1e-12)
                row.update(solid_principal=ps.tolist(), inertia_ratio=ratio.tolist())
                if ratio.max() > 4 or ratio.min() < 0.25:
                    row["issues"].append(_issue("warning", "inertia " + "/".join(f"{r:.2g}" for r in ratio) +
                                                "× that of a uniform solid of this shape", element, main["index"]))
            lo = np.min([m.bounds[0] for m in geo], axis=0)
            hi = np.max([m.bounds[1] for m in geo], axis=0)
            margin = 0.1 * (hi - lo) + 1e-3
            if np.any(com < lo - margin) or np.any(com > hi + margin):
                row["issues"].append(_issue("warning", "centre of mass outside the geometry's bounding box",
                                            element, main["index"]))
        part_rows.append(row)
        issues += row["issues"]

    # ---- symmetry ----------------------------------------------------------------------------------------------------
    robots = {}
    for element, root in roots.items():
        mine = [b for b in bodies if b["element"] == element]
        mass = sum(b["mass"] for b in mine)
        inv = np.linalg.inv(np.asarray(root, float))
        local = {b["name"]: (inv[:3, :3] @ np.asarray(b["com"], float) + inv[:3, 3]) for b in mine}
        com = sum(b["mass"] * local[b["name"]] for b in mine) / mass if mass > 0 else np.zeros(3)
        names = {b["name"].split("/", 1)[-1]: b for b in mine}
        pairs, seen = [], set()
        for short, b in names.items():
            other = mirror_name(short)
            if other is None or other not in names or short in seen or b["mass"] <= PLACEHOLDER_MASS:
                continue
            seen |= {short, other}
            o = names[other]
            dm = (b["mass"] - o["mass"]) / max(b["mass"], o["mass"])
            pb, po = principal(np.asarray(b["inertia"])), principal(np.asarray(o["inertia"]))
            di = float(np.max(np.abs(pb - po) / np.maximum(np.maximum(pb, po), 1e-12)))
            mirrored = local[o["name"]] * np.array([1, -1, 1])
            dc = float(np.linalg.norm(local[b["name"]] - mirrored))
            pair = {"a": b["name"], "b": o["name"], "mass_a": b["mass"], "mass_b": o["mass"], "dmass": dm,
                    "dinertia": di, "dcom": dc, "a_index": b["index"], "b_index": o["index"]}
            pairs.append(pair)
            if abs(dm) > 0.02:
                issues.append(_issue("warning", f"{short} / {other}: masses differ by {100 * dm:+.1f}%", element,
                                     b["index"]))
            if di > 0.05:
                issues.append(_issue("warning", f"{short} / {other}: principal inertia differs by {100 * di:.0f}%",
                                     element, b["index"]))
            if dc > 0.005:
                issues.append(_issue("warning", f"{short} / {other}: centres of mass are not mirror images "
                                                f"({1000 * dc:.0f} mm apart; current pose)", element, b["index"]))
        robots[element] = {"mass": mass, "com": com.tolist(), "pairs": pairs,
                           "lateral_com": float(com[1])}
        if mass > 0 and pairs and abs(com[1]) > 0.005:
            issues.append(_issue("info", f"robot centre of mass {1000 * com[1]:+.0f} mm off the x-z plane (root "
                                         f"frame, current pose)", element, None))
    order = {"error": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda i: (order[i["severity"]], str(i["element"]), i["body"] or 0))
    return {"links": link_rows, "parts": part_rows, "robots": robots, "issues": issues}
