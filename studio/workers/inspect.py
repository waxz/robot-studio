"""Physical-property checks shared by every worker: inertia, mass against geometry, mirror symmetry.

Runs inside a simulator's venv (numpy, trimesh). A worker gathers, at the current pose and in world coordinates:
- bodies: [{"index", "name", "element", "group", "parent" (index), "mass", "com": [3], "inertia": 3x3 about the CoM}]
- shapes: [{"body", "mesh": trimesh}] collision geometry (it describes volume; visual meshes are often open shells),
  else the visual geometry of that body
- frames: {body index: 4x4 world transform} of the bodies (for the mirror frame)
and calls `analyze`. Nothing is changed.

Checks:
- every link with mass (> 1 g): inertia positive and physically possible (triangle inequality of the principal
  moments); against its own geometry: inertia compared with a uniform solid of that shape and mass (convex hulls),
  centre of mass inside the geometry's bounding box. A link that carries a part's mass without geometry of its own
  is checked as part of its rigid part (links welded together);
- placeholder masses (<= 1 g on a link with geometry);
- density: mass over the volume of the link's geometry (convex hulls, so a hollow shell reads light); a density
  above any metal's is an error, a very low one a note;
- static joint torques: the torque (force for a slide joint) each joint needs to hold the current pose against
  gravity, with the robot's base held in place and no friction: tau = -axis . sum over the bodies the joint carries of
  (com - anchor) x (m g). A worker gives the joints' world anchors and axes (`joints`); effort limits are compared
  by the studio;
- mirror symmetry (optional) about a plane the user chooses: a frame (body) and the plane's normal axis in it. Links are paired
  geometrically: a link's centre of mass, mirrored, must land within `tolerance` of its partner's (names are not
  used). Pairs are compared on mass, principal moments and the mirrored centre of mass; links on the plane are
  self-symmetric; links without a partner are listed. Done at the current pose: set the joints symmetric first.
"""

from __future__ import annotations

import numpy as np

PLACEHOLDER_MASS = 1e-3 * 1.0001  # kg: <= 1 g, with room for float32 masses (USD stores 0.001 as 0.00100000005)
RATIO_LIMITS = (0.25, 4.0)  # inertia / uniform solid of the same shape
DENSITY_MAX = 20000.0  # kg/m3: above tungsten (19 300) and gold: impossible for a solid part
DENSITY_LOW = 50.0  # kg/m3: lighter than balsa for its hull: a note (shells are hollow, but this much?)
AXES = {"x": 0, "y": 1, "z": 2}


def _issue(severity: str, message: str, element=None, body=None, category: str = "mass") -> dict:
    """category: mass (weight, density, inertia, centre of mass), torque, mirror."""
    return {"severity": severity, "message": message, "element": element, "body": body, "category": category}


def principal(inertia: np.ndarray) -> np.ndarray:
    i = np.asarray(inertia, float)
    return np.sort(np.linalg.eigvalsh(0.5 * (i + i.T)))


def _hull(mesh):
    import trimesh

    if len(mesh.vertices) < 4:
        return None
    try:
        h = trimesh.convex.convex_hull(mesh.vertices)
        return h if h.volume > 1e-12 else None
    except Exception:
        return None


def _solid_inertia(meshes, mass: float, com: np.ndarray) -> np.ndarray | None:
    """Inertia of the shapes' hulls filled uniformly to `mass`, about `com`."""
    parts = [h for h in (_hull(m) for m in meshes) if h is not None]
    if not parts or mass <= 0:
        return None
    vol = sum(abs(p.volume) for p in parts)
    rho = mass / vol
    total = np.zeros((3, 3))
    for p in parts:
        m = rho * abs(p.volume)
        d = p.center_mass - com
        total += p.moment_inertia * rho + m * (d @ d * np.eye(3) - np.outer(d, d))
    return total


def _geometry_checks(mass: float, com, inertia, meshes, element, body) -> tuple[dict, list]:
    row, issues = {}, []
    com = np.asarray(com, float)
    p = principal(inertia)
    hulls = [h for h in (_hull(m) for m in meshes) if h is not None]
    if hulls and mass > 0:
        vol = float(sum(abs(h.volume) for h in hulls))
        row["volume"] = vol
        row["density"] = mass / vol
        if row["density"] > DENSITY_MAX:
            issues.append(_issue("error", f"density {row['density']:.0f} kg/m³ ({mass:.3g} kg in {vol * 1e3:.3g} L): "
                                          f"heavier than any metal: mass too high, or geometry too small", element, body))
        elif row["density"] < DENSITY_LOW:
            issues.append(_issue("info", f"density {row['density']:.0f} kg/m³ ({mass:.3g} kg in {vol * 1e3:.3g} L): "
                                         f"very light for its size", element, body))
    solid = _solid_inertia(meshes, mass, com)
    if solid is not None:
        estimate = principal(solid)  # a rough inertia from mass and shape: the hulls filled uniformly
        ratio = p / np.maximum(estimate, 1e-12)
        row["inertia_ratio"] = ratio.tolist()
        row["inertia_estimate"] = estimate.tolist()
        row["inertia_model"] = p.tolist()
        if ratio.max() > RATIO_LIMITS[1] or ratio.min() < RATIO_LIMITS[0]:
            issues.append(_issue("warning", "inertia " + " / ".join(f"{r:.2g}" for r in ratio) +
                                 " × a uniform solid of its shape", element, body))
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    margin = 0.1 * (hi - lo) + 1e-3
    outside = np.maximum(lo - margin - com, 0) + np.maximum(com - hi - margin, 0)
    row["com_inside"] = bool(not np.any(outside > 0))
    if not row["com_inside"]:
        issues.append(_issue("warning", f"centre of mass {1000 * np.linalg.norm(outside):.0f} mm outside its "
                                        f"geometry", element, body))
    return row, issues


def static_torques(bodies: list[dict], joints: list[dict], gravity: float) -> list[dict]:
    """Holding torque of each joint at the current pose: base held, gravity only, no friction.
    joints: [{"element", "name", "type": hinge|slide, "body" (child), "anchor": [3], "axis": [3] (world), "effort"?}]."""
    by_index = {b["index"]: b for b in bodies}
    children: dict[int, list[int]] = {}
    for b in bodies:
        if b.get("parent") in by_index and b["parent"] != b["index"]:
            children.setdefault(b["parent"], []).append(b["index"])
    g = np.array([0.0, 0.0, -float(gravity)])
    out = []
    for j in joints:
        if j["body"] not in by_index:
            continue
        stack, carried = [j["body"]], []
        while stack:
            k = stack.pop()
            carried.append(k)
            stack += children.get(k, [])
        mass = sum(by_index[k]["mass"] for k in carried)
        axis = np.asarray(j["axis"], float)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        anchor = np.asarray(j["anchor"], float)
        com = (sum(by_index[k]["mass"] * np.asarray(by_index[k]["com"], float) for k in carried) / mass
               if mass > 0 else anchor)
        if j["type"] == "slide":
            tau = -float(axis @ (mass * g))
            arm = 0.0
        else:
            tau = -float(axis @ np.cross(com - anchor, mass * g))
            r = com - anchor
            arm = float(np.linalg.norm(r - (r @ axis) * axis))  # distance of the carried CoM from the axis
        out.append({"element": j["element"], "name": j["name"], "type": j["type"], "body": j["body"],
                    "torque": tau, "carried_mass": float(mass), "lever": arm,
                    "effort": j.get("effort"), "mimic": bool(j.get("mimic"))})
    return out


def analyze(bodies: list[dict], shapes: list[dict], frames: dict, mirror: dict | None = None,
            joints: list[dict] | None = None, gravity: float = 9.81) -> dict:
    meshes: dict[int, list] = {}
    for s in shapes:
        meshes.setdefault(s["body"], []).append(s["mesh"])
    issues: list[dict] = []

    # ---- links -----------------------------------------------------------------------------------------------------
    links = {}
    for b in bodies:
        m, own = b["mass"], meshes.get(b["index"], [])
        p = principal(b["inertia"])
        row = {"name": b["name"], "element": b["element"], "mass": m, "principal": p.tolist(),
               "shapes": len(own), "issues": []}
        if m < 0:
            row["issues"].append(_issue("error", "negative mass", b["element"], b["index"]))
        if m > PLACEHOLDER_MASS:
            if p[0] <= 0:
                row["issues"].append(_issue("error", f"inertia not positive (principal {p[0]:.3g})", b["element"],
                                            b["index"]))
            elif p[0] + p[1] < p[2] * (1 - 1e-6):
                row["issues"].append(_issue("error", f"impossible inertia: {p[0]:.3g} + {p[1]:.3g} < {p[2]:.3g} "
                                                     f"(triangle inequality)", b["element"], b["index"]))
            if own:
                extra, found = _geometry_checks(m, b["com"], b["inertia"], own, b["element"], b["index"])
                row.update(extra)
                row["issues"] += found
        elif m > 0 and own:
            row["issues"].append(_issue("info", f"placeholder mass {m * 1000:.2g} g on a link with geometry",
                                        b["element"], b["index"]))
        links[b["index"]] = row
        issues += row["issues"]

    # ---- rigid parts: mass carried by links without geometry of their own -----------------------------------------
    groups: dict[tuple, list[dict]] = {}
    for b in bodies:
        groups.setdefault((b["element"], b["group"]), []).append(b)
    parts = []
    for (element, _), members in groups.items():
        inside = {b["index"] for b in members}
        tops = [b for b in members if b.get("parent") not in inside]
        top = tops[0] if tops else members[0]
        mass = sum(b["mass"] for b in members)
        row = {"element": element, "body": top["index"], "name": top["name"], "links": [b["name"] for b in members],
               "mass": mass, "issues": []}
        bare = [b for b in members if b["mass"] > PLACEHOLDER_MASS and not meshes.get(b["index"])]
        geo = [m for b in members for m in meshes.get(b["index"], [])]
        if mass > 0:
            com = sum(b["mass"] * np.asarray(b["com"], float) for b in members) / mass
            inertia = np.zeros((3, 3))
            for b in members:
                d = np.asarray(b["com"], float) - com
                inertia += np.asarray(b["inertia"], float) + b["mass"] * (d @ d * np.eye(3) - np.outer(d, d))
            row.update(com=com.tolist(), principal=principal(inertia).tolist(), bare=[b["name"] for b in bare])
            if bare and geo:  # only then is a part check needed: the links' own checks cannot see that mass
                extra, found = _geometry_checks(mass, com, inertia, geo, element, top["index"])
                row.update(extra)
                row["issues"] += found
            elif bare:
                row["issues"].append(_issue("warning", f"{mass:.3g} kg without any geometry", element, top["index"]))
        elif geo:
            row["issues"].append(_issue("info", "geometry but no mass", element, top["index"]))
        parts.append(row)
        issues += row["issues"]

    # ---- mirror symmetry -------------------------------------------------------------------------------------------
    sym = None
    if mirror and mirror.get("frame") in frames:
        tol = float(mirror.get("tolerance", 0.025))
        sym = _mirror(bodies, frames[mirror["frame"]], AXES[mirror.get("normal") or "y"], tol, issues)
        sym.update(frame=mirror["frame"], normal=mirror.get("normal") or "y", tolerance=tol)

    robots: dict = {}
    for b in bodies:
        r = robots.setdefault(b["element"], {"mass": 0.0, "com": np.zeros(3)})
        r["mass"] += b["mass"]
        r["com"] = r["com"] + b["mass"] * np.asarray(b["com"], float)
    for r in robots.values():
        r["com"] = (r["com"] / r["mass"]).tolist() if r["mass"] > 0 else [0.0, 0.0, 0.0]

    torques = static_torques(bodies, joints or [], gravity)
    for t in torques:
        if t["effort"] and t["effort"] > 0 and not t["mimic"]:
            t["load"] = abs(t["torque"]) / t["effort"]
            unit = "N" if t["type"] == "slide" else "N·m"
            if t["load"] > 1.0:
                issues.append(_issue("error", f"{t['name']}: needs {abs(t['torque']):.3g} {unit} to hold this pose, "
                                              f"limit {t['effort']:.3g} {unit} ({100 * t['load']:.0f}%)",
                                     t["element"], t["body"], "torque"))
            elif t["load"] > 0.8:
                issues.append(_issue("warning", f"{t['name']}: {100 * t['load']:.0f}% of its {t['effort']:.3g} {unit} "
                                                f"limit just to hold this pose", t["element"], t["body"], "torque"))

    order = {"error": 0, "warning": 1, "info": 2}
    cat = {"mass": 0, "torque": 1, "mirror": 2}
    issues.sort(key=lambda i: (order[i["severity"]], cat.get(i["category"], 3), str(i["element"]), i["body"] or 0))
    return {"links": links, "parts": parts, "robots": robots, "mirror": sym, "issues": issues, "torques": torques,
            "gravity": float(gravity)}


def _mirror(bodies: list[dict], frame: np.ndarray, axis: int, tol: float, issues: list) -> dict:
    """Pair links whose centres of mass are mirror images across the plane through `frame`, normal to its `axis`."""
    inv = np.linalg.inv(np.asarray(frame, float))
    heavy = [b for b in bodies if b["mass"] > PLACEHOLDER_MASS]
    local = {b["index"]: inv[:3, :3] @ np.asarray(b["com"], float) + inv[:3, 3] for b in heavy}
    flip = np.ones(3)
    flip[axis] = -1
    pairs, on_plane, unmatched, used = [], [], [], set()
    for b in sorted(heavy, key=lambda b: -b["mass"]):
        if b["index"] in used:
            continue
        p = local[b["index"]]
        if abs(p[axis]) < tol / 2:
            on_plane.append({"index": b["index"], "name": b["name"], "offset": float(p[axis]), "mass": b["mass"]})
            used.add(b["index"])
            continue
        target = p * flip
        best = min((o for o in heavy if o["index"] not in used and o["index"] != b["index"]
                    and o["element"] == b["element"]),
                   key=lambda o: np.linalg.norm(local[o["index"]] - target), default=None)
        if best is None or np.linalg.norm(local[best["index"]] - target) > tol:
            unmatched.append({"index": b["index"], "name": b["name"], "offset": float(p[axis]), "mass": b["mass"]})
            used.add(b["index"])
            continue
        used |= {b["index"], best["index"]}
        pa, pb = principal(b["inertia"]), principal(best["inertia"])
        dm = (b["mass"] - best["mass"]) / max(b["mass"], best["mass"])
        di = float(np.max(np.abs(pa - pb) / np.maximum(np.maximum(pa, pb), 1e-12)))
        dc = float(np.linalg.norm(local[best["index"]] - target))
        pairs.append({"a": b["name"], "b": best["name"], "a_index": b["index"], "b_index": best["index"],
                      "mass_a": b["mass"], "mass_b": best["mass"], "dmass": dm, "dinertia": di, "dcom": dc})
        sa, sb = b["name"].split("/", 1)[-1], best["name"].split("/", 1)[-1]
        if abs(dm) > 0.02:
            issues.append(_issue("warning", f"mirror {sa} / {sb}: masses differ by {100 * dm:+.1f}%",
                                 b["element"], b["index"], "mirror"))
        if di > 0.05:
            issues.append(_issue("warning", f"mirror {sa} / {sb}: principal inertia differs by {100 * di:.0f}%",
                                 b["element"], b["index"], "mirror"))
        if dc > 0.005:
            issues.append(_issue("warning", f"mirror {sa} / {sb}: centres of mass {1000 * dc:.0f} mm from mirror "
                                            f"images", b["element"], b["index"], "mirror"))
    for u in unmatched:
        issues.append(_issue("info", f"{u['name'].split('/', 1)[-1]} ({u['mass']:.3g} kg): no mirror partner, "
                                     f"{1000 * u['offset']:+.0f} mm from the plane", None, u["index"], "mirror"))
    return {"pairs": pairs, "on_plane": on_plane, "unmatched": unmatched}
