"""Validate a robot model (URDF or xacro) without a simulator: `studio check MODEL`.

    report = validate(Path("ur.urdf.xacro"), args={"ur_type": "ur5e", "name": "ur"})
    report["issues"]   # [{"severity": error|warning|info, "category", "message", "link"?, "joint"?}]

What is checked:
- files: ROS packages and every mesh and texture found (packages resolved without ROS: studio.urdf.packages);
- structure: one tree, links reached, floating and planar joints, mimic joints that point nowhere;
- joints: revolute and prismatic joints have lower < upper; effort and velocity limits are not 0 (a simulator
  reads 0 as "no force" or "cannot move"); the axis is not zero;
- mass: moving parts (behind a hinge or slide joint) have mass; inertia valid, against the geometry, centre of mass
  inside the geometry, placeholder masses (studio.workers.inspect);
- geometry: mesh sizes that look like millimetres (a part bigger than 5 m) or far too small; links with a visual but
  no collision geometry;
- self-contact at the initial pose between links that are not parent and child (FCL, meshes as convex hulls):
  simulators with self-collision on push such links apart at the start;
- static joint torques at the initial pose (base held, gravity only, no friction) against the effort limits;
- mirror symmetry, when asked for (a frame link and a normal axis).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

BIG = 5.0  # m: a part larger than this is probably in millimetres
SMALL = 1e-3  # m


def _issue(out: list, severity: str, category: str, message: str, **where) -> None:
    out.append({"severity": severity, "category": category, "message": message, **where})


def validate(source: Path | str, args: dict | None = None, packages: list | None = None,
             initial: dict | None = None, mirror: dict | None = None) -> dict:
    """initial: joint values for the pose checked (default: all 0). mirror: {"frame": link name, "normal": x|y|z,
    "tolerance": m}."""
    from studio.urdf.prepare import prepare
    from studio.workers.builtin_worker import BuiltinWorker

    t0 = time.time()
    source = Path(source).expanduser().resolve()
    issues: list[dict] = []
    prep = prepare(source, args, packages)
    for uri, why in prep.missing:
        _issue(issues, "error", "files", f"missing file {uri}: {why}")
    for w in prep.warnings:
        _issue(issues, "warning", "files", w)

    w = BuiltinWorker()
    project = {"elements": [{"id": "robot", "type": "robot", "asset": str(prep.urdf), "source_asset": str(source),
                             "initial_joints": initial or {}, "pose": {}}]}
    scene = w.build(project)
    robot = w.robots["robot"]
    model = robot.model
    geometry_msgs = []
    for msg in model.warnings:
        if "mesh not found" in msg:
            continue  # reported under files
        if "cannot read" in msg:
            geometry_msgs.append(msg)
            continue
        _issue(issues, "warning", "structure", msg)

    # joints
    for j in model.joints:
        if j.type in ("revolute", "prismatic"):
            if j.limits is None:
                _issue(issues, "error", "joints", f"{j.name}: {j.type} joint without lower and upper limits",
                       joint=j.name)
            elif j.limits[0] >= j.limits[1]:
                _issue(issues, "error", "joints", f"{j.name}: lower limit {j.limits[0]:g} is not below upper "
                                                  f"{j.limits[1]:g}", joint=j.name)
        if j.kind and not j.mimic:
            if j.effort is not None and j.effort <= 0:
                _issue(issues, "warning", "joints", f"{j.name}: effort limit {j.effort:g}: a simulator gives this "
                                                    f"joint no force", joint=j.name)
            if j.velocity is not None and j.velocity <= 0:
                _issue(issues, "warning", "joints", f"{j.name}: velocity limit {j.velocity:g}", joint=j.name)
        if j.kind and np.linalg.norm(j.axis) < 1e-9:
            _issue(issues, "error", "joints", f"{j.name}: zero axis", joint=j.name)

    # mass of moving parts
    sub = np.array([lk.mass for lk in model.links])
    for k in range(len(model.links) - 1, 0, -1):
        if model.links[k].parent >= 0:
            sub[model.links[k].parent] += sub[k]
    for k, lk in enumerate(model.links):
        if lk.joint is not None and lk.joint.kind and not lk.joint.mimic and sub[k] <= 0:
            _issue(issues, "error", "mass", f"{lk.name}: moves (joint {lk.joint.name}) but it and everything after "
                                            f"it has no mass", link=lk.name)
    if model.links and model.links[0].mass <= 0 and sub[0] > 0:
        root_part = [k for k in range(len(model.links)) if model.rigid_group(k) == 0]
        if sum(model.links[k].mass for k in root_part) <= 0:
            _issue(issues, "info", "mass", f"the root link {model.links[0].name} and the links welded to it have no "
                                           f"mass (usual for a fixed-base arm; a floating base needs mass)")

    # geometry: units and coverage
    vis_links = {k for k, _, _ in model.geometry("visual")}
    col = model.geometry("collision")
    col_links = {k for k, _, _ in col}
    for msg in geometry_msgs + [m for m in model.warnings if "cannot read" in m and m not in geometry_msgs]:
        _issue(issues, "error", "geometry", msg)
    size: dict[int, list[float]] = {}  # link -> extents of its parts
    for k, mesh, _ in col + [(k, m, None) for k, m, _ in model.geometry("visual")]:
        if len(mesh.vertices):
            size.setdefault(k, []).append(float(np.max(mesh.extents)))
    for k, ext in size.items():
        name = model.links[k].name
        if max(ext) > BIG:
            _issue(issues, "warning", "geometry", f"{name}: {sum(e > BIG for e in ext)} part(s) up to {max(ext):.1f} m "
                                                  f"across: mesh in millimetres? (scale 0.001 on the <mesh>)", link=name)
        elif 0 < max(ext) < SMALL:
            _issue(issues, "warning", "geometry", f"{name}: all parts under {max(ext) * 1000:.2f} mm: wrong scale?",
                   link=name)
    no_col = [model.links[k].name for k in sorted(vis_links - col_links)]
    if no_col:
        _issue(issues, "info", "geometry", f"{len(no_col)} link(s) with visual but no collision geometry (they never "
                                           f"collide): {', '.join(no_col[:8])}{' …' if len(no_col) > 8 else ''}")
    seen = set()
    issues = [i for i in issues if (i["message"] not in seen, seen.add(i["message"]))[0]]

    # self-contact at the initial pose (the worker allows these overlaps for joint moves)
    contacts = []
    # adjacent: the same rigid part, or rigid parts joined by one joint (as MuJoCo filters a body against its parent's
    # whole weld group): links welded to the thigh touch links welded to the shank at the knee
    group = [model.rigid_group(k) for k in range(len(model.links))]

    def adjacent_links(a: int, b: int) -> bool:
        ga, gb = group[a], group[b]
        up = lambda g: group[model.links[g].parent] if model.links[g].parent >= 0 else None  # noqa: E731
        return ga == gb or up(ga) == gb or up(gb) == ga
    for (a, b), depth in sorted(w.allowed.items(), key=lambda x: -x[1]):
        if depth <= w.PENETRATION:
            continue
        pair = [w.body_names[a].split("/", 1)[1], w.body_names[b].split("/", 1)[1]]
        adj = adjacent_links(a - robot.offset, b - robot.offset)
        contacts.append({"links": pair, "depth": depth, "adjacent": adj})
        if not adj:
            _issue(issues, "warning", "collision", f"{pair[0]} and {pair[1]} overlap by {depth * 1000:.1f} mm at the "
                                                   f"initial pose", link=pair[0])

    # physical properties (and mirror)
    mirror_req = None
    if mirror:
        frame = mirror.get("frame") or model.links[0].name
        if frame not in model.index:
            raise ValueError(f"mirror frame: no link '{frame}'")
        mirror_req = {"frame": robot.offset + model.index[frame], "normal": mirror.get("normal") or "y",
                      "tolerance": float(mirror.get("tolerance", 0.025))}
    rep = w.inspect(mirror_req)
    for i in rep["issues"]:
        link = w.body_names[i["body"]].split("/", 1)[1] if i.get("body") else None
        _issue(issues, i["severity"], i.get("category") or "mass", i["message"], **({"link": link} if link else {}))

    order = {"error": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda i: order[i["severity"]])
    joints_by_type: dict[str, int] = {}
    for j in model.joints:
        joints_by_type[j.type] = joints_by_type.get(j.type, 0) + 1
    el = scene["elements"]["robot"]
    links_rep = {w.body_names[int(b)].split("/", 1)[1]: v for b, v in rep["links"].items()}
    return {
        "model": {"source": str(source), "urdf": str(prep.urdf), "name": model.name, "xacro": prep.xacro,
                  "args": args or {}, "packages": {k: str(v) for k, v in prep.packages.items()},
                  "links": len(model.links), "joints": joints_by_type, "dof": len(model.movable),
                  "mimic": sum(1 for j in model.joints if j.mimic), "mass": model.total_mass(),
                  "root": model.links[0].name if model.links else None, "looks": el["looks"],
                  "visual_parts": len(model.geometry("visual")), "collision_parts": len(col)},
        "summary": {s: sum(1 for i in issues if i["severity"] == s) for s in ("error", "warning", "info")},
        "issues": issues, "contacts": contacts, "links": links_rep, "mirror": rep.get("mirror"),
        "torques": [{k: v for k, v in t.items() if k not in ("body", "element")} for t in rep.get("torques", [])],
        "seconds": round(time.time() - t0, 2),
    }


def named(i: dict) -> str:
    """The message, with its link or joint in front when the message does not name it."""
    who = i.get("link") or i.get("joint")
    return f"{who}: {i['message']}" if who and not i["message"].startswith(who) else i["message"]


def text_report(r: dict) -> str:
    m, s = r["model"], r["summary"]
    joints = ", ".join(f"{n} {t}" for t, n in sorted(m["joints"].items()))
    lines = [f"{m['name']}  ({Path(m['source']).name}{', xacro' if m['xacro'] else ''})",
             f"  links {m['links']} · joints {joints or 'none'} · {m['dof']} DoF"
             f"{f' (+{m['mimic']} mimic)' if m['mimic'] else ''} · mass {m['mass']:.3f} kg · root {m['root']}",
             f"  packages: {', '.join(f'{k} = {v}' for k, v in m['packages'].items()) or 'none'}",
             f"  geometry: {m['visual_parts']} visual parts ({m['looks']['textured']} textured, "
             f"{m['looks']['colored']} coloured, {m['looks']['default']} grey), {m['collision_parts']} collision parts",
             f"  {s['error']} errors · {s['warning']} warnings · {s['info']} notes  ({r['seconds']} s)"]
    mark = {"error": "✗", "warning": "!", "info": "·"}
    for i in r["issues"]:
        lines.append(f"  {mark[i['severity']]} [{i['category']}] {named(i)}")
    ts = [t for t in r.get("torques", []) if not t["mimic"]]
    if ts:
        peak = max(ts, key=lambda t: abs(t["torque"]))
        loaded = [t for t in ts if t.get("load") is not None]
        worst = max(loaded, key=lambda t: t["load"]) if loaded else None
        lines.append(f"  hold torques at the initial pose (base held, gravity only): peak {abs(peak['torque']):.3g} "
                     f"{'N' if peak['type'] == 'slide' else 'N·m'} at {peak['name']}"
                     + (f"; highest load {100 * worst['load']:.0f}% of its limit at {worst['name']}" if worst else
                        "; no effort limits in the model"))
    adj = [c for c in r["contacts"] if c["adjacent"]]
    if adj:
        lines.append(f"  · {len(adj)} pairs across a joint touch at the initial pose (normal at joints; allowed by "
                     f"the collision check)")
    if r.get("mirror"):
        mr = r["mirror"]
        lines.append(f"  mirror: {len(mr['pairs'])} pairs, {len(mr['on_plane'])} on the plane, "
                     f"{len(mr['unmatched'])} without a partner")
    return "\n".join(lines)


def html_report(reports: list[dict]) -> str:
    """One self-contained HTML page for one or several models."""
    import html

    rows, blocks = [], []
    for r in reports:
        m, s = r["model"], r["summary"]
        status = "bad" if s["error"] else "mid" if s["warning"] else "good"
        anchor = html.escape(m["name"])
        rows.append(f"<tr><td><a href='#{anchor}'>{html.escape(m['name'])}</a></td><td>{html.escape(Path(m['source']).name)}</td>"
                    f"<td class=r>{m['links']}</td><td class=r>{m['dof']}</td><td class=r>{m['mass']:.2f}</td>"
                    f"<td class='r {status}'>{s['error']}</td><td class=r>{s['warning']}</td><td class=r>{s['info']}</td></tr>")
        items = "".join(f"<li class={i['severity']}><b>{i['category']}</b> {html.escape(named(i))}</li>"
                        for i in r["issues"]) or "<li class=info>nothing found</li>"
        pk = "".join(f"<div><code>{html.escape(k)}</code> → {html.escape(v)}</div>" for k, v in m["packages"].items())
        blocks.append(f"<section id='{anchor}'><h2>{html.escape(m['name'])}</h2><p class=meta>{html.escape(m['source'])}"
                      f"{' · xacro ' + html.escape(str(m['args'])) if m['xacro'] else ''}</p>{pk}"
                      f"<p>{m['links']} links · {m['dof']} DoF · {m['mass']:.3f} kg · {m['visual_parts']} visual / "
                      f"{m['collision_parts']} collision parts</p><ul>{items}</ul></section>")
    return f"""<!doctype html><html><head><meta charset=utf-8><title>Robot model check</title><style>
body{{font:14px system-ui,sans-serif;margin:24px auto;max-width:1000px;color:#1f2937}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #e5e7eb;padding:4px 8px;text-align:left}}
.r{{text-align:right}}.bad{{color:#c62828;font-weight:700}}.mid{{color:#b26a00}}.good{{color:#2e7d32}}
li{{margin:2px 0}}li.error{{color:#c62828}}li.warning{{color:#b26a00}}li.info{{color:#4b5563}}
.meta{{color:#6b7280;font-size:12px}}code{{background:#f3f4f6;padding:0 4px}}section{{margin-top:28px}}
</style></head><body><h1>Robot model check</h1><table><tr><th>model</th><th>file</th><th class=r>links</th>
<th class=r>DoF</th><th class=r>kg</th><th class=r>errors</th><th class=r>warnings</th><th class=r>notes</th></tr>
{''.join(rows)}</table>{''.join(blocks)}</body></html>"""
