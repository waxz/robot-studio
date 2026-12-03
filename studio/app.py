"""The web UI (viser): draws the scene a worker compiled; explore robots, links and joints; move joints.

The project file is the source of truth (design D7); "Reload project" re-reads it and rebuilds.
Two blocks:
- Explorer: a search box, a type filter and the results as a row of buttons (viser's dropdown is always a text input).
  Clicking a part in the 3D view selects its link.
- Details: the selection's properties; rows of buttons for what it connects to (robot, joint, parent, children, child
  joints; a joint's parent and child link), click to jump; "Isolate" shows only the selection. Only a joint shows
  joint controls: slider, number input, "Free range", and a drag ring in the 3D view on the joint axis.
Joints move kinematically (no physics). With "Collision check" on (MuJoCo, or Isaac with PhysX), a move that would
create a new contact, or deepen one, stops at the last contact-free point.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import viser

from studio.config import AppConfig
from studio.project import Project, load_project, worker_payload
from studio.worker_client import WorkerClient, WorkerError

HIGHLIGHT = (255, 170, 0)
TYPES = ("All", "Links", "Joints")


def _node(body_name: str) -> str:
    return "/bodies/" + body_name.replace("/", ".")


def _short(name: str) -> str:
    return name.split("/", 1)[-1]


def body_tree(scene: dict, element: str) -> list[tuple[int, int]]:
    """[(body index, depth)] of an element's bodies in tree order."""
    bodies = scene["bodies"]
    children: dict[int, list[int]] = {}
    for i, b in enumerate(bodies):
        if i and b["element"] == element:
            children.setdefault(b["parent"], []).append(i)
    out: list[tuple[int, int]] = []

    def walk(i: int, depth: int) -> None:
        out.append((i, depth))
        for c in children.get(i, []):
            walk(c, depth + 1)

    for i, b in enumerate(bodies):
        if i and b["element"] == element and bodies[b["parent"]]["element"] != element:
            walk(i, 0)
    return out


def body_tree_markdown(scene: dict, element: str) -> str:
    lines = []
    for i, depth in body_tree(scene, element):
        b = scene["bodies"][i]
        joints = ", ".join(_short(j) for j in b["joints"]) or "fixed"
        lines.append(f"{'  ' * depth}- `{_short(b['name'])}` {b['mass']:.3f} kg · {joints}")
    return "\n".join(lines)


def mass_markdown(scene: dict) -> str:
    rows = ["| element | in scene | asset alone | |", "|---|---:|---:|---|"]
    for eid, e in scene["elements"].items():
        if e["type"] != "robot":
            continue
        ok = abs(e["mass"] - e["source_mass"]) <= 1e-4 * max(1.0, e["source_mass"])
        rows.append(f"| {eid} | {e['mass']:.3f} kg | {e['source_mass']:.3f} kg | {'ok' if ok else '**differs**'} |")
    rows.append(f"| **total** | **{scene['total_mass']:.3f} kg** | | |")
    return "\n".join(rows)


def _unit(jtype: str) -> tuple[float, str]:
    """(display units per worker unit, label): hinges in degrees, slides in metres."""
    return (180 / np.pi, "°") if jtype == "hinge" else (1.0, " m")


def _fmt(v: float, jtype: str) -> str:
    k, u = _unit(jtype)
    return f"{v * k:.2f}{u}" if jtype == "hinge" else f"{v * k:.4f}{u}"


def _vec(v, digits: int = 4) -> str:
    return "[" + ", ".join(f"{x:.{digits}f}" for x in v) + "]"


def _quat_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat_quat(r: np.ndarray) -> tuple:
    t = np.trace(r)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + r[i, i] - r[j, j] - r[k, k])
        q = [0.0] * 4
        q[0] = (r[k, j] - r[j, k]) / s
        q[i + 1], q[j + 1], q[k + 1] = s / 4, (r[j, i] + r[i, j]) / s, (r[k, i] + r[i, k]) / s
    q = np.asarray(q) / np.linalg.norm(q)
    return tuple(q if q[0] >= 0 else -q)


def axis_frame(axis) -> np.ndarray:
    """Rotation whose x axis is `axis` (the drag ring turns about local x)."""
    x = np.asarray(axis, float)
    x = x / (np.linalg.norm(x) or 1.0)
    helper = np.array([0, 0, 1.0]) if abs(x[2]) < 0.9 else np.array([0, 1.0, 0])
    y = np.cross(helper, x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def ring_delta(r_start: np.ndarray, r_now: np.ndarray, p_start: np.ndarray, p_now: np.ndarray, hinge: bool) -> float:
    """Joint change from a drag of the ring, whose local x axis is the joint axis: the rotation about that axis
    (hinge), or the displacement along it (slide)."""
    if hinge:
        rel = r_start.T @ r_now
        return float(np.arctan2(rel[2, 1], rel[1, 1]))
    return float(r_start[:, 0] @ (p_now - p_start))


# ---- HTML for the panels (viser's markdown has no tables with alignment, nor a height limit) --------------------------
CSS = ("font-family:system-ui,sans-serif;font-size:12px;line-height:1.35;color:#2b2f36;")
SEVERITY = {"error": ("#c62828", "error"), "warning": ("#b26a00", "warning"), "info": ("#4a6fa5", "info"),
            "ok": ("#2e7d32", "ok")}


def html_box(inner: str, height: int = 230) -> str:
    """A fixed-height scroll window: the panel below it never jumps when the content changes length."""
    return (f'<div style="{CSS}height:{height}px;overflow:auto;border:1px solid #dde1e6;border-radius:4px;'
            f'padding:6px 8px;background:#fbfbfc">{inner}</div>')


def html_table(rows: list[list], header: list[str] | None = None, align: str = "") -> str:
    """align: one letter per column, l or r (numbers right-aligned)."""
    def cell(v, i, tag="td"):
        a = "right" if (align[i:i + 1] or "l") == "r" else "left"
        return f'<{tag} style="text-align:{a};padding:1px 6px 1px 0;white-space:nowrap">{v}</{tag}>'
    head = ("<tr style='color:#6b7280'>" + "".join(cell(h, i, "th") for i, h in enumerate(header)) + "</tr>"
            if header else "")
    body = "".join("<tr>" + "".join(cell(v, i) for i, v in enumerate(r)) + "</tr>" for r in rows)
    return f'<table style="border-collapse:collapse;width:100%">{head}{body}</table>'


def badge(severity: str) -> str:
    color, text = SEVERITY[severity]
    return (f'<span style="color:#fff;background:{color};border-radius:3px;padding:0 4px;font-size:10px">'
            f'{text}</span>')


def tile(color: str, value: str, label: str) -> str:
    return (f'<div style="display:inline-block;min-width:58px;margin:0 6px 6px 0;padding:4px 8px;border-radius:6px;'
            f'background:#f3f4f6;text-align:center"><div style="font-size:17px;font-weight:700;color:{color}">'
            f'{value}</div><div style="font-size:10px;color:#6b7280">{label}</div></div>')


def pill(text: str, bg: str, fg: str) -> str:
    return (f'<span style="display:inline-block;margin:1px 3px 1px 0;padding:0 6px;border-radius:9px;background:{bg};'
            f'color:{fg};font-size:11px">{text}</span>')


def issue_html(i: dict, where: str | None = None) -> str:
    color = SEVERITY[i["severity"]][0]
    head = f"<b>{where}</b> · " if where else ""
    return (f'<div style="margin:2px 0;padding:2px 6px;border-left:3px solid {color};background:#f9fafb">'
            f'{head}{i["message"]}</div>')


def mass_bar(mass: float, top: float) -> str:
    w = max(2.0, 100 * mass / top) if top > 0 else 0
    return (f'<div style="min-width:80px;background:linear-gradient(to right,#cfe0f5 {w:.0f}%,transparent {w:.0f}%);'
            f'padding:0 3px">{mass:.3f}</div>')


def ratio_chips(ratios) -> str:
    """Inertia / uniform solid per principal axis: green 0.5-2, amber up to the limits 0.25-4, red beyond."""
    out = []
    for r in ratios:
        bg, fg = (("#d9f2df", "#1d6b33") if 0.5 <= r <= 2 else ("#fdecc8", "#8a5300") if 0.25 <= r <= 4
                  else ("#fbd5d5", "#a11d1d"))
        out.append(pill(f"{r:.2f}", bg, fg))
    return "".join(out)


def pct_chip(v: float, limit: float) -> str:
    bad = abs(v) > limit
    return pill(f"{100 * v:+.1f}%", "#fbd5d5" if bad else "#d9f2df", "#a11d1d" if bad else "#1d6b33")


def mm_chip(v: float, limit: float) -> str:
    bad = abs(v) > limit
    return pill(f"{1000 * v:.1f} mm", "#fbd5d5" if bad else "#d9f2df", "#a11d1d" if bad else "#1d6b33")


def section(title: str) -> str:
    return f'<div style="margin:6px 0 2px;font-weight:600;color:#374151">{title}</div>'


def kv(rows: list[tuple[str, str]]) -> str:
    return html_table([[f"<span style='color:#6b7280'>{k}</span>", v] for k, v in rows], align="ll")


class StudioApp:
    def __init__(self, cfg: AppConfig, project: Project, project_path: Path | None = None,
                 host: str | None = None, port: int | None = None, verbose: bool = True):
        self.cfg = cfg
        self.project = project
        self.project_path = Path(project_path).resolve() if project_path else None
        self.server = viser.ViserServer(host=host or cfg.server.host, port=port or cfg.server.port,
                                        label="Robot Studio", verbose=verbose)
        self.server.scene.set_up_direction("+z")
        self.worker: WorkerClient | None = None
        self.scene: dict | None = None
        self.poses: dict | None = None
        self.frames: dict[int, viser.FrameHandle] = {}
        self.meshes: dict[str, list] = {"visual": [], "collision": []}
        self.q: dict[tuple[str, str], float] = {}  # (element, joint) -> value (rad or m)
        self.joint_info: dict[tuple[str, str], dict] = {}
        self.widgets: dict[tuple[str, str], list] = {}  # (element, joint) -> slider/number (display units)
        self.sel: tuple | None = None  # ("robot", eid) | ("link", body index) | ("joint", (eid, name))
        self.free: dict[tuple[str, str], dict] = {}
        self.last_limit = ""
        self._highlight_nodes: list = []
        self._body_meshes: dict[int, dict] = {}
        self._syncing = False
        self._gui: list = []
        self._results: list = []
        self._editor: list = []
        self._ring = None
        self._drag = None  # (q at drag start, ring rotation at drag start)
        self._move_lock = threading.Lock()
        self._pending: tuple | None = None
        self.type_filter = "All"
        self.element_filter = "All"
        self.report: dict | None = None  # last physical-property check
        self.isolate = False
        self.result_rows: list = []
        self._result_sel: dict[str, tuple] = {}
        self.mirror: dict = {}  # mirror plane for the checks: {"frame": body, "normal": axis, "tolerance": m}
        self._static_gui()

    # ---- lifecycle ----------------------------------------------------------------------------------------------
    @property
    def url(self) -> str:
        return f"http://{self.server.get_host()}:{self.server.get_port()}"

    def start(self) -> None:
        self.load()

    def close(self) -> None:
        if self.worker:
            self.worker.close()
            self.worker = None
        self.server.stop()

    def serve_forever(self) -> None:
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    # ---- build ---------------------------------------------------------------------------------------------------
    def load(self) -> None:
        """(Re)start the worker if the simulator changed, build the project, redraw everything."""
        try:
            if self.worker is None or self.worker.simulator != self.project.simulator:
                if self.worker:
                    self.worker.close()
                    self.worker = None
                self.worker = WorkerClient.from_config(self.cfg, self.project.simulator)
            reply = self.worker.request({"op": "build",
                                         "project": worker_payload(self.project, self._project_dir())})
        except WorkerError as e:
            self.scene = None
            self.server.scene.reset()
            self._show_error(str(e), e.detail)
            return
        self.scene = reply["scene"]
        self.poses = self.scene["poses"]
        self.sel, self.free, self.last_limit, self.report = None, {}, "", None
        self.element_filter = "All"
        robots = [e for e, x in self.scene["elements"].items() if x["type"] == "robot"]
        self.mirror = {"frame": self.scene["elements"][robots[0]]["root_body"], "normal": "y",
                       "tolerance": 0.025} if robots else {}
        self._body_meshes.clear()
        self._highlight_nodes, self._ring = [], None
        self.q, self.joint_info = {}, {}
        for eid, e in self.scene["elements"].items():
            for j in e.get("joints", []):
                if j["type"] in ("hinge", "slide"):
                    self.q[(eid, j["name"])] = float(j["value"])
                    self.joint_info[(eid, j["name"])] = j
        self._draw(self.scene)
        self._scene_gui(self.scene)

    def reload(self) -> None:
        if self.project_path:
            try:
                self.project = load_project(self.project_path)
            except Exception as e:  # a broken file must not kill the UI
                self._show_error(f"cannot read {self.project_path}: {e}")
                return
        self.load()

    def _project_dir(self) -> Path | None:
        return self.project_path.parent if self.project_path else None

    @property
    def can_collide(self) -> bool:
        return bool(self.scene and self.scene.get("capabilities", {}).get("collision"))

    def _draw(self, scene: dict) -> None:
        sc = self.server.scene
        sc.reset()
        self.frames.clear()
        self.meshes = {"visual": [], "collision": []}
        for i, light in enumerate(self.project.visual.lights):
            color = tuple(int(255 * c) for c in light.color)
            if light.type == "ambient":
                sc.add_light_ambient(f"/lights/{i}", color=color, intensity=light.intensity)
            else:
                d = np.asarray(light.dir, float)
                d = d / (np.linalg.norm(d) or 1.0)
                sc.add_light_directional(f"/lights/{i}", color=color, intensity=light.intensity,
                                         cast_shadow=True, position=tuple(-5.0 * d))
        for p in scene["planes"]:
            sc.add_grid(f"/ground/{p['element'] or 'plane'}", width=20, height=20, cell_size=0.5, section_size=1.0,
                        plane_color=(225, 228, 232), plane_opacity=1.0, shadow_opacity=0.3,
                        position=tuple(p["pos"]), wxyz=tuple(p["quat"]))
        self._has_visual = {scene["bodies"][m["body"]]["element"] for m in scene["meshes"] if m["kind"] == "visual"}
        self._mesh_body: dict[int, tuple[str, int]] = {}  # id(handle) -> (kind, body)
        pos, quat = scene["poses"]["pos"], scene["poses"]["quat"]
        for i, b in enumerate(scene["bodies"]):
            self.frames[i] = sc.add_frame(_node(b["name"]), show_axes=False, axes_length=0.15, axes_radius=0.006,
                                          position=tuple(pos[i]), wxyz=tuple(quat[i]))
        for k, m in enumerate(scene["meshes"]):
            b = scene["bodies"][m["body"]]
            h = sc.add_glb(f"{_node(b['name'])}/{m['kind']}{k}", m["glb"], visible=self._visible(m["kind"], m["body"]))
            if b["element"] is not None:
                h.on_click(lambda _e, _b=m["body"]: self.select(("link", _b)))
            self.meshes[m["kind"]].append(h)
            self._mesh_body[id(h)] = (m["kind"], m["body"])

    # ---- visibility and isolation ----------------------------------------------------------------------------------
    def _visible(self, kind: str, body: int) -> bool:
        element = self.scene["bodies"][body]["element"]
        if kind == "visual":
            shown = self.cb_visual.value
        else:  # collision geometry stands in for elements without separate visual geometry
            shown = self.cb_collision.value or element not in getattr(self, "_has_visual", set())
        iso = self.isolated()
        return shown and (iso is None or body in iso)

    def _apply_visibility(self) -> None:
        with self.server.atomic():
            for handles in self.meshes.values():
                for h in handles:
                    kind, body = self._mesh_body[id(h)]
                    h.visible = self._visible(kind, body)

    def _group(self, body: int) -> set[int]:
        """The rigid part a link belongs to (links welded to it)."""
        sb = self.scene["bodies"]
        g, e = sb[body].get("group", body), sb[body]["element"]
        return {k for k, x in enumerate(sb) if x["element"] == e and x.get("group", k) == g} | {body}

    def isolated(self) -> set[int] | None:
        """Bodies to show while isolating the selection: a link's rigid part, a joint's two links' parts, a robot's
        links. None: show everything."""
        if not self.isolate or self.sel is None or not self.scene:
            return None
        sb = self.scene["bodies"]
        if self.sel[0] == "robot":
            return {k for k, x in enumerate(sb) if x["element"] == self.sel[1]}
        if self.sel[0] == "link":
            return self._group(self.sel[1])
        child = self.joint_info[self.sel[1]]["body"]
        parent = sb[child]["parent"]
        return self._group(child) | (self._group(parent) if sb[parent]["element"] is not None else set())

    def set_poses(self, poses: dict) -> None:
        self.poses = poses
        with self.server.atomic():
            for i, f in self.frames.items():
                f.position = tuple(poses["pos"][i])
                f.wxyz = tuple(poses["quat"][i])
        if self._drag is None:
            self._place_ring()

    # ---- joints ----------------------------------------------------------------------------------------------------
    def move_joint(self, element: str, joint: str, value: float) -> dict:
        """Move one joint (worker units); with the collision check it may stop early. Returns the worker reply."""
        check = bool(self.cb_check.value) and self.can_collide
        with self._move_lock:
            reply = self.worker.request({"op": "set_joints", "element": element, "joints": {joint: float(value)},
                                         "check": check})
        self.set_poses(reply["poses"])
        self.free = {}  # contact-free ranges depend on every joint: stale now
        reached = float(reply.get("values", {}).get(joint, value))
        self.q[(element, joint)] = reached
        lim = reply.get("limited", {}).get(joint)
        jt = self.joint_info[(element, joint)]["type"]
        if lim:
            pairs = "; ".join(f"{_short(a)} ↔ {_short(b)}" for a, b in lim["contacts"])
            self.last_limit = (f"**{joint}** stopped at {_fmt(reached, jt)} (asked {_fmt(lim['requested'], jt)}): "
                               f"contact {pairs}")
        else:
            self.last_limit = ""
        self._sync_widgets(element, joint)
        self._update_details()
        return reply

    def _move_latest(self, element: str, joint: str, value: float) -> None:
        """For drags: a move while another is being checked replaces the waiting one (no queue of stale moves)."""
        self._pending = (element, joint, value)
        if not self._move_lock.acquire(blocking=False):
            return
        self._move_lock.release()
        while self._pending is not None:
            element, joint, value = self._pending
            self._pending = None
            self.move_joint(element, joint, value)

    def _sync_widgets(self, element: str, joint: str) -> None:
        k, _ = _unit(self.joint_info[(element, joint)]["type"])
        self._syncing = True
        try:
            for h in self.widgets.get((element, joint), []):
                h.value = round(self.q[(element, joint)] * k, 3)
        finally:
            self._syncing = False

    def _limits(self, element: str, joint: str) -> tuple[float, float]:
        j = self.joint_info[(element, joint)]
        lo, hi = j["range"] or ((-np.pi, np.pi) if j["type"] == "hinge" else (-1.0, 1.0))
        return max(lo, -2 * np.pi), min(hi, 2 * np.pi)  # "unlimited" ranges like +-9.4 rad

    def _joint_widget(self, element: str, joint: str, number: bool = False):
        j = self.joint_info[(element, joint)]
        k, u = _unit(j["type"])
        lo, hi = self._limits(element, joint)
        value = round(float(np.clip(self.q[(element, joint)], lo, hi)) * k, 3)
        step = 0.1 if j["type"] == "hinge" else 0.001
        if number:
            h = self.server.gui.add_number(f"Value ({u.strip()})", value, min=round(lo * k, 3), max=round(hi * k, 3),
                                           step=step)
        else:
            h = self.server.gui.add_slider("Angle" if j["type"] == "hinge" else "Position", min=round(lo * k, 3),
                                           max=round(hi * k, 3), step=step, initial_value=value)
        self.widgets.setdefault((element, joint), []).append(h)

        @h.on_update
        def _(event, _e=element, _j=joint, _k=k):
            if not self._syncing:
                self.move_joint(_e, _j, float(event.target.value) / _k)
        return h

    # ---- drag ring -------------------------------------------------------------------------------------------------
    def _joint_world(self, key: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
        """(position, rotation whose x axis is the joint axis) in the world, at the current pose."""
        j = self.joint_info[key]
        r_body = _quat_mat(self.poses["quat"][j["body"]])
        p = np.asarray(self.poses["pos"][j["body"]], float) + r_body @ np.asarray(j.get("pos", [0, 0, 0]), float)
        return p, axis_frame(r_body @ np.asarray(j["axis"], float))

    def _place_ring(self) -> None:
        if self._ring is None or self.sel is None or self.sel[0] != "joint":
            return
        p, r = self._joint_world(self.sel[1])
        self._ring.position, self._ring.wxyz = tuple(p), _mat_quat(r)

    def _make_ring(self) -> None:
        if self._ring is not None:
            self._ring.remove()
            self._ring = None
        if self.sel is None or self.sel[0] != "joint" or not self.cb_ring.value:
            return
        key = self.sel[1]
        j = self.joint_info[key]
        lo, hi = self._limits(*key)
        q0 = self.q[key]
        p, r = self._joint_world(key)
        hinge = j["type"] == "hinge"
        # hinge: one ring about local x (active y and z); slide: one arrow along local x
        ring = self.server.scene.add_transform_controls(
            "/joint_ring", scale=0.25, active_axes=(False, True, True) if hinge else (True, False, False),
            disable_axes=hinge, disable_sliders=True, disable_rotations=not hinge, depth_test=False,
            rotation_limits=((lo - q0, hi - q0), (-1000.0, 1000.0), (-1000.0, 1000.0)),
            translation_limits=((lo - q0, hi - q0), (-1e3, 1e3), (-1e3, 1e3)),
            position=tuple(p), wxyz=_mat_quat(r))
        self._ring = ring

        @ring.on_update
        def _(event):
            phase = getattr(event, "phase", "update")  # viser >= 1.1: one callback, phases start / update / end
            if phase == "start":
                self._drag = (self.q[key], _quat_mat(ring.wxyz), np.asarray(ring.position, float))
                return
            if phase == "end":
                self._drag = None
                self._make_ring()  # back on the joint, with limits from the reached value
                return
            if self._drag is None:
                return
            q_start, r_start, p_start = self._drag
            delta = ring_delta(r_start, _quat_mat(ring.wxyz), p_start, np.asarray(ring.position, float), hinge)
            self._move_latest(key[0], key[1], float(np.clip(q_start + delta, lo, hi)))

    # ---- selection -------------------------------------------------------------------------------------------------
    def select(self, sel: tuple | None) -> None:
        self.sel = sel
        self.last_limit = ""
        if self.isolate:
            self._apply_visibility()  # isolation follows the selection
        self._render_results()
        self._rebuild_editor()
        self._highlight()
        self._update_details()
        self._make_ring()

    # compatibility helpers (tests, tools)
    def select_body(self, body: int | None) -> None:
        self.select(None if body is None else ("link", body))

    def select_joint(self, element: str, joint: str | None) -> None:
        self.select(None if joint is None else ("joint", (element, joint)))

    @property
    def sel_body(self) -> int | None:
        if self.sel is None:
            return None
        if self.sel[0] == "link":
            return self.sel[1]
        if self.sel[0] == "joint":
            return self.joint_info[self.sel[1]]["body"]
        return self.scene["elements"][self.sel[1]].get("root_body")

    @property
    def sel_joint(self) -> tuple[str, str] | None:
        return self.sel[1] if self.sel and self.sel[0] == "joint" else None

    def _highlight(self) -> None:
        for h in self._highlight_nodes:
            h.remove()
        self._highlight_nodes = []
        for f in self.frames.values():
            f.show_axes = self.cb_frames.value
        body = self.sel_body
        if body is None or (self.sel and self.sel[0] == "robot"):
            return
        b = self.scene["bodies"][body]
        if body not in self._body_meshes:
            try:
                self._body_meshes[body] = self.worker.request({"op": "body_mesh", "body": body})
            except WorkerError:
                self._body_meshes[body] = {"vertices": np.zeros((0, 3)), "faces": np.zeros((0, 3), int)}
        mesh = self._body_meshes[body]
        sc = self.server.scene
        if len(mesh["faces"]):
            h = sc.add_mesh_simple(f"{_node(b['name'])}/highlight", mesh["vertices"], mesh["faces"], color=HIGHLIGHT,
                                   opacity=0.55, scale=1.01, cast_shadow=False, receive_shadow=False)
            h.on_click(lambda _e, _b=body: self.select(("link", _b)))
            self._highlight_nodes.append(h)
        self.frames[body].show_axes = True
        if self.sel_joint is not None:
            j = self.joint_info[self.sel_joint]
            axis = np.asarray(j["axis"], float)
            axis = axis / (np.linalg.norm(axis) or 1.0)
            c = np.asarray(j.get("pos", [0, 0, 0]), float)
            pts = np.array([[c - 0.18 * axis, c + 0.18 * axis]], np.float32)
            self._highlight_nodes.append(sc.add_line_segments(f"{_node(b['name'])}/joint_axis", pts, (230, 40, 200),
                                                              thickness=0.008))

    # ---- explorer --------------------------------------------------------------------------------------------------
    def entries(self) -> list[tuple[tuple, str, str]]:
        """Every robot, link and joint in tree order: (selection, label, search text). A joint comes right above the
        link it moves."""
        out = []
        if not self.scene:
            return out
        robots = [eid for eid, e in self.scene["elements"].items() if e["type"] == "robot"]
        for eid in robots:
            out.append((("robot", eid), f"◆ {eid}", eid.lower()))
            for i, depth in body_tree(self.scene, eid):
                b = self.scene["bodies"][i]
                pad = "· " * depth
                for jn in b["joints"]:
                    key = (eid, _short(jn))
                    if key in self.joint_info:
                        jt = self.joint_info[key]["type"]
                        out.append((("joint", key), f"{pad}⟳ {key[1]}  ({jt})", f"{eid}/{key[1]}".lower()))
                out.append((("link", i), f"{pad}▣ {_short(b['name'])}", b["name"].lower()))
        return out

    def _label(self, sel: tuple) -> str:
        robots = [e for e, x in self.scene["elements"].items() if x["type"] == "robot"]
        prefix = (lambda e: f"{e}/") if len(robots) > 1 else (lambda e: "")
        if sel[0] == "robot":
            return f"◆ {sel[1]}"
        if sel[0] == "joint":
            return f"⟳ {prefix(sel[1][0])}{sel[1][1]}"
        b = self.scene["bodies"][sel[1]]
        return f"▣ {prefix(b['element'])}{_short(b['name'])}"

    MAX_RESULTS = 40

    def element_options(self) -> list[str]:
        """Layer 1 of the explorer: every robot (and, later, equipment) with links."""
        return [eid for eid, e in self.scene["elements"].items() if e.get("joints") is not None
                and e["type"] != "ground"] if self.scene else []

    MATRIX_MAX = 150

    def _branch(self, sel: tuple) -> tuple[str, int | None]:
        """(element, the child of the element's root on the way to the selection): a leg, an arm, a fixed part."""
        sb = self.scene["bodies"]
        if sel[0] == "robot":
            return sel[1], None
        body = self.joint_info[sel[1]]["body"] if sel[0] == "joint" else sel[1]
        e = sb[body]["element"]
        while sb[sb[body]["parent"]]["element"] == e and sb[sb[sb[body]["parent"]]["parent"]]["element"] == e:
            body = sb[body]["parent"]
        return e, (body if sb[sb[body]["parent"]]["element"] == e else None)

    def _rows(self, matches: list[tuple]) -> list[tuple[str, list[tuple]]]:
        """Group results into rows: the robot, one row per branch with joints (named after what its members share,
        e.g. "LF"), and one row for the fixed parts."""
        rows: dict[tuple, list[tuple]] = {}
        for m in matches:
            rows.setdefault(self._branch(m[0]), []).append(m)
        moving = {k for k, v in rows.items() if any(x[0][0] == "joint" for x in v)
                  or any(self.scene["bodies"][x[0][1]]["joints"] for x in v if x[0][0] == "link")}
        out, fixed = [], {}
        for (e, top), members in rows.items():
            if top is None:
                out.append((f"{e}" if members[0][0][0] == "robot" else f"{e} root", members))
            elif (e, top) in moving:
                names = [_short(self.scene["bodies"][top]["name"])] + [
                    x[0][1][1] if x[0][0] == "joint" else _short(self.scene["bodies"][x[0][1]]["name"]) for x in members]
                common = os.path.commonprefix(names).rstrip("_- ")
                out.append((common if len(common) >= 2 else names[0], members))
            else:
                fixed.setdefault(e, []).extend(members)
        out += [(f"{e} fixed", members) for e, members in fixed.items()]
        return out

    def _render_results(self) -> None:
        """Layered filters: element, then type (links / joints), then the search text. Results are a matrix of
        buttons, one row per branch (each leg or arm, the fixed parts); a search gives one flat row. Empty search and
        type "All": the robot and its joints. The selection is marked ▶."""
        if not hasattr(self, "explorer"):
            return
        for h in self.result_rows:
            h.remove()
        self.result_rows = []
        kind = {"All": None, "Links": "link", "Joints": "joint"}[self.type_filter]
        text = self.search.value.strip().lower()

        def element_of(sel):
            return sel[1] if sel[0] == "robot" else sel[1][0] if sel[0] == "joint" else \
                self.scene["bodies"][sel[1]]["element"]

        everything = [e for e in self.entries()
                      if self.element_filter == "All" or element_of(e[0]) == self.element_filter]
        if not text and kind is None:
            matches = [e for e in everything if e[0][0] in ("robot", "joint")]
        else:
            matches = [e for e in everything if (kind is None or e[0][0] == kind) and (not text or text in e[2])]
        shown = matches[: self.MATRIX_MAX]
        rows = [("Results", shown)] if text else self._rows(shown)
        self._result_sel = {}
        with self.explorer:
            for label, members in rows:
                mapping = {}
                for sel, _, _ in members:
                    name = ("▶ " if sel == self.sel else "") + self._label(sel)
                    mapping[name] = sel
                    self._result_sel[name] = sel
                row = self.server.gui.add_button_group(label, list(mapping))
                row.on_click(lambda event, _m=mapping: self.select(_m[event.target.value]))
                self.result_rows.append(row)
        scope = "all elements" if self.element_filter == "All" else self.element_filter
        what = "robot and joints" if not text and kind is None else self.type_filter.lower()
        more = f" · first {self.MATRIX_MAX}, type to narrow" if len(matches) > len(shown) else ""
        self.count.content = (f"<small>{len(matches)} · {what} · {scope}{more}</small>" if matches else
                              "<small>no match</small>")

    @property
    def result_labels(self) -> list[str]:
        return list(self._result_sel)

    def relations(self) -> list[tuple[str, list[tuple]]]:
        """(label, [selection]) rows for the details block: what the selection connects to."""
        if not self.sel or not self.scene:
            return []
        sb = self.scene["bodies"]

        def joints_of(body: int) -> list[tuple]:
            return [("joint", (sb[body]["element"], _short(j))) for j in sb[body]["joints"]
                    if (sb[body]["element"], _short(j)) in self.joint_info]

        def children(body: int) -> list[int]:
            return [k for k, x in enumerate(sb) if k and x["parent"] == body and x["element"] == sb[body]["element"]]

        rows: list[tuple[str, list[tuple]]] = []
        if self.sel[0] == "robot":
            e = self.scene["elements"][self.sel[1]]
            rows.append(("Root link", [("link", e["root_body"])]))
            rows.append(("Joints", [("joint", (self.sel[1], j["name"])) for j in e["joints"]
                                    if (self.sel[1], j["name"]) in self.joint_info]))
        elif self.sel[0] == "link":
            i = self.sel[1]
            b = sb[i]
            rows.append(("Robot", [("robot", b["element"])]))
            rows.append(("Joint", joints_of(i)))
            if sb[b["parent"]]["element"] == b["element"]:
                rows.append(("Parent", [("link", b["parent"])]))
            kids = children(i)
            rows.append(("Children", [("link", k) for k in kids]))
            rows.append(("Child joints", [j for k in kids for j in joints_of(k)]))
        else:
            child = self.joint_info[self.sel[1]]["body"]
            parent = sb[child]["parent"]
            rows.append(("Robot", [("robot", self.sel[1][0])]))
            if sb[parent]["element"] is not None:
                rows.append(("Parent link", [("link", parent)]))
            rows.append(("Child link", [("link", child)]))
        return [(label, sels) for label, sels in rows if sels]

    def _rebuild_editor(self) -> None:
        for h in self._editor:
            h.remove()
        for key in list(self.widgets):
            self.widgets[key] = [h for h in self.widgets[key] if h not in self._editor]
        self._editor = []
        if not hasattr(self, "details_box") or not self.sel:
            return
        gui = self.server.gui
        with self.details_box:
            for label, sels in self.relations():  # click to jump
                mapping = {self._label(x): x for x in sels}
                row = gui.add_button_group(label, list(mapping))
                row.on_click(lambda event, _m=mapping: self.select(_m[event.target.value]))
                self._editor.append(row)
            iso = gui.add_button("Show all" if self.isolate else "Isolate", color="gray" if self.isolate else None,
                                 hint="show only the selection (a link's rigid part, a joint's two links, a robot); "
                                      "it follows the selection until 'Show all'")
            self._editor.append(iso)

            @iso.on_click
            def _(_e):
                self.isolate = not self.isolate
                self._apply_visibility()
                self._rebuild_editor()

            if self.sel[0] == "joint":
                eid, name = self.sel[1]
                self._editor.append(self._joint_widget(eid, name))
                self._editor.append(self._joint_widget(eid, name, number=True))
                free_btn = gui.add_button("Free range", disabled=not self.can_collide,
                                          hint="sweep the joint to each limit; stop at the first new contact")
                self._editor.append(free_btn)

                @free_btn.on_click
                def _(_e, _key=(eid, name)):
                    self.free[_key] = self.worker.request({"op": "free_range", "element": _key[0], "joint": _key[1]})
                    self._update_details()

    def details_html(self) -> str:
        """The selection's properties (and, after "Run checks", its check results) as HTML."""
        if not self.scene or not self.sel:
            return "<span style='color:#6b7280'>Select a robot, link or joint in the explorer, or click a part in the 3D view.</span>"
        sb = self.scene["bodies"]
        out = []
        if self.sel[0] == "robot":
            eid = self.sel[1]
            e = self.scene["elements"][eid]
            lk = e.get("looks") or {}
            out.append(section(f"◆ Robot {eid}"))
            out.append(kv([("mass", f"{e['mass']:.3f} kg (asset {e['source_mass']:.3f} kg)"),
                           ("links / joints", f"{e['nbody']} / {len(e['joints'])}"),
                           ("nq / nv / actuators", f"{e['nq']} / {e['nv']} / {e['nu']}"),
                           ("visual geoms", f"{lk.get('visual', 0)}: {lk.get('textured', 0)} textured, "
                                            f"{lk.get('colored', 0)} coloured, {lk.get('default', 0)} grey"),
                           ("asset", f"<span style='font-size:11px'>{e['asset']}</span>")]))
            rob = (self.report or {}).get("robots", {}).get(eid)
            if rob:
                out.append(section("Checks"))
                out.append(kv([("centre of mass (root frame)", _vec(rob["com"], 3) + " m"),
                               ("mirrored pairs", str(len(rob["pairs"])))]))
        elif self.sel[0] == "link":
            i = self.sel[1]
            b = sb[i]
            pos = self.poses["pos"][i] if self.poses else [0, 0, 0]
            out.append(section(f"▣ Link {_short(b['name'])}"))
            out.append(kv([("mass", f"{b['mass']:.4f} kg"), ("with children", f"{b['subtree_mass']:.4f} kg"),
                           ("centre of mass", _vec(b.get('com', [0, 0, 0])) + " m (link frame)"),
                           ("inertia", _vec(b.get('inertia', [0, 0, 0]), 5) + " kg·m²"),
                           ("world position", _vec(pos, 3) + " m")]))
            out += self._check_html(i)
        else:
            eid, name = self.sel[1]
            j = self.joint_info[self.sel[1]]
            rng = j["range"]
            out.append(section(f"⟳ Joint {name} · {j['type']}"))
            rows = [("value", _fmt(self.q[self.sel[1]], j["type"])),
                    ("limits", f"{_fmt(rng[0], j['type'])} … {_fmt(rng[1], j['type'])}" if rng else "none"),
                    ("axis", _vec(j["axis"], 3) + " (child link frame)")]
            fr = self.free.get(self.sel[1])
            if fr:
                def why(pairs):
                    return "limit" if not pairs else ", ".join(f"{_short(a)} ↔ {_short(b)}" for a, b in pairs)
                rows.append(("contact-free", f"{_fmt(fr['lo'], j['type'])} ({why(fr['blocked_lo'])}) … "
                                             f"{_fmt(fr['hi'], j['type'])} ({why(fr['blocked_hi'])})"))
            out.append(kv(rows))
            if self.last_limit:
                out.append(f"<div style='margin-top:4px'>{badge('warning')} {self.last_limit}</div>")
            if not self.can_collide:
                note = self.scene.get("capabilities", {}).get("note", "")
                out.append(f"<div style='margin-top:4px;color:#6b7280'>no collision check: {note}</div>")
        return "".join(out)

    def _check_html(self, body: int) -> list[str]:
        if not self.report:
            return ["<div style='margin-top:6px;color:#6b7280'>Checks: run them in the Checks tab.</div>"]
        out = [section("Checks")]
        link = self.report["links"].get(body)
        rows = []
        if link and link["mass"] > 1e-3:
            rows.append(("own geometry", f"{link['shapes']} shape{'s' if link['shapes'] != 1 else ''}"))
            if "inertia_ratio" in link:
                rows.append(("inertia / uniform solid", ratio_chips(link["inertia_ratio"])))
            if "com_inside" in link:
                rows.append(("centre of mass", "inside its geometry" if link["com_inside"] else "outside!"))
        part = next((p for p in self.report["parts"] if body in self._group(p["body"])), None)
        if part and part.get("bare"):
            rows.append(("rigid part", f"{_short(part['name'])}: {part['mass']:.3f} kg, of it on links without "
                                       f"geometry: {', '.join(_short(n) for n in part['bare'])}"))
        sym = self.report.get("mirror")
        if sym:
            for p in sym["pairs"]:
                if body in (p["a_index"], p["b_index"]):
                    other = p["b"] if body == p["a_index"] else p["a"]
                    rows.append(("mirror", f"{_short(other)} · Δ mass {pct_chip(p['dmass'], 0.02)} · Δ inertia "
                                           f"{pct_chip(p['dinertia'], 0.05)} · Δ CoM {mm_chip(p['dcom'], 0.005)}"))
            for o in sym["on_plane"]:
                if o["index"] == body:
                    rows.append(("mirror", f"on the plane ({1000 * o['offset']:+.1f} mm)"))
            for u in sym["unmatched"]:
                if u["index"] == body:
                    rows.append(("mirror", f"no partner ({1000 * u['offset']:+.0f} mm from the plane)"))
        if rows:
            out.append(kv(rows))
        mirrors = {p["a_index"] for p in (sym or {}).get("pairs", []) if p["b_index"] == body}
        found = [i for i in self.report["issues"] if i.get("body") == body or i.get("body") in mirrors]
        out += [issue_html(i) for i in found] or [f"<div style='margin-top:3px'>{badge('ok')} no issue</div>"]
        return out

    def _update_details(self) -> None:
        if self.scene and hasattr(self, "details"):
            self.details.content = html_box(self.details_html(), height=200)

    # ---- checks ----------------------------------------------------------------------------------------------------
    def run_checks(self) -> None:
        """Physical-property checks at the current pose (studio/workers/inspect.py, in the worker)."""
        try:
            self.report = self.worker.request({"op": "inspect", "mirror": self.mirror or None})["report"]
        except WorkerError as e:
            self.checks_html.content = html_box(issue_html({"severity": "error", "message": str(e), "body": None,
                                                            "element": None}), height=120)
            return
        self.report["links"] = {int(k): v for k, v in self.report["links"].items()}
        self._render_checks()
        self._update_details()

    def _mirror_text(self) -> str:
        if not self.mirror or not self.scene:
            return "<small>no robot</small>"
        plane = {"x": "y-z", "y": "x-z", "z": "x-y"}[self.mirror["normal"]]
        frame = _short(self.scene["bodies"][self.mirror["frame"]]["name"])
        return (f"<small>Mirror plane: the <b>{plane}</b> plane of <b>{frame}</b> (normal {self.mirror['normal']}), "
                f"pairs within {1000 * self.mirror['tolerance']:.0f} mm. Set the joints symmetric first.</small>")

    def summary_html(self) -> str:
        """Left panel: counts, robot masses and the issues."""
        r = self.report
        sb = self.scene["bodies"]
        counts = {k: sum(i["severity"] == k for i in r["issues"]) for k in ("error", "warning", "info")}
        out = ["<div>" + "".join(tile(SEVERITY[k][0], str(n), k + ("s" if n != 1 else "")) for k, n in counts.items())]
        for eid, rob in r["robots"].items():
            out.append(tile("#374151", f"{rob['mass']:.2f}", f"kg · {eid}"))
        out.append("</div>")
        out += [issue_html(i, _short(sb[i["body"]]["name"]) if i["body"] else i["element"]) for i in r["issues"]] or [
            f"<div>{badge('ok')} nothing found</div>"]
        return "".join(out)

    def report_html(self) -> str:
        """Right panel: the tables."""
        r = self.report
        out = []
        links = sorted((v for v in r["links"].values() if v["mass"] > 1e-3), key=lambda v: -v["mass"])
        top = links[0]["mass"] if links else 1.0
        out.append(section(f"Links with mass ({len(links)}) · inertia: model against a uniform solid of the link's "
                           f"own shape and mass"))
        rows = []
        for v in links:
            if "inertia_ratio" in v:
                model = " ".join(f"{x:.2g}" for x in v["inertia_model"])
                est = " ".join(f"{x:.2g}" for x in v["inertia_estimate"])
                ratio = ratio_chips(v["inertia_ratio"])
            else:
                model = " ".join(f"{x:.2g}" for x in v["principal"])
                est, ratio = "<span style='color:#9ca3af'>no geometry</span>", ""
            com = "" if "com_inside" not in v else ("✓" if v["com_inside"] else
                                                    "<span style='color:#c62828'>outside</span>")
            rows.append([_short(v["name"]), mass_bar(v["mass"], top), f"<small>{model}</small>",
                         f"<small>{est}</small>", ratio, com])
        out.append(html_table(rows, ["link", "mass kg", "I model kg·m²", "I estimate", "model / estimate", "CoM"],
                              "llllll"))
        bare = [p for p in r["parts"] if p.get("bare")]
        if bare:
            out.append(section("Mass on links without geometry (checked as rigid parts)"))
            out.append(html_table([[_short(p["name"]), f"{p['mass']:.3f}", ", ".join(_short(n) for n in p["bare"]),
                                    ratio_chips(p["inertia_ratio"]) if "inertia_ratio" in p else "-"]
                                   for p in bare], ["part", "kg", "mass on", "model / estimate"], "lrll"))
        sym = r.get("mirror")
        if sym:
            out.append(section(f"Mirror symmetry · {len(sym['pairs'])} pairs"))
            out.append(self._mirror_text())
            out.append(html_table([[f"{_short(p['a'])} ↔ {_short(p['b'])}", f"{p['mass_a']:.3f} / {p['mass_b']:.3f}",
                                    pct_chip(p["dmass"], 0.02), pct_chip(p["dinertia"], 0.05),
                                    mm_chip(p["dcom"], 0.005)] for p in sym["pairs"]],
                                  ["pair", "kg", "Δ mass", "Δ inertia", "Δ CoM"], "lrlll"))
            if sym["on_plane"]:
                out.append("<div style='margin-top:4px'><small style='color:#6b7280'>on the plane:</small> " +
                           "".join(pill(_short(o["name"]), "#e5e7eb", "#374151") for o in sym["on_plane"]) + "</div>")
            if sym["unmatched"]:
                out.append("<div style='margin-top:2px'><small style='color:#6b7280'>no partner:</small> " +
                           "".join(pill(f"{_short(u['name'])} {1000 * u['offset']:+.0f} mm", "#fdecc8", "#8a5300")
                                   for u in sym["unmatched"]) + "</div>")
        return f'<div style="{CSS}">' + "".join(out) + "</div>"

    def chart_figures(self) -> list[tuple[str, object, float]]:
        """(title, plotly figure, aspect) for the Charts tab."""
        import plotly.graph_objects as go

        r = self.report
        layout = dict(margin=dict(l=8, r=8, t=34, b=8), font=dict(size=11), template="plotly_white", height=None)
        figs = []
        links = sorted((v for v in r["links"].values() if v["mass"] > 1e-3), key=lambda v: v["mass"])[-30:]
        f = go.Figure(go.Bar(x=[v["mass"] for v in links], y=[_short(v["name"]) for v in links], orientation="h",
                             marker_color="#5b8fc9"))
        f.update_layout(title="Mass per link (kg), heaviest 30", **layout)
        figs.append(("mass", f, 1.1))

        xs, ys, names, colors = [], [], [], []
        for v in r["links"].values():
            if "inertia_ratio" not in v:
                continue
            for k, (model, est) in enumerate(zip(v["inertia_model"], v["inertia_estimate"])):
                xs.append(est)
                ys.append(model)
                names.append(f"{_short(v['name'])} · axis {k + 1}<br>model {model:.3g}, estimate {est:.3g}")
                ratio = model / max(est, 1e-12)
                colors.append("#2e7d32" if 0.5 <= ratio <= 2 else "#b26a00" if 0.25 <= ratio <= 4 else "#c62828")
        if xs:
            lo, hi = min(xs + ys) / 2, max(xs + ys) * 2
            f = go.Figure()
            for k, dash in ((1, "solid"), (0.25, "dot"), (4, "dot")):
                f.add_trace(go.Scatter(x=[lo, hi], y=[k * lo, k * hi], mode="lines", hoverinfo="skip",
                                       line=dict(color="#9ca3af", dash=dash, width=1), showlegend=False))
            f.add_trace(go.Scatter(x=xs, y=ys, mode="markers", text=names, hovertemplate="%{text}<extra></extra>",
                                   marker=dict(color=colors, size=7, line=dict(width=0.5, color="#fff")),
                                   showlegend=False))
            f.update_layout(title="Principal inertia: model against estimate from mass and shape (kg·m²)",
                            xaxis=dict(type="log", title="estimate (uniform solid)"),
                            yaxis=dict(type="log", title="model"), **layout)
            figs.append(("inertia", f, 1.0))

        sym = r.get("mirror")
        if sym and sym["pairs"]:
            labels = [f"{_short(p['a'])}↔{_short(p['b'])}" for p in sym["pairs"]]
            f = go.Figure([go.Bar(name="Δ mass %", x=labels, y=[100 * abs(p["dmass"]) for p in sym["pairs"]],
                                  marker_color="#5b8fc9"),
                           go.Bar(name="Δ inertia %", x=labels, y=[100 * p["dinertia"] for p in sym["pairs"]],
                                  marker_color="#e3a43b"),
                           go.Bar(name="Δ CoM mm", x=labels, y=[1000 * p["dcom"] for p in sym["pairs"]],
                                  marker_color="#9b6bc4")])
            f.add_hline(y=2, line=dict(color="#c62828", dash="dot", width=1))
            f.update_layout(title="Mirror pairs (red line: 2 % / 2 mm)", barmode="group",
                            legend=dict(orientation="h", y=-0.35), xaxis=dict(tickangle=-45), **layout)
            figs.append(("mirror", f, 1.2))
        return figs

    def _render_checks(self) -> None:
        if self.flagged is not None:
            self.flagged.remove()
            self.flagged = None
        self.mirror_md.content = self._mirror_text()
        if not self.report:
            return
        self.checks_html.content = html_box(self.summary_html(), height=260)
        self.report_view.content = self.report_html()
        for h in self.charts:
            h.remove()
        self.charts = []
        with self.tab_charts:
            for _, fig, aspect in self.chart_figures():
                self.charts.append(self.server.gui.add_plotly(fig, aspect=aspect))
        bodies = []
        for i in self.report["issues"]:
            if i["body"] and i["severity"] != "info" and i["body"] not in bodies:
                bodies.append(i["body"])
        if bodies:
            mapping = {self._label(("link", b)): ("link", b) for b in bodies[:60]}
            with self.tab_checks:
                self.flagged = self.server.gui.add_button_group("Flagged", list(mapping))
            self.flagged.on_click(lambda event: self.select(mapping[event.target.value]))

    # ---- GUI -----------------------------------------------------------------------------------------------------
    def _static_gui(self) -> None:
        gui = self.server.gui
        gui.configure_theme(control_width="large", show_share_button=False, brand_color=(46, 104, 168))
        # two panels around the 3D view: controls on the left, the report and charts on the right
        gui.main_panel.dock_left()
        gui.main_panel.set_width(390)
        self.report_panel = gui.add_panel()
        self.report_panel.dock_right()
        self.report_panel.set_width(660)
        self.tab_report = self.report_panel.add_tab("Report")
        self.tab_charts = self.report_panel.add_tab("Charts")
        with self.tab_report:
            self.report_view = gui.add_html(html_box(
                "<span style='color:#6b7280'>Run the checks (Checks tab, left) to see the report here.</span>",
                height=120))
        self.charts: list = []
        self.header = gui.add_markdown("**Robot Studio**")
        tabs = gui.add_tab_group()
        self.tab_explore = tabs.add_tab("Explore", icon=None)
        self.tab_checks = tabs.add_tab("Checks", icon=None)
        self.tab_scene = tabs.add_tab("Scene", icon=None)
        self.flagged = None
        with self.tab_scene:
            self.cb_visual = gui.add_checkbox("Visual geometry", True)
            self.cb_collision = gui.add_checkbox("Collision geometry", False)
            self.cb_frames = gui.add_checkbox("Link frames", False)
            self.cb_check = gui.add_checkbox("Collision check", True,
                                             hint="joint moves stop at the last contact-free point")
            self.cb_ring = gui.add_checkbox("Drag ring", True, hint="a ring on the selected joint: drag it to turn "
                                                                    "the joint (an arrow for sliding joints)")
            with gui.add_folder("Project", expand_by_default=True):
                reload_btn = gui.add_button("Reload project", hint="re-read the project file and rebuild the scene",
                                            disabled=self.project_path is None)
                reset_btn = gui.add_button("Reset joints", color="gray")

        @self.cb_visual.on_update
        def _(_):
            self._apply_visibility()

        @self.cb_collision.on_update
        def _(_):
            self._apply_visibility()

        @self.cb_frames.on_update
        def _(_):
            self._highlight()

        @self.cb_ring.on_update
        def _(_):
            self._make_ring()

        @reload_btn.on_click
        def _(_):
            self.reload()

        @reset_btn.on_click
        def _(_):
            if self.worker and self.scene:
                self.set_poses(self.worker.request({"op": "reset"})["poses"])
                for eid, e in self.scene["elements"].items():
                    for j in e.get("joints", []):
                        if (eid, j["name"]) in self.q:
                            self.q[(eid, j["name"])] = float(j["value"])
                            self._sync_widgets(eid, j["name"])
                self.last_limit, self.free = "", {}
                self._update_details()

    def _clear_report(self) -> None:
        for h in self.charts:
            h.remove()
        self.charts = []
        self.report_view.content = html_box(
            "<span style='color:#6b7280'>Run the checks (Checks tab, left) to see the report here.</span>", height=120)

    def _clear_gui(self) -> None:
        for h in self._results + self._editor + self._gui:
            h.remove()
        self.result_rows = []  # removed with the explorer folder
        self._clear_report()
        if self.flagged is not None:
            self.flagged.remove()
            self.flagged = None
        self._gui, self._results, self._editor = [], [], []
        self.widgets = {}
        self.isolate = False
        if self._ring is not None:
            self._ring = None
        for attr in ("explorer", "details_box", "details", "checks_html"):
            self.__dict__.pop(attr, None)

    def _show_error(self, message: str, detail: str = "") -> None:
        self._clear_gui()
        text = f"**Error:** {message}"
        if detail:
            text += "\n\n```\n" + detail[-3000:] + "\n```"
        with self.tab_explore:
            self._gui.append(self.server.gui.add_markdown(text))

    def _scene_gui(self, scene: dict) -> None:
        gui = self.server.gui
        self._clear_gui()
        src = str(self.project_path) if self.project_path else "(not saved)"
        self.header.content = (f"**{self.project.name}** · {scene['simulator']} {scene['version']}  \n"
                               f"<small>{src}</small>")
        self.cb_check.disabled = not self.can_collide
        self.cb_check.value = self.can_collide

        # Scene tab: mass and warnings
        with self.tab_scene:
            info = gui.add_folder("Mass and warnings", expand_by_default=True)
            with info:
                warn = "".join(f"<div>{badge('warning')} {('<b>' + w['element'] + '</b>: ') if w['element'] else ''}"
                               f"{w['message']}</div>" for w in scene["warnings"]) or f"{badge('ok')} no warnings"
                gui.add_html(html_box(html_table(
                    [[eid, f"{e['mass']:.3f}", f"{e['source_mass']:.3f}",
                      badge("ok") if abs(e["mass"] - e["source_mass"]) <= 1e-4 * max(1.0, e["source_mass"])
                      else badge("warning")] for eid, e in scene["elements"].items() if e["type"] == "robot"],
                    ["element", "kg in scene", "kg asset", ""], "lrrl") + section("Warnings") + warn, height=160))
            self._gui.append(info)

        # Explore tab: layered filters, then the results
        with self.tab_explore:
            explorer = gui.add_folder("Explorer")
            self._gui.append(explorer)
            with explorer:
                elements = self.element_options()
                self.element_buttons = gui.add_button_group("Element", ["All", *elements] if len(elements) > 1
                                                            else elements or ["All"])
                self.filter = gui.add_button_group("Type", TYPES)
                self.search = gui.add_text("Search", "", hint="part of a link or joint name")
                self.count = gui.add_markdown("")
            self.explorer = explorer  # the results row is appended here
            self.element_filter = "All" if len(elements) != 1 else elements[0]

        # Checks tab: the mirror plane, then the report
        with self.tab_checks:
            plane = gui.add_folder("Mirror plane", expand_by_default=False)
            with plane:
                self.mirror_md = gui.add_markdown(self._mirror_text())
                use = gui.add_button("Use selected link as frame", color="gray")
                normal = gui.add_button_group("Normal", ["x", "y", "z"])
                tol = gui.add_number("Tolerance (mm)", 25.0, min=1.0, max=200.0, step=1.0)
            run = gui.add_button("Run checks (current pose)",
                                 hint="inertia, each link's mass against its geometry, mirror symmetry")
            self.checks_html = gui.add_html(html_box(
                "<span style='color:#6b7280'>Checks what the simulator loaded: each link's inertia (positive, "
                "possible) and, against its own geometry, a uniform solid of its shape and its centre of mass; mass "
                "on links without geometry; mirror symmetry about the plane above (links paired by their mirrored "
                "centres of mass). Click <b>Run checks</b>; the full report and charts open on the right.</span>",
                height=260))
            self._gui += [plane, run, self.checks_html]
        run.on_click(lambda _e: self.run_checks())

        @use.on_click
        def _(_e):
            if self.sel_body is not None:
                self.mirror["frame"] = self.sel_body
                self.mirror_md.content = self._mirror_text()

        @normal.on_click
        def _(event):
            if self.mirror:
                self.mirror["normal"] = event.target.value
                self.mirror_md.content = self._mirror_text()

        @tol.on_update
        def _(_e):
            if self.mirror:
                self.mirror["tolerance"] = float(tol.value) / 1000
                self.mirror_md.content = self._mirror_text()

        # Details: below the tabs, visible from every tab
        details = gui.add_folder("Details")
        self._gui.append(details)
        with details:
            self.details = gui.add_html("")
        self.details_box = details  # relations, actions and joint controls are appended below the text

        @self.search.on_update
        def _(_):
            if not self._syncing:
                self._render_results()

        @self.filter.on_click
        def _(event):
            self.type_filter = event.target.value
            self._render_results()

        @self.element_buttons.on_click
        def _(event):
            self.element_filter = event.target.value
            self._render_results()

        self._render_results()
        self._update_details()
