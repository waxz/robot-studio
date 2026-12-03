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

import threading
import time
from pathlib import Path

import numpy as np
import viser

from studio.config import AppConfig
from studio.project import Project, load_project, worker_payload
from studio.worker_client import WorkerClient, WorkerError

HIGHLIGHT = (255, 170, 0)
TYPES = ("All", "Robots", "Links", "Joints")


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
        self.isolate = False
        self.results = None
        self._result_sel: dict[str, tuple] = {}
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
        self.sel, self.free, self.last_limit = None, {}, ""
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

    def _render_results(self) -> None:
        """The results as a row of buttons (viser's dropdown is always a text input). Empty search, type "All": the
        robots and every joint. The selection is marked ▶."""
        if not hasattr(self, "explorer"):
            return
        if self.results is not None:
            self.results.remove()
            self.results = None
        kind = {"All": None, "Robots": "robot", "Links": "link", "Joints": "joint"}[self.type_filter]
        text = self.search.value.strip().lower()
        everything = self.entries()
        if not text and kind is None:
            matches = [e for e in everything if e[0][0] in ("robot", "joint")]
        else:
            matches = [e for e in everything if (kind is None or e[0][0] == kind) and (not text or text in e[2])]
        shown = matches[: self.MAX_RESULTS]
        self._result_sel = {}
        labels = []
        for sel, _, _ in shown:
            label = ("▶ " if sel == self.sel else "") + self._label(sel)
            self._result_sel[label] = sel
            labels.append(label)
        what = "robots and joints" if not text and kind is None else self.type_filter.lower()
        more = f" (first {self.MAX_RESULTS}: type to narrow)" if len(matches) > len(shown) else ""
        self.count.content = f"<small>{len(matches)} {what}{more}</small>" if matches else "<small>no match</small>"
        if labels:
            with self.explorer:
                self.results = self.server.gui.add_button_group("Results", labels)

            @self.results.on_click
            def _(event):
                sel = self._result_sel.get(event.target.value)
                if sel is not None:
                    self.select(sel)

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

    def _update_details(self) -> None:
        if not self.scene or not hasattr(self, "details"):
            return
        lines = []
        sb = self.scene["bodies"]
        if self.sel and self.sel[0] == "robot":
            e = self.scene["elements"][self.sel[1]]
            lk = e.get("looks") or {}
            lines += [f"**Robot `{self.sel[1]}`** · {e['mass']:.3f} kg",
                      f"- {e['nbody']} links · {len(e['joints'])} joints · nq {e['nq']} · nv {e['nv']} · "
                      f"{e['nu']} actuators",
                      f"- visual geoms {lk.get('visual', 0)}: {lk.get('textured', 0)} textured, "
                      f"{lk.get('colored', 0)} coloured, {lk.get('default', 0)} default grey",
                      f"- <small>{e['asset']}</small>"]
        elif self.sel and self.sel[0] == "link":
            b = sb[self.sel[1]]
            pos = self.poses["pos"][self.sel[1]] if self.poses else [0, 0, 0]
            lines += [f"**Link `{_short(b['name'])}`** · {b['element']}",
                      f"- mass {b['mass']:.4f} kg (with children {b['subtree_mass']:.4f} kg)",
                      f"- centre of mass {_vec(b.get('com', [0, 0, 0]))} m",
                      f"- inertia {_vec(b.get('inertia', [0, 0, 0]), 5)} kg·m² (body frame)",
                      f"- world position {_vec(pos, 3)} m"]
        elif self.sel and self.sel[0] == "joint":
            eid, name = self.sel[1]
            j = self.joint_info[self.sel[1]]
            rng = j["range"]
            lines += [f"**Joint `{name}`** · {j['type']} · {eid}",
                      f"- axis {_vec(j['axis'], 3)} in the child link's frame",
                      f"- limits {_fmt(rng[0], j['type'])} … {_fmt(rng[1], j['type'])}" if rng else "- no limits",
                      f"- value {_fmt(self.q[self.sel[1]], j['type'])}"]
            fr = self.free.get(self.sel[1])
            if fr:
                def why(pairs):
                    return "limit" if not pairs else ", ".join(f"{_short(a)} ↔ {_short(b)}" for a, b in pairs)
                lines.append(f"- contact-free {_fmt(fr['lo'], j['type'])} ({why(fr['blocked_lo'])}) … "
                             f"{_fmt(fr['hi'], j['type'])} ({why(fr['blocked_hi'])})")
            if self.last_limit:
                lines += [f"- ⚠ {self.last_limit}"]
            if not self.can_collide:
                lines += [f"- <small>no collision check: {self.scene.get('capabilities', {}).get('note', '')}</small>"]
        self.details.content = "\n".join(lines) or "Select a robot, link or joint (or click a part in the 3D view)."

    # ---- GUI -----------------------------------------------------------------------------------------------------
    def _static_gui(self) -> None:
        gui = self.server.gui
        gui.configure_theme(control_width="medium", show_share_button=False)
        self.header = gui.add_markdown("**Robot Studio**")
        with gui.add_folder("Scene", expand_by_default=False):
            self.cb_visual = gui.add_checkbox("Visual geometry", True)
            self.cb_collision = gui.add_checkbox("Collision geometry", False)
            self.cb_frames = gui.add_checkbox("Link frames", False)
            self.cb_check = gui.add_checkbox("Collision check", True,
                                             hint="joint moves stop at the last contact-free point")
            self.cb_ring = gui.add_checkbox("Drag ring", True, hint="a ring on the selected joint: drag it to turn "
                                                                    "the joint (an arrow for sliding joints)")
            reload_btn = gui.add_button("Reload project", hint="re-read the project file and rebuild the scene",
                                        disabled=self.project_path is None)
            reset_btn = gui.add_button("Reset joints")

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
                self.last_limit = ""
                self._update_details()

    def _clear_gui(self) -> None:
        for h in self._results + self._editor + self._gui:
            h.remove()
        if self.results is not None:
            self.results.remove()
            self.results = None
        self._gui, self._results, self._editor = [], [], []
        self.widgets = {}
        self.isolate = False
        if self._ring is not None:
            self._ring = None
        for attr in ("explorer", "details_box", "details"):
            self.__dict__.pop(attr, None)

    def _show_error(self, message: str, detail: str = "") -> None:
        self._clear_gui()
        text = f"**Error:** {message}"
        if detail:
            text += "\n\n```\n" + detail[-3000:] + "\n```"
        self._gui.append(self.server.gui.add_markdown(text))

    def _scene_gui(self, scene: dict) -> None:
        gui = self.server.gui
        self._clear_gui()
        src = str(self.project_path) if self.project_path else "(not saved)"
        self.header.content = (f"**{self.project.name}** · {scene['simulator']} {scene['version']}  \n"
                               f"<small>{src}</small>")
        self.cb_check.disabled = not self.can_collide
        self.cb_check.value = self.can_collide
        info = gui.add_folder("Mass and warnings", expand_by_default=False)
        with info:
            gui.add_markdown(mass_markdown(scene))
            if scene["warnings"]:
                gui.add_markdown("\n".join(f"- {'**' + w['element'] + '**: ' if w['element'] else ''}{w['message']}"
                                           for w in scene["warnings"]))
        self._gui.append(info)

        explorer = gui.add_folder("Explorer")
        self._gui.append(explorer)
        with explorer:
            self.search = gui.add_text("Search", "", hint="part of a robot, link or joint name")
            self.filter = gui.add_button_group("Type", TYPES)
            self.count = gui.add_markdown("")
        self.explorer = explorer  # the results row is appended here
        details = gui.add_folder("Details")
        self._gui.append(details)
        with details:
            self.details = gui.add_markdown("")
        self.details_box = details  # joint controls are appended below the properties

        @self.search.on_update
        def _(_):
            if not self._syncing:
                self._render_results()

        @self.filter.on_click
        def _(event):
            self.type_filter = event.target.value
            self._render_results()

        self._render_results()
        self._update_details()
