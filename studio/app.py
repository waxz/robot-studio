"""The web UI (viser): draws the scene a worker compiled; explore bodies and joints, move joints.

The project file is the source of truth (design D7); "Reload project" re-reads it and rebuilds.
- Explorer: choose an element, a body or a joint (or click a part in the 3D view). The selection is highlighted and its
  details shown (mass, centre of mass, inertia, parent, children, joint axis and limits, world position).
- Joints move kinematically (no physics). With "Collision check" on (workers that can: MuJoCo), a move that would
  create a new contact, or deepen one, stops at the last contact-free point; "Free range" shows the interval a joint
  can move through.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import viser

from studio.config import AppConfig
from studio.project import Project, load_project, worker_payload
from studio.worker_client import WorkerClient, WorkerError

HIGHLIGHT = (255, 170, 0)
NONE = "(none)"


def _node(body_name: str) -> str:
    return "/bodies/" + body_name.replace("/", ".")


def _short(name: str) -> str:
    return name.split("/", 1)[-1]


def _children(scene: dict, element: str) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for i, b in enumerate(scene["bodies"]):
        if i and b["element"] == element:
            out.setdefault(b["parent"], []).append(i)
    return out


def _roots(scene: dict, element: str, children: dict) -> list[int]:
    bodies = scene["bodies"]
    return [i for i, b in enumerate(bodies) if i and b["element"] == element
            and bodies[b["parent"]]["element"] != element]


def body_tree(scene: dict, element: str) -> list[tuple[int, int]]:
    """[(body index, depth)] in tree order."""
    children = _children(scene, element)
    out: list[tuple[int, int]] = []

    def walk(i: int, depth: int) -> None:
        out.append((i, depth))
        for c in children.get(i, []):
            walk(c, depth + 1)

    for r in _roots(scene, element, children):
        walk(r, 0)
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
        self.widgets: dict[tuple[str, str], list] = {}  # (element, joint) -> slider/number handles (display units)
        self.sel_body: int | None = None
        self.sel_joint: tuple[str, str] | None = None
        self.free: dict[tuple[str, str], dict] = {}  # last free-range result per joint
        self.last_limit: str = ""
        self._highlight_nodes: list = []
        self._body_meshes: dict[int, dict] = {}
        self._syncing = False
        self._gui: list = []  # handles removed on rebuild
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
        self.sel_body, self.sel_joint, self.free, self.last_limit = None, None, {}, ""
        self._body_meshes.clear()
        self._highlight_nodes = []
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

        has_visual = {scene["bodies"][m["body"]]["element"] for m in scene["meshes"] if m["kind"] == "visual"}
        pos, quat = scene["poses"]["pos"], scene["poses"]["quat"]
        for i, b in enumerate(scene["bodies"]):
            self.frames[i] = sc.add_frame(_node(b["name"]), show_axes=False, axes_length=0.15, axes_radius=0.006,
                                          position=tuple(pos[i]), wxyz=tuple(quat[i]))
        for k, m in enumerate(scene["meshes"]):
            b = scene["bodies"][m["body"]]
            # collision geometry is shown only for elements that have no separate visual geometry
            visible = m["kind"] == "visual" or b["element"] not in has_visual
            h = sc.add_glb(f"{_node(b['name'])}/{m['kind']}{k}", m["glb"], visible=visible)
            if b["element"] is not None:
                h.on_click(lambda _e, _b=m["body"]: self.select_body(_b))
            self.meshes[m["kind"]].append(h)

    def set_poses(self, poses: dict) -> None:
        self.poses = poses
        with self.server.atomic():
            for i, f in self.frames.items():
                f.position = tuple(poses["pos"][i])
                f.wxyz = tuple(poses["quat"][i])

    # ---- joints ----------------------------------------------------------------------------------------------------
    def move_joint(self, element: str, joint: str, value: float) -> dict:
        """Move one joint (worker units); with the collision check, it may stop early. Returns the worker reply."""
        check = bool(self.cb_check.value) and self.can_collide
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

    def _sync_widgets(self, element: str, joint: str) -> None:
        k, _ = _unit(self.joint_info[(element, joint)]["type"])
        self._syncing = True
        try:
            for h in self.widgets.get((element, joint), []):
                h.value = round(self.q[(element, joint)] * k, 4)
        finally:
            self._syncing = False

    def _joint_widget(self, label: str, element: str, joint: str, number: bool = False):
        j = self.joint_info[(element, joint)]
        k, u = _unit(j["type"])
        lo, hi = j["range"] or ((-np.pi, np.pi) if j["type"] == "hinge" else (-1.0, 1.0))
        lo, hi = max(lo, -2 * np.pi), min(hi, 2 * np.pi)  # "unlimited" ranges like +-9.4 rad
        value = round(float(np.clip(self.q[(element, joint)], lo, hi)) * k, 3)
        if number:
            h = self.server.gui.add_number(f"{label} ({u.strip()})", value, min=lo * k, max=hi * k,
                                           step=0.1 if j["type"] == "hinge" else 0.001)
        else:
            h = self.server.gui.add_slider(f"{label}", min=round(lo * k, 3), max=round(hi * k, 3),
                                           step=0.1 if j["type"] == "hinge" else 0.001, initial_value=round(value, 3))
        self.widgets.setdefault((element, joint), []).append(h)

        @h.on_update
        def _(event, _e=element, _j=joint, _k=k):
            if self._syncing:
                return
            self.move_joint(_e, _j, float(event.target.value) / _k)
        return h

    # ---- selection -------------------------------------------------------------------------------------------------
    def select_body(self, body: int | None) -> None:
        """Select a body (from the 3D view or the explorer); its joint, if it has one, is selected with it."""
        if not self.scene:
            return
        self.sel_body = body
        self.sel_joint = None
        if body is not None:
            b = self.scene["bodies"][body]
            joints = [(b["element"], _short(j)) for j in b["joints"] if (b["element"], _short(j)) in self.q]
            self.sel_joint = joints[0] if joints else None
            self._syncing = True
            try:
                if self.dd_element.value != b["element"]:
                    self.dd_element.value = b["element"]
                    self._fill_explorer(b["element"])
                self.dd_body.value = self._body_label(body)
                self.dd_joint.value = self.sel_joint[1] if self.sel_joint else NONE
            finally:
                self._syncing = False
        self._rebuild_joint_editor()
        self._highlight()
        self._update_details()

    def select_joint(self, element: str, joint: str | None) -> None:
        if joint is None or (element, joint) not in self.joint_info:
            self.sel_joint = None
        else:
            self.sel_joint = (element, joint)
            self.sel_body = self.joint_info[(element, joint)]["body"]
            self._syncing = True
            try:
                self.dd_body.value = self._body_label(self.sel_body)
            finally:
                self._syncing = False
        self._rebuild_joint_editor()
        self._highlight()
        self._update_details()

    def _highlight(self) -> None:
        for h in self._highlight_nodes:
            h.remove()
        self._highlight_nodes = []
        for f in self.frames.values():
            f.show_axes = self.cb_frames.value
        if self.sel_body is None:
            return
        b = self.scene["bodies"][self.sel_body]
        if self.sel_body not in self._body_meshes:
            try:
                self._body_meshes[self.sel_body] = self.worker.request({"op": "body_mesh", "body": self.sel_body})
            except WorkerError:
                self._body_meshes[self.sel_body] = {"vertices": np.zeros((0, 3)), "faces": np.zeros((0, 3), int)}
        mesh = self._body_meshes[self.sel_body]
        sc = self.server.scene
        if len(mesh["faces"]):
            h = sc.add_mesh_simple(f"{_node(b['name'])}/highlight", mesh["vertices"], mesh["faces"], color=HIGHLIGHT,
                                   opacity=0.55, scale=1.01, cast_shadow=False, receive_shadow=False)
            h.on_click(lambda _e, _b=self.sel_body: self.select_body(_b))
            self._highlight_nodes.append(h)
        self.frames[self.sel_body].show_axes = True
        if self.sel_joint is not None:
            j = self.joint_info[self.sel_joint]
            axis = np.asarray(j["axis"], float)
            axis = axis / (np.linalg.norm(axis) or 1.0)
            pts = np.array([[-0.18 * axis, 0.18 * axis]], np.float32)
            self._highlight_nodes.append(sc.add_line_segments(
                f"{_node(self.scene['bodies'][j['body']]['name'])}/joint_axis", pts, (230, 40, 200), thickness=0.008))

    def _body_label(self, body: int) -> str:
        return self._labels.get(body, NONE)

    def _fill_explorer(self, element: str | None) -> None:
        self._labels: dict[int, str] = {}
        self._label_body: dict[str, int] = {}
        options = [NONE]
        if element and element in self.scene["elements"]:
            for i, depth in body_tree(self.scene, element):
                label = "· " * depth + _short(self.scene["bodies"][i]["name"])
                while label in self._label_body:
                    label += " "
                self._labels[i], self._label_body[label] = label, i
                options.append(label)
        self.dd_body.options = options
        self.dd_body.value = NONE
        joints = [j["name"] for j in self.scene["elements"].get(element, {}).get("joints", [])
                  if j["type"] in ("hinge", "slide")] if element else []
        self.dd_joint.options = [NONE] + joints
        self.dd_joint.value = NONE

    def _rebuild_joint_editor(self) -> None:
        for h in getattr(self, "_editor", []):
            h.remove()
        for key in list(self.widgets):  # drop the editor's handles from the sync lists
            self.widgets[key] = [h for h in self.widgets[key] if h not in getattr(self, "_editor", [])]
        self._editor = []
        if self.sel_joint is None:
            return
        eid, name = self.sel_joint
        with self.explorer:
            self._editor.append(self._joint_widget(f"{name}", eid, name))
            self._editor.append(self._joint_widget(f"{name}", eid, name, number=True))
            free_btn = self.server.gui.add_button("Free range", hint="sweep this joint to each limit; stop at the "
                                                  "first new contact (other joints fixed)",
                                                  disabled=not self.can_collide)
            self._editor.append(free_btn)

            @free_btn.on_click
            def _(_e, _eid=eid, _name=name):
                self.free[(_eid, _name)] = self.worker.request({"op": "free_range", "element": _eid, "joint": _name})
                self._update_details()

    def _update_details(self) -> None:
        if not self.scene or not hasattr(self, "details"):
            return
        lines = []
        if self.sel_body is not None:
            sb = self.scene["bodies"]
            b = sb[self.sel_body]
            children = [_short(sb[i]["name"]) for i, c in enumerate(sb) if i and c["parent"] == self.sel_body]
            parent = sb[b["parent"]]["name"] or "world"
            pos = self.poses["pos"][self.sel_body] if self.poses else [0, 0, 0]
            lines += [f"**Body `{_short(b['name'])}`** · {b['element']}",
                      f"- mass {b['mass']:.4f} kg (with children {b['subtree_mass']:.4f} kg)",
                      f"- centre of mass {_vec(b.get('com', [0, 0, 0]))} m, inertia {_vec(b.get('inertia', [0, 0, 0]), 5)}"
                      f" kg·m² (body frame)",
                      f"- parent `{_short(parent)}`"
                      + (f" · children {', '.join(f'`{c}`' for c in children)}" if children else ""),
                      f"- world position {_vec(pos, 3)} m"]
        if self.sel_joint is not None:
            eid, name = self.sel_joint
            j = self.joint_info[self.sel_joint]
            rng = j["range"]
            lines += ["", f"**Joint `{name}`** · {j['type']}",
                      f"- axis {_vec(j['axis'], 3)} in `{_short(self.scene['bodies'][j['body']]['name'])}`'s frame",
                      f"- limits {_fmt(rng[0], j['type'])} … {_fmt(rng[1], j['type'])}" if rng else "- no limits",
                      f"- value {_fmt(self.q[self.sel_joint], j['type'])}"]
            fr = self.free.get(self.sel_joint)
            if fr:
                def why(pairs):
                    return "limit" if not pairs else ", ".join(f"{_short(a)} ↔ {_short(b)}" for a, b in pairs)
                lines.append(f"- contact-free {_fmt(fr['lo'], j['type'])} ({why(fr['blocked_lo'])}) … "
                             f"{_fmt(fr['hi'], j['type'])} ({why(fr['blocked_hi'])})")
        if self.last_limit:
            lines += ["", f"⚠ {self.last_limit}"]
        if not self.can_collide and self.scene:
            lines += ["", f"<small>No collision check: {self.scene.get('capabilities', {}).get('note', '')}</small>"]
        self.details.content = "\n".join(lines) or "Select a body or joint, or click a part in the 3D view."

    # ---- GUI -----------------------------------------------------------------------------------------------------
    def _static_gui(self) -> None:
        gui = self.server.gui
        gui.configure_theme(control_width="medium", show_share_button=False)
        self.header = gui.add_markdown("**Robot Studio**")
        with gui.add_folder("Scene"):
            self.cb_visual = gui.add_checkbox("Visual geometry", True)
            self.cb_collision = gui.add_checkbox("Collision geometry", False)
            self.cb_frames = gui.add_checkbox("Body frames", False)
            self.cb_check = gui.add_checkbox("Collision check", True,
                                             hint="joint moves stop at the last contact-free point")
            reload_btn = gui.add_button("Reload project", hint="re-read the project file and rebuild the scene",
                                        disabled=self.project_path is None)
            reset_btn = gui.add_button("Reset joints")

        @self.cb_visual.on_update
        def _(_):
            for h in self.meshes["visual"]:
                h.visible = self.cb_visual.value

        @self.cb_collision.on_update
        def _(_):
            for h in self.meshes["collision"]:
                h.visible = self.cb_collision.value

        @self.cb_frames.on_update
        def _(_):
            self._highlight()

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
        for h in self._gui:
            h.remove()
        self._gui = []
        self.widgets = {}
        self._editor = []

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
        if not self.can_collide:
            self.cb_check.value = False
        mass = gui.add_folder("Mass")
        with mass:
            gui.add_markdown(mass_markdown(scene))
        self._gui.append(mass)
        if scene["warnings"]:
            warn = gui.add_folder(f"Warnings ({len(scene['warnings'])})", expand_by_default=False)
            with warn:
                gui.add_markdown("\n".join(f"- {'**' + w['element'] + '**: ' if w['element'] else ''}{w['message']}"
                                           for w in scene["warnings"]))
            self._gui.append(warn)

        robots = [eid for eid, e in scene["elements"].items() if e["type"] == "robot"]
        self.explorer = gui.add_folder("Explorer")
        self._gui.append(self.explorer)
        with self.explorer:
            self.dd_element = gui.add_dropdown("Element", robots or [NONE],
                                               initial_value=robots[0] if robots else NONE)
            self.dd_body = gui.add_dropdown("Body", [NONE])
            self.dd_joint = gui.add_dropdown("Joint", [NONE])
            self.details = gui.add_markdown("")
        self._fill_explorer(robots[0] if robots else None)

        @self.dd_element.on_update
        def _(_):
            if self._syncing:
                return
            self._fill_explorer(self.dd_element.value)
            self.select_body(None)
            self.select_joint(self.dd_element.value, None)

        @self.dd_body.on_update
        def _(_):
            if self._syncing:
                return
            self.select_body(self._label_body.get(self.dd_body.value))

        @self.dd_joint.on_update
        def _(_):
            if self._syncing:
                return
            value = self.dd_joint.value
            self.select_joint(self.dd_element.value, None if value == NONE else value)

        for eid in robots:
            e = scene["elements"][eid]
            folder = gui.add_folder(f"Robot: {eid}", expand_by_default=False)
            self._gui.append(folder)
            with folder:
                lk = e.get("looks") or {}
                gui.add_markdown(f"{e['nbody']} bodies · {len(e['joints'])} joints · nq {e['nq']} · nv {e['nv']} · "
                                 f"{e['nu']} actuators  \n"
                                 f"visual geoms {lk.get('visual', 0)}: {lk.get('textured', 0)} textured, "
                                 f"{lk.get('colored', 0)} coloured, {lk.get('default', 0)} default grey  \n"
                                 f"<small>{e['asset']}</small>")
                with gui.add_folder("Joints", expand_by_default=False):
                    for j in e["joints"]:
                        if (eid, j["name"]) in self.joint_info:
                            self._joint_widget(j["name"], eid, j["name"])
                with gui.add_folder("Body tree", expand_by_default=False):
                    gui.add_markdown(body_tree_markdown(scene, eid))
        self._update_details()
