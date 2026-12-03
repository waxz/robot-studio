"""The web UI (viser): draws the scene a worker compiled and shows its bodies, masses and joints.

M1: view only. The project file is the source of truth (design D7); "Reload project" re-reads it and rebuilds.
Joint sliders move the robot kinematically (no physics) to check the model.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import viser

from studio.config import AppConfig
from studio.project import Project, load_project, worker_payload
from studio.worker_client import WorkerClient, WorkerError


def _node(body_name: str) -> str:
    return "/bodies/" + body_name.replace("/", ".")


def body_tree_markdown(scene: dict, element: str) -> str:
    bodies = scene["bodies"]
    children: dict[int, list[int]] = {}
    for i, b in enumerate(bodies):
        if i and b["element"] == element:
            children.setdefault(b["parent"], []).append(i)
    lines: list[str] = []

    def walk(i: int, depth: int) -> None:
        b = bodies[i]
        short = b["name"].split("/", 1)[-1]
        joints = ", ".join(j.split("/", 1)[-1] for j in b["joints"]) or "fixed"
        lines.append(f"{'  ' * depth}- `{short}` {b['mass']:.3f} kg · {joints}")
        for c in children.get(i, []):
            walk(c, depth + 1)

    for root in children.get(0, []):
        walk(root, 0)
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
        self.frames: dict[int, viser.FrameHandle] = {}
        self.meshes: dict[str, list] = {"visual": [], "collision": []}
        self._gui: list = []  # handles removed on rebuild
        self._sliders: list[tuple] = []  # (slider, initial value)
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
                self.worker = WorkerClient.from_config(self.cfg, self.project.simulator)
            reply = self.worker.request({"op": "build",
                                         "project": worker_payload(self.project, self._project_dir())})
        except WorkerError as e:
            self._show_error(str(e), e.detail)
            return
        self.scene = reply["scene"]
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
            self.meshes[m["kind"]].append(h)

    def set_poses(self, poses: dict) -> None:
        with self.server.atomic():
            for i, f in self.frames.items():
                f.position = tuple(poses["pos"][i])
                f.wxyz = tuple(poses["quat"][i])

    # ---- GUI -----------------------------------------------------------------------------------------------------
    def _static_gui(self) -> None:
        gui = self.server.gui
        gui.configure_theme(control_width="medium", show_share_button=False)
        self.header = gui.add_markdown("**Robot Studio**")
        with gui.add_folder("Scene"):
            self.cb_visual = gui.add_checkbox("Visual geometry", True)
            self.cb_collision = gui.add_checkbox("Collision geometry", False)
            self.cb_frames = gui.add_checkbox("Body frames", False)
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
            for f in self.frames.values():
                f.show_axes = self.cb_frames.value

        @reload_btn.on_click
        def _(_):
            self.reload()

        @reset_btn.on_click
        def _(_):
            if self.worker and self.scene:
                self.set_poses(self.worker.request({"op": "reset"})["poses"])
                for s, initial in self._sliders:
                    s.value = initial

    def _clear_gui(self) -> None:
        for h in self._gui:
            h.remove()
        self._gui = []
        self._sliders = []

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
        mass = gui.add_folder("Mass")
        with mass:
            gui.add_markdown(mass_markdown(scene))
        self._gui.append(mass)
        if scene["warnings"]:
            warn = gui.add_folder(f"Warnings ({len(scene['warnings'])})")
            with warn:
                gui.add_markdown("\n".join(f"- {'**' + w['element'] + '**: ' if w['element'] else ''}{w['message']}"
                                           for w in scene["warnings"]))
            self._gui.append(warn)

        for eid, e in scene["elements"].items():
            if e["type"] != "robot":
                continue
            folder = gui.add_folder(f"Robot: {eid}", expand_by_default=False)
            self._gui.append(folder)
            with folder:
                lk = e.get("looks") or {}
                gui.add_markdown(f"{e['nbody']} bodies · {len(e['joints'])} joints · nq {e['nq']} · nv {e['nv']} · "
                                 f"{e['nu']} actuators  \n"
                                 f"visual geoms {lk.get('visual', 0)}: {lk.get('textured', 0)} textured, "
                                 f"{lk.get('colored', 0)} coloured, {lk.get('default', 0)} default grey  \n"
                                 f"<small>{e['asset']}</small>")
                with gui.add_folder("Joints (kinematics only)", expand_by_default=False):
                    for j in e["joints"]:
                        if j["type"] not in ("hinge", "slide"):
                            continue
                        lo, hi = j["range"] or ((-np.pi, np.pi) if j["type"] == "hinge" else (-1.0, 1.0))
                        lo, hi = max(lo, -2 * np.pi), min(hi, 2 * np.pi)  # "unlimited" ranges like +-9.4 rad
                        s = gui.add_slider(j["name"], min=float(lo), max=float(hi), step=0.01,
                                           initial_value=float(np.clip(j["value"], lo, hi)))
                        self._sliders.append((s, s.value))

                        @s.on_update
                        def _(event, _eid=eid, _name=j["name"]):
                            poses = self.worker.request({"op": "set_joints", "element": _eid,
                                                         "joints": {_name: float(event.target.value)}})["poses"]
                            self.set_poses(poses)
                with gui.add_folder("Body tree", expand_by_default=False):
                    gui.add_markdown(body_tree_markdown(scene, eid))
