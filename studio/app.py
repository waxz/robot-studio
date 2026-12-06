"""The studio: the 3D view (viser) and the state and actions behind the web panel (studio/web.py).

viser only draws: the scene, the selection highlight, contacts that stopped a move (red), the joint drag ring, and
clicks on parts. Everything else is in the studio's own web panel (studio/web/), which talks to this class through
a JSON API and receives events (selection from a 3D click, joint values, contacts, reports) as server-sent events.

The project file is the source of truth (design D7); "reload" re-reads it and rebuilds. Joints move kinematically
(no physics). With the collision check on (MuJoCo, or Isaac with PhysX), a move that would create a new contact, or
deepen one, stops at the last contact-free point, and the contacting links are drawn red.
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import viser

from studio.config import AppConfig
from studio.editing import apply_edit, quat_to_rpy_deg
from studio.project import BUILTIN_CONTROLLERS, Project, load_project, save_project, worker_payload

BUILTIN_USES = set(BUILTIN_CONTROLLERS)
from studio.workers.shapes import CONVEYOR_KINDS, GENERATOR_CHOICES, GENERATOR_DEFAULTS, rpy_quat
from studio.worker_client import WorkerClient, WorkerError

HIGHLIGHT = (255, 170, 0)


def _trace_loop(lines: list, k: int):
    """The closed loop of lines through line k, followed from its end, turning as far left as possible at each corner
    (so the loop is the face on the left of the line): its corners from line k's start, or None if it does not close."""
    key = lambda x, y: (round(x, 5), round(y, 5))  # noqa: E731
    ends: dict = {}
    for j, (x0, y0, x1, y1) in enumerate(lines):
        ends.setdefault(key(x0, y0), []).append((j, (x1, y1)))
        ends.setdefault(key(x1, y1), []).append((j, (x0, y0)))
    x0, y0, x1, y1 = lines[k]
    start, cur, prev, used = (x0, y0), (x1, y1), (x0, y0), {k}
    corners = [start]
    for _ in range(len(lines)):
        corners.append(cur)
        if key(*cur) == key(*start):
            return corners[:-1] if len(corners) > 3 else None
        d_in = np.array(cur) - np.array(prev)
        best = None
        for j, other in ends.get(key(*cur), []):
            if j in used:
                continue
            d_out = np.array(other) - np.array(cur)
            turn = np.degrees(np.arctan2(d_in[0] * d_out[1] - d_in[1] * d_out[0], d_in @ d_out))  # + = left
            if best is None or turn > best[0]:
                best = (turn, j, other)
        if best is None:
            return None
        used.add(best[1])
        prev, cur = cur, best[2]
    return None


def _point_in_polygon(p, poly) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > p[1]) != (y2 > p[1]) and p[0] < (x2 - x1) * (p[1] - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _snap_glyph(snap: str, x: float, y: float, r: float):
    """A snap's mark as line segments at height 0.03 (as CAD draws them): a square on an endpoint (and an equipment
    end, a block, the first corner), a triangle on a midpoint, a circle on a centre, an X on an intersection, an
    hourglass on a point of a line; None for the grid, a free point and tracking."""
    kind = {"first corner": "endpoint", "block": "endpoint"}.get(snap, snap)
    if kind.startswith("end of"):
        kind = "endpoint"
    if kind == "endpoint":
        pts = [(-r, -r), (r, -r), (r, r), (-r, r)]
    elif kind == "midpoint":
        pts = [(-r, -0.7 * r), (r, -0.7 * r), (0, r)]
    elif kind == "center":
        pts = [(r * np.cos(a), r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)]
    elif kind == "intersection":
        segs = [[(-r, -r), (r, r)], [(-r, r), (r, -r)]]
        return np.array([[[x + a, y + b, 0.03] for a, b in s_] for s_ in segs], np.float32)
    elif kind == "on a line":
        pts = [(-r, r), (r, r), (-r, -r), (r, -r)]
    else:
        return None
    return np.array([[[x + pts[i][0], y + pts[i][1], 0.03], [x + pts[(i + 1) % len(pts)][0], y + pts[(i + 1) % len(pts)][1], 0.03]]
                     for i in range(len(pts))], np.float32)


def _rect_corners(mode: str, pts, angle_deg: float = 0.0):
    """A rectangle's corners in order: `rect` from two opposite corners, its sides at `angle_deg` (0: along x and y);
    `rect3` from a corner, the end of its first side (direction and length) and a point that sets its width."""
    p = [np.asarray(x, float) for x in pts]
    if mode == "rect":
        a = np.radians(angle_deg)
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        d = p[1] - p[0]
        w, h = float(d @ u), float(d @ n)
        if abs(w) < 1e-3 or abs(h) < 1e-3:
            return None
        return [p[0], p[0] + w * u, p[0] + w * u + h * n, p[0] + h * n]
    e = p[1] - p[0]
    L = float(np.linalg.norm(e))
    if L < 1e-3:
        return None
    n = np.array([-e[1], e[0]]) / L
    h = float((p[2] - p[0]) @ n)
    if abs(h) < 1e-3:
        return None
    return [p[0], p[1], p[1] + h * n, p[0] + h * n]


def _same_but_builtin_controllers(a, b) -> bool:
    """Two projects that differ at most in their built-in controllers (the joint hold) and their external ones (their
    own processes): the scene stays."""
    da, db = a.model_dump(mode="json"), b.model_dump(mode="json")
    files = lambda d: [c for c in d.pop("controllers") if not c["use"] in BUILTIN_USES and c.get("type") != "external"]  # noqa: E731
    return files(da) == files(db) and da == db


def _poly_dist(p, poly) -> float:
    """Distance from a point to a polygon's edges."""
    a = np.asarray(poly, float)
    b = np.roll(a, -1, axis=0)
    ab = b - a
    u = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(a + ab * u[:, None] - p, axis=1)))


def _rect(p: dict, chute: bool = False) -> list:
    """A length x width element's outline in its frame (x 0..length; a chute's slide reaches back to -slide)."""
    x0 = -float(p.get("slide") or 0.0) if chute else 0.0
    L, W = float(p["length"]), float(p["width"])
    return [[x0, -W / 2], [L, -W / 2], [L, W / 2], [x0, W / 2]]


CONTACT = (220, 38, 38)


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


def mass_markdown(scene: dict) -> str:
    rows = ["| element | in scene | asset alone | |", "|---|---:|---:|---|"]
    for eid, e in scene["elements"].items():
        if e["type"] != "robot":
            continue
        ok = abs(e["mass"] - e["source_mass"]) <= 1e-4 * max(1.0, e["source_mass"])
        rows.append(f"| {eid} | {e['mass']:.3f} kg | {e['source_mass']:.3f} kg | {'ok' if ok else '**differs**'} |")
    rows.append(f"| **total** | **{scene['total_mass']:.3f} kg** | | |")
    return "\n".join(rows)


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


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def _urdf_joints(payload: dict) -> dict:
    """{element: {joint: {"type", "lower", "upper", "effort", "velocity", "soft_lower", "soft_upper", "mimic"}}} from
    each robot's (prepared) URDF: limits as written in the file, for the joint-limit check and the torque check
    (efforts, when the simulator does not report them: Isaac)."""
    import xml.etree.ElementTree as ET

    def num(el, key):
        try:
            v = el.get(key) if el is not None else None
            return float(v) if v not in (None, "") else None
        except ValueError:
            return None

    out: dict = {}
    for el in payload.get("elements", []):
        if el.get("type") != "robot" or not str(el.get("asset", "")).lower().endswith(".urdf"):
            continue
        try:
            root = ET.parse(el["asset"]).getroot()
        except (OSError, ET.ParseError):
            continue
        for j in root.iter("joint"):
            lim, safe = j.find("limit"), j.find("safety_controller")
            out.setdefault(el["id"], {})[j.get("name")] = {
                "type": j.get("type"), "lower": num(lim, "lower"), "upper": num(lim, "upper"),
                "effort": num(lim, "effort"), "velocity": num(lim, "velocity"),
                "soft_lower": num(safe, "soft_lower_limit"), "soft_upper": num(safe, "soft_upper_limit"),
                "mimic": j.find("mimic") is not None}
    return out


def _urdf_efforts(payload: dict) -> dict:
    return {e: {n: j["effort"] for n, j in js.items() if j["effort"] is not None}
            for e, js in _urdf_joints(payload).items()}


class StudioApp:
    def __init__(self, cfg: AppConfig, project: Project, project_path: Path | None = None,
                 host: str | None = None, port: int | None = None, verbose: bool = True,
                 workspaces: list[Path] | None = None):
        self.cfg = cfg
        self.project = project
        self._relations_cache = None  # (project, controller files' mtimes, relations): see relations()
        self.project_path = Path(project_path).resolve() if project_path else None
        # folders whose projects the web UI may open, create and save into (none: any path, as before)
        self.workspaces = [Path(w).expanduser().resolve() for w in workspaces or []]
        self.server = viser.ViserServer(host=host or cfg.server.host, port=port or cfg.server.port,
                                        label="Robot Studio 3D", verbose=verbose)
        self.server.scene.set_up_direction("+z")
        self.server.gui.configure_theme(show_share_button=False, brand_color=(46, 104, 168))
        self.server.gui.main_panel.minimize()  # the controls live in the studio's web panel
        self.worker: WorkerClient | None = None
        self.scene: dict | None = None
        self.error: dict | None = None
        self.poses: dict | None = None
        self.frames: dict[int, viser.FrameHandle] = {}
        self.meshes: dict[str, list] = {"visual": [], "collision": []}
        self._mesh_body: dict[int, tuple[str, int]] = {}
        self._has_visual: set = set()
        self.q: dict[tuple[str, str], float] = {}
        self.joint_info: dict[tuple[str, str], dict] = {}
        self.sel: tuple | None = None  # ("robot", eid) | ("link", body) | ("joint", (eid, name))
        self.free: dict[tuple[str, str], dict] = {}
        self.last_limit: dict | None = None  # the last move stopped by a contact
        self.report: dict | None = None
        self.mirror: dict = {}
        self.efforts: dict = {}
        self.joint_specs: dict = {}
        self._assets: dict[str, str] = {}
        self._kin: dict = {}
        self._layouts: dict = {}  # layout element id -> studio.cad.dxf.Drawing, or the error reading it
        from studio.external import ExternalControllers

        self.external = ExternalControllers(on_change=self._external_changed)  # the project's standalone processes
        self._ext_emit = 0.0
        self._ext_timer: threading.Timer | None = None
        self._play_lock = threading.Lock()  # play / pause: see play()
        self._ext_lock = threading.Lock()  # _external_changed's throttle
        self.tool: dict | None = None  # a click tool in the 3D view (place and draw)
        self.ik_target: dict | None = None
        self._ik_gizmo = None
        self._ik_busy = False
        self._designs: dict = {}
        self._axis_nodes: list = []
        self.isolate = False
        self.display = {"visual": True, "collision": False, "frames": False, "check": True, "ring": True,
                        "joint_axes": False, "move": True,
                        "drag_lock": False,  # joint drag mode: clicks on parts do not change the selection
                        "ring_size": 0.25}  # m: the joint drag ring
        # editing: the project is the truth; every edit makes a new Project and rebuilds the scene
        self.undo_stack: list[Project] = []
        self.redo_stack: list[Project] = []
        self.dirty = False
        self._gizmo = None
        # physics: gravity on/off and magnitude; hold = PD on the joints towards their targets
        self.sim = {"playing": False, "time": 0.0, "gravity": True, "g": 9.81, "hold": True, "kp": 300.0,
                    "kd": 8.0, "realtime": 1.0, "actual": 0.0}
        self._sim_thread: threading.Thread | None = None
        self._contact_points = None
        self._joint_axes_nodes: list = []
        self._targets: dict = {}
        self._highlight_nodes: list = []
        self._contact_nodes: list = []
        self._body_meshes: dict[int, dict] = {}
        self._ring = None
        self._drag = None
        self._move_lock = threading.Lock()
        self._pending: tuple | None = None
        self._listeners: list[queue.Queue] = []
        self._listeners_lock = threading.Lock()

    # ---- events to the web panel -------------------------------------------------------------------------------------
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=200)
        with self._listeners_lock:
            self._listeners.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._listeners_lock:
            if q in self._listeners:
                self._listeners.remove(q)

    def emit(self, event_type: str, /, **payload) -> None:
        """An event to every open panel. Positional-only: a toast's `kind` (info, error) is part of the payload."""
        event = _jsonable({"type": event_type, **payload})
        with self._listeners_lock:
            for q in self._listeners:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    pass

    # ---- lifecycle ----------------------------------------------------------------------------------------------
    @property
    def url(self) -> str:
        return f"http://{self.server.get_host()}:{self.server.get_port()}"

    def start(self) -> None:
        self.load()

    def close(self) -> None:
        self.pause()
        self.external.close()
        if self.worker:
            self.worker.close()
            self.worker = None
        self.server.stop()

    def load(self) -> None:
        """(Re)start the worker if the simulator changed, build the project, redraw everything."""
        self.pause()
        self.error = None
        try:
            if self.worker is None or self.worker.simulator != self.project.simulator:
                if self.worker:
                    self.worker.close()
                    self.worker = None
                self.worker = WorkerClient.from_config(self.cfg, self.project.simulator)
            payload = worker_payload(self.project, self._project_dir(), self.cfg.ros.package_paths,
                                     library=self.library_dirs())
            held = self.external.untrusted_inner(self.project, self.project_path)
            if held:  # Python files of the project not allowed yet: built without them (the Project tab asks)
                from studio.project import resolve_controller

                drop = {str(resolve_controller(u, self._project_dir())) for u in held}
                payload["controller_files"] = [f for f in payload["controller_files"] if f not in drop]
                payload["controller_params"] = {k: v for k, v in payload["controller_params"].items() if k not in drop}
            reply = self.worker.request({"op": "build", "project": payload})
        except (WorkerError, OSError, ValueError, RuntimeError) as e:  # also: a ROS package or a xacro that fails
            self.scene = None
            self.server.scene.reset()
            self._contact_points = None  # gone with the scene
            self._drawn_frames, self._drawn_meshes = {}, {}
            self.error = {"message": str(e), "detail": getattr(e, "detail", "")}
            # no scene, so no external controllers: the ones running (this project's, or the last one's) stop
            self.external.close("the project did not build: its external controllers are not started")
            self.emit("external", external=self.external.state())
            self.emit("state")
            return
        self.scene = reply["scene"]
        self.poses = self.scene["poses"]
        self.flow, self._beam_state = None, {}  # the material flow's live state (MuJoCo), the beams as drawn
        self._beam_nodes: dict = {}  # sensor id -> its beams' node (hidden when another element is isolated)
        self._panel_nodes: dict = {}  # control panel id -> {button_<n>/led_<n>: its cylinder}
        self._panel_lock = threading.RLock()
        self._read_layouts(payload)
        self.sel, self.free, self.last_limit, self.report = None, {}, None, None
        self.isolate = False
        self._body_meshes.clear()
        self._highlight_nodes, self._contact_nodes, self._ring = [], [], None
        self.q, self.joint_info = {}, {}
        for eid, e in self.scene["elements"].items():
            for j in e.get("joints", []):
                if j["type"] in ("hinge", "slide"):
                    self.q[(eid, j["name"])] = float(j["value"])
                    self.joint_info[(eid, j["name"])] = j
        robots = [e for e, x in self.scene["elements"].items() if x["type"] == "robot"]
        enabled = bool(self.mirror.get("enabled"))  # optional: stays as the user set it
        self.mirror = {"frame": self.scene["elements"][robots[0]]["root_body"], "normal": "y",
                       "tolerance": 0.025, "enabled": enabled} if robots else {}
        self.joint_specs = _urdf_joints(payload)
        self.efforts = _urdf_efforts(payload)
        self._assets = {el["id"]: el["asset"] for el in payload["elements"] if el["type"] == "robot"}
        self._kin = {}
        self._designs = {}
        self._axis_nodes = []  # removed with the scene
        self._envelope_nodes = []
        self.ik_target = None  # {"element", "frame", "orientation", "check"} while the 3D target is shown
        self.display["check"] = self.can_collide
        self.sim.update(playing=False, time=0.0)
        self._sync_hold()
        gz = float((self.scene.get("physics") or {}).get("gravity", [0, 0, -self.sim["g"]])[2])
        if gz:
            self.sim["g"] = abs(gz)
        self._targets = {}
        self._draw(self.scene)
        if self.can_simulate:
            self._apply_gravity()
        self._draw_joint_axes()
        self._gizmo = None
        self._ik_gizmo = None  # the scene was cleared
        if self.project_path and self.workspaces:
            from studio.workspace import remember

            remember(self.project_path, self.workspaces)
        self._sync_external()
        self.emit("state")

    # ---- external controllers: the project's own processes (studio/external.py) -----------------------------------
    def _sync_external(self) -> None:
        """Start, stop or restart the external controllers so they match the project (MuJoCo, a saved project)."""
        self.external.sync(self.project, self.project_path, self.project.simulator == "mujoco")

    def external_action(self, use: str | None, action: str) -> dict:
        if action == "stop_all":  # every running one (kept as stopped)
            self.external.stop_all()
        elif action == "approve" and use in self.external.inner_pending:  # an inner file allowed: built with it
            self.external.action(use, action)
            self.load()
        else:
            self.external.action(use, action)
        return self.external.state()

    # ---- the fieldbus tab: channels chosen from the line's signals (studio/fieldbus/editor.py) ---------------------
    def _fieldbus_file(self, name: str) -> Path:
        """A file the fieldbus tab writes: a plain name or a path inside the project's folder."""
        d = self._project_dir()
        if d is None:
            raise ValueError("save the project first: the fieldbus files go beside it")
        p = (d / name).resolve()
        if d.resolve() not in p.parents or p.name in ("project.yaml", "") or p.suffix.lower() in (".py",):
            raise PermissionError(f"{name}: a fieldbus file goes in the project's folder (not a .py, not project.yaml)")
        return p

    def fieldbus(self, data: dict) -> dict:
        """op load | preview | save | generate (studio/web.py /api/fieldbus)."""
        from studio.fieldbus import codegen, editor, report

        op = data.get("op", "load")
        if op == "load":
            return {**editor.load(self.project, self._project_dir()), "generators": codegen.listing(),
                    "saved": self.project_path is not None}
        if op == "catalog":  # the line's devices and signals as the project is now (an edit, saved or not)
            return editor.catalog(self.project)
        model = editor.with_types(data["model"], self.project)  # a device added in the tab: its kind
        file = str(data.get("file") or "fieldbus.yaml")
        try:
            specs = editor.specs_of_model(model)
        except ValueError as e:
            if op in ("preview",):
                return {"error": str(e)}
            raise
        a = report.analyse(self.project, specs)
        errors = [f"{w}: {t}" for lvl, w, t in a["issues"] if lvl == "error"]
        if op == "preview":
            out = {"channels": [{"name": s.name, "port": s.port, "inputs": [s.inputs.size, s.inputs.fingerprint],
                                 "outputs": [s.outputs.size, s.outputs.fingerprint]} for s in specs],
                   "issues": a["issues"], "held": a["held"], "text": editor.text_of_model(model)}
            if data.get("report"):
                out["html"] = report.render(a, f"I/O map · {self.project.name}", file)
            return out
        if op == "save":
            if errors:
                raise ValueError("the config has errors: " + "; ".join(errors[:5]))
            path = self._fieldbus_file(file)
            path.write_text(editor.text_of_model(model))
            missing = [c["program"] for c in model.get("channels") or []
                       if c.get("program") and not (path.parent / c["program"]).exists()]
            ctrls = editor.controllers_for(self.project, model, file)
            wired = ctrls != [c.model_dump(exclude_defaults=True) for c in self.project.controllers]
            if wired:  # the project file is written only when its controllers change (a save writes all of it)
                self.edit({"action": "project", "changes": {"controllers": ctrls}})
                self.save()
            for c in ctrls:  # set up here by the user: allowed (a PLC mock's program runs without asking again)
                if c["use"] in (editor.GATEWAY, editor.PLC_MOCK) and self.project_path:
                    self.external.trust(self.project_path, c["use"], c.get("args", ""))
            restarted = []
            for key, proc in list(self.external.procs.items()):  # they read the config only when they start
                if proc.use in (editor.GATEWAY, editor.PLC_MOCK):
                    self.external.action(key, "restart")
                    restarted.append(key)
            self.emit("external", external=self.external.state())
            return {"path": str(path), "wired": wired, "restarted": restarted, "missing": missing,
                    "pending": [k for k in self.external.pending]}
        if op == "generate":
            gen = codegen.GENERATORS.get(data.get("generator", "ax"))
            if gen is None:
                raise ValueError(f"no code generator {data.get('generator')!r} ({', '.join(codegen.GENERATORS)})")
            name = data.get("channel")
            spec = next((s for s in specs if s.name == name), None) if name else (specs[0] if len(specs) == 1 else None)
            if spec is None:
                raise ValueError(f"which channel? {name or ''} ({', '.join(s.name for s in specs) or 'none'})")
            text = gen.generate(spec, file, data.get("options") or {})
            out = {"text": text, "channel": spec.name, "filename": data.get("filename") or spec.name + gen.suffix}
            if data.get("save"):
                p = self._fieldbus_file(out["filename"])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text)
                out["path"] = str(p)
            return out
        raise ValueError(f"unknown op {op!r} (load, preview, save, generate)")

    def _external_changed(self) -> None:
        """A process started, stopped or printed: the panel hears about it, at most 4 times a second."""
        import time

        now = time.monotonic()
        with self._ext_lock:  # called from the processes' reader threads at once
            emit = now - self._ext_emit >= 0.25
            if emit:
                self._ext_emit = now
            elif self._ext_timer is None:
                def later():
                    with self._ext_lock:
                        self._ext_timer = None
                    self._external_changed()

                self._ext_timer = threading.Timer(0.3, later)
                self._ext_timer.daemon = True
                self._ext_timer.start()
        if emit:
            self.emit("external", external=self.external.state())

    def reload(self) -> None:
        """Re-read the project file and rebuild. The external controllers restart (stopped before the rebuild, started
        after it): they read their own files (a fieldbus config, a PLC program) only when they start."""
        if self.project_path:
            try:
                self.project = load_project(self.project_path)
            except Exception as e:  # a broken file must not kill the studio
                self.error = {"message": f"cannot read {self.project_path}: {e}", "detail": ""}
                self.emit("state")
                return
        self.dirty = False
        self.external.close()
        self.emit("external", external=self.external.state())
        self.load()

    # ---- editing -------------------------------------------------------------------------------------------------
    def edit(self, edit: dict) -> None:
        """One edit (studio/editing.py): validated, put on the undo stack, then the scene is rebuilt."""
        new = apply_edit(self.project, edit)
        focus = edit.get("id")
        if edit.get("action") == "add":
            focus = new.elements[-1].id
        elif edit.get("action") == "update" and "id" in (edit.get("changes") or {}):
            focus = edit["changes"]["id"]
        elif edit.get("action") == "duplicate":
            old = {e.id for e in self.project.elements}
            focus = next((e.id for e in new.elements if e.id not in old), None)
        elif edit.get("action") == "remove":
            focus = None
        self._commit(new, focus)

    def _commit(self, new: Project, focus: str | None = None) -> None:
        self.undo_stack.append(self.project)
        del self.undo_stack[:-100]
        self.redo_stack.clear()
        self._switch(new, focus)

    def _switch(self, new: Project, focus: str | None) -> None:
        old = self.project
        self.project = new
        self.dirty = True
        if self.scene is not None and _same_but_builtin_controllers(old, new):  # kp, kd, hold on/off: no rebuild
            self._sync_hold()
            self._sync_external()
            self.emit("sim", sim=self.sim)
            self.emit("state")
            return
        self.load()
        if focus and self.scene and focus in self.scene["elements"] and self.scene["elements"][focus]["type"] != "ground":
            self.select(("robot", focus))

    def undo(self) -> None:
        if self.undo_stack:
            self.redo_stack.append(self.project)
            self._switch(self.undo_stack.pop(), self.sel[1] if self.sel and self.sel[0] == "robot" else None)

    def redo(self) -> None:
        if self.redo_stack:
            self.undo_stack.append(self.project)
            self._switch(self.redo_stack.pop(), self.sel[1] if self.sel and self.sel[0] == "robot" else None)

    def save(self, path: str | None = None) -> Path:
        """Write the project file; to another path, robot assets given relative to the old folder are rewritten
        relative to the new one."""
        target = Path(path).expanduser().resolve() if path else self.project_path
        if target is None:
            raise ValueError("no file yet: give a path to save to")
        self._check_inside(target)
        if target.is_dir() or target.suffix.lower() not in (".yaml", ".yml"):
            target = target / "project.yaml"
        if target.exists() and target != self.project_path:  # never overwrite a file that is not a project
            try:
                load_project(target)
            except Exception:
                raise ValueError(f"{target} exists and is not a studio project: not overwritten")
        project = self.project
        old_dir, new_dir = self._project_dir() or Path.cwd(), target.parent
        if new_dir != old_dir:
            import os

            els = []
            for e in project.elements:
                if e.type == "robot" and not Path(e.asset).expanduser().is_absolute():
                    absolute = (old_dir / Path(e.asset).expanduser()).resolve()
                    e = e.model_copy(update={"asset": os.path.relpath(absolute, new_dir)})
                els.append(e)
            project = project.model_copy(update={"elements": els})
        target.parent.mkdir(parents=True, exist_ok=True)
        save_project(project, target)
        self.project, self.project_path, self.dirty = project, target, False
        self._sync_external()  # a first save lets them start (they read the file)
        self.emit("state")
        return target

    def _roots(self) -> list[Path]:
        """The folders the studio's files belong to: the workspaces; without one (studio serve on a single robot or
        project), the project's folder, else the folder the studio started in."""
        return list(self.workspaces) or [self._project_dir() or Path.cwd()]

    def _check_inside(self, path: Path) -> None:
        """Open and save stay inside the workspaces (design.md D9). Without a workspace any path is allowed: the API
        takes requests from this machine's own page only (studio/web.py), and save never overwrites a file that is
        not a project."""
        from studio.workspace import inside

        if self.workspaces and not inside(path, self.workspaces):
            raise PermissionError(f"{path} is outside the workspaces ({', '.join(map(str, self.workspaces))})")

    def library_dirs(self) -> list[Path]:
        """Robot libraries (lib://NAME): each workspace's robots/, the one next to the project, [library] paths."""
        from studio.library import library_dirs

        return library_dirs(self.workspaces, self._project_dir(), self.cfg.library.paths)

    def library(self) -> dict:
        from studio.library import scan

        dirs = self.library_dirs()
        return {"libraries": [str(d) for d in dirs], "robots": scan(dirs),
                "used": sorted({e.asset for e in self.project.elements if e.type == "robot"
                                and e.asset.startswith("lib://")})}

    def projects(self) -> dict:
        """The projects of the workspaces, for the project switcher."""
        from studio.workspace import scan

        return {"workspaces": [str(w) for w in self.workspaces], "projects": scan(self.workspaces),
                "current": str(self.project_path or "")}

    def new_project(self, name: str, workspace: str | None = None, simulator: str = "builtin") -> Path:
        """A new project folder in a workspace (default: the first), opened."""
        from studio.workspace import new_project

        if not self.workspaces:
            raise ValueError("no workspace: start the studio on a workspace folder to create projects")
        ws = Path(workspace).expanduser().resolve() if workspace else self.workspaces[0]
        self._check_inside(ws)
        path = new_project(ws, name, simulator)
        self.open(str(path))
        return path

    def open(self, path: str) -> None:
        p = Path(path).expanduser().resolve()
        p = p / "project.yaml" if p.is_dir() else p
        self._check_inside(p)
        project = load_project(p)  # raises: a file that does not read leaves the current project as it is
        if p != self.project_path:  # the last project's external controllers stop now, not after this one builds
            self.external.close()
        self.project, self.project_path, self.dirty = project, p, False
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.load()

    def element_bodies(self, eid: str) -> list[int]:
        return [k for k, b in enumerate(self.scene["bodies"]) if b["element"] == eid] if self.scene else []

    def _element_pose(self, eid: str):
        el = next((e for e in self.project.elements if e.id == eid), None)
        pose = getattr(el, "pose", None)
        if pose is None:
            return None
        return np.asarray(pose.pos, float), np.asarray(rpy_quat(pose.rpy_deg), float)

    def _place_gizmo(self) -> None:
        """A move handle on the selected element (robot base, prop, generated shape); its pose goes into the project
        when released. While dragging, the element's parts follow it (drawn only; the scene rebuilds on release)."""
        if self._gizmo is not None:
            self._gizmo.remove()
            self._gizmo = None
        if (not self.display.get("move") or self.sim["playing"] or not self.scene or not self.sel
                or self.sel[0] != "robot"):
            return
        eid = self.sel[1]
        start = self._element_pose(eid)
        if start is None:
            return
        p0, q0 = start
        t0 = np.eye(4)
        t0[:3, :3], t0[:3, 3] = _quat_mat(q0), p0
        bodies = self.element_bodies(eid)
        b0 = {}
        for i in bodies:
            t = np.eye(4)
            t[:3, :3], t[:3, 3] = _quat_mat(self.poses["quat"][i]), self.poses["pos"][i]
            b0[i] = t
        g = self.server.scene.add_transform_controls("/gizmo", scale=0.5, position=tuple(p0), wxyz=tuple(q0),
                                                     depth_test=False, line_width=3.0)

        @g.on_update
        def _(ev):  # threadpool callbacks may come out of order: nothing after the release, nothing for an old handle
            if self._gizmo is not g:
                return
            if getattr(ev, "phase", None) == "end":  # released: the pose goes into the project
                self._gizmo = None
                pos = [round(float(v), 4) for v in g.position]
                self.edit({"action": "update", "id": eid,
                           "changes": {"pose": {"pos": pos, "rpy_deg": quat_to_rpy_deg(g.wxyz)}}})
                return
            t = np.eye(4)
            t[:3, :3], t[:3, 3] = _quat_mat(g.wxyz), np.asarray(g.position, float)
            delta = t @ np.linalg.inv(t0)
            with self.server.atomic():
                for i, tb in b0.items():
                    w = delta @ tb
                    self.frames[i].position = tuple(w[:3, 3])
                    self.frames[i].wxyz = tuple(_mat_quat(w[:3, :3]))

        self._gizmo = g

    def guard_viser(self, secret: str) -> bool:
        """Only the studio's own page (through studio/web.py's proxy, which adds X-Studio-Proxy) may open the 3D view's
        websocket: viser's internal port has no sign-in of its own, and another account on this machine could connect
        to it. A websocket without the header is closed before it gets anything. False: this viser has no such hook."""
        import hmac

        infra = getattr(self.server, "_websock_server", None)
        conns, cbs = getattr(infra, "_live_connections", None), getattr(infra, "_client_connect_cb", None)
        if not isinstance(conns, dict) or not isinstance(cbs, list):
            print("[studio] this viser cannot check who opens the 3D view: its internal port is open to this machine",
                  flush=True)
            return False

        async def check(client) -> None:
            c = conns.get(getattr(client, "client_id", None))
            if c is None:
                return
            got = (c.request.headers.get("X-Studio-Proxy") if getattr(c, "request", None) is not None else None) or ""
            if not hmac.compare_digest(got.encode(), secret.encode()):
                await c.close(1008, "the 3D view opens through the studio's page")

        cbs.insert(0, check)  # before viser's own: nothing is sent to it
        return True

    def _project_dir(self) -> Path | None:
        return self.project_path.parent if self.project_path else None

    @property
    def can_collide(self) -> bool:
        return bool(self.scene and self.scene.get("capabilities", {}).get("collision"))

    @property
    def can_simulate(self) -> bool:
        return bool(self.scene and self.scene.get("capabilities", {}).get("physics"))

    # ---- layouts (2D CAD drawings on the floor) -----------------------------------------------------------------------
    def _read_layouts(self, payload: dict) -> None:
        """The drawing of each layout element (studio.cad.dxf, cached per file version), or why it could not be read."""
        from studio.cad import dxf

        self._layouts = {}
        for el in payload["elements"]:
            if el["type"] != "layout":
                continue
            try:
                d = (dxf.read(el["file"], el["units"], el["skip"], el["origin"]) if el.get("file")
                     else dxf.from_lines(el.get("lines") or [], el.get("arcs") or []))
                if el.get("file") and el.get("crop"):
                    d = dxf.crop(d, el["crop"], el["origin"] == "lower_left")
                self._layouts[el["id"]] = d
            except Exception as e:
                self._layouts[el["id"]] = e

    def _layout_world(self, eid: str) -> np.ndarray:
        """4x4: the layout's frame (the drawing, in metres after its origin shift) in the world."""
        el = next(e for e in self.project.elements if e.id == eid)
        T = np.eye(4)
        T[:3, :3] = _quat_mat(rpy_quat(el.pose.rpy_deg))
        T[:3, 3] = el.pose.pos
        return T

    def _draw_layouts(self) -> None:
        sc = self.server.scene
        self._layout_nodes = {}
        for el in self.project.elements:
            d = self._layouts.get(el.id) if el.type == "layout" else None
            if d is None or isinstance(d, Exception):
                continue
            segs, layer_of = d.visible(el.hidden_layers)
            if not len(segs):
                continue
            pts = np.concatenate([segs, np.zeros((*segs.shape[:2], 1), np.float32)], axis=2)
            if el.color is not None:
                colors = np.tile(np.asarray([int(255 * c) for c in el.color], np.uint8), (len(segs), 2, 1))
            else:
                table = np.array([d.colors[n] for n in d.layers], np.uint8)
                colors = np.repeat(table[layer_of][:, None, :], 2, axis=1)
            T = self._layout_world(el.id)
            h = sc.add_line_segments(f"/layout/{el.id}", points=pts, colors=colors, thickness=1.5 if el.file else 2.5,
                                     thickness_units="screen",
                                     position=tuple(T[:3, 3] + [0, 0, 0.004]), wxyz=tuple(rpy_quat(el.pose.rpy_deg)))
            h.visible = self._element_shown(el.id)
            self._layout_nodes[el.id] = h
            try:
                h.on_click(lambda _e, _id=el.id: self.select(("robot", _id)))
            except Exception:  # not clickable in this viser version: select it in the panel
                pass

    def _floor_extent(self) -> tuple[float, float, float, float]:
        """x0, y0, x1, y1 the ground grid covers: 20 x 20 m, or more to hold the layouts and the equipment."""
        lo, hi = np.array([-10.0, -10.0]), np.array([10.0, 10.0])
        for el in self.project.elements:
            pose = getattr(el, "pose", None)
            if pose is not None and el.type != "layout":  # an element with some room around it
                xy = np.asarray(pose.pos[:2], float)
                lo, hi = np.minimum(lo, xy - 5), np.maximum(hi, xy + 5)
            d = self._layouts.get(el.id) if el.type == "layout" else None
            if d is None or isinstance(d, Exception) or not len(d.segments):
                continue
            c = d.segments.reshape(-1, 2)
            corners = np.array([[c[:, 0].min(), c[:, 1].min()], [c[:, 0].max(), c[:, 1].max()]])
            box = np.array([[corners[i, 0], corners[j, 1], 0, 1] for i in (0, 1) for j in (0, 1)])
            w = (self._layout_world(el.id) @ box.T).T[:, :2]
            lo, hi = np.minimum(lo, w.min(0) - 2), np.maximum(hi, w.max(0) + 2)
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])

    def layout_info(self, eid: str) -> dict:
        from studio.cad import dxf

        d = self._layouts.get(eid)
        el = next((e for e in self.project.elements if e.id == eid), None)
        if d is None or el is None:
            return {"error": "not a layout"}
        if isinstance(d, Exception):
            return {"error": str(d)}
        info = dxf.summary(d, el.hidden_layers, el.walls)
        T = self._layout_world(eid)
        for b in info["blocks"]:  # world positions, for placing
            for ins in b["inserts"]:
                ins["world"] = (T @ [*ins["pos"], 0.0, 1.0])[:3].round(4).tolist()
        return info

    def drawing_files(self) -> list[str]:
        """DXF / DWG files in the project folder (and below, 3 levels), relative to it: what a layout can name."""
        base = self._project_dir()
        if base is None:
            return []
        out = []
        for f in sorted(base.rglob("*")):
            rel = f.relative_to(base)
            if len(rel.parts) <= 4 and f.suffix.lower() in (".dxf", ".dwg") and not any(p.startswith(".") for p in rel.parts):
                out.append(rel.as_posix())
        return out[:200]

    # ---- the Layout tab: sketch like CAD, place equipment, in the 3D view ---------------------------------------------
    LINEAR = ("belt", "roller", "diverter", "wheel_sorter", "stairs", "ramp", "wall")  # start and end clicks
    CURVED = ("curved_belt", "curved_roller")                                         # centre, start, end
    SENSORS = ("ir_sensor", "laser_banner")
    SKETCH_MODES = ("select", "line", "rect", "rect3", "circle", "arc", "trim", "extend", "erase")
    CURVE_KINDS = ("curved_belt", "curved_roller", "curved_wall")  # the curve tool: centre, start, end
    PLACE_MODES = ("place", "conveyor", "curve", "along", "polygon", "shape")
    # align: x or y lined up with a point of the drawing (CAD object tracking); polar: from the last point at a
    # multiple of 15°. The panel switches them on; without settings (scripts, tests) the plain point snaps apply
    SNAPS = ("endpoint", "midpoint", "center", "intersection", "nearest", "align", "polar", "grid")
    DEFAULT_SNAPS = ("endpoint", "midpoint", "center", "intersection", "nearest", "grid")

    def start_tool(self, mode: str, kind: str | None = None, yaw: float = 0.0, reverse: bool = False,
                   snaps: list[str] | None = None, grid: float | None = None, target: dict | None = None) -> dict:
        """Sketch (line: a chain of lines, rect, circle: centre and radius, arc: centre, start, end; trim, extend,
        erase), place (one click; conveyor: start and end, the next starts at its end; curve: centre, start, end;
        along: a conveyor along the drawing line clicked; polygon: a polygon belt's corners), or point. Clicks snap
        to the enabled kinds (SNAPS); points can also be typed (tool_input)."""
        if mode == "sketch":
            mode = "line"
        if mode == "line" and kind:  # the conveyor tool's old name
            mode = "conveyor"
        if mode not in (*self.SKETCH_MODES, *self.PLACE_MODES, "point", "pick", "move", "paste"):
            raise ValueError(f"unknown tool '{mode}'")
        if mode == "paste":
            src = next((e for e in self.project.elements if e.id == (target or {}).get("element")), None)
            if src is None or getattr(src, "pose", None) is None:
                raise ValueError("paste: copy an element first (select it, Ctrl+C)")
        if mode == "move" and not any(e.id == (target or {}).get("element") and getattr(e, "pose", None) is not None
                                      for e in self.project.elements):
            raise ValueError("move: which element")
        if mode == "pick" and not (target and target.get("sketch") and target.get("kind") in ("line", "arc")):
            raise ValueError("pick: which point of which line or arc")
        if mode in self.PLACE_MODES and not kind:
            raise ValueError("pick what to place")
        if self.tool is None:
            self.server.scene.on_click()(self._tool_click)
        settings = getattr(self, "_snap_settings", {"snaps": list(self.DEFAULT_SNAPS), "grid": 0.05})
        if snaps is not None:
            settings["snaps"] = [s for s in snaps if s in self.SNAPS]
        if grid is not None:
            settings["grid"] = max(0.001, float(grid))
        self._snap_settings = settings
        self.tool = {"mode": mode, "kind": kind, "yaw": float(yaw), "reverse": bool(reverse), "points": [],
                     "last": None, "message": self._tool_hint(mode, kind, 0), "target": target, **settings}
        self.clear_hover()
        self._draw_tool()
        self.emit("tool", tool=self.tool)
        return self.tool

    def set_snaps(self, snaps: list[str] | None = None, grid: float | None = None) -> dict:
        settings = getattr(self, "_snap_settings", {"snaps": list(self.DEFAULT_SNAPS), "grid": 0.05})
        if snaps is not None:
            settings["snaps"] = [s for s in snaps if s in self.SNAPS]
        if grid is not None:
            settings["grid"] = max(0.001, float(grid))
        self._snap_settings = settings
        if self.tool:
            self.tool.update(settings)
            self.emit("tool", tool=self.tool)
        return settings

    def stop_tool(self) -> None:
        if self.tool is not None:
            self.server.scene.remove_click_callback(self._tool_click)
        self.tool = None
        self.clear_hover()
        self._draw_tool()
        self.emit("tool", tool=None)

    @staticmethod
    def _tool_hint(mode: str, kind: str | None, n: int) -> str:
        what = (kind or "").replace("_", " ")
        hints = {
            "conveyor": [f"{what}: its start", f"{what}: its end (the next one starts there)"],
            "curve": [f"{what}: the centre of the circle", f"{what}: where it starts (the radius)", f"{what}: where it ends"],
            "along": [f"{what}: click a line (a curved one: an arc) of the sketch or drawing: it runs along it, the way it was drawn"],
            "shape": [f"{what}: click an edge of a closed shape in the sketch: the belt fills the shape and carries along that edge"],
            "select": ["select: click a line or arc of the sketch to edit it"],
            "polygon": [f"{what}: its corners; the first edge is the direction it carries"],
            "line": ["line: its start", "line: the next point (Finish ends the chain)"],
            "rect": ["rectangle: a corner", "rectangle: the opposite corner (its sides at the angle set)"],
            "rect3": ["rectangle: a corner", "rectangle: the end of its first side (its direction and length)",
                      "rectangle: its width (a point beside the first side, or type it)"],
            "circle": ["circle: its centre", "circle: a point on it (or type the radius)"],
            "arc": ["arc: its centre", "arc: where it starts (the radius)", "arc: where it ends (the shorter way round)"],
            "trim": ["trim: click the piece to cut away (between the lines and arcs that cross it)"],
            "extend": ["extend: click near the end of a line: it grows to the first line or arc ahead"],
            "erase": ["erase: click a line or arc of the sketch"],
            "point": ["click a point: its coordinates and what it snapped to"],
            "pick": ["pick: click where the point goes (it snaps like the other tools)"],
            "move": ["move: click where it goes (it snaps; its height and turn stay) · Esc cancels"],
            "paste": ["paste: click where the copy goes (its origin; it snaps), then Create · R turns it 90°"],
        }.get(mode, [f"{what}: where it goes"])
        text = hints[min(n, len(hints) - 1)]
        if mode == "polygon" and n >= 3:
            text += " · click the first corner again (or Finish) to close it"
        keys = " · Enter: finish · C: close · Esc: cancel" if mode in ("line", "polygon") else " · Esc: cancel, again: exit"
        return text + " · or type a point: x,y · @dx,dy · length<angle" + keys

    def _sketches(self) -> list:
        return [e for e in self.project.elements if e.type == "layout" and not e.file]

    def _sketch(self):
        """The active sketch (the tools draw into it): the one chosen, else the first."""
        sks = self._sketches()
        return next((e for e in sks if e.id == getattr(self, "active_sketch", None)), sks[0] if sks else None)

    def sketch_action(self, data: dict) -> None:
        """The sketch manager: {activate: id} | {new: name?} | {select: {sketch, kind, index} or null}."""
        if "activate" in data:
            self.active_sketch = data["activate"]
            self.sketch_sel = None
        if "new" in data:
            ids = {e.id for e in self.project.elements}
            self.edit({"action": "add", "kind": "sketch", "lines": [], "arcs": []})
            self.active_sketch = next(e.id for e in self.project.elements if e.id not in ids)
            self.sketch_sel = None
        if "select" in data:
            self.sketch_sel = data["select"]
        self._draw_sketch_selection()
        active = self._sketch()  # the one in use: the chosen one, else the first
        self.emit("sketch", active=active.id if active else None, selection=getattr(self, "sketch_sel", None))

    def _draw_sketch_selection(self) -> None:
        """The selected sketch line or arc, thick and orange."""
        try:
            self.server.scene.remove_by_name("/tool/selected")
        except Exception:
            pass
        sel = getattr(self, "sketch_sel", None)
        sk = next((e for e in self._sketches() if sel and e.id == sel.get("sketch")), None)
        if sk is None:
            return
        from studio.cad.sketch import flatten

        items = sk.lines if sel["kind"] == "line" else sk.arcs
        if not 0 <= sel["index"] < len(items):
            return
        segs = [list(items[sel["index"]])] if sel["kind"] == "line" else flatten([items[sel["index"]]])
        pts = np.array([[[x0, y0, 0.03], [x1, y1, 0.03]] for x0, y0, x1, y1 in segs], np.float32)
        self.server.scene.add_line_segments("/tool/selected", points=pts, colors=(249, 115, 22), thickness=6.0,
                                            thickness_units="screen", position=(0.0, 0.0, 0.0))

    def walls_from_sketch(self, sketch: str, items: list | None = None, height: float = 1.0,
                          thickness: float = 0.1) -> int:
        """Walls standing on sketch lines (a wall each) and arcs (a curved wall each): the ones given as {kind, index},
        or every one of the sketch. One undo step. A sketch's old whole-drawing walls (walls: SKETCH) go with it."""
        sk = next((e for e in self._sketches() if e.id == sketch), None)
        if sk is None:
            raise ValueError(f"no sketch '{sketch}'")
        if items is None:
            items = [{"kind": "line", "index": k} for k in range(len(sk.lines))] + \
                    [{"kind": "arc", "index": k} for k in range(len(sk.arcs))]
        h, t = round(float(height), 4), round(float(thickness), 4)
        edits = []
        for it in items:
            k = int(it["index"])
            if it["kind"] == "line" and 0 <= k < len(sk.lines):
                x0, y0, x1, y1 = sk.lines[k]
                L = float(np.hypot(x1 - x0, y1 - y0))
                if L > 1e-3:
                    edits.append({"action": "add", "kind": "wall", "pos": [x0, y0, 0.0],
                                  "rpy_deg": [0.0, 0.0, round(float(np.degrees(np.arctan2(y1 - y0, x1 - x0))), 4)],
                                  "params": {"length": round(L, 4), "height": h, "thickness": t}})
            elif it["kind"] == "arc" and 0 <= k < len(sk.arcs):
                cx, cy, r, a0, a1 = sk.arcs[k]
                sweep = (a1 - a0) % 360 or 360.0
                edits.append({"action": "add", "kind": "curved_wall", "pos": [cx, cy, 0.0], "rpy_deg": [0.0, 0.0, 0.0],
                              "params": {"radius": round(float(r), 4), "start_deg": round(float(a0), 3),
                                         "end_deg": round(float(a0 + sweep), 3), "height": h, "thickness": t}})
        if not edits:
            raise ValueError("no line or arc to stand a wall on")
        if (sk.walls or {}).get("SKETCH"):
            edits.append({"action": "update", "id": sk.id, "changes": {"walls": {}}})
        self.edit_many(edits)
        return len([e for e in edits if e["action"] == "add"])

    # ---- drawings: browse the disk, import one (a DXF floor plan) ---------------------------------------------------
    def browse(self, path: str | None = None) -> dict:
        """A folder's subfolders and DXF / DWG files, for the import dialog; it starts in the project folder. Places to
        jump to: the project folder, the workspaces, home."""
        base = self._project_dir()
        start = Path(path).expanduser() if path else (base or Path.home())
        if not start.is_absolute():
            start = (base or Path.home()) / start
        start = start.resolve()
        if start.is_file():
            start = start.parent
        if not start.is_dir():
            raise ValueError(f"no folder {start}")
        dirs, files = [], []
        try:
            entries = sorted(start.iterdir(), key=lambda q: q.name.lower())
        except PermissionError as e:
            raise ValueError(f"cannot read {start}: {e}")
        for q in entries:
            if q.name.startswith("."):
                continue
            try:
                if q.is_dir():
                    dirs.append(q.name)
                elif q.suffix.lower() in (".dxf", ".dwg"):
                    files.append({"name": q.name, "size": q.stat().st_size, "mtime": q.stat().st_mtime})
            except OSError:
                continue
        places = ([{"label": "Project folder", "path": str(base)}] if base else []) + \
                 [{"label": f"Workspace {Path(w).name}", "path": str(Path(w).resolve())} for w in self.workspaces] + \
                 [{"label": "Home", "path": str(Path.home())}]
        inside = base is not None and (start == base.resolve() or base.resolve() in start.parents)
        return {"path": str(start), "parent": str(start.parent) if start.parent != start else None, "dirs": dirs[:500],
                "files": files[:500], "places": places, "in_project": inside}

    def layout_preview(self, eid: str, units: str | None = None, limit: int = 40000) -> dict:
        """The whole drawing of a layout, uncropped (for its crop and placement dialog): its line pieces in metres as
        read (at most `limit`, the longest kept), the layer colours, its extents, and the crop and pose now."""
        from studio.cad import dxf

        el = next((e for e in self.project.elements if e.id == eid and e.type == "layout" and e.file), None)
        if el is None:
            raise ValueError(f"no imported drawing '{eid}'")
        path = (self._project_dir() or Path.cwd()) / el.file
        d = dxf.read(path, units or el.units, el.skip, el.origin)
        vis, lay = d.visible(el.hidden_layers)
        segs = np.asarray(vis, float).reshape(-1, 2, 2)
        if len(segs) > limit:  # a huge plan: the longest pieces carry its shape
            keep = np.argsort(-np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1))[:limit]
            segs, lay = segs[keep], lay[keep]
        lo = segs.reshape(-1, 2).min(axis=0) if len(segs) else np.zeros(2)
        hi = segs.reshape(-1, 2).max(axis=0) if len(segs) else np.ones(2)
        return {"id": eid, "file": el.file, "units": d.units, "units_setting": units or el.units,
                "segments": np.round(segs.reshape(-1, 4), 4).tolist(), "layer": lay.tolist(),
                "colors": [list(d.colors.get(n, (90, 90, 90))) for n in d.layers], "bounds": [*lo.tolist(), *hi.tolist()],
                "crop": list(el.crop) if el.crop else None, "origin": el.origin, "pose": el.pose.model_dump(),
                "count": int(len(d.segments)), "shown": int(len(segs)), "inserts": len(d.inserts)}

    def upload_drawing(self, name: str, data: bytes) -> str:
        """A drawing sent from the browser (its bytes): saved in the project's drawings/ folder (a different file of
        the same name gets _1 ...), added as a layout."""
        base = self._project_dir()
        if base is None:
            raise ValueError("save the project first: a drawing is kept next to it")
        name = Path(name or "").name
        if Path(name).suffix.lower() not in (".dxf", ".dwg"):
            raise ValueError(f"not a DXF or DWG file: '{name}'")
        if not data:
            raise ValueError(f"'{name}' is empty")
        dest_dir = base / "drawings"
        dest_dir.mkdir(exist_ok=True)
        dest, k = dest_dir / name, 1
        while dest.exists() and dest.read_bytes() != data:
            dest, k = dest_dir / f"{Path(name).stem}_{k}{Path(name).suffix}", k + 1
        if not dest.exists():
            dest.write_bytes(data)
        rel = dest.relative_to(base).as_posix()
        self.edit({"action": "add", "kind": "layout", "asset": rel})
        return rel

    def import_drawing(self, path: str, copy: bool = True) -> str:
        """Add a DXF / DWG floor plan as a layout. A file outside the project folder is copied into its drawings/
        folder (copy), so the project keeps working when moved; else it is named by its absolute path."""
        import shutil

        base = self._project_dir()
        if base is None:
            raise ValueError("save the project first: a drawing is found relative to the project folder")
        src = Path(path).expanduser().resolve()
        if not src.is_file() or src.suffix.lower() not in (".dxf", ".dwg"):
            raise ValueError(f"not a DXF or DWG file: {src}")
        base = base.resolve()
        if base in src.parents:
            rel = src.relative_to(base).as_posix()
        elif copy:
            dest_dir = base / "drawings"
            dest_dir.mkdir(exist_ok=True)
            dest, k = dest_dir / src.name, 1
            while dest.exists() and dest.read_bytes() != src.read_bytes():
                dest, k = dest_dir / f"{src.stem}_{k}{src.suffix}", k + 1
            if not dest.exists():
                shutil.copy2(src, dest)
            rel = dest.relative_to(base).as_posix()
        else:
            rel = str(src)
        self.edit({"action": "add", "kind": "layout", "asset": rel})
        return rel

    def _sketch_update(self, lines=None, arcs=None) -> None:
        sk = self._sketch()
        clean = lambda xs: [[round(float(v), 6) for v in x] for x in xs]  # noqa: E731
        if sk is None:
            self.edit({"action": "add", "kind": "sketch", "lines": clean(lines or []), "arcs": clean(arcs or [])})
            return
        changes = {}
        if lines is not None:
            changes["lines"] = clean(lines)
        if arcs is not None:
            changes["arcs"] = clean(arcs)
        self.edit({"action": "update", "id": sk.id, "changes": changes})

    def _snap_targets(self):
        """Points to snap to, with their kind (and whether a snap setting allows it), and the line pieces (world)."""
        pts, kinds, segs = [], [], []
        for el in self.project.elements:
            d = self._layouts.get(el.id) if el.type == "layout" else None
            if d is not None and not isinstance(d, Exception) and len(d.segments):
                vis, _ = d.visible(el.hidden_layers)
                T = self._layout_world(el.id)
                w = (vis.reshape(-1, 2) @ T[:2, :2].T + T[:2, 3]).reshape(-1, 2, 2)
                segs.append(w)
                if el.file:  # a drawing: every piece's ends (a sketch's arcs are many short pieces: their own ends)
                    pts += [w[:, 0], w[:, 1], w.mean(axis=1)]
                    kinds += ["endpoint", "endpoint", "midpoint"]
                if d.inserts:
                    pts.append(np.array([i["pos"] for i in d.inserts]) @ T[:2, :2].T + T[:2, 3])
                    kinds.append("block")
            if el.type == "layout" and not el.file and "SKETCH" not in el.hidden_layers:  # a shown sketch: true ends, midpoints, centres, quadrants
                ends = [[x0, y0] for x0, y0, _, _ in el.lines] + [[x1, y1] for _, _, x1, y1 in el.lines]
                mids = [[(x0 + x1) / 2, (y0 + y1) / 2] for x0, y0, x1, y1 in el.lines]
                for cx, cy, r, a0, a1 in el.arcs:
                    full = (a1 - a0) % 360 < 1e-6
                    if not full:
                        ends += [[cx + r * np.cos(np.radians(a)), cy + r * np.sin(np.radians(a))] for a in (a0, a1)]
                    mids += [[cx + r * np.cos(np.radians(a)), cy + r * np.sin(np.radians(a))] for a in (0, 90, 180, 270)
                             if full or ((a - a0) % 360) <= ((a1 - a0) % 360)]
                for arr, kind in ((ends, "endpoint"), (mids, "midpoint"),
                                  ([[cx, cy] for cx, cy, *_ in el.arcs], "center")):
                    if arr:
                        pts.append(np.array(arr, float))
                        kinds.append(kind)
            if el.type == "generator":
                ends = self._equipment_ends(el)
                if ends:
                    pts.append(np.array(ends))
                    kinds.append(f"end of {el.id}")
                if el.kind in self.CURVED:
                    pts.append(np.array([el.pose.pos[:2]], float))
                    kinds.append("center")
        return pts, kinds, (np.concatenate(segs) if segs else np.zeros((0, 2, 2)))

    def _equipment_ends(self, el) -> list[list[float]]:
        p = el.resolved()
        x, y = el.pose.pos[0], el.pose.pos[1]
        yaw = np.radians(el.pose.rpy_deg[2])
        if el.kind == "polygon_belt":  # its corners
            from studio.workers.shapes import parse_outline

            c, s_ = np.cos(yaw), np.sin(yaw)
            return [[x + c * u - s_ * v, y + s_ * u + c * v] for u, v in parse_outline(p["outline"])]
        if el.kind in self.CURVED:
            rc = max(float(p["radius"]), float(p["width"]) / 2 + 0.05)
            return [[x + rc * np.cos(yaw + np.radians(a)), y + rc * np.sin(yaw + np.radians(a))]
                    for a in (p["start_deg"], p["end_deg"])]  # its centre is a centre snap (nothing drawn there)
        if "length" in p:
            return [[x, y], [x + float(p["length"]) * np.cos(yaw), y + float(p["length"]) * np.sin(yaw)]]
        return [[x, y]]

    @staticmethod
    def _snap_kind(kind: str) -> str:
        return {"block": "endpoint", "first corner": "endpoint"}.get(kind, "endpoint" if kind.startswith("end of") else kind)

    def _snap(self, origin, direction) -> dict | None:
        o, dvec = np.asarray(origin, float), np.asarray(direction, float)
        if dvec[2] > -1e-6:
            return None  # looking up: no floor there
        t = -o[2] / dvec[2]
        p = (o + t * dvec)[:2]
        radius = max(0.04, 0.012 * t)  # about the same size on screen at any distance
        return self._snap_point(p, radius)

    def _snap_point(self, p, radius: float) -> dict:
        """The point p snapped: endpoints, block references, equipment ends, centres, intersections (all rank 0),
        midpoints, then the nearest point on a line, then the grid; each only if enabled."""
        p = np.asarray(p, float)
        settings = getattr(self, "_snap_settings", {"snaps": list(self.DEFAULT_SNAPS), "grid": 0.05})
        on = set(settings["snaps"])
        pts, kinds, segs = self._snap_targets()
        if self.tool and self.tool["mode"] == "polygon" and self.tool["points"]:  # close on the first corner
            pts.append(np.array(self.tool["points"][:1]))
            kinds.append("first corner")
        if "intersection" in on and len(segs):  # crossings of the lines near the point
            from studio.cad.sketch import intersections

            a, b = segs[:, 0], segs[:, 1]  # the lines passing near the click (distance to the line, not its ends)
            ab = b - a
            u = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
            near = segs[np.linalg.norm(a + ab * u[:, None] - p, axis=1) < max(radius * 4, 0.2)][:200]
            sk = self._sketch()
            cross = intersections([list(s.ravel()) for s in near], [])
            if sk is not None and sk.arcs:  # true crossings with the sketch's arcs
                cross += intersections([list(s.ravel()) for s in near], [list(a) for a in sk.arcs])
            if cross:
                pts.append(np.array(cross, float))
                kinds.append("intersection")
        best = None
        for arr, kind in zip(pts, kinds):
            if not len(arr) or self._snap_kind(kind) not in on:
                continue
            dist = np.linalg.norm(arr - p, axis=1)
            k = int(np.argmin(dist))
            rank = 1 if kind == "midpoint" else 0.5 if kind == "intersection" else 0  # an end over a crossing there
            if dist[k] < radius and (best is None or (rank, dist[k]) < (best[0], best[1])):
                best = (rank, float(dist[k]), arr[k], kind)
        out = {"raw": [float(p[0]), float(p[1])], "radius": radius}
        if best is not None:
            return {**out, "point": [float(best[2][0]), float(best[2][1])], "snap": best[3]}
        if "nearest" in on and len(segs):  # nearest point on a line of the drawing or the sketch
            a, b = segs[:, 0], segs[:, 1]
            ab = b - a
            u = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
            q = a + ab * u[:, None]
            dist = np.linalg.norm(q - p, axis=1)
            k = int(np.argmin(dist))
            if dist[k] < radius:
                return {**out, "point": [float(q[k, 0]), float(q[k, 1])], "snap": "on a line", "segment": k}
        tracked = self._track(p, radius, on, pts, kinds, settings["grid"])
        if tracked is not None:
            return {**out, **tracked}
        if "grid" in on:
            g = settings["grid"]
            return {**out, "point": [float(np.round(p[0] / g) * g), float(np.round(p[1] / g) * g)], "snap": "grid"}
        return {**out, "point": [float(p[0]), float(p[1])], "snap": "free"}

    def _track(self, p, radius: float, on: set, pts: list, kinds: list, grid: float) -> dict | None:
        """CAD object tracking: x or y lined up with a point of the drawing, the sketch, the equipment or the last
        point (align), and the direction from the last point at a multiple of 15° (polar); the free coordinate (or
        the length) on the grid. "track" holds the guide lines to draw."""
        last = np.array(self.tool["points"][-1], float) if self.tool and self.tool["points"] else None
        snap_grid = (lambda v: float(np.round(v / grid) * grid)) if "grid" in on else float  # noqa: E731
        ax = ay = None
        if "align" in on:
            feats = [np.asarray(a, float).reshape(-1, 2) for a, k in zip(pts, kinds) if len(a) and k != "intersection"]
            if last is not None:
                feats.append(last[None])
            F = np.concatenate(feats) if feats else np.zeros((0, 2))
            if len(F) > 20000:  # a big drawing: the points around the cursor
                F = F[np.abs(F - p).min(axis=1) < 20 * radius]
            d = np.linalg.norm(F - p, axis=1)
            tol = 0.6 * radius
            for axis in (0, 1):
                m = (np.abs(F[:, axis] - p[axis]) < tol) & (d > 1e-9)
                if m.any():
                    k = np.flatnonzero(m)[np.argmin(d[m])]  # the nearest such point: the shortest guide line
                    if axis == 0:
                        ax = F[k]
                    else:
                        ay = F[k]
        polar = None
        if "polar" in on and last is not None:
            v = p - last
            length = float(np.hypot(*v))
            if length > radius:
                ang = float(np.degrees(np.arctan2(v[1], v[0])))
                t = round(ang / 15.0) * 15.0
                if abs(length * np.sin(np.radians(ang - t))) < 0.6 * radius:
                    polar = (t, np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]))
        q, snap, track = None, None, []
        if ax is not None and ay is not None:
            q, snap, track = np.array([ax[0], ay[1]]), "aligned x and y", [ax, ay]
        elif (ax is not None or ay is not None) and polar is not None:
            f, axis = (ax, 0) if ax is not None else (ay, 1)
            if abs(polar[1][axis]) > 0.05:  # where the polar line meets the alignment line
                s_ = (f[axis] - last[axis]) / polar[1][axis]
                if s_ > 0:
                    q, snap, track = last + s_ * polar[1], f"polar {polar[0]:.0f}° and aligned", [f, last]
        if q is None and ax is not None:
            q, snap, track = np.array([ax[0], snap_grid(p[1])]), "aligned x", [ax]
        elif q is None and ay is not None:
            q, snap, track = np.array([snap_grid(p[0]), ay[1]]), "aligned y", [ay]
        elif q is None and polar is not None:
            q = last + max(snap_grid(float((p - last) @ polar[1])), 0.0) * polar[1]
            snap, track = f"polar {polar[0]:.0f}°", [last]
        if q is None:
            return None
        return {"point": [float(q[0]), float(q[1])], "snap": snap,
                "track": [[[float(a[0]), float(a[1])], [float(q[0]), float(q[1])]] for a in track]}

    def _on_conveyor(self, xy) -> dict | None:
        """The conveyor under a point: its yaw there (the travel) and its height, for sensors and sources."""
        for el in self.project.elements:
            if el.type != "generator" or el.kind not in (*self.LINEAR[:4], *self.CURVED, "elevator", "polygon_belt"):
                continue
            p = el.resolved()
            yaw = np.radians(el.pose.rpy_deg[2])
            rel = np.array(xy) - el.pose.pos[:2]
            loc = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]) @ rel
            if el.kind == "polygon_belt":
                from studio.workers.shapes import parse_outline

                poly = np.array(parse_outline(p["outline"]))
                if _point_in_polygon(loc, poly):
                    return {"id": el.id, "yaw": el.pose.rpy_deg[2] + float(p["travel_deg"]), "height": float(p["height"]),
                            "width": float(np.ptp(poly[:, 1]))}
                continue
            if el.kind in self.CURVED:
                rc = max(float(p["radius"]), float(p["width"]) / 2 + 0.05)
                r, a = float(np.hypot(*loc)), float(np.degrees(np.arctan2(loc[1], loc[0])))
                lo, hi = sorted((p["start_deg"], p["end_deg"]))
                a = a if lo <= a <= hi else a + 360 if lo <= a + 360 <= hi else a - 360
                if abs(r - rc) <= p["width"] / 2 + 0.05 and lo - 1 <= a <= hi + 1:
                    turn = 90 if p["end_deg"] > p["start_deg"] else -90
                    return {"id": el.id, "yaw": el.pose.rpy_deg[2] + a + turn, "height": float(p["height"]), "width": float(p["width"])}
            elif -0.05 <= loc[0] <= float(p["length"]) + 0.05 and abs(loc[1]) <= float(p["width"]) / 2 + 0.05:
                return {"id": el.id, "yaw": el.pose.rpy_deg[2], "height": float(p["height"]), "width": float(p["width"])}
        return None

    def _note_client(self, event) -> None:
        """The browser that clicked in the 3D view: the one whose camera the hover uses."""
        cid = getattr(event, "client_id", None)
        if cid is not None:
            self._ptr_client = cid

    def _tool_click(self, event) -> None:
        self._note_client(event)
        try:
            self._calibrate(event)
        except Exception as e:  # never in the way of the click
            print(f"[hover] calibration skipped: {e}", flush=True)
        if self.tool is None:
            return
        hit = self._snap(event.ray_origin, event.ray_direction)
        if hit is not None:
            self._tool_point(hit)

    def pointer_down(self, u: float, v: float, size: tuple | None = None) -> None:
        """Where the panel saw the pointer go down in the 3D view: paired with viser's click (its true ray) to
        calibrate the hover."""
        import time

        self._down = (float(u), float(v), tuple(size) if size else None, time.monotonic())

    def _calibrate(self, event) -> None:
        """A click from viser carries the true ray for the pixel. Put it in the camera's frame (x/z, y/z: what a
        screen position maps to) and pair it with where the panel saw the pointer go down; the hover maps the
        panel's positions through a line fitted to the last pairs (per axis), so a canvas measured differently (a
        zoom, a scaled page), a field of view or aspect the server has wrong all drop out. Each click prints how far
        the plain model was off (the server's terminal)."""
        import time

        sp, cid = getattr(event, "screen_pos", None), getattr(event, "client_id", None)
        down = getattr(self, "_down", None)
        client = self.server.get_clients().get(cid) if cid is not None else None
        if sp is None or client is None:
            return
        cam = client.camera
        d = np.asarray(event.ray_direction, float)
        d /= np.linalg.norm(d)
        dc = _quat_mat(cam.wxyz).T @ d
        if dc[2] <= 1e-6:
            return
        ax, ay = dc[0] / dc[2], dc[1] / dc[2]
        sx, sy = float(sp[0]), float(sp[1])
        t = np.tan(float(cam.fov) / 2)
        size = down[2] if down else None
        aspect = float(size[0]) / float(size[1]) if size and float(size[1]) > 0 else float(cam.aspect)
        model = ((2 * sx - 1) * t * aspect, (2 * sy - 1) * t)  # viser's own pixel through the plain model
        fresh = down is not None and time.monotonic() - down[3] < 2.0
        if fresh and cid == getattr(self, "_ptr_client", cid):
            pairs = self.__dict__.setdefault("_calib_pairs", [])
            pairs.append((down[0], down[1], ax, ay, size))
            del pairs[:-8]
        origin_err = float(np.linalg.norm(np.asarray(event.ray_origin, float) - np.asarray(cam.position, float)))
        print(f"[hover] click: viser pixel {sx:.3f},{sy:.3f}" + (f" panel {down[0]:.3f},{down[1]:.3f}" if fresh else " (no panel pointer)")
              + f" | camera-frame {ax:.4f},{ay:.4f} model {model[0]:.4f},{model[1]:.4f}"
              + f" | fov {np.degrees(float(cam.fov)):.1f}° aspect server {float(cam.aspect):.3f} panel {aspect:.3f}"
              + f" | origin {origin_err * 1000:.0f} mm", flush=True)

    def _hover_axes(self, u: float, v: float, size, cam) -> tuple[float, float]:
        """The pointer's position in the camera frame (x/z, y/z): fitted to the clicks when there are some for this
        canvas size, else the plain model (vertical field of view, the canvas's aspect)."""
        t = np.tan(float(cam.fov) / 2)
        aspect = float(size[0]) / float(size[1]) if size and float(size[1]) > 0 else float(cam.aspect)
        out = [(2 * u - 1) * t * aspect, (2 * v - 1) * t]
        same = lambda s: s is None or size is None or all(abs(float(a) - float(b)) < 2 for a, b in zip(s[:2], size[:2]))  # noqa: E731
        pairs = [p for p in getattr(self, "_calib_pairs", []) if same(p[4])]
        for k, (q, val) in enumerate(((u, 0), (v, 1))):
            xs = np.array([p[k] for p in pairs], float)
            ys = np.array([p[2 + k] for p in pairs], float)
            slope0 = 2 * t * (aspect if k == 0 else 1.0)  # the plain model: centre at 0.5, this slope
            if len(xs) >= 2 and np.ptp(xs) > 0.15:  # a line through the clicks
                a, b = np.polyfit(xs, ys, 1)
                out[k] = a * q + b
            elif len(xs) >= 1:  # one click (or close ones): the model's slope, shifted onto them
                out[k] = slope0 * (q - 0.5) + float(np.mean(ys - slope0 * (xs - 0.5)))
        return out[0], out[1]

    def hover(self, u: float, v: float, size: tuple | None = None) -> dict | None:
        """The pointer over the 3D view (u, v: 0..1 across and down the canvas) while a tool is on: where a click would
        land, snapped, drawn with its guide lines and the piece being drawn (CAD's live snap marker). The ray comes
        from the camera of the browser that moved last (viser cameras: +z forward, +y down)."""
        if self.tool is None:
            return None
        clients = list(self.server.get_clients().values())
        if not clients:
            return None
        def mismatch(c):  # the browser this panel belongs to has a canvas of this size (CSS or device pixels)
            if not size:
                return 0.0
            w, h, dpr = (float(x) for x in size)
            iw, ih = float(c.camera.image_width or 0), float(c.camera.image_height or 0)
            return min(abs(iw - w * k) + abs(ih - h * k) for k in (1.0, dpr)) if iw and ih else 1e9

        def latest(c):
            try:
                return c.camera.update_timestamp
            except AssertionError:  # no camera yet
                return -1.0

        ready = [c for c in clients if latest(c) > 0] or clients
        # the browser that last clicked in the 3D view, when its canvas fits; else the best fitting, latest moved
        mine = next((c for c in ready if c.client_id == getattr(self, "_ptr_client", None) and mismatch(c) <= 4), None)
        cam = (mine or min(ready, key=lambda c: (round(mismatch(c)) > 4, mismatch(c), -latest(c)))).camera
        ax, ay = self._hover_axes(u, v, size, cam)  # the canvas's own aspect; calibrated by the clicks
        d = _quat_mat(cam.wxyz) @ np.array([ax, ay, 1.0])
        d /= np.linalg.norm(d)  # a unit ray, as viser's clicks (the snap radius grows with the distance)
        self._hover = self._snap(np.asarray(cam.position, float), d)
        self._draw_hover()
        return self._hover

    def clear_hover(self) -> None:
        """No hover mark (the pointer left the 3D view, or the tool changed or ended)."""
        self._hover = None
        self._draw_hover()

    def _draw_hover(self) -> None:
        """The hover marker (blue: snapped to the drawing, orange: tracking, grey: grid), the guide lines, and a preview
        of what the next click makes from the points so far."""
        sc = self.server.scene
        for name in ("/tool/hover_mark", "/tool/hover_dot", "/tool/track", "/tool/preview"):
            try:
                sc.remove_by_name(name)
            except Exception:
                pass
        hit, tool = getattr(self, "_hover", None), self.tool
        if not hit or not tool:
            return
        x, y = hit["point"]
        snap = hit["snap"]
        color = (120, 120, 130) if snap in ("grid", "free") else (234, 88, 12) if hit.get("track") else (37, 99, 235)
        # the mark in its own frame at the target, the dot a node of another name: a node re-added under the same
        # name kept the old one's place, so a square after a dot was drawn where the dot had been
        glyph = _snap_glyph(snap, 0.0, 0.0, 0.75 * float(hit.get("radius", 0.05)))
        if glyph is not None:  # CAD's marks: what it caught, around the target point, in green
            sc.add_line_segments("/tool/hover_mark", points=glyph, colors=(22, 163, 74), thickness=3.0,
                                 thickness_units="screen", position=(x, y, 0.0))
        else:
            sc.add_icosphere("/tool/hover_dot", radius=0.035, color=color, position=(x, y, 0.025))
        if hit.get("track"):
            pts = np.array([[[*a, 0.022], [*b, 0.022]] for a, b in hit["track"]], np.float32)
            sc.add_line_segments("/tool/track", points=pts, colors=(234, 88, 12), thickness=1.5, thickness_units="screen", position=(0.0, 0.0, 0.0))
        segs = self._preview_segments(np.array([x, y]))
        if segs:
            pts = np.array([[[x0, y0, 0.02], [x1, y1, 0.02]] for x0, y0, x1, y1 in segs], np.float32)
            sc.add_line_segments("/tool/preview", points=pts, colors=(37, 99, 235), thickness=2.0, thickness_units="screen", position=(0.0, 0.0, 0.0))

    def _preview_segments(self, q) -> list:
        from studio.cad.sketch import flatten

        tool = self.tool
        pts = [np.asarray(x, float) for x in tool["points"]]
        mode = tool["mode"]
        if mode == "pick":  # the line or arc as it would be
            t = tool.get("target") or {}
            sk = next((e for e in self._sketches() if e.id == t.get("sketch")), None)
            items = (sk.lines if t.get("kind") == "line" else sk.arcs) if sk else []
            k = int(t.get("index", -1))
            if not 0 <= k < len(items):
                return []
            if t["kind"] == "line":
                x0, y0, x1, y1 = items[k]
                return [[q[0], q[1], x1, y1]] if t.get("which", 0) in (0, "start") else [[x0, y0, q[0], q[1]]]
            arc = list(items[k])
            if t.get("which") == "center":
                arc[:2] = list(q)
            elif t.get("which") in ("start", "end"):
                arc[3 if t["which"] == "start" else 4] = float(np.degrees(np.arctan2(q[1] - arc[1], q[0] - arc[0])))
            return flatten([arc], 6.0)
        if not pts:
            return []
        a = pts[-1]
        if mode in ("rect", "rect3"):
            corners = _rect_corners(mode, [*pts, q], tool["yaw"]) if (mode == "rect" or len(pts) == 2) else None
            if corners is None:
                return [[a[0], a[1], q[0], q[1]]]  # the first side so far
            return [[*corners[i], *corners[(i + 1) % 4]] for i in range(4)]
        if mode == "circle":
            r = float(np.linalg.norm(q - a))
            return flatten([[a[0], a[1], r, 0.0, 0.0]], 6.0) + [[a[0], a[1], q[0], q[1]]] if r > 1e-3 else []
        if mode in ("arc", "curve") and len(pts) == 2:
            c, b = pts
            r = float(np.linalg.norm(b - c))
            a0 = float(np.degrees(np.arctan2(*(b - c)[::-1])))
            sweep = (float(np.degrees(np.arctan2(*(q - c)[::-1]))) - a0 + 180) % 360 - 180
            lo = a0 if sweep > 0 else a0 + sweep
            return flatten([[c[0], c[1], r, lo, lo + abs(sweep)]], 4.0) if abs(sweep) > 0.5 else []
        if mode == "polygon" and len(pts) >= 2:
            return [[*a, *q], [*q, *pts[0]]]
        if mode in ("line", "conveyor", "arc", "curve", "polygon"):
            return [[a[0], a[1], q[0], q[1]]]
        return []

    def tool_input(self, text: str) -> dict:
        """A typed point for the active tool, as CAD command lines take them: "x,y" (absolute), "@dx,dy" (from the last
        point), "length<angle" (from the last point, degrees counter-clockwise from +x); a bare number is a radius
        (circle, arc) or a length along the last direction."""
        tool = self.tool
        if tool is None:
            raise ValueError("no tool active: pick one first")
        text = text.strip().replace(" ", "")
        last = np.array(tool["points"][-1], float) if tool["points"] else None
        try:
            if "<" in text:
                length, angle = (float(v) for v in text.split("<"))
                if last is None:
                    raise ValueError("length<angle needs a last point")
                p = last + length * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            elif text.startswith("@"):
                dx, dy = (float(v) for v in text[1:].split(","))
                if last is None:
                    raise ValueError("@dx,dy needs a last point")
                p = last + [dx, dy]
            elif "," in text:
                x, y = (float(v) for v in text.split(","))
                p = np.array([x, y])
            else:
                value = float(text)
                if last is None:
                    raise ValueError("a bare number needs a last point")
                if tool["mode"] in ("circle", "arc", "curve") and len(tool["points"]) == 1:
                    p = last + [value, 0.0]  # a radius
                elif tool["mode"] == "rect3" and len(tool["points"]) == 2:  # the width, to the left of the first side
                    e = last - np.array(tool["points"][0], float)
                    n = np.array([-e[1], e[0]]) / max(np.linalg.norm(e), 1e-12)
                    p = last + value * n
                else:
                    prev = np.array(tool["points"][-2], float) if len(tool["points"]) > 1 else last - [1.0, 0.0]
                    d = (last - prev) / max(np.linalg.norm(last - prev), 1e-12)
                    p = last + value * d
        except ValueError as e:
            raise ValueError(f"'{text}': {e}" if "needs" in str(e) else f"'{text}': type x,y · @dx,dy · length<angle")
        self._tool_point({"point": [float(p[0]), float(p[1])], "snap": "typed", "raw": [float(p[0]), float(p[1])],
                          "radius": 0.05})
        return self.tool

    def _tool_point(self, hit: dict) -> None:
        tool = self.tool
        tool["last"] = hit
        pts = tool["points"]
        pts.append(hit["point"])
        mode, kind = tool["mode"], tool["kind"]
        if mode in ("place", "conveyor", "curve", "polygon", "paste") and tool.get("pending"):  # one thing at a time
            pts.pop()
            tool["note"] = "a preview is waiting: Create it (Enter) or drop it (Esc) first"
            self.emit("toast", kind="info", text=tool["note"])
            self._draw_tool()
            self.emit("tool", tool=tool)
            return
        capture = mode in ("place", "conveyor", "curve")  # what the clicks make is a preview until Create
        if capture:
            self._capture = []
        try:
            if mode == "point":
                tool["points"] = [hit["point"]]
            elif mode == "pick":
                tool["points"] = []
                self._pick(hit["point"])
                mode = tool["mode"]  # back to select
            elif mode == "paste":  # a preview of the copy at the click; Create makes it, the tool stays for more
                tool["points"] = []
                eid = tool["target"]["element"]
                tool["pending"] = {"adds": [], "src": [], "hit": hit, "clicks": True,
                                   "paste": {"element": eid, "xy": list(hit["point"]), "turn": float(tool.get("turn", 0.0))}}
                tool["note"] = f"preview: a copy of {eid} at {hit['point'][0]:.2f}, {hit['point'][1]:.2f} m · Enter: create · R: turn 90° · Esc: cancel"
            elif mode == "move":  # one click: the element there, then the tool ends
                eid = tool["target"]["element"]
                el = next(e for e in self.project.elements if e.id == eid)
                self.stop_tool()
                self.edit({"action": "update", "id": eid,
                           "changes": {"pose": {"pos": [round(hit["point"][0], 6), round(hit["point"][1], 6), el.pose.pos[2]]}}})
                return
            elif mode == "select":
                from studio.cad.sketch import nearest

                tool["points"] = []
                found = None
                for sk in [self._sketch(), *[e for e in self._sketches() if e is not self._sketch()]]:
                    if sk is None:
                        continue
                    n = nearest([list(x) for x in sk.lines], [list(x) for x in sk.arcs], hit["raw"],
                                max(hit.get("radius", 0.05), 0.05))
                    if n:
                        found = {"sketch": sk.id, "kind": n[0], "index": n[1]}
                        break
                tool["note"] = "nothing there" if found is None else f"{found['kind']} {found['index']} of {found['sketch']}"
                if found:
                    self.active_sketch = found["sketch"]
                self.sketch_action({"select": found})
            elif mode == "place":
                self._place(kind, hit["point"], tool["yaw"])
                tool["points"] = []
            elif mode == "conveyor" and len(pts) == 2:
                (x0, y0), (x1, y1) = pts
                length = float(np.hypot(x1 - x0, y1 - y0))
                if length > 0.05:
                    key = {"stairs": "run", "ramp": "length", "wall": "length"}.get(kind, "length")
                    params = {key: round(length if kind != "stairs" else length / 6, 4)}
                    self._add(kind, [x0, y0], np.degrees(np.arctan2(y1 - y0, x1 - x0)), params, near=pts)
                tool["points"] = [pts[1]]  # the next one starts at this end
            elif mode in ("curve", "arc") and len(pts) == 3:
                c, a, b = (np.array(x) for x in pts)
                rc = float(np.linalg.norm(a - c))
                a0 = float(np.degrees(np.arctan2(*(a - c)[::-1])))
                sweep = (float(np.degrees(np.arctan2(*(b - c)[::-1]))) - a0 + 180) % 360 - 180
                if rc > 1e-3 and abs(sweep) > 0.5:
                    if mode == "curve":
                        self._add(kind, c.tolist(), 0.0, {"radius": round(rc, 4), "start_deg": round(a0, 2),
                                                          "end_deg": round(a0 + sweep, 2)}, near=[a, b])
                    else:  # an arc is kept counter-clockwise
                        start, end = (a0, a0 + sweep) if sweep > 0 else (a0 + sweep, a0)
                        sk = self._sketch()
                        self._sketch_update(arcs=[*(sk.arcs if sk else []), [c[0], c[1], rc, start % 360, end % 360]])
                tool["points"] = []
            elif mode == "circle" and len(pts) == 2:
                c, a = (np.array(x) for x in pts)
                r = float(np.linalg.norm(a - c))
                if r > 1e-3:
                    sk = self._sketch()
                    self._sketch_update(arcs=[*(sk.arcs if sk else []), [c[0], c[1], r, 0.0, 0.0]])
                tool["points"] = []
            elif (mode == "rect" and len(pts) == 2) or (mode == "rect3" and len(pts) == 3):
                corners = _rect_corners(mode, pts, tool["yaw"])
                if corners is not None:
                    sk = self._sketch()
                    rect = [[*corners[i], *corners[(i + 1) % 4]] for i in range(4)]
                    self._sketch_update(lines=[*(sk.lines if sk else []), *rect])
                tool["points"] = []
            elif mode == "line" and len(pts) == 1:
                tool["chain"] = list(pts[0])  # a new chain: where Close returns to
            elif mode == "line" and len(pts) >= 2:
                (x0, y0), (x1, y1) = pts[-2:]
                if np.hypot(x1 - x0, y1 - y0) > 1e-4:
                    sk = self._sketch()
                    self._sketch_update(lines=[*(sk.lines if sk else []), [x0, y0, x1, y1]])
                tool["points"] = [pts[-1]]
            elif mode in ("trim", "extend", "erase"):
                from studio.cad import sketch as cad

                sk = self._sketch()
                tool["points"] = []
                if sk is None:
                    tool["note"] = "no sketch yet: draw lines first"
                else:
                    op = {"trim": cad.trim, "extend": cad.extend, "erase": cad.erase}[mode]
                    lines, arcs, note = op([list(x) for x in sk.lines], [list(x) for x in sk.arcs], hit["raw"],
                                           max(hit.get("radius", 0.05), 0.05))
                    tool["note"] = note
                    if lines != [list(x) for x in sk.lines] or arcs != [list(x) for x in sk.arcs]:
                        self._sketch_update(lines=lines, arcs=arcs)
            elif mode in ("along", "shape"):  # from the sketch: a preview first; the same click again (or Enter) adds
                tool["points"] = []
                pend = tool.get("pending")
                adds, src = self._prepare(hit)
                if pend and adds and adds == pend["adds"]:
                    self._confirm()
                elif adds:
                    tool["pending"] = {"adds": adds, "src": src, "hit": hit}
                    tool["note"] = self._pending_note(adds)
            elif mode == "polygon":
                if len(pts) >= 4 and hit.get("snap") == "first corner":
                    pts.pop()
                    self.finish_tool()
                    return
            if capture and self._capture:
                tool["pending"] = {"adds": self._capture, "src": [], "hit": hit, "clicks": True}
                tool["note"] = self._pending_note(self._capture)
        except Exception as e:  # a bad placement must not end the tool
            self.emit("toast", kind="error", text=str(e))
            tool["points"] = []
        finally:
            if capture:
                self._capture = None
        tool["message"] = self._tool_hint(mode, kind, len(tool["points"]))
        self._draw_tool()
        self.emit("tool", tool=tool)

    def _pick(self, point) -> None:
        """Move one point of a sketch line or arc to a clicked (snapped) point: a line's start or end, an arc's centre,
        start or end (its radius kept). Then the tool is Select again, with that line or arc selected."""
        t = self.tool["target"]
        sk = next((e for e in self._sketches() if e.id == t["sketch"]), None)
        if sk is None:
            raise ValueError(f"no sketch '{t['sketch']}'")
        lines, arcs = [list(x) for x in sk.lines], [list(x) for x in sk.arcs]
        k, which = int(t["index"]), t.get("which", 0)
        x, y = float(point[0]), float(point[1])
        if t["kind"] == "line":
            w = 0 if which in (0, "0", "start") else 1
            lines[k][2 * w:2 * w + 2] = [x, y]
            if np.hypot(lines[k][2] - lines[k][0], lines[k][3] - lines[k][1]) < 1e-4:
                raise ValueError("both ends of the line would be at one point")
        else:
            cx, cy = arcs[k][:2]
            if which == "center":
                arcs[k][:2] = [x, y]
            elif which in ("start", "end"):
                arcs[k][3 if which == "start" else 4] = float(np.degrees(np.arctan2(y - cy, x - cx))) % 360
            else:
                raise ValueError(f"an arc's point is center, start or end, not '{which}'")
        self.active_sketch = sk.id
        self.tool.update(mode="select", target=None, note=f"{t['kind']} {k}: moved its {which if which not in (0, 1) else ('start', 'end')[which]}")
        self._sketch_update(lines=lines, arcs=arcs)
        self.sketch_action({"select": {"sketch": sk.id, "kind": t["kind"], "index": k}})

    def cancel_tool(self) -> bool:
        """Esc: drop the piece in progress (its points so far). False when there was none (the panel then leaves the
        mode)."""
        tool = self.tool
        if not tool or not (tool["points"] or tool.get("chain") or tool.get("pending")):
            return False
        tool["points"], tool["chain"], tool["pending"] = [], None, None
        tool["message"] = self._tool_hint(tool["mode"], tool["kind"], 0)
        tool["note"] = "cancelled"
        self._draw_tool()
        self._draw_hover()
        self.emit("tool", tool=tool)
        return True

    def finish_tool(self, close: bool = False) -> None:
        """Polygon: close it (a polygon belt with these corners, carrying along the first edge, or the turn set).
        Line: end the chain (the next click starts a new one); with `close`, first a line back to where the chain
        started (an open outline becomes a closed shape: a triangle, a polygon)."""
        tool = self.tool
        if not tool:
            return
        if tool.get("pending"):  # Enter on a preview: create it
            self._confirm()
            tool["message"] = self._tool_hint(tool["mode"], tool["kind"], len(tool["points"]))
            self._draw_tool()
            self.emit("tool", tool=tool)
            return
        if close and tool["mode"] == "line" and tool.get("chain") and tool["points"]:
            (x0, y0), (x1, y1) = tool["points"][-1], tool["chain"]
            if np.hypot(x1 - x0, y1 - y0) > 1e-4:
                sk = self._sketch()
                self._sketch_update(lines=[*(sk.lines if sk else []), [x0, y0, x1, y1]])
                tool["note"] = "closed"
        tool["chain"] = None
        if tool["mode"] == "polygon":
            pts = np.array(tool["points"], float)
            if len(pts) >= 3:
                e = pts[1] - pts[0]
                yaw = float(np.degrees(np.arctan2(e[1], e[0])))
                c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
                loc = (pts - pts[0]) @ np.array([[c, -s_], [s_, c]])  # the frame at the first corner, x along edge 0
                outline = " ".join(f"{u:.4f},{v:.4f}" for u, v in loc)
                self._capture = []
                try:  # a preview: Create adds it
                    self._add(tool["kind"], pts[0], yaw, {"outline": outline, "travel_deg": float(tool["yaw"])},
                              near=pts)
                    if self._capture:
                        src = [[*pts[i], *pts[(i + 1) % len(pts)]] for i in range(len(pts))]
                        tool["pending"] = {"adds": self._capture, "src": src, "hit": None, "clicks": True}
                        tool["note"] = self._pending_note(self._capture)
                except Exception as ex:
                    self.emit("toast", kind="error", text=str(ex))
                finally:
                    self._capture = None
        tool["points"] = []
        tool["message"] = self._tool_hint(tool["mode"], tool["kind"], 0)
        self._draw_tool()
        self.emit("tool", tool=tool)

    def _along_line(self, kind: str, hit: dict) -> None:
        run = self._straight_run(hit) if hit["snap"] not in ("grid", "free") else None
        if run is None:
            self.emit("toast", kind="info", text="no drawing line there: click on a line of the layout")
            return
        (x0, y0), (x1, y1) = run[::-1] if self.tool["reverse"] else run
        self._src = [[x0, y0, x1, y1]]
        self._add(kind, [x0, y0], np.degrees(np.arctan2(y1 - y0, x1 - x0)),
                  {"length": round(float(np.hypot(x1 - x0, y1 - y0)), 4)}, near=[[x0, y0], [x1, y1]])

    def _prepare(self, hit: dict):
        """What the along / shape tool would add for this click, without adding it: [(kind, xy, yaw, params, near)]
        and the sketch lines it follows (drawn orange)."""
        tool = self.tool
        self._capture, self._src = [], []
        try:
            if tool["mode"] == "shape":
                self._from_shape(tool["kind"], hit)
            elif tool["kind"] in self.CURVE_KINDS:
                self._along_arc(tool["kind"], hit)
            else:
                self._along_line(tool["kind"], hit)
            return self._capture, self._src
        finally:
            self._capture = None

    def _confirm(self) -> None:
        """Add what the preview shows."""
        pend = self.tool.pop("pending", None) if self.tool else None
        if not pend:
            return
        if pend.get("paste"):
            q = pend["paste"]
            new_id = self.paste(q["element"], q["xy"], q["turn"])
            self.tool["note"] = f"added {new_id}: click for another copy, Esc to stop"
            return
        self._batch = []
        try:
            for a in pend["adds"]:
                self._add(**a)
            edits = self._batch
        finally:
            self._batch = None
        self.edit_many(edits)
        self.tool["note"] = f"added: {self._pending_note(pend['adds'], short=True)}"

    @staticmethod
    def _pending_note(adds, short: bool = False) -> str:
        a = adds[0]
        k, prm = a["kind"].replace("_", " "), a["params"]
        size = (f"{prm['length']:.2f} m" if "length" in prm else
                f"r {prm['radius']:.2f} m, {abs(prm['end_deg'] - prm['start_deg']):.0f}°" if "radius" in prm else
                f"{len(prm['outline'].split())} corners" if prm.get("outline") else
                f"at {a['xy'][0]:.2f}, {a['xy'][1]:.2f} m, facing {a['yaw']:.0f}°")
        text = f"{k}, {size}"
        return text if short else f"preview: {text} · Enter or click it again: create · R: the other way · Esc: cancel"

    def set_reverse(self, reverse: bool) -> None:
        """The direction of what the along / shape tools make; a preview turns round at once."""
        if not self.tool:
            return
        self.tool["reverse"] = bool(reverse)
        pend = self.tool.get("pending")
        if pend and pend.get("paste"):  # a copy: R turns it a quarter round (and the next ones too)
            pend["paste"]["turn"] = (pend["paste"]["turn"] + 90.0) % 360.0
            self.tool["turn"] = pend["paste"]["turn"]
        elif pend and pend.get("clicks"):  # made by clicks: the same thing turned round
            pend["adds"] = [self._reversed(a) for a in pend["adds"]]
            self.tool["note"] = self._pending_note(pend["adds"])
        elif pend:
            adds, src = self._prepare(pend["hit"])
            self.tool["pending"] = {"adds": adds, "src": src, "hit": pend["hit"]} if adds else None
            if adds:
                self.tool["note"] = self._pending_note(adds)
        self._draw_tool()
        self.emit("tool", tool=self.tool)

    @staticmethod
    def _reversed(a: dict) -> dict:
        """What an add makes, carrying the other way: a straight one from its far end, a curve from its end angle to its
        start, a polygon belt's travel turned half round, anything else turned half round."""
        a = {**a, "params": dict(a["params"])}
        prm, yaw = a["params"], a["yaw"]
        if "length" in prm and a["kind"] in ("belt", "roller", "diverter", "wheel_sorter", "elevator", "ramp", "wall"):
            L = float(prm["length"])
            a["xy"] = [a["xy"][0] + L * np.cos(np.radians(yaw)), a["xy"][1] + L * np.sin(np.radians(yaw))]
            a["yaw"] = (yaw + 180 + 180) % 360 - 180
        elif "start_deg" in prm and "end_deg" in prm:
            prm["start_deg"], prm["end_deg"] = prm["end_deg"], prm["start_deg"]
        elif a["kind"] == "polygon_belt":
            prm["travel_deg"] = (float(prm.get("travel_deg", 0.0)) + 180 + 180) % 360 - 180
        else:
            a["yaw"] = (yaw + 180 + 180) % 360 - 180
        return a

    def _along_arc(self, kind: str, hit: dict) -> None:
        """A curved conveyor on the sketch arc clicked: its centre, radius, start and end (counter-clockwise as drawn;
        reversed: clockwise)."""
        from studio.cad.sketch import nearest

        for sk in self._sketches():
            n = nearest([], [list(a) for a in sk.arcs], hit["raw"], max(hit.get("radius", 0.05), 0.1))
            if n:
                cx, cy, r, a0, a1 = sk.arcs[n[1]]
                sweep = (a1 - a0) % 360
                if sweep < 1e-6:
                    raise ValueError("that is a whole circle: trim it to an arc first")
                start, end = (a0, a0 + sweep) if not self.tool["reverse"] else (a0 + sweep, a0)
                from studio.cad.sketch import flatten

                self._src = flatten([[cx, cy, r, a0, a1]], 4.0)
                ends = [[cx + r * np.cos(np.radians(a)), cy + r * np.sin(np.radians(a))] for a in (start, end)]
                self._add(kind, [cx, cy], 0.0, {"radius": round(r, 4), "start_deg": round(start, 3), "end_deg": round(end, 3)},
                          near=ends)
                return
        self.emit("toast", kind="info", text="no sketch arc there: draw one with Arc (Sketch mode), or click a line for a straight conveyor")

    def _from_shape(self, kind: str, hit: dict) -> None:
        """A polygon belt filling the closed shape of sketch lines whose edge was clicked; it carries along that edge
        (its drawn direction, or reversed)."""
        from studio.cad.sketch import nearest

        for sk in self._sketches():
            lines = [list(x) for x in sk.lines]
            n = nearest(lines, [], hit["raw"], max(hit.get("radius", 0.05), 0.1))
            if not n:
                continue
            loop = _trace_loop(lines, n[1])
            if loop is None:
                raise ValueError("that line is not part of a closed shape (its ends must meet other lines all round)")
            if self.tool["reverse"]:
                loop = [loop[1], loop[0], *loop[:1:-1]]  # the same shape, the first edge the other way
            pts = np.array(loop, float)
            self._src = [[*pts[i], *pts[(i + 1) % len(pts)]] for i in range(len(pts))]
            e = pts[1] - pts[0]
            yaw = float(np.degrees(np.arctan2(e[1], e[0])))
            c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            loc = (pts - pts[0]) @ np.array([[c, -s_], [s_, c]])
            self._add(kind, pts[0], yaw, {"outline": " ".join(f"{u:.4f},{v:.4f}" for u, v in loc), "travel_deg": 0.0},
                      near=pts)
            return
        self.emit("toast", kind="info", text="no sketch line there: click an edge of a closed shape")

    def _straight_run(self, hit: dict):
        """The line clicked, extended through the lines that continue it straight: its two ends. A sketch line runs
        the way it was drawn."""
        from studio.cad.sketch import nearest

        for sk in self._sketches():
            n = nearest([list(x) for x in sk.lines], [], hit["raw"], max(hit.get("radius", 0.05), 0.1))
            if n:
                x0, y0, x1, y1 = sk.lines[n[1]]
                return [[x0, y0], [x1, y1]]
        pts, kinds, segs = self._snap_targets()
        if not len(segs):
            return None
        p = np.array(hit["point"])
        a, b = segs[:, 0], segs[:, 1]
        ab = b - a
        u = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
        k = int(np.argmin(np.linalg.norm(a + ab * u[:, None] - p, axis=1)))
        d = ab[k] / max(np.linalg.norm(ab[k]), 1e-12)
        n = np.array([-d[1], d[0]])
        on = (np.abs((a - a[k]) @ n) < 1e-3) & (np.abs((b - a[k]) @ n) < 1e-3)  # on the same straight line
        lo, hi = 0.0, float(np.linalg.norm(ab[k]))
        grown = True
        while grown:  # extend through touching collinear pieces only
            grown = False
            for s0, s1 in zip(((a[on] - a[k]) @ d), ((b[on] - a[k]) @ d)):
                s0, s1 = min(s0, s1), max(s0, s1)
                if s0 < lo - 1e-6 and s1 >= lo - 1e-3:
                    lo, grown = s0, True
                if s1 > hi + 1e-6 and s0 <= hi + 1e-3:
                    hi, grown = s1, True
        return [(a[k] + lo * d).tolist(), (a[k] + hi * d).tolist()]

    def _add(self, kind: str, xy, yaw: float, params: dict | None = None, near=None) -> None:
        """Add an element. A conveyor that starts or ends on another one (`near`: its ends or corners; else xy) takes
        that one's height, so a line stays level."""
        if getattr(self, "_capture", None) is not None:  # a preview: what it would add
            self._capture.append({"kind": kind, "xy": [float(xy[0]), float(xy[1])], "yaw": float(yaw),
                                  "params": dict(params or {}),
                                  "near": None if near is None else [[float(v) for v in q] for q in near]})
            return
        params = dict(params or {})
        if kind in CONVEYOR_KINDS and kind != "elevator" and "height" not in params:
            h = next((c["height"] for c in map(self._on_conveyor, near if near is not None else [xy]) if c), None)
            if h is not None and abs(h - GENERATOR_DEFAULTS[kind]["height"]) > 1e-6:
                params["height"] = round(float(h), 4)
        e = {"action": "add", "kind": kind, "pos": [float(xy[0]), float(xy[1]), 0.0],
             "rpy_deg": [0.0, 0.0, round(float(yaw), 3)], "params": params}
        if getattr(self, "_batch", None) is not None:  # several at once: one edit (one undo step)
            self._batch.append(e)
            return
        self.edit(e)

    def paste(self, eid: str, xy, turn: float = 0.0) -> str:
        """A copy of an element with its origin at xy (its height kept), turned `turn` degrees more; one undo step.
        Returns the copy's id."""
        new = apply_edit(self.project, {"action": "duplicate", "id": eid})
        old_ids = {e.id for e in self.project.elements}
        copy_id = next(e.id for e in new.elements if e.id not in old_ids)
        src = next(e for e in self.project.elements if e.id == eid)
        rpy = list(src.pose.rpy_deg)
        rpy[2] = round((rpy[2] + float(turn) + 180) % 360 - 180, 4)
        new = apply_edit(new, {"action": "update", "id": copy_id, "changes": {"pose": {
            "pos": [round(float(xy[0]), 6), round(float(xy[1]), 6), src.pose.pos[2]], "rpy_deg": rpy}}})
        self._commit(new, copy_id)
        return copy_id

    def _element_outline(self, eid: str) -> list:
        """An element's outline on the floor in its own frame (relative to its origin, unturned): a generator's
        footprint, a prop's size, else the box around its parts (a robot's links), a little wider."""
        from studio.workers.shapes import footprint

        el = next(e for e in self.project.elements if e.id == eid)
        yaw = np.radians(el.pose.rpy_deg[2])
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        o = np.asarray(el.pose.pos[:2], float)
        local = lambda pts: (np.asarray(pts, float) - o) @ R  # noqa: E731  world -> its frame
        if el.type == "generator":
            d = el.model_dump(mode="json")
            polys = footprint(d) or self._outline_of({"kind": el.kind, "params": el.params, "pose": d["pose"]})
            return [local(q) for q in polys]
        if el.type == "prop":
            sx, sy = (el.size[0], el.size[1]) if el.shape == "box" else (2 * el.size[0], 2 * el.size[0])
            return [np.array([[-sx / 2, -sy / 2], [sx / 2, -sy / 2], [sx / 2, sy / 2], [-sx / 2, sy / 2]])]
        bodies = self.element_bodies(eid) if self.scene else []
        if bodies and self.poses:
            xy = local(np.asarray(self.poses["pos"], float)[bodies][:, :2])
            lo, hi = xy.min(axis=0) - 0.15, xy.max(axis=0) + 0.15
            return [np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])]
        return [np.array([[-0.25, -0.25], [0.25, -0.25], [0.25, 0.25], [-0.25, 0.25]])]

    def edit_many(self, edits: list[dict]) -> None:
        """Several edits as one step on the undo stack (and one rebuild); the last added element is selected."""
        new = self.project
        for e in edits:
            new = apply_edit(new, e)
        if edits:
            added = [x.id for x in new.elements if x.id not in {y.id for y in self.project.elements}]
            self._commit(new, added[-1] if added else None)

    def _place(self, kind: str, xy, yaw: float) -> None:
        """One click: sensors and sources on a conveyor turn with it and take its height and width."""
        params = {}
        conv = self._on_conveyor(xy) if kind in (*self.SENSORS, "source") else None
        if conv is not None:
            yaw, h, w = conv["yaw"], conv["height"], conv["width"]
            if kind == "ir_sensor":
                params = {"beam_height": round(h + 0.1, 3), "span": round(w + 0.3, 3)}
            elif kind == "laser_banner":
                params = {"beam_bottom": round(h + 0.05, 3), "beam_top": round(h + 0.35, 3), "span": round(w + 0.3, 3)}
            elif kind == "source":
                params = {"height": h, "width": round(min(w, 0.6), 3)}
        self._add(kind, xy, yaw, params)

    def _draw_pending(self) -> None:
        """A preview from the sketch: the sketch lines it follows (orange), the conveyor's outline (green) and its
        travel (an arrow along its centre line)."""
        from studio.workers.shapes import footprint

        sc = self.server.scene
        for name in ("/tool/pend_src", "/tool/pend_shape", "/tool/pend_arrow", "/tool/pend_fill"):
            try:
                sc.remove_by_name(name)
            except Exception:
                pass
        pend = (self.tool or {}).get("pending")
        if not pend:
            return
        z = 0.05
        if pend["src"]:
            pts = np.array([[[x0, y0, z], [x1, y1, z]] for x0, y0, x1, y1 in pend["src"]], np.float32)
            sc.add_line_segments("/tool/pend_src", points=pts, colors=(249, 115, 22), thickness=6.0, thickness_units="screen", position=(0.0, 0.0, 0.0))
        segs, arrow, extra_fill = [], [], []
        for a in pend["adds"]:
            el = {"type": "generator", "kind": a["kind"], "params": a["params"],
                  "pose": {"pos": [*a["xy"], 0.0], "rpy_deg": [0.0, 0.0, a["yaw"]]}}
            polys = footprint(el) or self._outline_of(el)
            for q in polys:
                segs += [[*q[i], *q[(i + 1) % len(q)]] for i in range(len(q))]
            arrow += self._travel_arrow(el, polys)
        if pend.get("paste"):  # a copy: its outline at the click (origin there, turned as it will be)
            q = pend["paste"]
            src = next((e for e in self.project.elements if e.id == q["element"]), None)
            if src is not None:
                yaw = np.radians(src.pose.rpy_deg[2] + q["turn"])
                R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
                for poly in self._element_outline(q["element"]):
                    w = np.asarray(poly) @ R.T + np.asarray(q["xy"], float)
                    segs += [[*w[i], *w[(i + 1) % len(w)]] for i in range(len(w))]
                    extra_fill.append(w)
                arrow += [[q["xy"][0], q["xy"][1], q["xy"][0] + 0.4 * np.cos(yaw), q["xy"][1] + 0.4 * np.sin(yaw)]]
        fill_v, fill_f = [], []
        for w in extra_fill:
            base = len(fill_v)
            fill_v += [[x, y, z - 0.005] for x, y in w]
            fill_f += [[base, base + i, base + i + 1] for i in range(1, len(w) - 1)]
        for a in pend["adds"]:  # a translucent fill: easy to see what Create will add
            el = {"type": "generator", "kind": a["kind"], "params": a["params"],
                  "pose": {"pos": [*a["xy"], 0.0], "rpy_deg": [0.0, 0.0, a["yaw"]]}}
            for q in (footprint(el) or self._outline_of(el)):
                q = np.asarray(q, float)
                base = len(fill_v)
                fill_v += [[x, y, z - 0.005] for x, y in q]
                fill_f += [[base, base + i, base + i + 1] for i in range(1, len(q) - 1)]
        if fill_f:
            sc.add_mesh_simple("/tool/pend_fill", np.asarray(fill_v, np.float32), np.asarray(fill_f, np.int32),
                               color=(74, 222, 128), opacity=0.6, side="double", cast_shadow=False, receive_shadow=False)
        if segs:
            pts = np.array([[[x0, y0, z], [x1, y1, z]] for x0, y0, x1, y1 in segs], np.float32)
            sc.add_line_segments("/tool/pend_shape", points=pts, colors=(22, 163, 74), thickness=2.5, thickness_units="screen", position=(0.0, 0.0, 0.0))
        if arrow:
            pts = np.array([[[x0, y0, z + 0.01], [x1, y1, z + 0.01]] for x0, y0, x1, y1 in arrow], np.float32)
            sc.add_line_segments("/tool/pend_arrow", points=pts, colors=(22, 163, 74), thickness=4.0, thickness_units="screen", position=(0.0, 0.0, 0.0))

    @staticmethod
    def _outline_of(el: dict) -> list:
        """A preview outline for what has no conveyor footprint: its length x width (a sensor: its span across), else
        a half-metre square; turned and placed as it will be."""
        from studio.workers.shapes import GENERATOR_DEFAULTS

        p = {**GENERATOR_DEFAULTS.get(el["kind"], {}), **el["params"]}
        x, y = el["pose"]["pos"][:2]
        yaw = np.radians(el["pose"]["rpy_deg"][2])
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        if el["kind"] == "curved_wall":  # the band it stands on
            r, t = float(p["radius"]), max(float(p["thickness"]), 0.05)
            a = np.radians(np.linspace(float(p["start_deg"]), float(p["end_deg"]), 25))
            ring = [[(r + t / 2) * np.cos(v), (r + t / 2) * np.sin(v)] for v in a] + \
                   [[(r - t / 2) * np.cos(v), (r - t / 2) * np.sin(v)] for v in a[::-1]]
            return [np.asarray(ring, float) @ R.T + [x, y]]
        if "length" in p and ("width" in p or "thickness" in p):
            L, W = float(p["length"]), max(float(p.get("width", p.get("thickness", 0.1))), 0.05)
            x0 = -float(p.get("slide") or 0.0) if el["kind"] == "chute" else 0.0
            box = [[x0, -W / 2], [L, -W / 2], [L, W / 2], [x0, W / 2]]
        elif "span" in p:
            S = float(p["span"])
            box = [[-0.05, -S / 2], [0.05, -S / 2], [0.05, S / 2], [-0.05, S / 2]]
        else:
            box = [[-0.25, -0.25], [0.25, -0.25], [0.25, 0.25], [-0.25, 0.25]]
        return [np.asarray(box, float) @ R.T + [x, y]]

    @staticmethod
    def _travel_arrow(el: dict, polys) -> list:
        """Line pieces of an arrow showing which way a conveyor carries."""
        from studio.workers.shapes import GENERATOR_DEFAULTS, arc_sweep, parse_outline

        p = {**GENERATOR_DEFAULTS.get(el["kind"], {}), **el["params"]}
        x, y = el["pose"]["pos"][:2]
        yaw = np.radians(el["pose"]["rpy_deg"][2])
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        if "length" not in p and el["kind"] not in ("curved_belt", "curved_roller", "curved_wall", "polygon_belt"):  # its facing
            line = [np.array([x, y]), R @ [0.45, 0.0] + [x, y]]
        elif el["kind"] in ("curved_belt", "curved_roller", "curved_wall"):
            rc = max(p["radius"], p.get("width", 0.0) / 2 + 0.05) if "width" in p else float(p["radius"])
            a0, sweep, _ = arc_sweep(p)
            ts = np.linspace(a0, a0 + sweep, 24)
            line = [R @ [rc * np.cos(t), rc * np.sin(t)] + [x, y] for t in ts]
        elif el["kind"] == "polygon_belt":
            c = np.asarray(parse_outline(p["outline"]), float).mean(axis=0)
            d = np.array([np.cos(np.radians(p["travel_deg"])), np.sin(np.radians(p["travel_deg"]))])
            span = float(np.ptp(np.asarray(parse_outline(p["outline"]), float), axis=0).max()) * 0.35
            line = [R @ (c - d * span) + [x, y], R @ (c + d * span) + [x, y]]
        else:
            line = [np.array([x, y]), R @ [p["length"], 0.0] + [x, y]]
        line = [np.asarray(q, float) for q in line]
        segs = [[*line[i], *line[i + 1]] for i in range(len(line) - 1)]
        tip, back = line[-1], line[-2]
        d = (tip - back) / max(np.linalg.norm(tip - back), 1e-9)
        n = np.array([-d[1], d[0]])
        size = 0.25
        segs += [[*tip, *(tip - d * size + n * size * 0.6)], [*tip, *(tip - d * size - n * size * 0.6)]]
        return segs

    def _draw_tool(self) -> None:
        """The last point (and what it snapped to) and the lines between the points clicked so far."""
        sc = self.server.scene
        for name in ("/tool/point", "/tool/rubber"):
            try:
                sc.remove_by_name(name)
            except Exception:
                pass
        self._draw_pending()
        tool = self.tool
        if not tool or not tool.get("last"):
            return
        x, y = tool["last"]["point"]
        color = (37, 99, 235) if tool["last"]["snap"] not in ("grid", "free") else (120, 120, 130)
        sc.add_icosphere("/tool/point", radius=0.04, color=color, position=(x, y, 0.02))
        if len(tool["points"]) > 1:
            pts = np.array([[[*tool["points"][i], 0.02], [*tool["points"][i + 1], 0.02]]
                            for i in range(len(tool["points"]) - 1)], np.float32)
            sc.add_line_segments("/tool/rubber", points=pts, colors=(37, 99, 235), thickness=3.0, thickness_units="screen", position=(0.0, 0.0, 0.0))

    def _focus_points(self):
        """What Focus frames: the selected sketch line or arc, else the selected element, else the active sketch."""
        from studio.cad.sketch import flatten

        sel = getattr(self, "sketch_sel", None)
        sk = next((e for e in self._sketches() if sel and e.id == sel.get("sketch")), None)
        if sk is not None:
            items = sk.lines if sel["kind"] == "line" else sk.arcs
            if 0 <= sel["index"] < len(items):
                segs = [list(items[sel["index"]])] if sel["kind"] == "line" else flatten([items[sel["index"]]])
                return np.array([[x, y, 0.0] for x0, y0, x1, y1 in segs for x, y in ((x0, y0), (x1, y1))])
        if self.sel and self.scene:
            eid = self.sel[1] if self.sel[0] in ("robot", "joint") else self.scene["bodies"][self.sel[1]]["element"]
            bodies = self.element_bodies(eid)
            if bodies and self.poses:
                return np.asarray(self.poses["pos"], float)[bodies]
        sk = self._sketch()
        if sk is not None and (sk.lines or sk.arcs):
            segs = [list(x) for x in sk.lines] + flatten([list(a) for a in sk.arcs])
            return np.array([[x, y, 0.0] for x0, y0, x1, y1 in segs for x, y in ((x0, y0), (x1, y1))])
        return None

    def set_view(self, view: str) -> None:
        """Every browser's camera: top (looking down), front (from -y), side (from +x), iso, fit (the same direction,
        the whole scene in view), or focus (the same direction, the selection in view)."""
        if view == "focus":
            pts = self._focus_points()
            if pts is None:
                raise ValueError("nothing to focus on: select an element or a sketch line first")
            return self._frame(pts, "fit", min_size=1.0)
        pos = np.asarray(self.poses["pos"], float) if self.poses else np.zeros((0, 3))
        pts = [pos[pos[:, 2] > -5][:, :3]] if len(pos) else []
        for el in self.project.elements:  # the drawings' own extents (not the floor grid around them)
            d = self._layouts.get(el.id) if el.type == "layout" else None
            if d is not None and not isinstance(d, Exception) and len(d.segments):
                c = d.segments.reshape(-1, 2)
                T = self._layout_world(el.id)
                pts.append((np.c_[c, np.zeros(len(c)), np.ones(len(c))] @ T.T)[:, :3])
        self._frame(np.vstack(pts) if pts else np.zeros((1, 3)), view)

    def _frame(self, pts, view: str, min_size: float = 2.0) -> None:
        lo, hi = pts.min(0), pts.max(0)
        centre = (lo + hi) / 2
        size = max(float(np.max(hi[:2] - lo[:2])), float(hi[2] - lo[2]), min_size)
        dirs = {"top": (0, 0, 1), "front": (0, -1, 0.35), "side": (1, 0, 0.35), "iso": (1, -1, 0.8)}
        for client in self.server.get_clients().values():
            cam = client.camera
            if view == "fit":
                d = np.asarray(cam.position, float) - np.asarray(cam.look_at, float)
            elif view in dirs:
                d = np.asarray(dirs[view], float)
            else:
                raise ValueError(f"unknown view '{view}' (top, front, side, iso, fit)")
            d /= max(np.linalg.norm(d), 1e-9)
            fov = float(getattr(cam, "fov", 1.0) or 1.0)
            dist = size / (2 * np.tan(fov / 2)) * 1.1 + size * 0.2
            with client.atomic():
                # looking straight down, +z cannot be the screen's up: +y is (north up, as a floor plan). The up
                # direction first: setting it re-aims the camera
                cam.up_direction = (0.0, 1.0, 0.0) if view == "top" else (0.0, 0.0, 1.0)
                cam.position = tuple(centre + d * dist)
                cam.look_at = tuple(centre)


    def place_at_insert(self, element: str, layout: str, index: int, rotate: bool = True) -> None:
        """Move an element (a robot, a prop) onto a block reference of a layout: its x, y (and the block's rotation),
        keeping its own height. One edit (undo)."""
        d = self._layouts.get(layout)
        if d is None or isinstance(d, Exception):
            raise ValueError(f"no readable layout '{layout}'")
        ins = d.inserts[int(index)]
        el = next((e for e in self.project.elements if e.id == element), None)
        if el is None or getattr(el, "pose", None) is None or el.type == "layout":
            raise ValueError(f"'{element}' cannot be placed")
        lay = next(e for e in self.project.elements if e.id == layout)
        p = self._layout_world(layout) @ [*ins["pos"], 0.0, 1.0]
        rpy = list(el.pose.rpy_deg)
        if rotate:
            rpy[2] = (lay.pose.rpy_deg[2] + ins["rot_deg"] + 180) % 360 - 180
        self.edit({"action": "update", "id": element,
                   "changes": {"pose": {"pos": [round(float(p[0]), 6), round(float(p[1]), 6), el.pose.pos[2]],
                                        "rpy_deg": [round(float(v), 6) for v in rpy]}}})

    # ---- material flow (MuJoCo: studio/workers/flow.py) ----------------------------------------------------------------
    def _draw_beams(self) -> None:
        """Each sensor's beams: green when clear, red when a parcel blocks it; redrawn only when that changes."""
        info = (self.scene or {}).get("flow") or {}
        units = (self.flow or {}).get("units", {})
        for sid, beams in (info.get("sensors") or {}).items():
            state = tuple((units.get(sid) or {}).get("beams") or [False] * len(beams))
            if self._beam_state.get(sid) == state:
                continue
            self._beam_state[sid] = state
            pts = np.asarray(beams, np.float32)
            colors = np.array([[(230, 40, 40) if b else (40, 200, 90)] * 2 for b in state], np.uint8)
            node = self.server.scene.add_line_segments(f"/flow/{sid}", points=pts, colors=colors, thickness=3.0,
                                                       thickness_units="screen", position=(0.0, 0.0, 0.0))
            node.visible = self._element_shown(sid)
            self._beam_nodes[sid] = node

    def _draw_panels(self) -> None:
        """Each control panel's buttons and lamps (MuJoCo): a lamp lit bright or dark, a button sunk in while it is
        pressed; a click on a button presses it (for the panel's press_time). Redrawn only when that changes."""
        from studio.workers.shapes import PANEL_BUTTON_R, PANEL_COLORS, PANEL_LED_R

        info = (self.scene or {}).get("flow") or {}
        units = (self.flow or {}).get("units", {})
        sc = self.server.scene
        rgb = lambda c, k=1.0: tuple(int(255 * min(1.0, v * k)) for v in PANEL_COLORS[c])  # noqa: E731
        for pid, pan in (info.get("panels") or {}).items():
            u = units.get(pid) or {}
            down, lit = u.get("buttons") or {}, u.get("leds") or {}
            state = ("panel", tuple(sorted(k for k, v in down.items() if v)), tuple(sorted(k for k, v in lit.items() if v)))
            if self._beam_state.get(pid) == state:
                continue
            with self._panel_lock:  # an Explore click (HTTP thread) and the sim loop redraw it at once
                first = pid not in self._beam_state or pid not in self._panel_nodes
                self._beam_state[pid] = state
                n = np.asarray(pan["normal"], float)
                if first:
                    axis, ang = np.array([-n[1], n[0], 0.0]), float(np.arccos(np.clip(n[2], -1, 1)))
                    axis = axis / np.linalg.norm(axis) if np.linalg.norm(axis) > 1e-9 else np.array([1.0, 0.0, 0.0])
                    wxyz = (float(np.cos(ang / 2)), *(axis * np.sin(ang / 2)).tolist())  # z (viser's cylinder) to the normal
                    self._beam_nodes[pid] = sc.add_frame(f"/flow/{pid}", show_axes=False)
                    self._beam_nodes[pid].visible = self._element_shown(pid)
                    nodes = self._panel_nodes[pid] = {}
                    for b in pan["buttons"]:
                        h = sc.add_cylinder(f"/flow/{pid}/button_{b['name']}", radius=PANEL_BUTTON_R * 1.05, height=0.02,
                                            color=rgb(b["color"]), wxyz=wxyz, position=tuple(b["pos"]))
                        h.on_click(lambda _e, _p=pid, _b=b["name"]: self._press(_p, _b, _e))
                        nodes["button_" + b["name"]] = h
                    for led in pan["leds"]:
                        nodes["led_" + led["name"]] = sc.add_cylinder(
                            f"/flow/{pid}/led_{led['name']}", radius=PANEL_LED_R * 1.1, height=0.016, color=rgb(led["color"]),
                            wxyz=wxyz, position=tuple(np.asarray(led["pos"]) + n * 0.004))
                nodes = self._panel_nodes[pid]
                try:
                    self._set_panel(pan, nodes, n, down, lit, rgb)
                except RuntimeError:  # its nodes went with a scene rebuild meanwhile: drawn anew next time
                    self._panel_nodes.pop(pid, None)
                    self._beam_state.pop(pid, None)

    def _set_panel(self, pan: dict, nodes: dict, n, down: dict, lit: dict, rgb) -> None:
        """A drawn panel's buttons (sunk in, brighter while pressed) and lamps (bright when lit): the same nodes,
        their colour and position changed."""
        with self.server.atomic():
            for b in pan["buttons"]:
                pressed = bool(down.get(b["name"]))
                h = nodes["button_" + b["name"]]
                h.color = rgb(b["color"], 1.25 if pressed else 1.0)
                h.position = tuple(np.asarray(b["pos"]) + n * (-0.004 if pressed else 0.006))
            for led in pan["leds"]:
                c = rgb(led["color"])
                nodes["led_" + led["name"]].color = rgb(led["color"], 1.3) if lit.get(led["name"]) else \
                    tuple(int(0.3 * v + 20) for v in c)

    def _press(self, panel: str, button: str, event=None) -> None:
        """A click on a control panel's button in the 3D view: pressed for the panel's press_time."""
        self._note_client(event)
        try:
            self.command({"element": panel, "press": button})
        except Exception as e:  # not running, or the button is gone (an edit): said, not raised in viser's thread
            self.emit("toast", kind="error", text=f"{panel}/{button}: {e}")

    def _flow_update(self, flow: dict | None, emit: bool = True) -> None:
        if flow is None:
            return
        self.flow = flow
        self._draw_beams()
        self._draw_panels()
        if emit:
            self.emit("flow", flow=flow)

    def command(self, cmd: dict) -> dict:
        """A command to the equipment (studio/workers/flow.py): a conveyor's speed or run, a diverter's push, an
        elevator's level, a wheel sorter's steer or wheel speed (per row), a source on or off, a chute emptied."""
        if not (self.scene or {}).get("capabilities", {}).get("flow"):
            raise ValueError("the equipment moves in MuJoCo: switch the project's simulator to MuJoCo")
        with self._move_lock:
            r = self.worker.request({"op": "command", "command": cmd})
        self.set_poses(r["poses"])
        self._flow_update(r["flow"])
        return r["flow"]

    # ---- drawing -----------------------------------------------------------------------------------------------------
    def _draw(self, scene: dict) -> None:
        """Draw a built scene. What was drawn already stays: each body's frame (found by its name, moved to its new
        pose) and each mesh whose GLB is the same (most of a line after an edit: the rest of the line did not change);
        everything else (lights, the floor, layouts, beams, highlights, gizmos) is removed and drawn again."""
        sc = self.server.scene
        old_frames, old_meshes = getattr(self, "_drawn_frames", {}), getattr(self, "_drawn_meshes", {})
        names = [b["name"] for b in scene["bodies"]]
        if len(set(names)) != len(names) or not hasattr(sc, "_handle_from_node_name"):
            old_frames, old_meshes = {}, {}  # bodies not told apart by name: drawn anew
        plan = self._mesh_plan(scene)
        keep = {_node(n) for n in names if _node(n) in old_frames}
        keep |= {name for name, (digest, _m) in plan.items() if old_meshes.get(name, (None,))[0] == digest}
        self._soft_reset(keep)
        self._contact_points = None  # gone with the scene
        self.frames.clear()
        self.meshes = {"visual": [], "collision": []}
        self._drawn_frames, self._drawn_meshes = {}, {}
        self._body_index = {n: i for i, n in enumerate(names)}
        for i, light in enumerate(self.project.visual.lights):
            color = tuple(int(255 * c) for c in light.color)
            if light.type == "ambient":
                sc.add_light_ambient(f"/lights/{i}", color=color, intensity=light.intensity)
            else:
                d = np.asarray(light.dir, float)
                d = d / (np.linalg.norm(d) or 1.0)
                sc.add_light_directional(f"/lights/{i}", color=color, intensity=light.intensity,
                                         cast_shadow=True, position=tuple(-5.0 * d))
        x0, y0, x1, y1 = self._floor_extent()
        big = max(x1 - x0, y1 - y0) > 40  # a hall: 1 m cells, 5 m sections
        for p in scene["planes"]:
            sc.add_grid(f"/ground/{p['element'] or 'plane'}", width=x1 - x0, height=y1 - y0,
                        cell_size=1.0 if big else 0.5, section_size=5.0 if big else 1.0,
                        plane_color=(225, 228, 232), plane_opacity=1.0, shadow_opacity=0.3,
                        position=(p["pos"][0] + (x0 + x1) / 2, p["pos"][1] + (y0 + y1) / 2, p["pos"][2]),
                        wxyz=tuple(p["quat"]))
        self._draw_layouts()
        self._beam_state, self._beam_nodes, self._panel_nodes = {}, {}, {}
        self._draw_beams()
        self._draw_panels()
        self._draw_tool()
        self._draw_sketch_selection()
        self._draw_parcels(scene)
        self._has_visual = {scene["bodies"][m["body"]]["element"] for m in scene["meshes"] if m["kind"] == "visual"}
        self._visual_bodies = {m["body"] for m in scene["meshes"] if m["kind"] == "visual"}
        self._mesh_body = {}
        pos, quat = scene["poses"]["pos"], scene["poses"]["quat"]
        for i, b in enumerate(scene["bodies"]):
            if i in self._parcel_index:  # drawn by the parcels' instanced node
                continue
            name = _node(b["name"])
            h = old_frames.get(name) if name in keep else None
            if h is None:
                h = sc.add_frame(name, show_axes=False, axes_length=0.15, axes_radius=0.006, position=tuple(pos[i]),
                                 wxyz=tuple(quat[i]))
            else:  # kept: moved only when it moved
                if not np.allclose(h.position, pos[i], atol=1e-9):
                    h.position = tuple(pos[i])
                if not np.allclose(h.wxyz, quat[i], atol=1e-9):
                    h.wxyz = tuple(quat[i])
            self.frames[i] = self._drawn_frames[name] = h
        self._deferred = []  # collision meshes drawn only when the collision view is first switched on
        for name, (digest, m) in plan.items():
            if m["body"] in self._parcel_index:
                continue
            if name in keep:  # the same GLB as drawn: kept, its visibility as it is now
                h = old_meshes[name][1]
                h.visible = self._visible(m["kind"], m["body"])
                self._own_mesh(name, digest, m, h)
            elif m["kind"] == "collision" and not self.display["collision"] and not self._stand_in(m["body"]):
                self._deferred.append((name, digest, m))  # hidden anyway (a robot with visual meshes)
            else:
                self._add_mesh(name, digest, m)

    @staticmethod
    def _mesh_plan(scene: dict) -> dict:
        """Every mesh by its node name (its body's, its kind and its number on that body) -> (its GLB's digest, it)."""
        import hashlib

        count: dict = {}
        out = {}
        for m in scene["meshes"]:
            b = scene["bodies"][m["body"]]["name"]
            j = count[(b, m["kind"])] = count.get((b, m["kind"]), -1) + 1
            glb = m["glb"] if isinstance(m["glb"], (bytes, bytearray)) else str(m["glb"]).encode()
            out[f"{_node(b)}/{m['kind']}{j}"] = (hashlib.blake2b(glb, digest_size=16).digest(), m)
        return out

    def _soft_reset(self, keep: set[str]) -> None:
        """The scene emptied but for the nodes in keep (and the folders above them): viser's reset, minus those."""
        sc = self.server.scene
        if not keep:
            sc.reset()
            return
        above = {n.rsplit("/", k)[0] for n in keep for k in range(1, n.count("/")) if n.count("/") > 1}
        for name, h in list(sc._handle_from_node_name.items()):
            if name in keep or name in above or name == "/WorldAxes" or h._impl.removed:
                continue
            h.remove()

    def _stand_in(self, body: int) -> bool:
        """A collision mesh drawn with the collision view off: a robot without visual geometry, a part drawn only so."""
        element = self.scene["bodies"][body]["element"]
        robot = (self.scene["elements"].get(element) or {}).get("type") == "robot"
        return element not in self._has_visual if robot else body not in self._visual_bodies

    def _add_mesh(self, name: str, digest: bytes, m: dict) -> None:
        b = self.scene["bodies"][m["body"]]
        h = self.server.scene.add_glb(name, m["glb"], visible=self._visible(m["kind"], m["body"]))
        if b["element"] is not None:  # by its body's name: the mesh may outlive this scene's numbering
            h.on_click(lambda _e, _n=b["name"]: self._clicked(self._body_index[_n], _e))
        self._own_mesh(name, digest, m, h)

    def _own_mesh(self, name: str, digest: bytes, m: dict, h) -> None:
        self.meshes[m["kind"]].append(h)
        self._mesh_body[id(h)] = (m["kind"], m["body"])
        self._drawn_meshes[name] = (digest, h)

    def _draw_parcels(self, scene: dict) -> None:
        """Every parcel of the material flow as one instanced node: a unit box scaled to each parcel's size, in its
        colour. Moving hundreds of parcels is then one update a frame, not two messages per parcel (240 parcels:
        17 ms a frame before). Parked ones (under the floor, waiting in their source's pool) are drawn at scale 0."""
        parcels = scene.get("parcels") or []
        self._parcel_index = {p["body"]: k for k, p in enumerate(parcels)}
        self._parcel_node = None
        if not parcels:
            return
        import trimesh

        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        self._parcel_bodies = np.array([p["body"] for p in parcels], np.int64)
        self._parcel_sizes = np.array([p["size"] for p in parcels], np.float32)
        pos, quat = np.asarray(scene["poses"]["pos"]), np.asarray(scene["poses"]["quat"])
        colors = (np.clip(np.array([p["rgba"][:3] for p in parcels]), 0, 1) * 255).astype(np.uint8)
        self._parcel_node = self.server.scene.add_batched_meshes_simple(
            "/parcels", box.vertices.astype(np.float32), box.faces.astype(np.int32),
            batched_wxyzs=quat[self._parcel_bodies].astype(np.float32),
            batched_positions=pos[self._parcel_bodies].astype(np.float32),
            batched_scales=self._parcel_scales(pos), batched_colors=colors, lod="off")
        self._parcel_node.visible = self.isolated() is None

    def _parcel_scales(self, pos) -> np.ndarray:
        out = self._parcel_sizes.copy()
        out[np.asarray(pos)[self._parcel_bodies][:, 2] < -5.0] = 0.0  # parked: not drawn
        return out

    def set_poses(self, poses: dict) -> None:
        """Move the drawn bodies; only those that moved (a conveyor line has hundreds of parts that never do)."""
        old = self.poses
        self.poses = poses
        pos, quat = np.asarray(poses["pos"]), np.asarray(poses["quat"])
        if getattr(self, "_parcel_node", None) is not None:  # every parcel in one update; only what changed is sent
            node = self._parcel_node
            ppos = pos[self._parcel_bodies].astype(np.float32)
            pquat = quat[self._parcel_bodies].astype(np.float32)
            scales = self._parcel_scales(pos)
            last = getattr(self, "_parcel_sent", None)
            if last is None or last[0] is not node:
                last = (node, None, None, None)
            with self.server.atomic():
                if last[1] is None or not np.array_equal(last[1], ppos):
                    node.batched_positions = ppos
                if last[2] is None or not np.array_equal(last[2], pquat):
                    node.batched_wxyzs = pquat
                if last[3] is None or not np.array_equal(last[3], scales):  # a parcel spawned or parked: rarely
                    node.batched_scales = scales
            self._parcel_sent = (node, ppos, pquat, scales)
        if old is not None and len(old["pos"]) == len(pos):
            moved = np.flatnonzero(np.any(np.abs(pos - np.asarray(old["pos"])) > 1e-6, axis=1)
                                   | np.any(np.abs(quat - np.asarray(old["quat"])) > 1e-6, axis=1))
        else:
            moved = range(len(pos))
        with self.server.atomic():
            for i in moved:
                f = self.frames.get(int(i))
                if f is not None:
                    f.position = tuple(pos[i])
                    f.wxyz = tuple(quat[i])
        if self._drag is None:
            self._place_ring()

    # ---- visibility and isolation ----------------------------------------------------------------------------------
    def _visible(self, kind: str, body: int) -> bool:
        if kind == "visual":
            shown = self.display["visual"]
        else:  # collision geometry stands in for robots without separate visual geometry; a generated shape's parts
            # are each drawn from what they have (a diverter's rods are drawn only, its belt collides)
            shown = self.display["collision"] or self._stand_in(body)
        iso = self.isolated()
        return shown and (iso is None or body in iso)

    def _element_shown(self, element: str) -> bool:
        """An element's extra nodes (a sensor's beams): shown unless another element is isolated."""
        iso = self.isolated()
        if iso is None or (self.sel and self.sel[0] == "robot" and self.sel[1] == element):
            return True
        return any(self.scene["bodies"][b]["element"] == element for b in iso)

    def _apply_visibility(self) -> None:
        with self.server.atomic():
            for handles in self.meshes.values():
                for h in handles:
                    kind, body = self._mesh_body[id(h)]
                    h.visible = self._visible(kind, body)
            for sid, node in [*self._beam_nodes.items(), *getattr(self, "_layout_nodes", {}).items()]:
                node.visible = self._element_shown(sid)  # beams, drawings, parcels: nodes of their own, not meshes
            if getattr(self, "_parcel_node", None) is not None:
                self._parcel_node.visible = self.isolated() is None

    def group(self, body: int) -> set[int]:
        """The rigid part a link belongs to (links welded to it)."""
        sb = self.scene["bodies"]
        g, e = sb[body].get("group", body), sb[body]["element"]
        return {k for k, x in enumerate(sb) if x["element"] == e and x.get("group", k) == g} | {body}

    def isolated(self) -> set[int] | None:
        if not self.isolate or self.sel is None or not self.scene:
            return None
        sb = self.scene["bodies"]
        if self.sel[0] == "robot":
            return {k for k, x in enumerate(sb) if x["element"] == self.sel[1]}
        if self.sel[0] == "link":
            return self.group(self.sel[1])
        child = self.joint_info[self.sel[1]]["body"]
        parent = sb[child]["parent"]
        return self.group(child) | (self.group(parent) if sb[parent]["element"] is not None else set())

    def set_display(self, **flags) -> None:
        for k, v in flags.items():
            if k == "ring_size":
                self.display[k] = float(min(max(float(v), 0.05), 2.0))
            elif k in self.display:
                self.display[k] = bool(v) and (k != "check" or self.can_collide)
        if self.display["collision"] and getattr(self, "_deferred", None):  # first time on: the meshes not drawn yet
            deferred, self._deferred = self._deferred, []
            with self.server.atomic():
                for name, digest, m in deferred:
                    self._add_mesh(name, digest, m)
        self._apply_visibility()
        self._highlight()
        self._make_ring()
        self._draw_joint_axes()
        self._place_gizmo()
        self.emit("display", display=self.display, isolate=self.isolate)

    def set_isolate(self, on: bool) -> None:
        self.isolate = bool(on)
        self._apply_visibility()
        self.emit("display", display=self.display, isolate=self.isolate)

    # ---- selection -------------------------------------------------------------------------------------------------
    def _clicked(self, body: int, event=None) -> None:
        """A click on a part in the 3D view. In joint drag mode the selection stays (the ring is what to grab)."""
        self._note_client(event)
        if self.tool is not None:  # placing: the click is a point, not a selection
            return
        if self.display.get("drag_lock") and self.sel_joint is not None:
            return
        self.select(("link", body))

    def select(self, sel: tuple | None) -> None:
        if sel and sel[0] == "link" and self.scene:  # a part of a prop or generated shape: the whole element
            eid = self.scene["bodies"][sel[1]]["element"]
            if eid is not None and self.scene["elements"].get(eid, {}).get("type") in ("prop", "generator", "layout"):
                sel = ("robot", eid)
        self.sel = sel
        self._place_gizmo()
        if self.isolate:
            self._apply_visibility()
        self._highlight()
        self._make_ring()
        self.emit("selection", selection=self.selection_json())

    def select_body(self, body: int | None) -> None:
        self.select(None if body is None else ("link", body))

    def select_joint(self, element: str, joint: str | None) -> None:
        self.select(None if joint is None else ("joint", (element, joint)))

    def selection_json(self) -> dict | None:
        if self.sel is None:
            return None
        if self.sel[0] == "robot":
            return {"kind": "robot", "element": self.sel[1]}
        if self.sel[0] == "link":
            return {"kind": "link", "body": self.sel[1]}
        return {"kind": "joint", "element": self.sel[1][0], "name": self.sel[1][1]}

    @staticmethod
    def selection_from_json(s: dict | None) -> tuple | None:
        if not s:
            return None
        if s["kind"] == "robot":
            return ("robot", s["element"])
        if s["kind"] == "link":
            return ("link", int(s["body"]))
        return ("joint", (s["element"], s["name"]))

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

    def _body_mesh(self, body: int) -> dict:
        if body not in self._body_meshes:
            try:
                self._body_meshes[body] = self.worker.request({"op": "body_mesh", "body": body})
            except WorkerError:
                self._body_meshes[body] = {"vertices": np.zeros((0, 3)), "faces": np.zeros((0, 3), int)}
        return self._body_meshes[body]

    def _highlight(self) -> None:
        for h in self._highlight_nodes:
            h.remove()
        self._highlight_nodes = []
        for f in self.frames.values():
            f.show_axes = self.display["frames"]
        if self.sel and self.sel[0] == "robot" and self.scene["elements"].get(self.sel[1], {}).get("type") != "robot":
            for k in self.element_bodies(self.sel[1]):  # a prop or a generated shape: all of it
                mesh = self._body_mesh(k)
                if len(mesh["faces"]):
                    h = self.server.scene.add_mesh_simple(
                        f"{_node(self.scene['bodies'][k]['name'])}/highlight", mesh["vertices"], mesh["faces"],
                        color=HIGHLIGHT, opacity=0.55, scale=1.01, cast_shadow=False, receive_shadow=False)
                    self._highlight_nodes.append(h)
            return
        body = self.sel_body
        if body is None or (self.sel and self.sel[0] == "robot"):
            return
        b = self.scene["bodies"][body]
        mesh = self._body_mesh(body)
        sc = self.server.scene
        if len(mesh["faces"]):
            h = sc.add_mesh_simple(f"{_node(b['name'])}/highlight", mesh["vertices"], mesh["faces"], color=HIGHLIGHT,
                                   opacity=0.55, scale=1.01, cast_shadow=False, receive_shadow=False)
            h.on_click(lambda _e, _b=body: self._clicked(_b, _e))
            self._highlight_nodes.append(h)
        self.frames[body].show_axes = True
        if self.sel_joint is not None:
            j = self.joint_info[self.sel_joint]
            self._highlight_nodes += self._joint_marker(f"{_node(b['name'])}/joint_marker", j, size=0.2, frame=True)

    def _joint_marker(self, name: str, j: dict, size: float = 0.2, frame: bool = False) -> list:
        """A joint's own marker, in its child link's frame (so it moves with the link): an arrow along the axis, a
        curved arrow showing the positive direction (right-hand rule; a double arrow for a sliding joint), and with
        `frame` the joint frame (x along the axis) as small axes."""
        sc = self.server.scene
        axis = np.asarray(j["axis"], float)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        c = np.asarray(j.get("pos", [0, 0, 0]), float)
        r = axis_frame(axis)
        nodes = [sc.add_arrows(f"{name}/axis", np.array([[c - 0.4 * size * axis, c + size * axis]], np.float32),
                               (200, 30, 190), shaft_radius=0.006 * size / 0.2, head_radius=0.016 * size / 0.2,
                               head_length=0.04 * size / 0.2)]
        if j["type"] == "hinge":  # 270 degrees around the axis, arrowhead at the end: the positive rotation
            ang = np.linspace(0, 1.5 * np.pi, 28)
            rad = 0.45 * size
            pts = c + 0.25 * size * axis + rad * (np.cos(ang)[:, None] * r[:, 1] + np.sin(ang)[:, None] * r[:, 2])
            segs = np.stack([pts[:-1], pts[1:]], axis=1).astype(np.float32)
            nodes.append(sc.add_line_segments(f"{name}/arc", segs, (200, 30, 190), thickness=0.004 * size / 0.2))
            tip, tangent = pts[-1], pts[-1] - pts[-2]
            tangent = tangent / np.linalg.norm(tangent)
            nodes.append(sc.add_arrows(f"{name}/arc_head", np.array([[tip - 0.05 * size * tangent,
                                                                      tip + 0.05 * size * tangent]], np.float32),
                                       (200, 30, 190), shaft_radius=0.001, head_radius=0.014 * size / 0.2,
                                       head_length=0.035 * size / 0.2))
        else:
            nodes.append(sc.add_arrows(f"{name}/slide", np.array([[c, c - 0.6 * size * axis]], np.float32),
                                       (200, 30, 190), shaft_radius=0.004, head_radius=0.012, head_length=0.03))
        if frame:  # the joint frame: x along the axis
            nodes.append(sc.add_frame(f"{name}/frame", axes_length=0.5 * size, axes_radius=0.004 * size / 0.2,
                                      position=tuple(c), wxyz=_mat_quat(r)))
        return nodes

    def _draw_joint_axes(self) -> None:
        """Scene option: every joint's marker at once (smaller, no frame)."""
        for h in self._joint_axes_nodes:
            h.remove()
        self._joint_axes_nodes = []
        if not self.display.get("joint_axes") or not self.scene:
            return
        for (eid, name), j in self.joint_info.items():
            b = self.scene["bodies"][j["body"]]
            self._joint_axes_nodes += self._joint_marker(f"{_node(b['name'])}/axes_{name}", j, size=0.12)

    def _show_contacts(self, pairs: list[list[str]]) -> None:
        """Draw the links in contact (that stopped a move) red; cleared by the next move."""
        for h in self._contact_nodes:
            h.remove()
        self._contact_nodes = []
        names = {b["name"]: i for i, b in enumerate(self.scene["bodies"])}
        for name in {n for pair in pairs for n in pair}:
            body = names.get(name)
            if body is None or not self.scene["bodies"][body]["element"]:
                continue  # the floor (world) is drawn already
            mesh = self._body_mesh(body)
            if len(mesh["faces"]):
                self._contact_nodes.append(self.server.scene.add_mesh_simple(
                    f"{_node(name)}/contact", mesh["vertices"], mesh["faces"], color=CONTACT, opacity=0.7,
                    scale=1.015, cast_shadow=False, receive_shadow=False))

    # ---- kinematics (Pinocchio, studio/kinematics.py) ---------------------------------------------------------------
    def kin(self, element: str):
        """The element's Pinocchio model, built once per scene from the prepared URDF (or MJCF)."""
        if element not in self._kin:
            asset = self._assets.get(element)
            if asset is None:
                raise KeyError(f"'{element}' is not a robot")
            if not asset.lower().endswith((".urdf", ".xml")):
                raise ValueError(f"kinematics needs a URDF or MJCF robot, not {Path(asset).name}")
            from studio.kinematics import Kinematics

            self._kin[element] = Kinematics.load(asset)
        return self._kin[element]

    def _root_world(self, element: str) -> np.ndarray:
        b = self.scene["elements"][element]["root_body"]
        t = np.eye(4)
        t[:3, :3] = _quat_mat(self.poses["quat"][b])
        t[:3, 3] = self.poses["pos"][b]
        return t

    def _values(self, element: str) -> dict[str, float]:
        return {n: v for (e, n), v in self.q.items() if e == element}

    def kinematics(self, element: str, frame: str) -> dict:
        """Degrees of freedom, and at the current pose: the frame's Jacobian, singular values, lost directions, and
        Pinocchio's gravity torques."""
        k = self.kin(element)
        values = self._values(element)
        out = k.analyze(frame, values, self._root_world(element))
        out["dof"] = k.dof()
        out["element"] = element
        out["gravity"] = k.gravity(values, self.sim["g"])
        out["limits"] = {j["name"]: [j["lower"], j["upper"]] for j in k.joints}
        out["tips"] = self._tips(element)
        return out

    def _tips(self, element: str) -> list[str]:
        """Links at the end of a moving chain (end effectors, feet): candidates for the frame."""
        sc = self.scene
        bodies = [i for i, b in enumerate(sc["bodies"]) if b["element"] == element]
        parents = {sc["bodies"][i]["parent"] for i in bodies}
        moving = {j["body"] for j in sc["elements"][element].get("joints", [])}
        tips = []
        for i in bodies:
            if i in parents:
                continue
            k, behind = i, False
            while k and sc["bodies"][k]["element"] == element:
                if k in moving:
                    behind = True
                    break
                k = sc["bodies"][k]["parent"]
            if behind:
                tips.append(sc["bodies"][i]["name"].split("/", 1)[1])
        # likely end effectors first: tool / tcp / hand / foot / gripper / ee names
        words = ("tcp", "tool", "ee", "end_effector", "hand", "gripper", "foot", "flange", "wrist")
        return sorted(tips, key=lambda n: next((k for k, w in enumerate(words) if w in n.lower()), len(words)))

    def set_joint_values(self, element: str, values: dict[str, float], check: bool | None = None) -> dict:
        """Several joints at once (IK results). With the collision check, the move stops at the first new contact."""
        check = (self.display["check"] and self.can_collide) if check is None else (check and self.can_collide)
        if self.sim["playing"]:
            self._targets.setdefault(element, {}).update({n: float(v) for n, v in values.items()})
            return {"values": values, "limited": {}}
        with self._move_lock:
            reply = self.worker.request({"op": "set_joints", "element": element,
                                         "joints": {n: float(v) for n, v in values.items()}, "check": check})
        self.set_poses(reply["poses"])
        self.free = {}
        for n, v in reply.get("values", {}).items():
            self.q[(element, n)] = float(v)
        lim = next(iter(reply.get("limited", {}).values()), None)
        joint = next(iter(reply.get("limited", {})), None)
        self.last_limit = ({"element": element, "joint": joint, "reached": self.q[(element, joint)],
                            "requested": lim["requested"], "contacts": lim["contacts"]} if lim else None)
        self._show_contacts(lim["contacts"] if lim else [])
        self.emit("joints", values=[{"element": element, "name": n, "value": self.q[(element, n)]} for n in values],
                  limit=self.last_limit)
        return reply

    def ik_solve(self, element: str, frame: str, target_world: np.ndarray, solver: str = "num",
                 orientation: bool = True, options: dict | None = None, seed: dict | None = None) -> dict:
        """Any IK solver (studio/ik_solvers/: built in, examples; the workspace's ik_solvers/: yours) on one target
        in the world, from the current joint values: its solutions, each verified (studio/ik_plugins.run)."""
        from studio.ik_plugins import solve, solver_dirs

        target_root = np.linalg.inv(self._root_world(element)) @ np.asarray(target_world, float)
        d = self.design(element, frame)
        return solve(self.kin(element), frame, target_root, seed if seed is not None else self._values(element),
                     solver, orientation, options=options, dirs=solver_dirs(self.workspaces),
                     label=d._label if len(d.joints) == 6 else None)

    def solve_ik(self, element: str, frame: str, target: np.ndarray, orientation: bool = True,
                 check: bool | None = None, restarts: int = 12, apply: bool = True,
                 target_json: dict | None = None, solver: str = "num") -> dict:
        """IK to a world pose with any solver; the first solution that reaches the target within the limits (the
        nearest the current pose) is applied (with the collision check when on). The panel gets the result, every
        solution, what the solver printed and the target."""
        out = self.ik_solve(element, frame, target, solver, orientation if solver != "all" else True,
                            options={"restarts": restarts})
        sols = out["solutions"]
        best = next((x for x in sols if x["exact"] and x["within_limits"]), sols[0] if sols else None)
        info = out.get("info") or {}
        r = {"element": element, "frame": frame, "orientation": orientation, "joints": out.get("joints", []),
             "iterations": info.get("iterations", 0), "starts": info.get("starts", 1), "ms": out["ms"],
             "solver": solver, "plugin_error": out["error"], "values": best["values"] if best else {},
             "converged": bool(best and best["exact"] and best["within_limits"]), "limited": False,
             "position_error": best["position_error"] if best else None,
             "rotation_error": best["rotation_error"] if best else None}
        if best is not None:
            kin = self.kin(element)
            r["at_limit"] = [n for n, v in best["values"].items() if kin.by_name[n]["nq"] == 1 and
                             (abs(v - kin.by_name[n]["lower"]) < 1e-6 or abs(v - kin.by_name[n]["upper"]) < 1e-6)]
        if apply and best is not None and best["within_limits"]:
            reply = self.set_joint_values(element, best["values"], check)
            r["limited"] = bool(reply.get("limited"))
            if r["limited"]:
                r["converged"] = False
        self.emit("ik", result={kk: v for kk, v in r.items() if kk != "values"}, solutions=sols[:40],
                  target=target_json, log=out["log"], plugin_error=out["error"], ms=out["ms"])
        return r

    @staticmethod
    def _target_json(m: np.ndarray) -> dict:
        from studio.kinematics import _matrix_rpy

        return {"pos": np.asarray(m[:3, 3], float).tolist(), "rpy": [float(np.degrees(a)) for a in _matrix_rpy(m[:3, :3])]}

    def move_ik_target(self, m: np.ndarray) -> None:
        """Put the 3D target where the panel's target is (a typed target, a solve): no drift between the two."""
        if self._ik_gizmo is not None:
            self._ik_gizmo.position = tuple(np.asarray(m[:3, 3], float))
            self._ik_gizmo.wxyz = tuple(_mat_quat(m[:3, :3]))

    def show_ik_target(self, element: str | None, frame: str | None = None, orientation: bool = True,
                       check: bool = False, solver: str = "num") -> None:
        """A draggable IK target in the 3D view at the frame's pose: dragging solves continuously (no restarts,
        so the arm moves smoothly), releasing solves once more (with restarts and, if asked, the collision check)."""
        if self._ik_gizmo is not None:
            self._ik_gizmo.remove()
            self._ik_gizmo = None
        self.ik_target = None
        if not element or not frame:
            self.emit("ik_target", target=None)
            return
        k = self.kin(element)
        t = self._root_world(element) @ k.placement(frame, self._values(element))
        self.ik_target = {"element": element, "frame": frame, "orientation": orientation, "check": check,
                          "solver": solver}
        g = self.server.scene.add_transform_controls("/ik_target", scale=0.25, position=tuple(t[:3, 3]),
                                                     wxyz=tuple(_mat_quat(t[:3, :3])), depth_test=False,
                                                     line_width=3.0, disable_rotations=not orientation)

        @g.on_update
        def _(ev):
            if self._ik_gizmo is not g:
                return
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = _quat_mat(g.wxyz), np.asarray(g.position, float)
            final = getattr(ev, "phase", None) == "end"
            if not final and self._ik_busy:
                return  # the next update brings a newer pose
            self._ik_busy = True
            try:
                # every solver the same way; while dragging no restarts (the arm follows from where it is),
                # on release a full solve and, if asked, the collision check
                self.solve_ik(element, frame, m, orientation, check if final else False,
                              restarts=12 if final else 0, target_json=self._target_json(m), solver=solver)
            finally:
                self._ik_busy = False

        self._ik_gizmo = g
        self.emit("ik_target", target=self.ik_target)

    # ---- arm design (studio/arm_design.py) ----------------------------------------------------------------------
    def design(self, element: str, frame: str):
        key = (element, frame)
        if key not in self._designs:
            from studio.arm_design import ArmDesign

            self._designs[key] = ArmDesign(self.kin(element), frame)
        return self._designs[key]

    def design_report(self, element: str, frame: str) -> dict:
        d = self.design(element, frame)
        return {"element": element, **d.report(), **d.reach(500)}

    def ik_all(self, element: str, frame: str, target_world: np.ndarray) -> list[dict]:
        """Every analytical IK solution (the built-in "all" solver), for the panel to apply one."""
        return self.ik_solve(element, frame, target_world, "all")["solutions"]

    # ---- your own IK solvers (studio/ik_plugins.py) ----------------------------------------------------------------
    def ik_solvers(self) -> dict:
        from studio.ik_plugins import discover, solver_dirs

        dirs = solver_dirs(self.workspaces)
        return {"solvers": discover(dirs), "dirs": [str(d) for d in dirs],
                "workspace_dir": str(dirs[0]) if self.workspaces else None}

    def ik_plugin(self, element: str, frame: str, target_world: np.ndarray, solver: str, orientation: bool = True,
                  seed: dict | None = None) -> dict:
        return self.ik_solve(element, frame, target_world, solver, orientation, seed=seed)

    def ik_benchmark(self, element: str, frame: str, solver: str, n: int = 30, orientation: bool = True) -> dict:
        """Any solver on n random reachable targets (forward kinematics of random values within the limits), each
        solved from the zero pose: how often it reaches the target within the limits, how long it takes."""
        from studio.ik_plugins import solve, solver_dirs

        d = self.design(element, frame)
        rng = np.random.default_rng(0)
        targets = [d.kin.placement(frame, d._random(rng)) for _ in range(n)]
        ok, ms, errs, counts, failures = 0, [], [], [], []
        for T in targets:
            out = solve(d.kin, frame, T, {}, solver, orientation if solver != "all" else True, d.joints,
                        dirs=solver_dirs(self.workspaces))
            ms.append(out["ms"])
            if out["error"]:
                failures.append(out["error"])
                if len(failures) >= 3:
                    break
            good = [x for x in out["solutions"] if x["exact"] and x["within_limits"]]
            ok += bool(good)
            counts.append(len(good))
            errs.append(min((x["position_error"] for x in out["solutions"]), default=float("nan")))
        done = len(ms)
        return {"solver": solver, "targets": done, "success": ok / max(done, 1),
                "ms": float(np.median(ms)) if ms else None, "ms_max": float(np.max(ms)) if ms else None,
                "error_mm": float(np.nanmedian(errs)) * 1000 if errs and not np.all(np.isnan(errs)) else None,
                "solutions": float(np.mean(counts)) if counts else 0.0,
                "error": failures[0] if failures else None}

    def new_ik_solver(self, name: str) -> Path:
        """A new solver file in the first workspace's ik_solvers/, from the example."""
        from studio.ik_plugins import TEMPLATE, solver_dirs
        from studio.workspace import slug

        if not self.workspaces:
            raise ValueError("no workspace: start the studio on a workspace folder to keep your solvers there")
        folder = solver_dirs(self.workspaces)[0]
        folder.mkdir(parents=True, exist_ok=True)
        path, k = folder / f"{slug(name)}.py", 1
        while path.exists():
            path, k = folder / f"{slug(name)}_{k}.py", k + 1
        text = TEMPLATE.read_text().replace('NAME = "Example: damped least squares"', f"NAME = {name.strip()!r}")
        path.write_text(text)
        return path

    def new_controller(self, source: str | None = None) -> Path:
        """controller.py (or controller_1.py ...) in the project folder from the template, or a copy of `source` (an
        example or a workspace controller, its name kept); the project uses it (in place of the source, if it did)."""
        base = self._project_dir()
        if base is None:
            raise ValueError("save the project first: its controller lives next to it")
        from studio.project import resolve_controller

        src = resolve_controller(source, base) if source else Path(__file__).parent / "workers" / "controller_template.py"
        if not src.is_file() or src.suffix != ".py":
            raise ValueError(f"no controller file {src}")
        if source:  # an example, a workspace's or the project's own: not any file on the machine
            from studio.project import CONTROLLER_EXAMPLES
            from studio.workspace import inside

            if not inside(src, [CONTROLLER_EXAMPLES, *self._roots(), base]):
                raise PermissionError(f"{src} is not a controller of the studio, the workspaces or the project")
        stem = src.stem if source else "controller"  # an example keeps its name
        path, k = base / f"{stem}.py", 1
        while path.exists():
            path, k = base / f"{stem}_{k}.py", k + 1
        path.write_text(src.read_text())
        ctrls = [c.model_dump() for c in self.project.controllers]
        old = next((i for i, c in enumerate(ctrls) if source and c["use"] == source), None)
        if old is not None:
            ctrls[old]["use"] = path.name
        else:
            ctrls.append({"use": path.name})
        self.edit({"action": "project", "changes": {"controllers": ctrls}})
        return path

    def compare_arms(self, n: int = 30) -> list[dict]:
        """Every robot arm in the scene: design, closed form, and numerical against analytical IK on the same random
        reachable targets."""
        out = []
        for eid, e in self.scene["elements"].items():
            if e["type"] != "robot":
                continue
            try:
                tips = self._tips(eid)
                if not tips:
                    continue
                d = self.design(eid, tips[0])
                rep = d.report()
                if len(rep["joints"]) < 3:
                    continue
                out.append({"element": eid, "frame": tips[0], "mass": e.get("mass"), **rep, **d.reach(800),
                            "benchmark": d.benchmark(n)})
            except Exception as ex:  # one model that does not analyse must not hide the others
                out.append({"element": eid, "error": f"{type(ex).__name__}: {ex}"})
        return out

    def envelope(self, element: str, frame: str, n: int = 8000, collision: bool = True, floor: bool = False,
                 point: str = "j5", show: bool = False) -> dict:
        """The robot's operating space (arm_design.workspace): every joint over its limits (n samples plus the
        plane's boundary), without self-collision (and without touching the floor, if asked: the worker checks the
        configurations in batches, with the collision rules of joint moves)."""
        d = self.design(element, frame)
        names, values = d.workspace_samples(n)
        free = None
        if (collision or floor) and self.can_collide:
            free = []
            for k in range(0, len(values), 2000):
                free += self.worker.request({"op": "contact_free", "element": element, "joints": names,
                                             "values": values[k:k + 2000].tolist(), "world": floor},
                                            timeout=900)["free"]
        e = d.workspace(values, free, point)
        e["collision"], e["floor"] = free is not None, bool(floor and free is not None)
        self.show_envelope(element, e if show else None)
        e.pop("points")
        return e

    def show_envelope(self, element: str, e: dict | None = None) -> None:
        """The operating space as points in the 3D view, coloured by height."""
        for nd in getattr(self, "_envelope_nodes", []):
            nd.remove()
        self._envelope_nodes = []
        if e is None or not e.get("points"):
            return
        root = self._root_world(element)
        pts = np.asarray(e["points"], float)
        world = (root[:3, :3] @ pts.T).T + root[:3, 3]
        z = world[:, 2]
        t = (z - z.min()) / max(z.max() - z.min(), 1e-9)
        colors = np.column_stack([40 + 180 * t, 110 + 60 * (1 - t), 220 - 150 * t]).astype(np.uint8)
        self._envelope_nodes.append(self.server.scene.add_point_cloud(
            "/design/envelope", world.astype(np.float32), colors=colors, point_size=0.01, point_shape="circle"))

    def show_axis_lines(self, element: str | None, frame: str | None = None, length: float = 0.6) -> None:
        """The chain's joint axes as long lines in the 3D view at the current pose (parallel and intersecting axes
        become visible), and the wrist centre when the last three axes meet."""
        for n in self._axis_nodes:
            n.remove()
        self._axis_nodes = []
        if not element or not frame:
            return
        k, d = self.kin(element), self.design(element, frame)
        model, pin = k.model, k.pin
        data = model.createData()
        pin.forwardKinematics(model, data, k.q_of(self._values(element)))
        root = self._root_world(element)
        segs, cols = [], []
        palette = [(220, 60, 60), (230, 140, 30), (200, 180, 20), (60, 160, 70), (40, 120, 220), (130, 80, 200), (200, 80, 160)]
        pts, dirs = [], []
        for i, n in enumerate(d.joints):  # each axis at the current pose: its joint frame's axis, in the world
            oMi = data.oMi[model.getJointId(n)]
            jm = model.joints[model.getJointId(n)]
            short = jm.shortname()
            axis = np.asarray(jm.extract().axis, float) if "Unaligned" in short else \
                np.asarray({"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}.get(short[-1], [0, 0, 1]), float)
            h = root[:3, :3] @ oMi.rotation @ axis
            p = root[:3, :3] @ oMi.translation + root[:3, 3]
            pts.append(p)
            dirs.append(h)
            segs.append([p - length * h, p + length * h])
            cols.append([palette[i % len(palette)]] * 2)
        self._axis_nodes.append(self.server.scene.add_line_segments(
            "/design/axes", np.asarray(segs, np.float32), np.asarray(cols, np.uint8), line_width=3.0))
        if len(pts) >= 6:
            from studio.arm_design import _closest_point

            c, res = _closest_point(pts[-3:], dirs[-3:])
            if res < 1e-3:
                self._axis_nodes.append(self.server.scene.add_icosphere(
                    "/design/wrist_centre", radius=0.02, color=(20, 20, 20), position=tuple(c)))

    # ---- joints ----------------------------------------------------------------------------------------------------
    def move_joint(self, element: str, joint: str, value: float) -> dict:
        """Move one joint (worker units); with the collision check it may stop early: the contacts are drawn red and
        reported to the panel. While the physics plays, this sets the joint's target instead (the hold drives it)."""
        if self.sim["playing"]:
            self._targets.setdefault(element, {})[joint] = float(value)
            return {"values": {joint: self.q[(element, joint)]}, "limited": {}, "collision_checked": False,
                    "target": True}
        check = self.display["check"] and self.can_collide
        with self._move_lock:
            reply = self.worker.request({"op": "set_joints", "element": element, "joints": {joint: float(value)},
                                         "check": check})
        self.set_poses(reply["poses"])
        self.free = {}  # contact-free ranges depend on every joint
        reached = float(reply.get("values", {}).get(joint, value))
        self.q[(element, joint)] = reached
        lim = reply.get("limited", {}).get(joint)
        self.last_limit = ({"element": element, "joint": joint, "reached": reached, "requested": lim["requested"],
                            "contacts": lim["contacts"]} if lim else None)
        self._show_contacts(lim["contacts"] if lim else [])
        self.emit("joints", values=[{"element": element, "name": joint, "value": reached}], limit=self.last_limit)
        return reply

    def _move_latest(self, element: str, joint: str, value: float) -> None:
        """For drags: a move while another is being checked replaces the waiting one."""
        self._pending = (element, joint, value)
        if not self._move_lock.acquire(blocking=False):
            return
        self._move_lock.release()
        while self._pending is not None:
            element, joint, value = self._pending
            self._pending = None
            self.move_joint(element, joint, value)

    def reset_joints(self) -> None:
        self.pause()
        self.set_poses(self.worker.request({"op": "reset"})["poses"])
        self.sim["time"] = 0.0
        if (self.scene or {}).get("capabilities", {}).get("flow"):
            self._flow_update(self.worker.request({"op": "command", "command": {}})["flow"])
        self._targets = {}
        self._show_contact_points([])
        self.emit("sim", sim=self.sim)
        for (eid, name), j in self.joint_info.items():
            self.q[(eid, name)] = float(j["value"])
        self.last_limit, self.free = None, {}
        self._show_contacts([])
        self.emit("joints", values=[{"element": e, "name": n, "value": v} for (e, n), v in self.q.items()],
                  limit=None)

    def free_range(self, element: str, joint: str) -> dict:
        r = self.worker.request({"op": "free_range", "element": element, "joint": joint})
        self.free[(element, joint)] = r
        return r

    def limits(self, element: str, joint: str) -> tuple[float, float]:
        j = self.joint_info[(element, joint)]
        lo, hi = j["range"] or ((-np.pi, np.pi) if j["type"] == "hinge" else (-1.0, 1.0))
        return max(lo, -2 * np.pi), min(hi, 2 * np.pi)

    # ---- drag ring -------------------------------------------------------------------------------------------------
    def _joint_world(self, key: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
        j = self.joint_info[key]
        r_body = _quat_mat(self.poses["quat"][j["body"]])
        p = np.asarray(self.poses["pos"][j["body"]], float) + r_body @ np.asarray(j.get("pos", [0, 0, 0]), float)
        return p, axis_frame(r_body @ np.asarray(j["axis"], float))

    def _lever(self, key: tuple[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(axis point, unit axis, lever point) of a joint in the world: the lever points from the axis toward the
        centre of what the joint moves, at least ring_size long, so the handle sits beside the link, not inside."""
        p, r = self._joint_world(key)
        axis = r[:, 0]
        j = self.joint_info[key]
        sb = self.scene["bodies"]
        moved, stack = [], [j["body"]]
        while stack:  # the bodies the joint carries
            b = stack.pop()
            moved.append(b)
            stack += [k for k, x in enumerate(sb) if k and x["parent"] == b and x["element"] == sb[b]["element"]]
        centre = np.mean([np.asarray(self.poses["pos"][b], float) for b in moved], axis=0)
        d = centre - p
        if j["type"] == "hinge":
            d = d - (d @ axis) * axis
        length = max(np.linalg.norm(d), self.display.get("ring_size", 0.25))
        u = d / np.linalg.norm(d) if np.linalg.norm(d) > 1e-6 else r[:, 1]
        return p, axis, p + length * u

    def _place_ring(self) -> None:
        if self._ring is None or self.sel_joint is None or self._drag is not None:
            return
        _, axis, lever = self._lever(self.sel_joint)
        self._ring.position = tuple(lever)

    def _make_ring(self) -> None:
        """The joint's drag handle: like the IK target, a move handle (arrows and a plane square) on a lever beside
        the joint. A hinge: the handle moves in the plane normal to the axis, the joint follows the angle the lever
        sweeps (any distance from the axis works, no exact ring to hit). A slide: an arrow along the axis."""
        if self._ring is not None:
            self._ring.remove()
            self._ring = None
        for n in getattr(self, "_lever_nodes", []):
            n.remove()
        self._lever_nodes = []
        if self.sel_joint is None or not self.display["ring"]:
            return
        key = self.sel_joint
        j = self.joint_info[key]
        lo, hi = self.limits(*key)
        hinge = j["type"] == "hinge"
        p, axis, lever = self._lever(key)
        # handle frame: hinge -> local z along the axis (translations x, y span the plane); slide -> local x along it
        rot = axis_frame(axis)
        frame = np.column_stack([rot[:, 1], rot[:, 2], rot[:, 0]]) if hinge else rot
        size = self.display.get("ring_size", 0.25)
        ring = self.server.scene.add_transform_controls(
            "/joint_ring", scale=size, active_axes=(True, True, False) if hinge else (True, False, False),
            disable_rotations=True, disable_sliders=not hinge, depth_test=False, line_width=3.0,
            position=tuple(lever), wxyz=_mat_quat(frame))
        self._ring = ring
        self._lever_nodes.append(self.server.scene.add_line_segments(
            "/joint_lever", np.asarray([[p, lever]], np.float32), np.asarray([[(240, 160, 0)] * 2], np.uint8),
            line_width=2.0))

        @ring.on_update
        def _(event):
            phase = getattr(event, "phase", "update")
            if self._ring is not ring:
                return
            pos = np.array(ring.position, float)  # a copy: viser updates its array in place
            if phase == "start" or self._drag is None:
                self._drag = {"q": self.q[key], "angle": 0.0, "last": pos, "p": p, "axis": axis, "start": pos}
                if phase == "start":
                    return
            d = self._drag
            if hinge:  # the angle swept about the axis since the last update, accumulated (no jump past 180 deg)
                v0, v1 = d["last"] - d["p"], pos - d["p"]
                v0, v1 = v0 - (v0 @ d["axis"]) * d["axis"], v1 - (v1 @ d["axis"]) * d["axis"]
                if np.linalg.norm(v0) > 1e-6 and np.linalg.norm(v1) > 1e-6:
                    d["angle"] += float(np.arctan2(d["axis"] @ np.cross(v0, v1), v0 @ v1))
                value = d["q"] + d["angle"]
            else:
                value = d["q"] + float(d["axis"] @ (pos - d["start"]))
            d["last"] = pos
            self._move_latest(key[0], key[1], float(np.clip(value, lo, hi)))
            if phase == "end":
                self._drag = None
                self._make_ring()  # the handle back on the lever at the new angle

    # ---- physics -----------------------------------------------------------------------------------------------------
    FRAME = 1 / 30  # s of wall time per drawn frame

    def _apply_gravity(self) -> None:
        g = [0.0, 0.0, -self.sim["g"] if self.sim["gravity"] else 0.0]
        self.worker.request({"op": "physics", "gravity": g})

    def set_sim(self, **settings) -> None:
        """gravity (bool), g (m/s²), hold (bool), kp, kd, realtime (the speed asked for: simulated seconds per wall
        second; 0 = as fast as it goes)."""
        for k in ("gravity", "hold"):
            if k in settings:
                self.sim[k] = bool(settings[k])
        for k in ("g", "kp", "kd", "realtime"):
            if k in settings:
                self.sim[k] = float(settings[k])
        if self.can_simulate and ("gravity" in settings or "g" in settings):
            self._apply_gravity()
        self.emit("sim", sim=self.sim)

    def _show_contact_points(self, points: list) -> None:
        """The contact points (30 times a second while playing): one node, its points replaced when they change and
        hidden when there are none (not a new node each frame)."""
        pts = np.asarray(points, np.float32).reshape(-1, 3)
        h = self._contact_points
        if not len(pts):
            if h is not None and h.visible:
                h.visible = False
            return
        if h is None:
            self._contact_points = self.server.scene.add_point_cloud(
                "/contact_points", pts, colors=(230, 30, 30), point_size=0.03, point_shape="circle")
            return
        if h.points.shape != pts.shape or not np.array_equal(h.points, pts):
            h.points = pts
        if not h.visible:
            h.visible = True

    def step_physics(self, n: int | None = None, pace: dict | None = None) -> dict:
        """Advance the physics; n steps, or one frame's worth (FRAME x realtime). pace: the worker runs the steps in
        real time (the loop's; mujoco_worker.step)."""
        dt = float(self.scene.get("physics", {}).get("timestep", 0.002))
        speed = self.sim["realtime"] if self.sim["realtime"] > 0 else 1.0  # max: frames of 1 x, back to back
        if not n:  # a frame's worth; the fraction carried to the next (1/30 s at 4 ms is 8.33 steps: 8 lost 4 %)
            self._step_debt = getattr(self, "_step_debt", 0.0) + self.FRAME * speed / dt
            n = max(1, int(self._step_debt))
            self._step_debt -= n
        with self._move_lock:
            r = self.worker.request(self._step_msg(n, pace))
        return self._step_apply(r)

    def _step_msg(self, n: int, pace: dict | None) -> dict:
        hold = {"kp": self.sim["kp"], "kd": self.sim["kd"]} if self.sim["hold"] else None
        targets, self._targets = self._targets, {}
        return {"op": "step", "n": n, "hold": hold, "targets": targets, "pace": pace}

    def _step_apply(self, r: dict) -> dict:
        """A step's reply into the app: the 3D view (poses, contacts), the joints, the flow."""
        self.set_poses(r["poses"])
        self.sim["time"] = r["time"]
        for element, values in r["joints"].items():
            for name, v in values.items():
                if (element, name) in self.q:
                    self.q[(element, name)] = v
        self._show_contact_points(r["contacts"])
        self._flow_update(r.get("flow"), emit=False)  # the loop sends it to the panel with the rest
        if r.get("unstable"):
            self.pause()
            self.emit("toast", kind="error", text="The simulation became unstable and was reset")
        return r

    MAX_LAG = 0.5      # s of wall time: further behind than this, the clock is given up (a slip) and restarted
    CATCH_UP = 4       # frames' worth of steps at most in one frame, catching up

    def _loop(self) -> None:
        """Play, locked to the wall clock: the simulated time is due to be speed x the wall time since play (or since
        the speed last changed), so a controller running beside it (a PLC) sees simulated seconds as real ones. Each
        frame asks for the steps that bring the simulation to where it is due at the frame's end, up to CATCH_UP
        frames' worth, and the worker paces them: each scan of the line (sensors, controllers, the IO bridge; every
        physics.mujoco.scan s) waits for its own wall time, so a PLC gets its inputs every scan period in real time,
        not a frame's worth at once. A slow frame (a garbage collection) is made up in the next ones, not lost. The
        next frame's steps are sent before the last one is drawn (WorkerClient.submit), so the 3D view, the contacts
        and the panel are drawn while the worker runs: the browser's work is off the simulation's cycle. When the
        machine cannot keep up at all (behind by more than MAX_LAG), the schedule restarts from now and the slip is
        counted.
        `actual` is the speed measured over the last 2 s, `lag_ms` how far the simulated time is behind the wall
        clock."""
        import time

        dt = float(self.scene.get("physics", {}).get("timestep", 0.002))
        last_emit = 0.0
        window: list[tuple[float, float]] = []  # (wall, simulated) over the last 2 s: the speed it really runs at
        self.sim.update(actual=0.0, lag_ms=0.0, slips=0, step_ms=None, steps_per_s=None, cycle_ms=None,
                        cycle_used_ms=None, budget=None)
        perf: list[tuple[float, float, int, int]] = []  # (wall, worker ms, steps, scans) per frame over the last 2 s
        clock = {"wall": time.monotonic(), "sim": float(self.sim["time"]), "speed": self.sim["realtime"]}

        def plan(sim_time: float) -> tuple[int, dict | None]:
            """The next frame's steps from the simulated time it starts at: to where it is due at the frame's end."""
            now = time.monotonic()
            speed = self.sim["realtime"]
            if speed != clock["speed"]:  # a new speed: a new schedule from here
                clock.update(wall=now, sim=sim_time, speed=speed)
            if speed <= 0:  # as fast as it goes
                self.sim["lag_ms"] = 0.0
                return max(1, int(round(self.FRAME / dt))), None
            behind = clock["sim"] + speed * (now - clock["wall"]) - sim_time  # simulated seconds
            if behind > self.MAX_LAG * speed:  # cannot keep up: give the lost time up, count it
                self.sim["slips"] += 1
                clock.update(wall=now, sim=sim_time)
                behind = 0.0
            self.sim["lag_ms"] = round(1000.0 * max(0.0, behind) / speed, 1)
            n = int(round((behind + self.FRAME * speed) / dt))
            n = min(n, max(1, int(self.CATCH_UP * self.FRAME * speed / dt)))
            # the simulated time now is due at this wall time (in the past when behind: no waiting then)
            return n, {"wall": now - behind / speed, "speed": speed}

        def submit(sim_time: float) -> bool:
            n, pace = plan(sim_time)
            if n <= 0:  # ahead of the wall clock (a speed lowered): nothing this frame
                return False
            self.worker.submit(self._step_msg(n, pace))
            return True

        # Pipelined: the next frame's steps are sent before this one is drawn, so the worker keeps scanning while
        # the app moves the 3D view, the contacts and the panel (a browser's work is off the simulation's cycle).
        # The worker paces the scans to the wall clock; a frame is as long as its steps take in real time.
        pending = submit(float(self.sim["time"]))
        while True:
            if not pending:
                if not self.sim["playing"]:
                    break
                time.sleep(self.FRAME)
                pending = submit(float(self.sim["time"]))
                continue
            try:
                r = self.worker.collect()
            except WorkerError as e:
                self.sim["playing"] = False
                self.emit("toast", kind="error", text=str(e))
                break
            pending = self.sim["playing"] and not r.get("unstable") and submit(float(r["time"]))
            self._step_apply(r)  # (pauses itself when unstable)
            t1 = time.monotonic()
            if "timing" in r:
                tm = r["timing"]
                perf.append((t1, tm["flow_ms"] + tm["physics_ms"] + tm["after_ms"] + tm["state_ms"],
                             int(tm["steps"]), int(tm.get("scans", 0))))
                while len(perf) > 2 and t1 - perf[0][0] > 2.0:
                    perf.pop(0)
                self._perf(perf, self.sim["realtime"], dt)
            window.append((t1, float(self.sim["time"])))
            while len(window) > 2 and t1 - window[0][0] > 2.0:
                window.pop(0)
            if len(window) > 1 and window[-1][0] > window[0][0]:
                self.sim["actual"] = round((window[-1][1] - window[0][1]) / (window[-1][0] - window[0][0]), 3)
            if t1 - last_emit > 0.1:  # the panel: about 10 updates a second
                last_emit = t1
                self.emit("sim", sim=self.sim, ncontacts=len(r["contacts"]),
                          values=[{"element": e, "name": n_, "value": v} for (e, n_), v in self.q.items()])
                if self.flow is not None:
                    self.emit("flow", flow=self.flow)
            if not pending and not self.sim["playing"]:
                break
        self.sim.update(actual=0.0, lag_ms=0.0)
        self.emit("sim", sim=self.sim, values=[{"element": e, "name": n, "value": v} for (e, n), v in self.q.items()])

    def _perf(self, perf: list, speed: float, dt: float) -> None:
        """The simulation bar's cost figures over the last 2 s (the worker's own time, not its waits): ms of compute
        per physics step, physics steps per wall second, and the scan cycle (physics.mujoco.scan, the PLC's cycle):
        its compute and the share of its wall-time budget (scan / speed) it uses; at 100 % it cannot keep up."""
        busy = sum(p[1] for p in perf)
        steps = sum(p[2] for p in perf)
        scans = sum(p[3] for p in perf)
        span = perf[-1][0] - perf[0][0]
        cycle = float((self.scene or {}).get("physics", {}).get("scan", dt))
        used = busy / scans if scans else None
        self.sim.update(step_ms=round(busy / steps, 3) if steps else None,
                        steps_per_s=round(sum(p[2] for p in perf[1:]) / span) if span > 0 else None,
                        cycle_ms=round(1e3 * cycle, 2),
                        cycle_used_ms=round(used, 3) if used is not None else None,
                        budget=round(100.0 * used / (1e3 * cycle / speed), 1) if used is not None and speed > 0 else None)

    def play(self) -> None:
        with self._play_lock:  # check and start as one step: two quick Plays start one loop
            if not self.can_simulate or self.sim["playing"]:
                return
            self._show_contacts([])
            self.last_limit = None
            self.sim["playing"] = True
            self._place_gizmo()
            self._sim_thread = threading.Thread(target=self._loop, daemon=True)
            self._sim_thread.start()
        self.emit("sim", sim=self.sim)

    def pause(self) -> None:
        with self._play_lock:
            self.sim["playing"] = False
            t = self._sim_thread
            self._sim_thread = None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=5)

    def stop(self) -> None:
        """Pause from the panel: the move handle comes back, the panel hears about it."""
        self.pause()
        self._place_gizmo()
        self.emit("sim", sim=self.sim)

    def step_once(self) -> None:
        if not self.can_simulate:
            return
        self.pause()
        self.step_physics()
        self.emit("sim", sim=self.sim, values=[{"element": e, "name": n, "value": v} for (e, n), v in self.q.items()])

    # ---- checks ----------------------------------------------------------------------------------------------------
    def set_mirror(self, frame: int | None = None, normal: str | None = None, tolerance: float | None = None,
                   enabled: bool | None = None) -> None:
        if enabled is not None:
            self.mirror["enabled"] = bool(enabled)
        if frame is not None:
            self.mirror["frame"] = int(frame)
        if normal in ("x", "y", "z"):
            self.mirror["normal"] = normal
        if tolerance is not None:
            self.mirror["tolerance"] = float(tolerance)
        self.emit("mirror", mirror=self.mirror)

    def run_checks(self, free_ranges: str | None = None) -> dict:
        """The physical-property checks (worker) and the joint limits (here). free_ranges: an element whose joints'
        contact-free ranges are measured too (a sweep per joint: a few seconds for a legged robot)."""
        mirror = {k: v for k, v in self.mirror.items() if k != "enabled"} if self.mirror.get("enabled") else None
        self.report = self.worker.request({"op": "inspect", "mirror": mirror, "gravity": self.sim["g"],
                                           "efforts": self.efforts})["report"]
        self.report["links"] = {int(k): v for k, v in self.report["links"].items()}
        rows, issues = self._joint_limits(free_ranges)
        self.report["joints"] = rows
        self.report["issues"] += issues
        order = {"error": 0, "warning": 1, "info": 2}
        self.report["issues"].sort(key=lambda i: order[i["severity"]])
        self.emit("report")
        return self.report

    def _joint_limits(self, free_for: str | None) -> tuple[list[dict], list[dict]]:
        """Each moving joint: its limits as the scene has them and as the URDF writes them, the current value and its
        margin, effort and velocity limits, soft limits; optionally the contact-free range at the current pose."""
        rows, issues = [], []

        def issue(sev, el, body, msg):
            issues.append({"severity": sev, "message": msg, "element": el, "body": body, "category": "limits"})

        for (eid, name), j in self.joint_info.items():
            spec = self.joint_specs.get(eid, {}).get(name, {})
            rng = j.get("range")
            value = self.q.get((eid, name), j.get("value"))
            row = {"element": eid, "name": name, "type": j["type"], "urdf_type": spec.get("type"), "body": j["body"],
                   "range": rng, "value": value, "effort": spec.get("effort"), "velocity": spec.get("velocity"),
                   "soft": [spec.get("soft_lower"), spec.get("soft_upper")]
                   if spec.get("soft_lower") is not None or spec.get("soft_upper") is not None else None}
            hinge = j["type"] == "hinge"
            unit = (lambda v: f"{np.degrees(v):.1f}°") if hinge else (lambda v: f"{1000 * v:.1f} mm")
            if rng is None:
                kind = spec.get("type")
                if kind in ("revolute", "prismatic"):
                    issue("error", eid, j["body"], f"{name}: {kind} joint without limits")
                else:
                    issue("info", eid, j["body"], f"{name}: no limits ({kind or 'continuous'}): turns freely")
            else:
                lo, hi = rng
                span = hi - lo
                row["span"] = span
                if span <= 0:
                    issue("error", eid, j["body"], f"{name}: lower limit {unit(lo)} is not below upper {unit(hi)}")
                elif value is not None:
                    if value < lo - 1e-9 or value > hi + 1e-9:
                        issue("error", eid, j["body"], f"{name}: at {unit(value)}, outside its limits {unit(lo)} … {unit(hi)}")
                    margin = min(value - lo, hi - value)
                    row["margin"] = margin / span
                    if 0 <= margin < 0.02 * span:
                        issue("info", eid, j["body"], f"{name}: at its limit ({unit(value)})")
                if hinge and span > 2 * np.pi + 1e-6:
                    issue("info", eid, j["body"], f"{name}: range {np.degrees(span):.0f}° is more than a turn "
                                                  f"(multi-turn joint: one pose, several angles)")
                soft = row["soft"]
                if soft and ((soft[0] is not None and soft[0] < lo - 1e-9) or (soft[1] is not None and soft[1] > hi + 1e-9)):
                    issue("warning", eid, j["body"], f"{name}: soft limits outside the hard limits")
            if not spec.get("mimic"):
                if row["effort"] is not None and row["effort"] <= 0:
                    issue("warning", eid, j["body"], f"{name}: effort limit {row['effort']:g}: a simulator gives it no force")
                if row["velocity"] is not None and row["velocity"] <= 0:
                    issue("warning", eid, j["body"], f"{name}: velocity limit {row['velocity']:g}: cannot move")
            if free_for == eid and rng is not None and self.can_collide:
                f = self.worker.request({"op": "free_range", "element": eid, "joint": name}, timeout=300)
                row["free"] = [f["lo"], f["hi"]]
                row["blocked"] = [f.get("blocked_lo") or [], f.get("blocked_hi") or []]
                usable = (f["hi"] - f["lo"]) / (rng[1] - rng[0]) if rng[1] > rng[0] else 1.0
                row["usable"] = usable
                if usable < 0.999:
                    who = "; ".join(" ↔ ".join(x.split("/")[-1] for x in pr) for pr in
                                    (row["blocked"][0][:1] + row["blocked"][1][:1]))
                    issue("info" if usable > 0.5 else "warning", eid, j["body"],
                          f"{name}: contact-free {unit(f['lo'])} … {unit(f['hi'])} of {unit(rng[0])} … {unit(rng[1])} "
                          f"({100 * usable:.0f} %) at this pose" + (f" ({who})" if who else ""))
            rows.append(row)
        return rows, issues

    # ---- how the equipment hangs together (the explorer's Structure) ------------------------------------------------
    def relations(self) -> dict[str, dict[str, list[str]]]:
        """Per element: the conveyor it stands on (sensors, sources) and what stands on it, which conveyors it feeds
        and is fed by (its exit lands on the other's surface: a line, a merge, a chute), the sensor that triggers it,
        and whether the controller names it. From the project, so it holds in every simulator. Kept until the project
        changes (an edit replaces it) or a controller file does (state() asks on every event)."""
        files = self.project.controller_files() + [c.use for c in self.project.external_controllers() if c.use.endswith(".py")]
        stamps = tuple((f, self._controller_mtime(f)) for f in files)
        hit = self._relations_cache
        if hit is not None and hit[0] is self.project and hit[1] == stamps:
            return hit[2]
        rel = self._relations(files)
        self._relations_cache = (self.project, stamps, rel)
        return rel

    def _controller_mtime(self, name: str) -> int:
        from studio.project import resolve_controller

        try:
            base = self._project_dir()
            return resolve_controller(name, base).stat().st_mtime_ns if base or name.startswith("studio:") else 0
        except OSError:
            return 0

    def _relations(self, files: list[str]) -> dict[str, dict[str, list[str]]]:
        from studio.workers.shapes import footprint, parse_outline

        els = {e.id: e for e in self.project.elements if e.type in ("generator", "prop", "robot")}
        rel: dict[str, dict[str, list[str]]] = {eid: {} for eid in els}
        add = lambda a, key, b: rel[a].setdefault(key, []).append(b) if b not in rel[a].get(key, []) else None  # noqa: E731
        conv = {eid: [np.asarray(q, float) for q in footprint(e.model_dump(mode="json"))] for eid, e in els.items()
                if e.type == "generator" and e.kind in CONVEYOR_KINDS}

        def world(e, pts):
            yaw = np.radians(e.pose.rpy_deg[2])
            R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            return np.asarray(pts, float).reshape(-1, 2) @ R.T + np.asarray(e.pose.pos[:2], float)

        boxes = {cid: [(q.min(axis=0), q.max(axis=0)) for q in polys] for cid, polys in conv.items()}

        def under(xy, skip=None, tol=0.0):
            for cid, polys in conv.items():
                if cid == skip:
                    continue
                for q, (lo, hi) in zip(polys, boxes[cid]):  # outside its box (and the tolerance): not on it
                    if xy[0] < lo[0] - tol or xy[1] < lo[1] - tol or xy[0] > hi[0] + tol or xy[1] > hi[1] + tol:
                        continue
                    if _point_in_polygon(xy, q) or (tol and _poly_dist(xy, q) < tol):
                        return cid
            return None

        def exits(e):  # points just past where a conveyor delivers (its end; a diverter's side too)
            p = e.resolved()
            if e.kind in self.CURVED:
                rc = max(float(p["radius"]), float(p["width"]) / 2 + 0.05)
                a = np.radians(p["end_deg"])
                sign = 1.0 if p["end_deg"] > p["start_deg"] else -1.0
                return world(e, [[rc * np.cos(a) - sign * 0.08 * np.sin(a), rc * np.sin(a) + sign * 0.08 * np.cos(a)]])
            if e.kind == "polygon_belt":
                poly = np.asarray(parse_outline(p["outline"]), float)
                ccw = 1.0 if np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) > 0 else -1.0
                tr = np.radians(float(p["travel_deg"]))
                tdir = np.array([np.cos(tr), np.sin(tr)])
                rails = {int(x) % len(poly) for x in str(p.get("frame_edges") or "").replace(";", ",").split(",") if x.strip()}
                out = []
                for i in range(len(poly)):
                    a, b = poly[i], poly[(i + 1) % len(poly)]
                    e_ = b - a
                    n = np.array([e_[1], -e_[0]]) * ccw / max(np.linalg.norm(e_), 1e-9)
                    if n @ tdir > 0.25 and i not in rails:  # an edge it carries out over (a merge's long side too)
                        out.append((a + b) / 2 + n * 0.08)
                return world(e, out) if out else np.zeros((0, 2))
            L, W = float(p.get("length", 1.0)), float(p.get("width", 0.6))
            pts = [[L + 0.08, 0.0]]
            if e.kind == "diverter":
                pts.append([L / 2, -float(np.sign(p["side"]) or 1) * (W / 2 + 0.15)])
            if e.kind == "wheel_sorter":
                pts += [[L / 2, y * (W / 2 + 0.15)] for y in (-1, 1)]
            return world(e, pts)

        for eid, e in els.items():
            if e.type != "generator":
                continue
            p = e.resolved()
            if eid in conv:
                for xy in exits(e):
                    to = under(xy, skip=eid, tol=0.1)
                    if to is None:  # a chute there
                        to = next((cid for cid, c in els.items() if c.type == "generator" and c.kind == "chute"
                                   and _point_in_polygon(xy, world(c, _rect(c.resolved(), chute=True)))), None)
                    if to is not None:
                        add(eid, "feeds", to)
                        add(to, "fed_by", eid)
            elif e.kind in ("ir_sensor", "laser_banner", "source"):
                c = (world(e, [[float(p["length"]) / 2, 0.0]])[0] if e.kind == "source" else np.asarray(e.pose.pos[:2], float))
                on = under(c, tol=0.05)
                if on is not None:
                    add(eid, "on", on)
                    add(on, "carries", eid)
            for key in ("trigger", "infeed"):  # a diverter's trigger sensor, an elevator's infeed conveyor
                other = str(p.get(key) or "")
                if other in rel:
                    add(eid, "triggered_by" if key == "trigger" else "infeed", other)
                    add(other, "triggers" if key == "trigger" else "infeed_of", eid)
        for f in files:  # the inner ones and the external PLC programs: the elements they name
            text = self._controller_text(f)
            for eid in rel:
                if f'"{eid}"' in text or f"'{eid}'" in text:
                    rel[eid].setdefault("controller", []).append(f)
        return rel

    def _controller_text(self, name: str) -> str:
        from studio.project import resolve_controller

        path = resolve_controller(name, self._project_dir()) if self._project_dir() or name.startswith("studio:") else None
        try:
            return path.read_text() if path and path.is_file() else ""
        except OSError:
            return ""

    def controllers_available(self) -> dict:
        """The Project tab's controller menu (studio/controller_plugins.py): the built-in joint hold (offered when
        there is a robot), the project folder's step(io) files, the workspace's controllers/ and the examples; and
        what the project uses, each with its description (for those not on offer: a file that is gone)."""
        from studio.controller_plugins import describe, discover

        robots = any(e.type == "robot" for e in self.project.elements)
        found = discover(self._project_dir(), self.workspaces, robots)
        by_use = {c["use"]: c for c in found}
        used = []
        for c in self.project.controllers:
            info = by_use.get(c.use)
            if info is None:  # not found where the menu looks: describe the file itself
                from studio.project import resolve_controller

                path = resolve_controller(c.use, self._project_dir())
                info = {"use": c.use, "kind": "project", "file": str(path), **(describe(path) if path.is_file() else
                        {"name": Path(c.use).stem, "description": "", "doc": "", "error": "file not found"})}
            used.append(info)
        return {"controllers": found, "in_use": [c.use for c in self.project.controllers], "used": used,
                "robots": robots, "project_dir": str(self._project_dir() or "")}

    def _sync_hold(self) -> None:
        """The physics' joint hold follows the project's joint-hold controller (on, kp, kd)."""
        hold = self.project.hold()
        self.sim["hold"] = hold is not None
        if hold:
            self.sim["kp"], self.sim["kd"] = float(hold["kp"]), float(hold["kd"])

    # ---- state for the web panel -------------------------------------------------------------------------------------
    def state(self) -> dict:
        if self.scene is None:
            return _jsonable({"project": {"name": self.project.name, "simulator": self.project.simulator,
                                          "path": str(self.project_path or ""), **self._edit_state()},
                              "workspaces": [str(w) for w in self.workspaces], "error": self.error,
                              "external": self.external.state()})
        sc = self.scene
        bodies = [{"index": i, "name": b["name"], "short": _short(b["name"]), "element": b["element"],
                   "parent": b["parent"], "mass": b["mass"], "subtree_mass": b["subtree_mass"],
                   "com": b.get("com"), "inertia": b.get("inertia"), "group": b.get("group", i),
                   "joints": [_short(j) for j in b["joints"]],
                   "position": self.poses["pos"][i] if self.poses else None}
                  for i, b in enumerate(sc["bodies"])]
        joints = [{"element": e, "name": n, "type": j["type"], "range": j["range"], "limits": self.limits(e, n),
                   "value": self.q[(e, n)], "body": j["body"], "axis": j["axis"]}
                  for (e, n), j in self.joint_info.items()]
        elements = []
        for eid, e in sc["elements"].items():
            if e["type"] in ("prop", "generator", "layout"):
                elements.append({"id": eid, "type": e["type"], "mass": e["mass"], "root_body": e["root_body"],
                                 "nbody": len(e["bodies"]), "njoint": 0, "tree": e["bodies"],
                                 "dynamic": e.get("dynamic", False),
                                 **({"layout": self.layout_info(eid)} if e["type"] == "layout" else {})})
                continue
            if e["type"] != "robot":
                continue
            elements.append({"type": "robot", "id": eid, "mass": e["mass"], "source_mass": e["source_mass"],
                             "root_body": e["root_body"], "nbody": e["nbody"], "njoint": len(e["joints"]),
                             "nq": e["nq"], "nv": e["nv"], "nu": e["nu"], "looks": e.get("looks"),
                             "asset": e["asset"], "tree": [i for i, _ in body_tree(sc, eid)],
                             "packages": e.get("packages") or {}})
        return _jsonable({
            "project": {"name": self.project.name, "simulator": sc["simulator"], "version": sc["version"],
                        "path": str(self.project_path or ""), **self._edit_state()},
            "workspaces": [str(w) for w in self.workspaces],
            "capabilities": sc.get("capabilities", {}), "warnings": sc["warnings"], "total_mass": sc["total_mass"],
            "elements": elements, "bodies": bodies, "joints": joints, "selection": self.selection_json(),
            "display": self.display, "isolate": self.isolate, "mirror": self.mirror, "sim": self.sim,
            "physics": sc.get("physics"), "ik_target": self.ik_target, "flow": self.flow, "tool": self.tool,
            "sketch": {"active": (self._sketch().id if self._sketch() else None), "selection": getattr(self, "sketch_sel", None)},
            "flow_kinds": (sc.get("flow") or {}).get("units", {}),
            "free": [{"element": e, "name": n, **r} for (e, n), r in self.free.items()],
            "limit": self.last_limit, "report": self.report, "error": self.error, "relations": self._safe_relations(),
            "external": self.external.state()})

    def _safe_relations(self) -> dict:
        try:
            return self.relations()
        except Exception as e:  # never break the panel over it
            return {"_error": str(e)}

    def _edit_state(self) -> dict:
        return {"dirty": self.dirty, "undo": len(self.undo_stack), "redo": len(self.redo_stack),
                "doc": self.project.model_dump(mode="json"), "generator_defaults": GENERATOR_DEFAULTS,
                "generator_choices": GENERATOR_CHOICES}
