"""The studio's web panel: page, JSON API and events, driven over HTTP as the panel does (ANYmal D example)."""

import json
import os
import socket
import urllib.request
from pathlib import Path

import pytest

from studio.config import AppConfig, SimulatorConfig
from studio.project import load_project

EXAMPLE = Path(__file__).parents[1] / "examples" / "anymal_d" / "project.yaml"
from _env import MUJOCO_PY  # noqa: E402  (STUDIO_TEST_MUJOCO_PYTHON, else studio.toml's)
ISAAC_PY = Path(os.environ.get("STUDIO_TEST_ISAAC_PYTHON", "~/.venv-isaac/bin/python")).expanduser()


def _ports() -> int:
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port + 1))
                return port
            except OSError:
                continue


class Studio:
    def __init__(self, simulator: str, python: Path, floor: bool = True, physx: bool = False):
        from studio.app import StudioApp
        from studio.web import StudioWeb

        p = load_project(EXAMPLE)
        elements = p.elements if floor else [e for e in p.elements if e.type != "ground"]
        project = p.model_copy(update={"simulator": simulator, "elements": elements})
        sims = {"mujoco": SimulatorConfig(), "isaac": SimulatorConfig()}
        sims[simulator] = SimulatorConfig(python=str(python), accept_eula=physx, physx=physx)
        port = _ports()
        self.app = StudioApp(AppConfig(simulators=sims), project, EXAMPLE, host="127.0.0.1", port=port + 1,
                             verbose=False)
        self.web = StudioWeb(self.app, "127.0.0.1", port)
        self.web.start()
        self.app.start()
        self.events = self.app.subscribe()

    def get(self, path: str):
        with urllib.request.urlopen(self.web.url + path) as r:
            body = r.read()
            return json.loads(body) if r.headers.get_content_type() == "application/json" else body

    def post(self, path: str, data: dict):
        req = urllib.request.Request(self.web.url + path, json.dumps(data).encode(),
                                     {"Content-Type": "application/json", "X-Studio-Token": self.web.token})
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    def drain(self) -> list[dict]:
        out = []
        while not self.events.empty():
            out.append(self.events.get_nowait())
        return out

    def close(self):
        self.web.stop()
        self.app.close()


@pytest.fixture(scope="module")
def studio():
    if not MUJOCO_PY.exists():
        pytest.skip("no MuJoCo venv")
    s = Studio("mujoco", MUJOCO_PY, floor=False)
    yield s
    s.close()


def _index(state, name):
    return next(b["index"] for b in state["bodies"] if b["name"] == f"anymal/{name}")


def test_page_and_assets(studio):
    assert b"Robot Studio" in studio.get("/")
    assert len(studio.get("/static/plotly.min.js")) > 1_000_000  # served from the plotly package
    assert b"EventSource" in studio.get("/static/app.js")
    assert studio.get("/api/config")["viser_path"] == "/viser/"
    viser_page = studio.get("/viser/")  # the 3D view through the page's own port
    assert b"Viser" in viser_page and len(viser_page) > 100_000


def test_state_select_isolate(studio):
    state = studio.get("/api/state")
    assert state["elements"][0]["id"] == "anymal" and len(state["joints"]) == 12
    assert state["capabilities"]["collision"] is True
    shank = _index(state, "LF_SHANK")
    studio.drain()
    assert studio.post("/api/select", {"selection": {"kind": "link", "body": shank}})["ok"]
    assert studio.get("/api/state")["selection"] == {"kind": "link", "body": shank}
    assert {"type": "selection", "selection": {"kind": "link", "body": shank}} in studio.drain()
    assert studio.app._highlight_nodes  # highlighted in the 3D view
    studio.post("/api/isolate", {"on": True})
    shown = {studio.app._mesh_body[id(h)][1] for h in studio.app.meshes["visual"] if h.visible}
    assert shown and shown <= studio.app.group(shank) and _index(state, "base") not in shown
    studio.post("/api/isolate", {"on": False})
    assert all(h.visible for h in studio.app.meshes["visual"])


def test_collision_is_highlighted_and_reported(studio):
    studio.post("/api/reset", {})
    studio.post("/api/select", {"selection": {"kind": "joint", "element": "anymal", "name": "LF_HAA"}})
    studio.drain()
    r = studio.post("/api/joint", {"element": "anymal", "name": "LF_HAA", "value": -0.78})
    assert -0.70 < r["value"] < -0.60 and r["limit"]["contacts"]  # stopped by the base
    assert ["anymal/LF_HFE_drive", "anymal/base"] in [sorted(p) for p in r["limit"]["contacts"]]
    assert len(studio.app._contact_nodes) == 2  # both links drawn red
    events = [e for e in studio.drain() if e["type"] == "joints"]
    assert events and events[-1]["limit"]["joint"] == "LF_HAA"
    studio.post("/api/joint", {"element": "anymal", "name": "LF_HAA", "value": 0.0})
    assert not studio.app._contact_nodes  # cleared by the next free move
    assert studio.get("/api/state")["limit"] is None


def test_mirror_frame_and_checks(studio):
    state = studio.get("/api/state")
    base = _index(state, "base")
    studio.post("/api/reset", {})
    studio.post("/api/checks", {})  # mirror is optional: off unless switched on
    report = studio.get("/api/state")["report"]
    assert report["mirror"] is None and len(report["torques"]) == 12
    assert all(t["effort"] == 80 for t in report["torques"])  # ANYmal's URDF limits
    assert studio.post("/api/mirror", {"frame": base, "normal": "y", "tolerance": 0.025,
                                       "enabled": True})["mirror"]["frame"] == base
    studio.post("/api/checks", {})
    report = studio.get("/api/state")["report"]
    assert len(report["mirror"]["pairs"]) == 15 and report["mirror"]["frame"] == base
    assert not [i for i in report["issues"] if i["severity"] != "info"]
    studio.post("/api/mirror", {"normal": "x"})  # the y-z plane: legs are front/back mirrors there
    studio.post("/api/checks", {})
    assert studio.get("/api/state")["report"]["mirror"]["normal"] == "x"


def test_isaac_state():
    if not ISAAC_PY.exists():
        pytest.skip("no Isaac venv")
    s = Studio("isaac", ISAAC_PY)
    try:
        state = s.get("/api/state")
        assert state["project"]["simulator"] == "isaac" and state["capabilities"]["collision"] is False
        assert state["display"]["check"] is False
        r = s.post("/api/joint", {"element": "anymal", "name": "LF_KFE", "value": -1.0})
        assert r["value"] == pytest.approx(-1.0) and r["limit"] is None
    finally:
        s.close()


def test_physics_gravity_hold_and_targets():
    """Gravity: limp, the robot folds onto the floor; holding its joints, it stands. During play a joint move sets
    the target the hold drives towards."""
    if not MUJOCO_PY.exists():
        pytest.skip("no MuJoCo venv")
    s = Studio("mujoco", MUJOCO_PY)
    try:
        state = s.get("/api/state")
        assert state["capabilities"]["physics"] and state["physics"]["gravity"] == [0, 0, -9.81]
        base = _index(state, "base")
        app = s.app
        s.post("/api/sim", {"hold": False})
        for _ in range(60):  # 2 s
            app.step_physics()
        assert app.poses["pos"][base][2] < 0.2  # limp: lying on the floor
        assert app._contact_points is not None
        s.post("/api/reset", {})
        assert app.sim["time"] == 0 and abs(app.poses["pos"][base][2] - 0.69) < 1e-6
        s.post("/api/sim", {"hold": True, "kp": 300, "kd": 8})
        for _ in range(60):
            app.step_physics()
        assert app.poses["pos"][base][2] > 0.55  # held: standing
        app.sim["playing"] = True  # as during play: a joint move becomes a target
        r = s.post("/api/joint", {"element": "anymal", "name": "LF_HFE", "value": 0.6})
        assert r["limit"] is None
        app.sim["playing"] = False
        for _ in range(30):
            app.step_physics()
        assert app.q[("anymal", "LF_HFE")] > 0.4  # the hold drives the joint towards its target (it is still
        # settling under load after 1 s: 0.79 rad with kp 300, kd 8)
        s.post("/api/reset", {})
        s.post("/api/sim", {"gravity": False, "hold": False})
        for _ in range(30):
            app.step_physics()
        assert abs(app.poses["pos"][base][2] - 0.69) < 1e-3  # no gravity: it floats
        import time

        t0 = app.sim["time"]
        s.post("/api/sim", {"action": "play"})
        time.sleep(0.5)
        s.post("/api/sim", {"action": "pause"})
        assert 0.3 < app.sim["time"] - t0 < 0.8  # about real time
    finally:
        s.close()


def test_joint_axes_display(studio):
    studio.post("/api/display", {"joint_axes": True})
    assert len(studio.app._joint_axes_nodes) >= 12 * 3  # axis arrow, arc and arc head per hinge
    studio.post("/api/display", {"joint_axes": False})
    assert not studio.app._joint_axes_nodes
    studio.post("/api/select", {"selection": {"kind": "joint", "element": "anymal", "name": "LF_KFE"}})
    assert len(studio.app._highlight_nodes) >= 5  # highlight mesh, axis, arc, arc head, joint frame


def test_isaac_physics():
    """PhysX dynamics: limp, ANYmal folds onto the floor; holding its joints (PhysX drives), it stands. The same
    heights as MuJoCo (0.11 m limp; 0.6-0.7 m held). A checked move afterwards uses the contact scene again."""
    if not ISAAC_PY.exists():
        pytest.skip("no Isaac venv")
    s = Studio("isaac", ISAAC_PY, physx=True)
    try:
        state = s.get("/api/state")
        assert state["capabilities"]["physics"] and state["capabilities"]["collision"]
        base = _index(state, "base")
        app = s.app
        s.post("/api/sim", {"hold": False})
        for _ in range(60):  # 2 s
            app.step_physics()
        assert app.poses["pos"][base][2] < 0.2
        assert app._contact_points is not None
        s.post("/api/reset", {})
        assert abs(app.poses["pos"][base][2] - 0.69) < 1e-6
        s.post("/api/sim", {"hold": True, "kp": 300, "kd": 8})
        for _ in range(60):
            app.step_physics()
        assert 0.55 < app.poses["pos"][base][2] < 0.75
        s.post("/api/reset", {})
        r = s.post("/api/joint", {"element": "anymal", "name": "LF_HAA", "value": -0.78})
        assert r["limit"] and ["anymal/LF_FOOT", "world"] in [sorted(p) for p in r["limit"]["contacts"]]
    finally:
        s.close()


def test_the_3d_view_opens_only_through_the_studios_page(studio):
    """viser's internal port has no sign-in: a websocket straight to it (another account on this machine) is closed
    before it gets anything; through the page's port (the proxy marks it) the 3D view works."""
    import viser
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    proto = [f"viser-v{viser.__version__}"]
    with connect(f"ws://127.0.0.1:{studio.app.server.get_port()}/", subprotocols=proto, open_timeout=10) as ws:
        with pytest.raises(ConnectionClosed) as e:
            for _ in range(1000):
                ws.recv(timeout=5)
        assert e.value.rcvd is not None and e.value.rcvd.code == 1008
    port = int(studio.web.url.rsplit(":", 1)[1])
    with connect(f"ws://127.0.0.1:{port}/viser", subprotocols=proto, open_timeout=10) as ws:
        assert ws.recv(timeout=10)  # the scene comes
