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
MUJOCO_PY = Path(os.environ.get("STUDIO_TEST_MUJOCO_PYTHON", "~/.venv-robot/bin/python")).expanduser()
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
    def __init__(self, simulator: str, python: Path, floor: bool = True):
        from studio.app import StudioApp
        from studio.web import StudioWeb

        p = load_project(EXAMPLE)
        elements = p.elements if floor else [e for e in p.elements if e.type != "ground"]
        project = p.model_copy(update={"simulator": simulator, "elements": elements})
        sims = {"mujoco": SimulatorConfig(), "isaac": SimulatorConfig()}
        sims[simulator] = SimulatorConfig(python=str(python))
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
                                     {"Content-Type": "application/json"})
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
    assert studio.get("/api/config")["viser_port"] == studio.app.server.get_port()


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
    assert studio.post("/api/mirror", {"frame": base, "normal": "y", "tolerance": 0.025})["mirror"]["frame"] == base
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
