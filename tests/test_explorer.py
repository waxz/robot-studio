"""Isaac worker (USD reader), collision-limited joints, explorer selection. Uses the ANYmal D example."""

import os
import socket
from pathlib import Path

import numpy as np
import pytest

from studio.config import AppConfig, SimulatorConfig
from studio.project import load_project, worker_payload
from studio.worker_client import WorkerClient

EXAMPLE = Path(__file__).parents[1] / "examples" / "anymal_d" / "project.yaml"
MUJOCO_PY = Path(os.environ.get("STUDIO_TEST_MUJOCO_PYTHON", "~/.venv-robot/bin/python")).expanduser()
ISAAC_PY = Path(os.environ.get("STUDIO_TEST_ISAAC_PYTHON", "~/.venv-isaac/bin/python")).expanduser()
needs_mujoco = pytest.mark.skipif(not MUJOCO_PY.exists(), reason=f"no MuJoCo venv at {MUJOCO_PY}")
needs_isaac = pytest.mark.skipif(not ISAAC_PY.exists(), reason=f"no Isaac venv at {ISAAC_PY}")
POSE = {"LF_HAA": 0.2, "LF_HFE": 0.5, "LF_KFE": -1.0}


def _project(simulator: str = "mujoco", floor: bool = True):
    """The example, with the simulator chosen here (the file's own setting may be either)."""
    p = load_project(EXAMPLE)
    elements = p.elements if floor else [e for e in p.elements if e.type != "ground"]
    return p.model_copy(update={"simulator": simulator, "elements": elements})


def _build(w, floor: bool = True):
    payload = worker_payload(_project(w.simulator, floor), EXAMPLE.parent)
    return w.request({"op": "build", "project": payload})["scene"]


def _body(scene, name):
    return next(i for i, b in enumerate(scene["bodies"]) if b["name"] == f"anymal/{name}")


@pytest.fixture(scope="module")
def mujoco():
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        yield w, _build(w)


@pytest.fixture(scope="module")
def isaac():
    with WorkerClient("isaac", ISAAC_PY) as w:
        yield w, _build(w)


@needs_isaac
def test_isaac_reads_anymal(isaac):
    w, scene = isaac
    robot = scene["elements"]["anymal"]
    assert robot["mass"] == pytest.approx(64.49221, abs=1e-5)
    assert robot["looks"] == {"visual": 64, "textured": 37, "colored": 26, "default": 1}  # as in MuJoCo
    assert not scene["warnings"], scene["warnings"]  # includes: joint frames reproduce the authored pose
    assert len(robot["joints"]) == 12 and scene["capabilities"]["collision"] is False
    assert scene["poses"]["pos"][robot["root_body"]] == pytest.approx([0, 0, 0.69], abs=1e-6)


@needs_isaac
@needs_mujoco
def test_isaac_and_mujoco_agree_on_kinematics(isaac, mujoco):
    """The same joint angles put the foot in the same place: URDF -> MuJoCo and URDF -> USD joint frames."""
    feet = []
    for w, scene in (mujoco, isaac):
        w.request({"op": "reset"})
        poses = w.request({"op": "set_joints", "element": "anymal", "joints": POSE})["poses"]
        feet.append(poses["pos"][_body(scene, "LF_FOOT")])
    assert np.abs(feet[0] - feet[1]).max() < 1e-5, feet
    assert np.abs(feet[0] - [0.0, 0.0, 0.0]).max() > 0.1  # it did move somewhere real


@needs_mujoco
def test_collision_limits_a_joint(mujoco):
    """Self-collision: without the floor (which stops this move first: the feet hang 1.2 cm above it)."""
    w, _ = mujoco
    _build(w, floor=False)
    r = w.request({"op": "set_joints", "element": "anymal", "joints": {"LF_HAA": -0.78}, "check": True})
    reached = r["values"]["LF_HAA"]
    assert -0.70 < reached < -0.60  # stopped by the base before the joint limit (-0.785)
    assert ["anymal/LF_HFE_drive", "anymal/base"] in [sorted(p) for p in r["limited"]["LF_HAA"]["contacts"]]
    free = w.request({"op": "free_range", "element": "anymal", "joint": "LF_HAA"})
    assert free["lo"] == pytest.approx(reached, abs=0.02)
    unchecked = w.request({"op": "set_joints", "element": "anymal", "joints": {"LF_HAA": -0.78}})
    assert unchecked["values"]["LF_HAA"] == pytest.approx(-0.78) and not unchecked["limited"]


@needs_mujoco
def test_floor_blocks_a_foot(mujoco):
    w, _ = mujoco
    _build(w)
    r = w.request({"op": "set_joints", "element": "anymal", "joints": {"LF_KFE": 1.2}, "check": True})
    assert r["values"]["LF_KFE"] < 0.3  # the foot reaches the floor long before 1.2 rad
    assert ["anymal/LF_FOOT", "world"] in [sorted(p) for p in r["limited"]["LF_KFE"]["contacts"]]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@needs_mujoco
def test_explorer_selection_and_joint_move():
    from studio.app import StudioApp

    cfg = AppConfig(simulators={"mujoco": SimulatorConfig(python=str(MUJOCO_PY)), "isaac": SimulatorConfig()})
    app = StudioApp(cfg, _project("mujoco", floor=False), EXAMPLE, port=_free_port(), verbose=False)
    try:
        app.start()
        shank = _body(app.scene, "LF_SHANK")
        app.select_body(shank)  # as a click in the 3D view does
        assert app.sel_joint == ("anymal", "LF_KFE")
        assert app._highlight_nodes, "nothing highlighted"
        assert "Body `LF_SHANK`" in app.details.content and "Joint `LF_KFE`" in app.details.content
        app.select_joint("anymal", "LF_HAA")
        app.move_joint("anymal", "LF_HAA", -0.78)  # collision check is on by default
        assert app.q[("anymal", "LF_HAA")] > -0.70
        assert "stopped" in app.details.content and "base" in app.details.content
        degrees = [h.value for h in app.widgets[("anymal", "LF_HAA")]]
        assert all(v == pytest.approx(np.degrees(app.q[("anymal", "LF_HAA")]), abs=0.01) for v in degrees)
    finally:
        app.close()


@needs_isaac
def test_app_with_isaac():
    """Switching the project to simulator: isaac works (it was 'no worker for simulator isaac')."""
    from studio.app import StudioApp

    project = _project("isaac")
    cfg = AppConfig(simulators={"mujoco": SimulatorConfig(), "isaac": SimulatorConfig(python=str(ISAAC_PY))})
    app = StudioApp(cfg, project, EXAMPLE, port=_free_port(), verbose=False)
    try:
        app.start()
        assert app.scene is not None and app.scene["simulator"] == "isaac"
        assert not app.can_collide and app.cb_check.disabled
        app.select_body(_body(app.scene, "LF_SHANK"))
        assert app.sel_joint == ("anymal", "LF_KFE")
        app.move_joint("anymal", "LF_KFE", -1.0)
        assert app.q[("anymal", "LF_KFE")] == pytest.approx(-1.0)
    finally:
        app.close()
