"""Isaac worker (USD reader), collision-limited joints, explorer selection. Uses the ANYmal D example."""

import os
import socket
from pathlib import Path

import numpy as np
import pytest

from studio.config import AppConfig, SimulatorConfig
from studio.project import load_project, worker_payload
from studio.worker_client import WorkerClient, WorkerError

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
        assert app.sel == ("link", shank) and app._highlight_nodes, "nothing highlighted"
        assert "Link LF_SHANK" in app.details.content and ("anymal", "LF_KFE") not in app.widgets  # no joint controls
        assert "height:200px;overflow:auto" in app.details.content  # a fixed scroll window
        # the explorer: one list, search and type filter
        # details: what the link connects to, as clickable rows
        rows = dict(app.relations())
        assert rows["Joint"] == [("joint", ("anymal", "LF_KFE"))]
        assert rows["Parent"] == [("link", _body(app.scene, "LF_KFE_drive"))]
        assert ("link", _body(app.scene, "LF_shank_fixed")) in rows["Children"]
        # isolation: only the shank's rigid part stays visible, and it follows the selection
        app.isolate = True
        app._apply_visibility()
        shown = {app._mesh_body[id(h)][1] for h in app.meshes["visual"] if h.visible}
        assert shown and shown <= app._group(shank) and _body(app.scene, "base") not in shown
        app.select_joint("anymal", "LF_KFE")
        shown = {app._mesh_body[id(h)][1] for h in app.meshes["visual"] if h.visible}
        assert app._group(_body(app.scene, "LF_KFE_drive")) & shown  # the joint shows both of its links
        app.isolate = False
        app._apply_visibility()
        assert all(h.visible for h in app.meshes["visual"])
        # the explorer: results as buttons, search and type filter
        app.search.value = ""
        app.type_filter = "All"
        app._render_results()
        assert "◆ anymal" in app.result_labels and len(app.result_labels) == 13  # robots and joints by default
        app.search.value = "kfe"
        app._render_results()
        assert all("KFE" in label for label in app.result_labels) and len(app.result_labels) == 8
        app.type_filter = "Links"
        app.search.value = "lf_shank"
        app._render_results()
        assert app.result_labels == ["▣ LF_SHANK", "▣ LF_shank_fixed"]  # any case
        app.select_joint("anymal", "LF_HAA")
        assert "Joint LF_HAA" in app.details.content and len(app.widgets[("anymal", "LF_HAA")]) == 2
        assert app._ring is not None  # the drag ring sits on the joint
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
        app.select_joint("anymal", "LF_KFE")
        app.move_joint("anymal", "LF_KFE", -1.0)
        assert app.q[("anymal", "LF_KFE")] == pytest.approx(-1.0)
    finally:
        app.close()


@pytest.fixture(scope="module")
def isaac_physx():
    env = {"STUDIO_ISAAC_PHYSX": "1", "OMNI_KIT_ACCEPT_EULA": "YES"}
    with WorkerClient("isaac", ISAAC_PY, start_timeout=900, env=env) as w:
        yield w


@needs_isaac
@needs_mujoco
def test_physx_and_mujoco_agree_on_collision_limits(isaac_physx, mujoco):
    """Same rules (ContactLimits), two contact engines: the stop point and the blocking pair agree."""
    results = {}
    for name, w in (("mujoco", mujoco[0]), ("physx", isaac_physx)):
        scene = _build(w, floor=False)
        assert scene["capabilities"]["collision"], name
        r = w.request({"op": "set_joints", "element": "anymal", "joints": {"LF_HAA": -0.78}, "check": True})
        results[name] = (r["values"]["LF_HAA"], [sorted(p) for p in r["limited"]["LF_HAA"]["contacts"]])
        _build(w)  # with the floor
        r = w.request({"op": "set_joints", "element": "anymal", "joints": {"LF_HAA": -0.78}, "check": True})
        results[name + "_floor"] = r["values"]["LF_HAA"]
    assert results["physx"][0] == pytest.approx(results["mujoco"][0], abs=0.005)
    assert results["physx"][1] == results["mujoco"][1] == [["anymal/LF_HFE_drive", "anymal/base"]]
    assert results["physx_floor"] == pytest.approx(results["mujoco_floor"], abs=0.02)  # about 1 mm at the foot


def test_drag_ring_maps_to_joint_angle():
    """The ring turns about its local x axis = the joint axis; other rotations do not move the joint."""
    from studio.app import axis_frame, ring_delta

    def rot(axis, a):
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k

    joint_axis = np.array([0.3, -0.5, 0.8])
    r0 = axis_frame(joint_axis)
    assert r0[:, 0] == pytest.approx(joint_axis / np.linalg.norm(joint_axis))
    assert ring_delta(r0, rot(joint_axis, 0.4) @ r0, 0, 0, True) == pytest.approx(0.4)
    assert ring_delta(r0, rot(joint_axis, -1.2) @ r0, 0, 0, True) == pytest.approx(-1.2)
    p0 = np.zeros(3)
    assert ring_delta(r0, r0, p0, p0 + 0.05 * r0[:, 0] + 0.2 * r0[:, 1], False) == pytest.approx(0.05)


def _inspect(w, project):
    w.request({"op": "build", "project": worker_payload(project, ASSETS_DIR)})
    return w.request({"op": "inspect"})["report"]


ASSETS_DIR = Path(__file__).parent / "assets"


@needs_mujoco
def test_checks_find_broken_physics(mujoco):
    from studio.project import Project, RobotElement

    w, _ = mujoco
    report = _inspect(w, Project(name="bad", elements=[RobotElement(id="bad", asset="bad_inertia.urdf",
                                                                      base="fixed")]))
    messages = [i["message"] for i in report["issues"]]
    assert any("left_leg / right_leg: masses differ by -23.1%" in m or "right_leg / left_leg" in m for m in messages)
    assert any("denser than steel" in m for m in messages)
    box = next(p for p in report["parts"] if p["name"].endswith("/box"))
    assert box["density"] == pytest.approx(50000, rel=0.01) and box["material"] == "tungsten"


@needs_isaac
@needs_mujoco
def test_checks_agree_between_simulators(mujoco, isaac):
    """ANYmal D: no issues, same robot mass and centre of mass, the same mirrored pairs, from MuJoCo and from USD."""
    reports = {}
    for name, (w, _) in (("mujoco", mujoco), ("isaac", isaac)):
        _build(w)
        reports[name] = w.request({"op": "inspect"})["report"]
    for r in reports.values():
        assert not [i for i in r["issues"] if i["severity"] != "info"], r["issues"]
    a, b = reports["mujoco"]["robots"]["anymal"], reports["isaac"]["robots"]["anymal"]
    assert a["mass"] == pytest.approx(b["mass"], abs=1e-3)
    assert np.allclose(a["com"], b["com"], atol=1e-4)
    assert {(p["a"], p["b"]) for p in a["pairs"]} >= {("anymal/LF_HFE_drive", "anymal/RF_HFE_drive")}
    assert all(abs(p["dmass"]) < 1e-6 for p in a["pairs"] + b["pairs"])


@needs_mujoco
def test_mujoco_refuses_impossible_inertia(mujoco, tmp_path):
    """MuJoCo's compiler rejects a link whose principal moments break the triangle inequality: the studio shows
    its message (the model never loads, so the checks cannot run on it)."""
    from studio.project import Project, RobotElement

    bad = (ASSETS_DIR / "bad_inertia.urdf").read_text().replace(
        '<inertia ixx="0.083" iyy="0.083" izz="0.083"', '<inertia ixx="0.01" iyy="0.01" izz="0.083"')
    f = tmp_path / "rod.urdf"
    f.write_text(bad)
    w, _ = mujoco
    with pytest.raises(WorkerError, match="A \\+ B >= C"):
        w.request({"op": "build", "project": worker_payload(
            Project(name="x", elements=[RobotElement(id="x", asset=str(f), base="fixed")]), None)})
    _build(w)  # leave the shared worker with a scene


def test_analyze_flags_impossible_inertia():
    from studio.workers.inspect import analyze

    body = {"index": 1, "name": "r/rod", "element": "r", "group": 1, "parent": 0, "mass": 0.5,
            "com": [0, 0, 0], "inertia": np.diag([0.001, 0.001, 0.01])}
    report = analyze([body], [], {"r": np.eye(4)})
    assert [i["message"] for i in report["issues"]] == [
        "impossible inertia: 0.001 + 0.001 < 0.01 (triangle inequality)"]
