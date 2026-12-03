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


def _inspect(w, project, frame_name: str, normal: str = "y"):
    scene = w.request({"op": "build", "project": worker_payload(project, ASSETS_DIR)})["scene"]
    frame = [b["name"] for b in scene["bodies"]].index(frame_name)
    return w.request({"op": "inspect", "mirror": {"frame": frame, "normal": normal, "tolerance": 0.025}})["report"]


ASSETS_DIR = Path(__file__).parent / "assets"


@needs_mujoco
def test_checks_find_broken_physics(mujoco):
    from studio.project import Project, RobotElement

    w, _ = mujoco
    project = Project(name="bad", elements=[RobotElement(id="bad", asset="bad_inertia.urdf", base="fixed")])
    report = _inspect(w, project, "bad/base")
    messages = [i["message"] for i in report["issues"]]
    assert "mirror right_leg / left_leg: masses differ by +23.1%" in messages  # paired by geometry, not by name
    box = next(v for v in report["links"].values() if v["name"] == "bad/box")
    assert max(box["inertia_ratio"]) < 0.25 and any("× a uniform solid of its shape" in m for m in messages)
    legs = report["mirror"]["pairs"]
    assert len(legs) == 1 and {legs[0]["a"], legs[0]["b"]} == {"bad/left_leg", "bad/right_leg"}
    # the same robot mirrored about its y-z plane instead: the legs are not mirror images there
    report = _inspect(w, project, "bad/base", normal="x")
    assert not report["mirror"]["pairs"]
    _build(w)


@needs_isaac
@needs_mujoco
def test_checks_agree_between_simulators(mujoco, isaac):
    """ANYmal D: no warnings, the same links, mass, centre of mass and mirror pairs, from MuJoCo and from the USD."""
    reports = {}
    for name, (w, _) in (("mujoco", mujoco), ("isaac", isaac)):
        scene = _build(w)
        base = [b["name"] for b in scene["bodies"]].index("anymal/base")
        reports[name] = w.request({"op": "inspect", "mirror": {"frame": base, "normal": "y", "tolerance": 0.025}})[
            "report"]
    for r in reports.values():
        assert not [i for i in r["issues"] if i["severity"] != "info"], r["issues"]
    a, b = reports["mujoco"], reports["isaac"]
    assert a["robots"]["anymal"]["mass"] == pytest.approx(b["robots"]["anymal"]["mass"], abs=1e-3)
    assert np.allclose(a["robots"]["anymal"]["com"], b["robots"]["anymal"]["com"], atol=1e-4)
    pairs = [{frozenset((p["a"], p["b"])) for p in r["mirror"]["pairs"]} for r in (a, b)]
    assert pairs[0] == pairs[1] and len(pairs[0]) == 15
    unmatched = [{u["name"] for u in r["mirror"]["unmatched"]} for r in (a, b)]
    assert unmatched[0] == unmatched[1] and "anymal/boxi_payload" in unmatched[0]  # Boxi's CoM is 19 mm off
    boxi = next(v for v in a["links"].values() if v["name"] == "anymal/boxi_payload")
    assert boxi["shapes"] > 0 and boxi["com_inside"] and 0.5 < min(boxi["inertia_ratio"])  # checked on its own


@needs_mujoco
def test_mujoco_refuses_impossible_inertia(mujoco, tmp_path):
    """MuJoCo's compiler rejects a link whose principal moments break the triangle inequality: the studio shows
    its message (the model never loads, so the checks cannot run on it)."""
    from studio.project import Project, RobotElement

    bad = (ASSETS_DIR / "bad_inertia.urdf").read_text().replace(
        '<inertia ixx="0.00002" iyy="0.00002" izz="0.00002"', '<inertia ixx="0.00001" iyy="0.00001" izz="0.0001"')
    assert bad != (ASSETS_DIR / "bad_inertia.urdf").read_text()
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
    messages = [i["message"] for i in report["issues"]]
    assert "impossible inertia: 0.001 + 0.001 < 0.01 (triangle inequality)" in messages
    assert "0.5 kg without any geometry" in messages
