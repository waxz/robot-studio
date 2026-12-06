"""M2: props and generated shapes, physics settings per simulator, and project editing (undo, save, open).

Worker and app tests need a MuJoCo venv (studio.toml's, or STUDIO_TEST_MUJOCO_PYTHON). The Isaac test starts Isaac Sim
with PhysX, which takes minutes: it runs only with STUDIO_TEST_ISAAC_PHYSX=1 (and ~/.venv-isaac or
STUDIO_TEST_ISAAC_PYTHON).
"""

import os
import shutil
import socket
from pathlib import Path

import numpy as np
import pytest

from studio.config import AppConfig, SimulatorConfig
from studio.editing import apply_edit, new_element, quat_to_rpy_deg, unique_id
from studio.project import Project, load_project, worker_payload
from studio.worker_client import WorkerClient
from studio.workers.shapes import expand, rpy_quat

ASSETS = Path(__file__).parent / "assets"
from _env import MUJOCO_PY  # noqa: E402  (STUDIO_TEST_MUJOCO_PYTHON, else studio.toml's)
ISAAC_PY = Path(os.environ.get("STUDIO_TEST_ISAAC_PYTHON", "~/.venv-isaac/bin/python")).expanduser()
needs_mujoco = pytest.mark.skipif(not MUJOCO_PY.exists(), reason=f"no MuJoCo venv at {MUJOCO_PY}")
needs_isaac_physx = pytest.mark.skipif(not (ISAAC_PY.exists() and os.environ.get("STUDIO_TEST_ISAAC_PHYSX")),
                                       reason="Isaac with PhysX: set STUDIO_TEST_ISAAC_PHYSX=1")


def _world() -> Project:
    """Ground, stairs climbing +x from x = 1, a dynamic box above the first step, a static ball."""
    return Project.model_validate({"name": "props", "elements": [
        {"id": "ground", "type": "ground"},
        {"id": "stairs", "type": "generator", "kind": "stairs", "pose": {"pos": [1.0, 0, 0]}},
        {"id": "box", "type": "prop", "shape": "box", "size": [0.2, 0.2, 0.2], "dynamic": True, "mass": 2.0,
         "pose": {"pos": [1.15, 0, 0.6]}},
        {"id": "ball", "type": "prop", "shape": "sphere", "size": [0.1, 0, 0], "pose": {"pos": [-1, 0, 0.1]}}]})


# ---- shapes and edits (no simulator) --------------------------------------------------------------------------
def test_expand_shapes():
    stairs = expand({"id": "s", "type": "generator", "kind": "stairs", "params": {"steps": 3},
                     "pose": {"pos": [1, 0, 0], "rpy_deg": [0, 0, 90]}})
    assert [s["name"] for s in stairs] == ["s/stairs0", "s/stairs1", "s/stairs2"]
    assert stairs[2]["size"] == pytest.approx([0.3, 1.5, 0.45])
    assert stairs[1]["pos"] == pytest.approx([1.0, 0.45, 0.15])  # yaw 90: the stairs climb along +y
    ramp = expand({"id": "r", "type": "generator", "kind": "ramp", "params": {"angle_deg": 30}})[0]
    assert ramp["pos"][2] > 0 and not ramp["dynamic"]
    (box,) = expand({"id": "b", "type": "prop", "shape": "box", "size": [1, 2, 3], "dynamic": True, "mass": 3})
    assert box["mass"] == 3 and box["dynamic"] and box["rgba"][3] == 1.0


def test_rpy_round_trip():
    for rpy in ([0, 0, 0], [10, -20, 30], [-170, 45, 90], [0, 0, -135]):
        assert quat_to_rpy_deg(rpy_quat(rpy)) == pytest.approx(rpy, abs=1e-3)


def test_edits():
    p = _world()
    assert unique_id("box", ["box"]) == "box1" and unique_id("box1", ["box", "box1"]) == "box2"
    p1 = apply_edit(p, {"action": "add", "kind": "box"})
    assert p1.elements[-1].id == "box1" and p1.elements[-1].pose.pos[2] == pytest.approx(0.15)  # resting on the floor
    assert len(p.elements) == 4  # the original is untouched (undo keeps it)
    p2 = apply_edit(p1, {"action": "update", "id": "box1", "changes": {"pose": {"pos": [0, 1, 2]}, "dynamic": True}})
    e = p2.elements[-1]
    assert e.pose.pos == (0, 1, 2) and e.pose.rpy_deg == (0, 0, 0) and e.dynamic  # deep merge: rpy kept
    p3 = apply_edit(p2, {"action": "update", "id": "stairs", "changes": {"params": {"steps": 3}}})
    assert p3.elements[1].params == {"steps": 3}
    p4 = apply_edit(p3, {"action": "update", "id": "stairs", "changes": {"kind": "wall"}})
    assert p4.elements[1].kind == "wall" and p4.elements[1].params == {}  # stairs numbers do not carry over
    p5 = apply_edit(p4, {"action": "duplicate", "id": "ball"})
    assert [x.id for x in p5.elements][-3:] == ["ball", "ball1", "box1"]
    p6 = apply_edit(p5, {"action": "remove", "id": "ball1"})
    assert "ball1" not in [x.id for x in p6.elements]
    p7 = apply_edit(p6, {"action": "physics", "simulator": "mujoco", "changes": {"timestep": 0.001}})
    assert p7.physics.mujoco.timestep == 0.001 and p7.physics.isaac.dt == 0.005
    p8 = apply_edit(p7, {"action": "project", "changes": {"name": "renamed", "simulator": "isaac"}})
    assert p8.name == "renamed" and p8.simulator == "isaac"
    p9 = apply_edit(p8, {"action": "update", "id": "box1", "changes": {"id": "crate"}})
    assert p9.elements[-1].id == "crate"


@pytest.mark.parametrize("edit", [
    {"action": "update", "id": "box", "changes": {"mass": -1}},
    {"action": "update", "id": "box", "changes": {"size": [1, 2]}},
    {"action": "update", "id": "box", "changes": {"id": "ball"}},  # duplicate id
    {"action": "update", "id": "box", "changes": {"type": "robot"}},
    {"action": "update", "id": "nope", "changes": {}},
    {"action": "physics", "simulator": "mujoco", "changes": {"integrator": "leapfrog"}},
    {"action": "add", "kind": "robot"},  # no asset
    {"action": "add", "kind": "teapot"},
    {"action": "fly"},
])
def test_bad_edits_raise(edit):
    with pytest.raises(ValueError):
        apply_edit(_world(), edit)


def test_new_element_defaults():
    for kind in ("box", "sphere", "cylinder", "capsule", "stairs", "ramp", "wall", "ground"):
        e = new_element(kind, [])
        Project.model_validate({"name": "x", "elements": [e]})
    assert new_element("sphere", [])["pose"]["pos"][2] == pytest.approx(0.15)
    assert new_element("capsule", [])["pose"]["pos"][2] == pytest.approx(0.23)


# ---- MuJoCo worker ------------------------------------------------------------------------------------------------
@needs_mujoco
def test_mujoco_props_and_physics_settings():
    p = apply_edit(_world(), {"action": "physics", "simulator": "mujoco", "changes": {"timestep": 0.0025}})
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        scene = w.request({"op": "build", "project": worker_payload(p, ASSETS)})["scene"]
        assert scene["physics"]["timestep"] == pytest.approx(0.0025)
        names = [b["name"] for b in scene["bodies"]]
        el = scene["elements"]
        assert el["stairs"]["type"] == "generator" and len(el["stairs"]["bodies"]) == 6 and el["stairs"]["mass"] == 0
        assert el["box"]["mass"] == pytest.approx(2.0) and el["ball"]["mass"] == 0  # static: no mass counted
        box = names.index("box/box")
        r = w.request({"op": "step", "n": 800})
        assert r["poses"]["pos"][box][2] == pytest.approx(0.25, abs=0.01)  # on the first step (0.15 + 0.1)
        assert w.request({"op": "reset"})["poses"]["pos"][box][2] == pytest.approx(0.6)
        report = w.request({"op": "inspect"})["report"]
        assert not report["robots"]  # props are not checked


# ---- the app: edit, undo, save, open -----------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@needs_mujoco
def test_app_editing(tmp_path):
    from studio.app import StudioApp

    src = tmp_path / "a"
    src.mkdir()
    shutil.copy(ASSETS / "project.yaml", src / "project.yaml")
    shutil.copy(ASSETS / "arm.urdf", src / "arm.urdf")
    cfg = AppConfig(simulators={"mujoco": SimulatorConfig(python=str(MUJOCO_PY)), "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(src / "project.yaml"), src / "project.yaml", port=_free_port(), verbose=False)
    try:
        app.start()
        n0 = len(app.scene["bodies"])
        app.edit({"action": "add", "kind": "stairs"})
        assert app.scene["elements"]["stairs"]["type"] == "generator"
        assert len(app.scene["bodies"]) == n0 + 6
        assert app.sel == ("robot", "stairs") and app._gizmo is not None  # the new element is selected, with a handle
        state = app.state()
        assert state["project"]["dirty"] and state["project"]["undo"] == 1
        assert any(e["id"] == "stairs" and e["type"] == "generator" for e in state["elements"])
        part = app.scene["elements"]["stairs"]["bodies"][2]
        app.select(("link", part))
        assert app.sel == ("robot", "stairs")  # a click on one step selects the stairs
        app.edit({"action": "update", "id": "stairs", "changes": {"pose": {"pos": [2, 0, 0]}}})
        assert app.poses["pos"][part][0] == pytest.approx(2 + 0.75)
        app.undo()
        assert app.poses["pos"][part][0] == pytest.approx(1.5 + 0.75) and app.state()["project"]["redo"] == 1
        app.redo()
        assert app.poses["pos"][part][0] == pytest.approx(2.75)
        with pytest.raises(ValueError):
            app.edit({"action": "update", "id": "stairs", "changes": {"friction": -1}})
        assert app.state()["project"]["undo"] == 2  # a refused edit changes nothing

        out = tmp_path / "b" / "project.yaml"
        app.save(str(out))  # another folder: the robot asset is rewritten relative to it
        assert not app.dirty and app.project_path == out.resolve()
        again = load_project(out)
        assert [e.id for e in again.elements][-1] == "stairs"
        assert (out.parent / again.elements[1].asset).resolve() == (src / "arm.urdf").resolve()

        app.open(str(src))  # the original file: no stairs
        assert "stairs" not in app.scene["elements"] and app.state()["project"]["undo"] == 0
        app.open(str(out.parent))
        assert app.scene["total_mass"] == pytest.approx(16.0)  # the arms, found through the rewritten paths
    finally:
        app.close()


# ---- Isaac (PhysX) ------------------------------------------------------------------------------------------------
@needs_isaac_physx
def test_isaac_props():
    env = {"STUDIO_ISAAC_PHYSX": "1", "OMNI_KIT_ACCEPT_EULA": "YES"}
    p = apply_edit(_world(), {"action": "physics", "simulator": "isaac", "changes": {"dt": 0.004}})
    with WorkerClient("isaac", ISAAC_PY, start_timeout=900, env=env) as w:
        scene = w.request({"op": "build", "project": worker_payload(p, ASSETS)}, timeout=900)["scene"]
        assert scene["physics"]["timestep"] == pytest.approx(0.004)
        names = [b["name"] for b in scene["bodies"]]
        assert len(scene["elements"]["stairs"]["bodies"]) == 6
        box = names.index("box/box")
        r = w.request({"op": "step", "n": 400})
        assert r["poses"]["pos"][box][2] == pytest.approx(0.25, abs=0.01) and not r["unstable"]
        assert np.isfinite(r["poses"]["pos"]).all()
        assert w.request({"op": "reset"})["poses"]["pos"][box][2] == pytest.approx(0.6)
        assert len(w.request({"op": "body_mesh", "body": box})["faces"]) == 12


@needs_mujoco
def test_joint_target_while_playing():
    """While the physics plays, selecting a joint and moving it sets its target; the hold drives the joint there."""
    import time

    from studio.app import StudioApp

    cfg = AppConfig(simulators={"mujoco": SimulatorConfig(python=str(MUJOCO_PY)), "isaac": SimulatorConfig()})
    path = Path(__file__).parents[1] / "examples" / "anymal_d" / "project.yaml"
    from studio.project import ControllerRef

    project = load_project(path).model_copy(update={"simulator": "mujoco", "controllers": [ControllerRef(use="joint_hold")]})
    app = StudioApp(cfg, project, path, port=_free_port(), verbose=False)  # the joint hold: a controller to add
    key = ("anymal", "LF_KFE")
    try:
        app.start()
        app.play()
        time.sleep(1.5)  # landed and standing
        app.select(("joint", key))
        assert app.sel == ("joint", key)
        q0 = app.q[key]
        assert app.move_joint(*key, q0 - 0.5).get("target")
        time.sleep(2.0)
        assert app.sim["playing"]
        assert app.q[key] == pytest.approx(q0 - 0.5, abs=0.2)  # a PD under load: it settles near the target
    finally:
        app.close()


@needs_mujoco
def test_play_is_locked_to_the_wall_clock(tmp_path):
    """Playing at 1x the simulated time follows the wall clock (a controller beside it, a PLC, sees real seconds): a
    slow frame is made up in the next ones; at 2x twice as fast; the speed asked for and the speed measured."""
    import time

    from studio.app import StudioApp

    cfg = AppConfig(simulators={"mujoco": SimulatorConfig(python=str(MUJOCO_PY)), "isaac": SimulatorConfig()})
    project = Project.model_validate({"name": "clock", "simulator": "mujoco", "elements": [
        {"id": "ground", "type": "ground"},
        {"id": "b", "type": "generator", "kind": "belt", "params": {"length": 3.0, "speed": 1.0}}]})
    app = StudioApp(cfg, project, None, port=_free_port(), verbose=False)
    try:
        app.start()
        for speed in (1.0, 2.0):
            app.set_sim(realtime=speed)
            app.play()
            w0, s0 = time.monotonic(), app.sim["time"]
            time.sleep(0.5)
            app._step_debt = 0.0
            stall = time.monotonic()
            with app._move_lock:  # a slow frame: the loop waits 0.2 s for the worker
                time.sleep(0.2)
            assert time.monotonic() - stall >= 0.2
            time.sleep(2.3)
            w1, s1 = time.monotonic(), app.sim["time"]
            app.pause()
            assert (s1 - s0) / (w1 - w0) == pytest.approx(speed, rel=0.03), (speed, (s1 - s0) / (w1 - w0))
            assert app.sim["slips"] == 0
    finally:
        app.close()


def test_comments_become_fields_and_survive_a_save(tmp_path):
    """YAML comments are lost when the studio writes a project: a hand-written file's comments become fields the first
    time it is read (the top block: the description; above an element or at the end of its line: its note; elsewhere:
    the description, with the section), and those fields are saved and read back."""
    path = tmp_path / "project.yaml"
    path.write_text("""# A test line.
# Two lines of it.
schema_version: 1
name: notes
physics:
  # finer steps
  mujoco: {timestep: 0.002}
elements:
  - {id: ground, type: ground}
  # the main belt
  - {id: belt, type: generator, kind: belt, params: {length: 2.0}}  # 2 m
  - id: box
    type: prop
    shape: box
    pose: {pos: [0, 0, 0.5]}  # dropped from 0.5 m
""")
    p = load_project(path)
    assert p.description == "A test line.\nTwo lines of it.\n\n(physics) finer steps"
    notes = {e.id: e.note for e in p.elements}
    assert notes == {"ground": "", "belt": "the main belt\n2 m", "box": "dropped from 0.5 m"}
    p = apply_edit(p, {"action": "project", "changes": {"description": "Edited.\nIn the panel."}})
    p = apply_edit(p, {"action": "update", "id": "ground", "changes": {"note": "the floor"}})
    from studio.project import save_project

    save_project(p, path)
    text = path.read_text()
    assert "#" not in text and "description: |-" in text and "note: the floor" in text
    q = load_project(path)
    assert q.description == "Edited.\nIn the panel." and {e.id: e.note for e in q.elements}["belt"] == "the main belt\n2 m"
    assert {e.id: e.note for e in q.elements}["ground"] == "the floor"


@needs_isaac_physx
def test_isaac_builds_a_line_without_robots():
    """A conveyor line (no robot, no dynamic prop: nothing moves in PhysX) builds and steps; it used to fail building
    the contact view of nothing. The material flow is MuJoCo's: a warning says the line does not run here."""
    env = {"STUDIO_ISAAC_PHYSX": "1", "OMNI_KIT_ACCEPT_EULA": "YES"}
    p = Project.model_validate({"name": "line", "elements": [
        {"id": "ground", "type": "ground"},
        {"id": "belt_1", "type": "generator", "kind": "belt", "params": {"length": 2.0}},
        {"id": "eye_1", "type": "generator", "kind": "ir_sensor", "pose": {"pos": [1.0, 0, 0]}}]})
    with WorkerClient("isaac", ISAAC_PY, start_timeout=900, env=env) as w:
        scene = w.request({"op": "build", "project": worker_payload(p, ASSETS)}, timeout=900)["scene"]
        msgs = [x["message"] for x in scene["warnings"]]
        assert any("no material flow" in m and "belt_1" in m for m in msgs), msgs
        r = w.request({"op": "step", "n": 20})
        assert not r["unstable"] and np.isfinite(r["poses"]["pos"]).all()
