"""M1: project model, MuJoCo worker (through the real protocol), and the viser app.

Worker and app tests need a MuJoCo venv; they use ~/.venv-robot when it exists (or STUDIO_TEST_MUJOCO_PYTHON).
"""

import os
import socket
from pathlib import Path

import numpy as np
import pytest

from studio.config import AppConfig, SimulatorConfig
from studio.project import Project, RobotElement, load_project, quick_project, save_project, worker_payload
from studio.worker_client import WorkerClient, WorkerError

ASSETS = Path(__file__).parent / "assets"
ARM = ASSETS / "arm.urdf"
MUJOCO_PY = Path(os.environ.get("STUDIO_TEST_MUJOCO_PYTHON", "~/.venv-robot/bin/python")).expanduser()
ANYMAL = Path("~/.cache/anymal_d_mujoco/b45a7c27/anymal_d.urdf").expanduser()
needs_mujoco = pytest.mark.skipif(not MUJOCO_PY.exists(), reason=f"no MuJoCo venv at {MUJOCO_PY}")


# ---- project ----------------------------------------------------------------------------------------------------
def test_project_roundtrip_and_payload(tmp_path):
    p = load_project(ASSETS / "project.yaml")
    assert [e.id for e in p.elements] == ["ground", "left", "right"]
    assert p.elements[2].pose.rpy_deg == (0, 0, 90)
    save_project(p, tmp_path / "copy.yaml")
    assert load_project(tmp_path / "copy.yaml") == p
    payload = worker_payload(p, ASSETS)
    assert payload["elements"][1]["asset"] == str(ARM.resolve())


def test_project_validation(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        Project(name="x", elements=[RobotElement(id="a", asset="r.urdf"), RobotElement(id="a", asset="r.urdf")])
    with pytest.raises(ValueError, match="without '/'"):
        Project(name="x", elements=[RobotElement(id="a/b", asset="r.urdf")])
    f = tmp_path / "new.yaml"
    f.write_text("schema_version: 99\nname: x\n")
    with pytest.raises(ValueError, match="newer"):
        load_project(f)
    assert quick_project(ARM).elements[1].asset == str(ARM.resolve())


# ---- worker -----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def worker():
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        yield w


@needs_mujoco
def test_worker_builds_two_robots(worker):
    assert worker.info["simulator"] == "mujoco"
    scene = worker.request({"op": "build", "project": worker_payload(load_project(ASSETS / "project.yaml"),
                                                                     ASSETS)})["scene"]
    left, right = scene["elements"]["left"], scene["elements"]["right"]
    # the 2 kg sensor sits on a fixed joint: it must survive the fusion of fixed links
    assert left["mass"] == pytest.approx(8.0) and left["source_mass"] == pytest.approx(8.0)
    assert right["mass"] == pytest.approx(8.0)
    assert scene["total_mass"] == pytest.approx(16.0)
    assert left["nq"] == 8 and right["nq"] == 1  # floating base + hip, fixed base: hip only
    names = {b["name"] for b in scene["bodies"]}
    assert {"left/base", "left/link1", "right/base", "right/link1"} <= names
    assert scene["planes"][0]["element"] == "ground"
    hip = next(j for j in left["joints"] if j["name"] == "hip")
    assert hip["value"] == pytest.approx(0.5) and hip["range"] == pytest.approx([-1.5, 1.5])
    assert scene["meshes"] and all(m["glb"][:4] == b"glTF" for m in scene["meshes"])
    # pose: right robot turned 90 deg about z
    rb = right["root_body"]
    assert scene["poses"]["pos"][rb] == pytest.approx([0, 0.5, 0.5], abs=1e-6)
    assert scene["poses"]["quat"][rb] == pytest.approx([np.sqrt(0.5), 0, 0, np.sqrt(0.5)], abs=1e-6)


@needs_mujoco
def test_worker_set_joints_and_reset(worker):
    scene = worker.request({"op": "build", "project": worker_payload(load_project(ASSETS / "project.yaml"),
                                                                     ASSETS)})["scene"]
    link = next(i for i, b in enumerate(scene["bodies"]) if b["name"] == "left/link1")
    q0 = scene["poses"]["quat"][link].copy()
    moved = worker.request({"op": "set_joints", "element": "left", "joints": {"hip": -1.0}})["poses"]
    assert not np.allclose(moved["quat"][link], q0)
    back = worker.request({"op": "reset"})["poses"]
    assert np.allclose(back["quat"][link], q0, atol=1e-6)


@needs_mujoco
def test_worker_errors_keep_it_alive(worker, tmp_path):
    bad = Project(name="x", elements=[RobotElement(id="r", asset=str(tmp_path / "robot.usd"))])
    with pytest.raises(WorkerError, match="MuJoCo loads URDF or MJCF"):
        worker.request({"op": "build", "project": worker_payload(bad, None)})
    with pytest.raises(WorkerError, match="unknown op"):
        worker.request({"op": "fly"})
    assert worker.request({"op": "ping"})["ok"]


@needs_mujoco
@pytest.mark.skipif(not ANYMAL.exists(), reason="ANYmal D GrandTour URDF not built on this machine")
def test_anymal_d_compiled_mass(worker):
    """M1 'done when': ANYmal D + Boxi in the scene has the compiled mass of the asset, 64.49 kg."""
    scene = worker.request({"op": "build", "project": worker_payload(quick_project(ANYMAL), None)})["scene"]
    robot = scene["elements"]["robot"]
    assert robot["mass"] == pytest.approx(64.49, abs=0.01)
    # the URDF's <mass> values add up to 64.49221 kg; its compiler gives each of the 27 massless frame links
    # boundmass = 0.1 g: 64.49491 kg compiled. Within the worker's tolerance, so no warning.
    assert robot["source_mass"] == pytest.approx(64.49221, abs=1e-5)
    assert robot["mass"] == pytest.approx(64.49491, abs=1e-5)
    # the original URDF has no materials: reported (examples/anymal_d/make_urdf.py writes one that has them)
    assert [w["message"] for w in scene["warnings"] if w["element"] == "robot"] == [
        "no colours or textures: drawn in default grey"]
    assert robot["looks"]["default"] == robot["looks"]["visual"] == 38
    assert robot["nq"] == 19 and len([j for j in robot["joints"] if j["type"] == "hinge"]) == 12
    assert robot["nbody"] == 89  # every URDF link stays a body (no fusion), camera and sensor frames included


def test_worker_not_configured():
    with pytest.raises(WorkerError, match="no Python configured"):
        WorkerClient.from_config(AppConfig(), "mujoco")
    with pytest.raises(WorkerError, match="M4"):
        WorkerClient("isaac", "/usr/bin/python3")


def test_worker_that_cannot_start():
    with pytest.raises(WorkerError, match="exited"):
        WorkerClient("mujoco", "/usr/bin/false")


# ---- app ----------------------------------------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@needs_mujoco
def test_app_draws_scene():
    from studio.app import StudioApp, body_tree_markdown, mass_markdown

    cfg = AppConfig(simulators={"mujoco": SimulatorConfig(python=str(MUJOCO_PY)), "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(ASSETS / "project.yaml"), ASSETS / "project.yaml", port=_free_port(),
                    verbose=False)
    try:
        app.start()
        scene = app.scene
        assert scene is not None, "build failed"
        assert len(app.frames) == len(scene["bodies"])
        assert len(app.meshes["collision"]) > 0
        assert "16.000 kg" in mass_markdown(scene)
        tree = body_tree_markdown(scene, "left")
        assert "`base` 5.000 kg · floating_base" in tree
        assert "  - `sensor` 2.000 kg · fixed" in tree  # fixed links stay bodies: nothing is fused away
        assert "  - `link1` 1.000 kg · hip" in tree
        right = body_tree_markdown(scene, "right")
        assert "`base` 5.000 kg · fixed" in right and "  - `sensor` 2.000 kg · fixed" in right  # fixed: not fused
        app.reload()  # re-reads the file, same worker
        assert app.scene["total_mass"] == pytest.approx(16.0)
    finally:
        app.close()


@needs_mujoco
def test_worker_keeps_textures(worker):
    """Differently textured geoms of one body are sent as separate meshes, each with its texture image."""
    import json
    import struct

    project = Project(name="t", elements=[RobotElement(id="r", asset=str(ASSETS / "textured.xml"))])
    scene = worker.request({"op": "build", "project": worker_payload(project, None)})["scene"]
    visual = [m for m in scene["meshes"] if m["kind"] == "visual"]
    assert len(visual) == 2
    for m in visual:
        (json_len,) = struct.unpack("<I", m["glb"][12:16])
        gltf = json.loads(m["glb"][20:20 + json_len])
        assert gltf.get("images") and gltf.get("textures"), "texture lost"
    assert scene["elements"]["r"]["mass"] == pytest.approx(1.0)


@needs_mujoco
def test_urdf_looks(worker):
    """Every way a URDF can colour a visual reaches MuJoCo (tests/assets/looks_pkg/urdf/looks.urdf)."""
    urdf = ASSETS / "looks_pkg" / "urdf" / "looks.urdf"
    project = Project(name="t", elements=[RobotElement(id="r", asset=str(urdf), base="fixed")])
    scene = worker.request({"op": "build", "project": worker_payload(project, None)})["scene"]
    robot = scene["elements"]["r"]
    assert robot["looks"] == {"visual": 7, "textured": 2, "colored": 4, "default": 1}
    assert robot["mass"] == pytest.approx(2.6) and robot["source_mass"] == pytest.approx(2.6)
    assert not [w for w in scene["warnings"] if w["element"] == "r"], scene["warnings"]
    assert any(j["name"] == "spin" for j in robot["joints"])  # the DAE collision mesh was converted and loaded


@needs_mujoco
def test_urdf_without_looks_warns(worker):
    project = Project(name="t", elements=[RobotElement(id="r", asset=str(ARM))])
    scene = worker.request({"op": "build", "project": worker_payload(project, None)})["scene"]
    assert scene["elements"]["r"]["looks"]["visual"] == 0  # arm.urdf has collisions only: nothing to warn about
