"""Robot library (studio/library.py): entries with and without robot.yaml, lib:// references in projects shared by
several projects, default xacro arguments, the library as a ROS package root, the panel's API and the CLI."""

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from studio.library import entry, library_dirs, resolve, scan
from studio.project import GroundElement, Project, RobotElement, save_project, worker_payload

ASSETS = Path(__file__).parent / "assets"
EXAMPLES = Path(__file__).parents[1] / "examples"

XACRO = """<?xml version="1.0"?>
<robot name="arm" xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:arg name="length" default="0.3"/>
  <link name="base"><visual><geometry><mesh filename="package://shared_meshes/box.stl"/></geometry></visual></link>
  <link name="tip"/>
  <joint name="j" type="revolute"><parent link="base"/><child link="tip"/><origin xyz="0 0 $(arg length)"/>
    <axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="5" velocity="1"/></joint>
</robot>"""


@pytest.fixture
def ws(tmp_path):
    """A workspace with a robot library (an entry with robot.yaml and xacro defaults, one without, a raw ROS
    package used by the first) and two projects that share the first robot."""
    import trimesh

    lib = tmp_path / "ws" / "robots"
    (lib / "arm" / "urdf").mkdir(parents=True)
    (lib / "arm" / "urdf" / "arm.urdf.xacro").write_text(XACRO)
    (lib / "arm" / "robot.yaml").write_text("name: Test arm\nfile: urdf/arm.urdf.xacro\nbase: fixed\ntip: tip\n"
                                            "xacro_args: {length: 0.5}\n")
    (lib / "plain").mkdir()
    (lib / "plain" / "plain.urdf").write_text((ASSETS / "arm.urdf").read_text())
    (lib / "shared_meshes").mkdir()  # a ROS package in the library, found through package://
    (lib / "shared_meshes" / "package.xml").write_text("<package><name>shared_meshes</name></package>")
    trimesh.creation.box(extents=[0.1, 0.1, 0.1]).export(lib / "shared_meshes" / "box.stl")
    (lib / "empty").mkdir()
    for name, args in (("one", {}), ("two", {"length": "0.8"})):
        (tmp_path / "ws" / name).mkdir()
        save_project(Project(name=name, elements=[GroundElement(id="ground"),
                                                  RobotElement(id="arm", asset="lib://arm", base="fixed",
                                                               xacro_args=args)]),
                     tmp_path / "ws" / name / "project.yaml")
    return tmp_path / "ws"


def test_entries(ws):
    lib = ws / "robots"
    e = entry(lib / "arm")
    assert e["name"] == "Test arm" and e["base"] == "fixed" and e["xacro_args"] == {"length": "0.5"}
    assert e["file"].endswith("urdf/arm.urdf.xacro")
    assert entry(lib / "plain")["file"].endswith("plain.urdf") and entry(lib / "plain")["name"] == "plain"
    assert entry(lib / "empty") is None and entry(lib / "shared_meshes") is None
    assert [x["id"] for x in scan([lib])] == ["arm", "plain"]
    assert library_dirs([ws]) == [lib.resolve()]
    assert library_dirs(None, ws / "one") == [lib.resolve()]  # the robots/ next to the project's folder
    assert resolve("lib://plain", [lib])["file"].endswith("plain.urdf")
    assert resolve("lib://arm/urdf/arm.urdf.xacro", [lib])["file"].endswith("arm.urdf.xacro")
    with pytest.raises(FileNotFoundError, match="not in the library"):
        resolve("lib://nope", [lib])
    with pytest.raises(FileNotFoundError, match="no file"):
        resolve("lib://arm/missing.urdf", [lib])


def test_projects_share_a_robot(ws):
    from studio.project import load_project
    from studio.urdf.model import RobotModel

    tips = {}
    for name in ("one", "two"):
        payload = worker_payload(load_project(ws / name / "project.yaml"), ws / name)
        el = next(e for e in payload["elements"] if e["type"] == "robot")
        assert el["source_asset"] == "lib://arm" and Path(el["asset"]).suffix == ".urdf"  # prepared
        m = RobotModel.load(el["asset"])
        tips[name] = m.fk({})[m.index["tip"]][2, 3]
        assert not [w for w in m.warnings if "not found" in w]  # package://shared_meshes found in the library
    assert tips == {"one": pytest.approx(0.5), "two": pytest.approx(0.8)}  # entry default, project override


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_app_library(ws):
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    path = ws / "one" / "project.yaml"
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[ws])
    try:
        app.start()
        assert app.scene is not None, app.error
        lib = app.library()
        assert [r["id"] for r in lib["robots"]] == ["arm", "plain"] and lib["used"] == ["lib://arm"]
        app.edit({"action": "add", "kind": "robot", "asset": "lib://plain", "base": "fixed", "name": "plain"})
        added = app.project.elements[-1]
        assert added.id == "plain" and added.base == "fixed" and added.pose.pos == (0, 0, 0)
        assert app.scene["elements"]["plain"]["mass"] == pytest.approx(8.0)
        app.edit({"action": "update", "id": "plain", "changes": {"asset": "lib://nope"}})
        assert app.scene is None and "not in the library" in app.error["message"]  # reported, not a crash
        app.undo()
        assert app.scene is not None
    finally:
        app.close()


def test_cli(ws):
    r = subprocess.run([sys.executable, "-m", "studio.cli", "robots", str(ws), "--json"], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert [e["id"] for e in json.loads(r.stdout)] == ["arm", "plain"]
    r = subprocess.run([sys.executable, "-m", "studio.cli", "check", str(ws / "robots" / "arm"), "--json"],
                       capture_output=True, text=True, timeout=120)
    rep = json.loads(r.stdout)
    assert rep["model"]["args"] == {"length": "0.5"} and "shared_meshes" in rep["model"]["packages"]
    assert r.returncode == 1 and any(i["category"] == "mass" for i in rep["issues"])  # the test arm's massless tip


def test_example_library():
    """Every folder in examples/robots is an entry, whatever is there (a checkout may hold local models too), and
    the ones the repository ships are among them."""
    entries = {e["id"]: e for e in scan([EXAMPLES / "robots"])}
    folders = {p.name for p in (EXAMPLES / "robots").iterdir() if p.is_dir() and not p.name.startswith((".", "_"))}
    assert set(entries) == folders
    assert {"anymal_d", "fanuc_crx10ia", "fanuc_lrmate200id", "abb_irb1200", "kuka_kr6r900", "ur5e",
            "franka_fr3"} <= set(entries)
    assert {k: e["error"] for k, e in entries.items() if e["error"]} == {}
    for project in ("anymal_d", "industrial_arms"):
        text = (EXAMPLES / project / "project.yaml").read_text()
        assert "lib://" in text and ".urdf" not in text.split("elements:")[1]
