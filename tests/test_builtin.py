"""The studio without a simulator: ROS packages without ROS, xacro, the URDF model, FCL contacts, the built-in worker,
and `studio check`. Needs only the studio's own venv (yourdfpy, python-fcl, xacro, trimesh).

A small ROS workspace is written for the tests: a package whose folder name differs from its name, a second package
used through $(find), xacro arguments, package:// meshes, a COLLADA mesh in inches. The open-source models from
GitHub (tools/models.yaml) are checked only when they are already in ~/.cache/robot_studio/models.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from studio.urdf.collision import CollisionScene
from studio.urdf.model import RobotModel
from studio.urdf.packages import PackageIndex
from studio.urdf.prepare import prepare
from studio.worker_client import WorkerClient, WorkerError

ASSETS = Path(__file__).parent / "assets"
MODELS = Path("~/.cache/robot_studio/models").expanduser()

XACRO = """<?xml version="1.0"?>
<robot name="demo" xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:arg name="arm_length" default="0.4"/>
  <xacro:property name="L" value="$(arg arm_length)"/>
  <xacro:include filename="$(find demo_common)/urdf/macros.xacro"/>
  <link name="base">
    <inertial><mass value="5"/><inertia ixx="0.05" iyy="0.05" izz="0.05" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="package://demo_description/meshes/base.stl"/></geometry></visual>
    <collision><geometry><mesh filename="package://demo_description/meshes/base.stl"/></geometry></collision>
  </link>
  <xacro:arm name="arm" parent="base" length="${L}"/>
  <link name="finger_a"><inertial><mass value="0.1"/><inertia ixx="1e-5" iyy="1e-5" izz="1e-5" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="finger_b"><inertial><mass value="0.1"/><inertia ixx="1e-5" iyy="1e-5" izz="1e-5" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="finger_a_joint" type="prismatic"><parent link="arm"/><child link="finger_a"/><origin xyz="0 0 ${L}"/>
    <axis xyz="0 1 0"/><limit lower="0" upper="0.04" effort="10" velocity="1"/></joint>
  <joint name="finger_b_joint" type="prismatic"><parent link="arm"/><child link="finger_b"/><origin xyz="0 0 ${L}"/>
    <axis xyz="0 -1 0"/><limit lower="0" upper="0.04" effort="10" velocity="1"/><mimic joint="finger_a_joint"/></joint>
</robot>
"""

MACROS = """<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:macro name="arm" params="name parent length">
    <link name="${name}">
      <inertial><origin xyz="0 0 ${length/2}"/><mass value="1"/>
        <inertia ixx="${length*length/12}" iyy="${length*length/12}" izz="0.0005" ixy="0" ixz="0" iyz="0"/></inertial>
      <visual><origin xyz="0 0 ${length/2}"/><geometry><box size="0.05 0.05 ${length}"/></geometry>
        <material name="orange"><color rgba="1 0.5 0 1"/></material></visual>
      <collision><origin xyz="0 0 ${length/2}"/><geometry><box size="0.05 0.05 ${length}"/></geometry></collision>
    </link>
    <joint name="${name}_joint" type="revolute"><parent link="${parent}"/><child link="${name}"/>
      <origin xyz="0 0 0.05"/><axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="10" velocity="1"/></joint>
  </xacro:macro>
</robot>
"""


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    """A colcon-like workspace: src/demo_robot (package demo_description) and src/common (package demo_common)."""
    import trimesh

    root = tmp_path_factory.mktemp("ws")
    desc = root / "src" / "demo_robot"
    common = root / "src" / "common"
    for d in (desc / "urdf", desc / "meshes", common / "urdf"):
        d.mkdir(parents=True)
    (desc / "package.xml").write_text("<package format='3'><name>demo_description</name></package>")
    (common / "package.xml").write_text("<package format='3'>\n  <name>  demo_common </name>\n</package>")
    (common / "urdf" / "macros.xacro").write_text(MACROS)
    (desc / "urdf" / "demo.urdf.xacro").write_text(XACRO)
    trimesh.creation.box(extents=[0.3, 0.2, 0.1]).export(desc / "meshes" / "base.stl")
    (root / "build").mkdir()
    (root / ".git").mkdir()  # the workspace is a repository: the model's neighbourhood
    return root


# ---- packages, xacro -------------------------------------------------------------------------------------------
def test_package_index(ws, monkeypatch):
    model = ws / "src" / "demo_robot" / "urdf" / "demo.urdf.xacro"
    monkeypatch.delenv("ROS_PACKAGE_PATH", raising=False)
    monkeypatch.delenv("AMENT_PREFIX_PATH", raising=False)
    idx = PackageIndex(model)
    assert idx.find("demo_description") == ws / "src" / "demo_robot"  # by package.xml name, not folder name
    assert idx.find("demo_common") == ws / "src" / "common"
    assert idx.resolve("package://demo_description/meshes/base.stl", model.parent).exists()
    with pytest.raises(FileNotFoundError, match="ros_nowhere"):
        idx.require("ros_nowhere")
    # the same packages through the ROS environment, from a model elsewhere
    lone = ws.parent / "lone.urdf"
    lone.write_text("<robot name='x'/>")
    monkeypatch.setenv("ROS_PACKAGE_PATH", str(ws / "src"))
    assert PackageIndex(lone).find("demo_common") == ws / "src" / "common"
    monkeypatch.delenv("ROS_PACKAGE_PATH")
    share = ws.parent / "install_prefix" / "share" / "demo_installed"
    share.mkdir(parents=True, exist_ok=True)
    (share / "package.xml").write_text("<package><name>demo_installed</name></package>")
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(share.parents[1]))
    assert PackageIndex(lone).find("demo_installed") == share
    assert PackageIndex(lone, extra=[ws / "src"]).find("demo_description") == ws / "src" / "demo_robot"


def test_prepare_xacro(ws):
    model = ws / "src" / "demo_robot" / "urdf" / "demo.urdf.xacro"
    p = prepare(model, {"arm_length": "0.6"})
    assert p.xacro and not p.missing and set(p.packages) == {"demo_description", "demo_common"}
    text = p.urdf.read_text()
    assert "package://" not in text and str(ws / "src" / "demo_robot" / "meshes" / "base.stl") in text
    m = RobotModel.load(p.urdf)
    assert m.fk({})[m.index["finger_a"]][2, 3] == pytest.approx(0.05 + 0.6)  # the argument reached the macro
    assert prepare(model).urdf != p.urdf  # another argument, another prepared file
    with pytest.raises(ValueError, match="xacro"):
        bad = ws / "src" / "demo_robot" / "urdf" / "bad.urdf.xacro"
        bad.write_text(XACRO.replace("$(find demo_common)", "$(find no_such_pkg)"))
        prepare(bad)


def test_missing_mesh_reported(tmp_path):
    u = tmp_path / "r.urdf"
    u.write_text("<robot name='r'><link name='a'><visual><geometry><mesh filename='package://ghost/m.stl'/></geometry>"
                 "</visual><visual><geometry><mesh filename='gone.stl'/></geometry></visual></link></robot>")
    p = prepare(u)
    assert [m[0] for m in p.missing] == ["package://ghost/m.stl", "gone.stl"]


# ---- model, contacts ---------------------------------------------------------------------------------------------
def test_model_kinematics_and_mimic(ws):
    m = RobotModel.load(prepare(ws / "src" / "demo_robot" / "urdf" / "demo.urdf.xacro").urdf)
    assert [j.name for j in m.movable] == ["arm_joint", "finger_a_joint"]  # finger_b mimics finger_a
    assert m.total_mass() == pytest.approx(6.2)
    T = m.fk({"arm_joint": np.pi / 2, "finger_a_joint": 0.03})
    # arm rotated +90 deg about y: its tip (0, 0, 0.4) goes to (0.4, 0, 0) above the joint
    assert T[m.index["finger_a"]][:3, 3] == pytest.approx([0.4, 0.03, 0.05])
    assert T[m.index["finger_b"]][:3, 3] == pytest.approx([0.4, -0.03, 0.05])
    vis = m.geometry("visual")
    assert any(look.rgba == (1, 0.5, 0, 1) for _, _, look in vis)


def test_collada_unit(tmp_path):
    """COLLADA files in inches (KUKA's KR 210 visuals): the unit is applied, as ROS tools do."""
    import trimesh

    from studio.urdf.looks import collada_unit

    dae = tmp_path / "inch.dae"
    trimesh.creation.box(extents=[10, 10, 10]).export(dae)
    text = dae.read_text()
    assert "<asset>" in text and "<unit" not in text
    dae.write_text(text.replace("<asset>", '<asset><unit meter="0.0254" name="inch"/>', 1))
    assert collada_unit(dae) == pytest.approx(0.0254)
    u = tmp_path / "r.urdf"
    u.write_text(f"<robot name='r'><link name='a'><visual><geometry><mesh filename='{dae}'/></geometry></visual></link></robot>")
    (_, mesh, _), = RobotModel.load(u).geometry("visual")
    assert mesh.extents == pytest.approx([0.254] * 3)


def test_contacts():
    s = CollisionScene()
    t = np.eye(4)
    s.add_primitive(1, "box", (1, 1, 1))
    s.add_primitive(2, "sphere", (0.3,))
    s.add_ground()
    s.finish()
    t2 = np.eye(4)
    t2[:3, 3] = [0.7, 0, 2]
    t1 = np.eye(4)
    t1[2, 3] = 0.4  # the box sinks 0.1 into the floor
    got = s.query({1: t1, 2: t2})
    assert got[(0, 1)] == pytest.approx(0.1, abs=1e-6) and (1, 2) not in got
    t2[2, 3] = 0.4
    assert s.query({1: t1, 2: t2})[(1, 2)] == pytest.approx(0.1, abs=1e-6)
    s.groups = {1: 1, 2: 1}  # one rigid part: never in contact with itself
    assert (1, 2) not in s.query({1: t1, 2: t2})


# ---- the worker (subprocess, the studio's own python) ------------------------------------------------------------
@pytest.fixture(scope="module")
def builtin():
    from studio.project import load_project, worker_payload

    with WorkerClient("builtin", sys.executable) as w:
        scene = w.request({"op": "build", "project": worker_payload(load_project(ASSETS / "project.yaml"), ASSETS)})["scene"]
        yield w, scene


def test_builtin_scene(builtin):
    w, scene = builtin
    assert scene["simulator"] == "builtin" and scene["total_mass"] == pytest.approx(16.0)
    assert scene["capabilities"] == {**scene["capabilities"], "collision": True, "physics": False}
    names = [b["name"] for b in scene["bodies"]]
    assert {"left/base", "left/sensor", "left/link1", "right/sensor"} <= set(names)
    sensor = scene["bodies"][names.index("right/sensor")]
    assert sensor["group"] == names.index("right/base")  # welded by a fixed joint
    hip = next(j for j in scene["elements"]["left"]["joints"] if j["name"] == "hip")
    assert hip["value"] == pytest.approx(0.5) and hip["range"] == [-1.5, 1.5]
    with pytest.raises(WorkerError, match="physics"):
        w.request({"op": "step", "n": 1})


def test_builtin_checked_move(builtin):
    w, scene = builtin
    r = w.request({"op": "set_joints", "element": "right", "joints": {"hip": 1.0}, "check": True})
    assert r["collision_checked"] and r["values"]["hip"] < 0.3 and r["limited"]["hip"]["contacts"]  # the test arm's
    free = w.request({"op": "free_range", "element": "right", "joint": "hip"})               # link meets its sensor
    assert free["collision_checked"] and free["hi"] < 0.3
    r = w.request({"op": "set_joints", "element": "right", "joints": {"hip": 1.0}, "check": False})
    assert r["values"]["hip"] == 1.0
    w.request({"op": "reset"})
    report = w.request({"op": "inspect", "mirror": None})["report"]
    assert set(report["robots"]) == {"left", "right"}


def test_builtin_agrees_with_mujoco(builtin):
    mujoco_py = Path(os.environ.get("STUDIO_TEST_MUJOCO_PYTHON", "~/.venv-robot/bin/python")).expanduser()
    if not mujoco_py.exists():
        pytest.skip("no MuJoCo venv")
    from studio.project import load_project, worker_payload

    w, scene = builtin
    w.request({"op": "reset"})
    with WorkerClient("mujoco", mujoco_py) as m:
        ms = m.request({"op": "build", "project": worker_payload(load_project(ASSETS / "project.yaml"), ASSETS)})["scene"]
    assert ms["total_mass"] == pytest.approx(scene["total_mass"])
    a = dict(zip([b["name"] for b in scene["bodies"]], np.asarray(scene["poses"]["pos"])))
    b = dict(zip([b["name"] for b in ms["bodies"]], np.asarray(ms["poses"]["pos"])))
    for name in a:
        if name in b and name != "world":
            assert a[name] == pytest.approx(b[name], abs=1e-9), name


# ---- studio check ------------------------------------------------------------------------------------------------
def _check(*args) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-m", "studio.cli", "check", *map(str, args)], capture_output=True, text=True,
                       timeout=300)
    return r.returncode, r.stdout + r.stderr


def test_check_cli(ws, tmp_path):
    code, out = _check(ws / "src" / "demo_robot" / "urdf" / "demo.urdf.xacro", "--arg", "arm_length:=0.5", "--json")
    assert code == 0, out
    r = json.loads(out)
    assert r["model"]["dof"] == 2 and r["model"]["mimic"] == 1 and r["model"]["xacro"]
    assert r["model"]["packages"].keys() == {"demo_description", "demo_common"}
    code, out = _check(ASSETS / "bad_inertia.urdf", "--mirror-frame", "base", "--html", tmp_path / "r.html")
    assert code == 0 and "box" in out and "30" in out  # inertia far off, the mirror pair 30 % apart: warnings
    assert (tmp_path / "r.html").read_text().startswith("<!doctype html>")
    broken = tmp_path / "broken.urdf"
    broken.write_text("""<robot name='b'>
      <link name='a'><inertial><mass value='1'/><inertia ixx='1' iyy='1' izz='1' ixy='0' ixz='0' iyz='0'/></inertial></link>
      <link name='b'><visual><geometry><mesh filename='big.stl' scale='1 1 1'/></geometry></visual></link>
      <joint name='j' type='revolute'><parent link='a'/><child link='b'/><axis xyz='0 0 1'/>
        <limit lower='1' upper='-1' effort='0' velocity='1'/></joint></robot>""")
    import trimesh

    trimesh.creation.box(extents=[300, 50, 50]).export(tmp_path / "big.stl")  # millimetres
    code, out = _check(broken, "--json")
    assert code == 1
    issues = {(i["category"], i["severity"]) for i in json.loads(out)["issues"]}
    assert {("joints", "error"), ("joints", "warning"), ("mass", "error"), ("geometry", "warning")} <= issues


@pytest.mark.skipif(not (MODELS / "ur_description").exists(), reason="GitHub models not downloaded "
                                                                       "(tools/validate_models.py)")
def test_github_models():
    from studio.urdf.validate import validate

    ur = validate(MODELS / "ur_description" / "urdf" / "ur.urdf.xacro", {"ur_type": "ur5e", "name": "ur"})
    assert ur["model"]["mass"] == pytest.approx(21.7) and ur["model"]["dof"] == 6 and not ur["summary"]["error"]
    if (MODELS / "kuka_experimental").exists():
        kr = validate(MODELS / "kuka_experimental" / "kuka_kr210_support" / "urdf" / "kr210l150.xacro")
        assert not [i for i in kr["issues"] if i["category"] == "geometry"]  # inch COLLADA visuals scaled


# ---- physical properties: density, static torques ----------------------------------------------------------------
def test_static_torques_and_density(builtin):
    """The test arm's link (1 kg, CoM 0.15 m from the hip): hanging 0, horizontal m g L; MuJoCo-free."""
    w, scene = builtin
    w.request({"op": "reset"})
    for q, expect in ((0.0, 0.0), (np.pi / 2, 9.81 * 0.15), (-np.pi / 2, -9.81 * 0.15)):
        w.request({"op": "set_joints", "element": "right", "joints": {"hip": q}})
        rep = w.request({"op": "inspect", "gravity": 9.81})["report"]
        (t,) = [x for x in rep["torques"] if x["element"] == "right"]
        assert t["torque"] == pytest.approx(expect, abs=1e-9) and t["carried_mass"] == pytest.approx(1.0)
        assert t["effort"] == 50 and t["load"] == pytest.approx(abs(expect) / 50)
    rep = w.request({"op": "inspect", "gravity": 9.81, "efforts": {}})["report"]
    assert rep["gravity"] == 9.81
    base = next(v for k, v in rep["links"].items() if v["name"] == "right/base")
    assert base["density"] > 0 and base["volume"] > 0
    w.request({"op": "reset"})


def test_torque_and_density_issues():
    from studio.workers.inspect import analyze

    import trimesh

    cube = trimesh.creation.box(extents=[0.1, 0.1, 0.1])  # 1 L
    bodies = [{"index": 1, "name": "r/base", "element": "r", "group": 1, "parent": 0, "mass": 30.0,
               "com": [0, 0, 0], "inertia": np.eye(3) * 30 * 0.01 / 6},  # 30 t/m3: impossible
              {"index": 2, "name": "r/arm", "element": "r", "group": 2, "parent": 1, "mass": 2.0,
               "com": [0.5, 0, 0], "inertia": np.eye(3) * 1e-3}]
    shapes = [{"body": 1, "mesh": cube}]
    joints = [{"element": "r", "name": "j", "type": "hinge", "body": 2, "anchor": [0, 0, 0], "axis": [0, 1, 0],
               "effort": 5.0}]
    rep = analyze(bodies, shapes, {}, joints=joints, gravity=10.0)
    (t,) = rep["torques"]
    assert t["torque"] == pytest.approx(-10.0) and t["load"] == pytest.approx(2.0)  # m g L = 2 * 10 * 0.5
    cats = {(i["category"], i["severity"]) for i in rep["issues"]}
    assert ("torque", "error") in cats and ("mass", "error") in cats
    assert rep["links"][1]["density"] == pytest.approx(30000)


def test_submit_collect_keeps_order(builtin):
    """The play loop's pipeline (WorkerClient.submit/collect): a request() sent while a submitted one is still out
    gets its own reply, and collect() still gets the submitted one's."""
    w, _ = builtin
    w.submit({"op": "ping"})
    assert w.submitted
    mid = w.request({"op": "ping"})
    mid2 = w.request({"op": "ping"})  # a second one in between: the kept reply stays kept
    got = w.collect()
    assert mid["ok"] and mid2["ok"] and got["ok"] and not w.submitted
    with pytest.raises(WorkerError):
        w.collect()  # nothing out
    w.submit({"op": "no_such_op"})
    with pytest.raises(WorkerError):
        w.submit({"op": "ping"})  # one at a time
    with pytest.raises(WorkerError):
        w.collect()  # the worker's error, raised here
    assert w.request({"op": "ping"})["ok"]
