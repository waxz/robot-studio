"""Kinematic analysis with Pinocchio (studio/kinematics.py): DoF, Jacobian, singularities, IK, gravity torques, and
the app's kinematics and IK calls on the built-in backend. A planar two-link arm gives exact answers."""

import socket
import sys
from pathlib import Path

import numpy as np
import pytest

from studio.config import AppConfig, SimulatorConfig
from studio.ik_plugins import solve as ik_solve
from studio.kinematics import Kinematics, target_matrix

pytest.importorskip("pinocchio")
ASSETS = Path(__file__).parent / "assets"
MODELS = Path("~/.cache/robot_studio/models").expanduser()
L1, L2 = 0.5, 0.4

PLANAR = f"""<robot name="planar">
  <link name="base"/>
  <link name="l1"><inertial><origin xyz="{L1 / 2} 0 0"/><mass value="2"/>
    <inertia ixx="0.001" iyy="0.04" izz="0.04" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="l2"><inertial><origin xyz="{L2 / 2} 0 0"/><mass value="1"/>
    <inertia ixx="0.001" iyy="0.013" izz="0.013" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="tip"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/><axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="20" velocity="1"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="{L1} 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.8" upper="2.8" effort="10" velocity="1"/></joint>
  <joint name="tip_fixed" type="fixed"><parent link="l2"/><child link="tip"/><origin xyz="{L2} 0 0"/></joint>
</robot>"""


@pytest.fixture(scope="module")
def planar(tmp_path_factory):
    p = tmp_path_factory.mktemp("planar") / "planar.urdf"
    p.write_text(PLANAR)
    return Kinematics.load(p)


def test_dof_and_jacobian(planar):
    d = planar.dof()
    assert d["nq"] == d["nv"] == d["joints"] == 2 and d["kinds"] == {"hinge": 2}
    assert planar.chain("tip") == ["j1", "j2"]
    q1, q2 = 0.3, 0.9
    a = planar.analyze("tip", {"j1": q1, "j2": q2})
    J = np.asarray(a["jacobian"])
    expect = np.array([[-L1 * np.sin(q1) - L2 * np.sin(q1 + q2), -L2 * np.sin(q1 + q2)],
                       [L1 * np.cos(q1) + L2 * np.cos(q1 + q2), L2 * np.cos(q1 + q2)]])
    assert J[:2] == pytest.approx(expect, abs=1e-9)
    assert J[5] == pytest.approx([1, 1]) and np.abs(J[2:5]).max() < 1e-12  # planar: wz only
    assert a["rank"] == 2 and a["rank_translation"] == 2 and not a["singular"]
    assert a["manipulability_translation"] is not None
    assert a["position"] == pytest.approx([L1 * np.cos(q1) + L2 * np.cos(q1 + q2), L1 * np.sin(q1) + L2 * np.sin(q1 + q2), 0])
    # stretched out: the tip cannot move along the arm
    s = planar.analyze("tip", {"j1": 0.0, "j2": 0.0})
    assert s["rank_translation"] == 1


def test_root_placement(planar):
    root = target_matrix([1, 2, 3], [0, 0, 90])  # the robot turned 90 degrees about z
    a = planar.analyze("tip", {}, root)
    assert a["position"] == pytest.approx([1, 2 + L1 + L2, 3])
    assert np.asarray(a["jacobian"])[0, 0] == pytest.approx(-(L1 + L2))  # world axes


def test_ik(planar):
    """The built-in numerical solver (studio/ik_solvers/numerical.py), through the solver contract."""
    target = target_matrix([0.6, 0.3, 0.0])
    out = ik_solve(planar, "tip", target, {"j1": 0.1, "j2": 0.2}, "num", orientation=False)
    (r,) = out["solutions"]
    assert r["exact"] and r["position_error"] < 1e-4 and out["info"]["starts"] == 1
    assert planar.placement("tip", r["values"])[:3, 3] == pytest.approx([0.6, 0.3, 0.0], abs=1e-4)
    far = ik_solve(planar, "tip", target_matrix([1.5, 0, 0]), {}, "num", orientation=False, options={"restarts": 2})
    (r,) = far["solutions"]
    assert not r["exact"] and r["position_error"] == pytest.approx(1.5 - (L1 + L2), abs=1e-3)
    assert far["info"]["starts"] == 3
    # an orientation the arm can reach: the tip pointing along +y at (0, 0.9)
    pose = target_matrix([0.0, L1 + L2, 0.0], [0, 0, 90])
    (r,) = ik_solve(planar, "tip", pose, {"j1": 0.5, "j2": 0.5}, "num", orientation=True)["solutions"]
    assert r["exact"] and r["rotation_error"] < 1e-3


def test_gravity_matches_static_torques(planar):
    q = {"j1": 0.0, "j2": 0.0}
    planar.model.gravity.linear = np.array([0, -9.81, 0])  # gravity in the arm's plane: -y
    import pinocchio as pin

    tau = pin.computeGeneralizedGravity(planar.model, planar.data, planar.q_of(q))
    assert tau[0] == pytest.approx(9.81 * (2 * L1 / 2 + 1 * (L1 + L2 / 2)))  # m1 g L1/2 + m2 g (L1 + L2/2)
    assert planar.gravity(q, 9.81) == {"j1": pytest.approx(0.0), "j2": pytest.approx(0.0)}  # -z: along the axes


# ---- the app (built-in backend) ----------------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def app():
    from studio.app import StudioApp
    from studio.project import load_project

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    p = load_project(ASSETS / "project.yaml").model_copy(update={"simulator": "builtin"})
    a = StudioApp(cfg, p, ASSETS / "project.yaml", port=_free_port(), verbose=False)
    a.start()
    yield a
    a.close()


def test_app_kinematics(app):
    k = app.kinematics("left", "link1")
    assert k["chain"] == ["hip"] and k["dof"]["joints"] == 1 and k["frame_dof"] == 1
    assert k["tips"] and "link1" in k["tips"]
    # the left arm stands at (0, -0.5, 0.5) with hip at 0.5 rad: the frame's world position comes from the scene
    b = [i for i, x in enumerate(app.scene["bodies"]) if x["name"] == "left/link1"][0]
    assert k["position"] == pytest.approx(np.asarray(app.poses["pos"][b], float), abs=1e-5)
    # 1 kg, CoM 0.15 m below the hip; +0.5 rad about +y swings it to -x: holding needs +m g L sin(0.5)
    assert k["gravity"]["hip"] == pytest.approx(9.81 * 0.15 * np.sin(0.5), abs=1e-6)


def test_app_ik(app):
    cur = app._root_world("right") @ app.kin("right").placement("link1", app._values("right"))
    before = app.q[("right", "hip")]
    # turn link1 by -0.4 rad about y: a pure orientation target (its origin sits on the joint)
    t = cur.copy()
    c, s = np.cos(-0.4), np.sin(-0.4)
    t[:3, :3] = cur[:3, :3] @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    r = app.solve_ik("right", "link1", t, orientation=True, check=False)
    assert r["converged"] and app.q[("right", "hip")] == pytest.approx(before - 0.4, abs=1e-3)
    app.reset_joints()


@pytest.mark.skipif(not (MODELS / "ur_description").exists(), reason="GitHub models not downloaded")
def test_ur5e_ik_and_singularity():
    from studio.urdf.prepare import prepare

    k = Kinematics.load(prepare(MODELS / "ur_description" / "urdf" / "ur.urdf.xacro", {"ur_type": "ur5e", "name": "ur"}).urdf)
    zero = k.analyze("tool0", {})
    assert zero["singular"] and zero["rank"] == 5  # wrist singularity at the zero pose
    rng = np.random.default_rng(3)
    for _ in range(10):
        q = {j["name"]: float(rng.uniform(-2.5, 2.5)) for j in k.joints}
        out = ik_solve(k, "tool0", k.placement("tool0", q), {}, "num", orientation=True)
        assert out["solutions"][0]["exact"]
        every = ik_solve(k, "tool0", k.placement("tool0", q), {}, "all")  # the analytical solver, same contract
        assert 1 <= sum(s["exact"] for s in every["solutions"]) <= 8 and every["info"]["method"] == "closed form"
