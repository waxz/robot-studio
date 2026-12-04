"""Your own IK solvers (studio/ik_plugins.py): the examples, the problem helpers, verification of what a solver
returns, reloading on save, errors, the benchmark and a new solver from the template."""

import socket
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pinocchio")

from studio.ik_plugins import BUILTIN_DIR, Problem, discover, run  # noqa: E402
from studio.kinematics import Kinematics, target_matrix  # noqa: E402

ROBOTS = Path(__file__).parents[1] / "examples" / "robots"
WORLD = Path(__file__).parents[1] / "examples" / "industrial_arms"


@pytest.fixture(scope="module")
def ur5e():
    return Kinematics.load(ROBOTS / "ur5e" / "ur5e.urdf")


def _target(kin, q):
    return kin.placement("tool0", q)


def test_problem_helpers(ur5e):
    q0 = {"shoulder_lift_joint": -1.0, "elbow_joint": 1.2}
    p = Problem(ur5e, "tool0", _target(ur5e, q0), {}, orientation=True)
    assert p.joints[0] == "shoulder_pan_joint" and len(p.joints) == 6
    q = np.array([0.0, -1.0, 1.2, 0.0, 0.0, 0.0])
    assert np.allclose(p.error(q), 0, atol=1e-12)
    J = p.jacobian(q)
    dq = np.array([0.0, 0.0, 0.0, 1e-6, 0.0, 0.0])  # the Jacobian predicts the error change
    assert np.allclose(p.error(q) - p.error(q + dq), J @ dq, atol=1e-10)
    pts, dirs = p.axes(q)
    assert pts.shape == dirs.shape == (6, 3) and np.allclose(np.linalg.norm(dirs, axis=1), 1)
    assert np.all(p.clip(np.full(6, 100.0)) <= p.upper)


@pytest.mark.parametrize("example,orientation", [("dls_example.py", True), ("ccd_example.py", False)])
def test_examples(ur5e, example, orientation):
    rng = np.random.default_rng(2)
    reached = 0
    for _ in range(8):
        q = {n: float(rng.uniform(-2, 2)) for n in ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                                     "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]}
        p = Problem(ur5e, "tool0", _target(ur5e, q), {}, orientation=orientation)
        out = run(BUILTIN_DIR / example, p)
        assert out["error"] is None and out["log"]  # it printed its summary
        reached += bool(out["solutions"] and out["solutions"][0]["exact"])
    assert reached >= 6


def test_reload_errors_and_shapes(tmp_path, ur5e):
    f = tmp_path / "mine.py"
    p = Problem(ur5e, "tool0", _target(ur5e, {}), {}, orientation=True)
    f.write_text("NAME = 'v1'\ndef solve(problem):\n    return problem.seed\n")
    out = run(f, p)
    assert out["solutions"][0]["exact"]  # the seed (zero) is the target here
    time.sleep(0.01)
    f.write_text("NAME = 'v2'\ndef solve(problem):\n    print('hello')\n    raise RuntimeError('boom')\n")
    out = run(f, p)  # reloaded after the edit
    assert "boom" in out["error"] and "hello" in out["log"] and out["solutions"] == []
    f.write_text("def solve(problem):\n    return [0.0, 1.0]\n")
    assert "6 joints" in run(f, p)["error"]
    f.write_text("def solve(problem):\n    return [problem.seed, problem.seed + 0.5, {'elbow_joint': 0.0}]\n")
    out = run(f, p)
    assert len(out["solutions"]) == 3 and out["solutions"][0]["exact"]
    assert sum(s["exact"] for s in out["solutions"]) == 2  # the dict fills the other joints from the seed
    f.write_text("def solve(problem):\n    return None\n")
    assert run(f, p)["solutions"] == []
    (tmp_path / "broken.py").write_text("def solve(:\n")
    listed = {x["name"]: x for x in discover([tmp_path])}
    assert listed["broken"]["error"] and listed["mine"]["error"] is None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_app(tmp_path):
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    path = WORLD / "project.yaml"
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False, workspaces=[tmp_path])
    try:
        app.start()
        new = app.new_ik_solver("My solver")
        assert new == tmp_path / "ik_solvers" / "my_solver.py" and "NAME = 'My solver'" in new.read_text()
        listed = app.ik_solvers()["solvers"]
        assert [x["name"] for x in listed if not x["builtin"]] == ["My solver"]
        sid = f"file:{new}"
        tool = app._root_world("ur5e") @ app.kin("ur5e").placement("tool0", app._values("ur5e"))
        target = target_matrix(tool[:3, 3] + [0.05, 0.05, -0.05], None, tool)
        out = app.ik_plugin("ur5e", "tool0", target, sid)
        assert out["error"] is None and out["solutions"][0]["exact"] and out["solutions"][0]["label"]
        b = app.ik_benchmark("ur5e", "tool0", sid, 10)
        assert b["targets"] == 10 and b["success"] >= 0.8
        assert app.ik_benchmark("ur5e", "tool0", "all", 5)["solutions"] > 1
        with pytest.raises(PermissionError):
            app.ik_plugin("ur5e", "tool0", target, f"file:{tmp_path / 'elsewhere.py'}")
    finally:
        app.close()


def test_builtin_solvers_are_solver_files(ur5e):
    """The built-in solvers live in studio/ik_solvers/ and follow the same contract as yours."""
    from studio.ik_plugins import solver_file

    listed = {x["id"]: x for x in discover([BUILTIN_DIR])}
    assert listed["num"]["kind"] == listed["all"]["kind"] == "builtin"
    assert {x["kind"] for x in listed.values()} == {"builtin", "example"}
    assert solver_file("num") == BUILTIN_DIR.resolve() / "numerical.py"
    assert solver_file("all") == BUILTIN_DIR.resolve() / "analytical.py"
    with pytest.raises(KeyError):
        solver_file("nope")
    q = {"shoulder_lift_joint": -1.0, "elbow_joint": 1.2, "wrist_2_joint": 0.7}
    p = Problem(ur5e, "tool0", _target(ur5e, q), {}, orientation=True)
    p.options["restarts"] = 0
    out = run(solver_file("num"), p)
    assert out["error"] is None and "start(s)" in out["log"] and out["info"]["starts"] == 1
    out = run(solver_file("all"), Problem(ur5e, "tool0", _target(ur5e, q), {}))
    assert out["info"]["family"] == "6R-THREE_INNER_PARALLEL" and len(out["solutions"]) >= 2
    assert all(s["exact"] for s in out["solutions"])
    # continuous joints are not clipped to +-pi (no limits)
    p2 = Problem(ur5e, "tool0", _target(ur5e, {}), {})
    assert np.all(p2.limited)  # UR5e: every joint limited (+-360 / +-180 degrees)


@pytest.mark.parametrize("arm", ["fanuc_lrmate200id/lrmate200id.urdf", "abb_irb1200/irb1200_5_90.urdf",
                                 "kuka_kr6r900/kr6r900sixx.urdf"])
def test_spherical_wrist_example_matches_eaik(arm):
    """docs/ik_solver_guide.md section 4: the subproblem closed form gives EAIK's solution set, and the configuration
    that made the target is among its solutions."""
    from studio.ik_plugins import solve

    k = Kinematics.load(ROBOTS / arm)
    example = f"file:{BUILTIN_DIR / 'spherical_wrist_example.py'}"
    rng = np.random.default_rng(7)
    p = Problem(k, "tool0", np.eye(4), {})
    turn = lambda a: abs((a + np.pi) % (2 * np.pi) - np.pi)  # noqa: E731
    for _ in range(8):
        q = dict(zip(p.joints, p.random(rng)))
        T = k.placement("tool0", q)
        mine = sorted(tuple(np.round(list(s["values"].values()), 5)) for s in solve(k, "tool0", T, {}, example)["solutions"] if s["exact"])
        eaik = sorted(tuple(np.round(list(s["values"].values()), 5)) for s in solve(k, "tool0", T, {}, "all")["solutions"] if s["exact"])
        assert len(mine) == len(eaik) <= 8 and np.allclose(mine, eaik, atol=1e-4)
        assert min(max(turn(v - q[n]) for n, v in zip(p.joints, s)) for s in mine) < 1e-5


def test_offset_wrist_is_a_solver(ur5e):
    """studio/ik_solvers/offset_wrist.py: a solver file (id crx) and what "all" uses for the CRX."""
    from studio.ik_plugins import solve

    assert {x["id"]: x["kind"] for x in discover([BUILTIN_DIR])}["crx"] == "builtin"
    crx = Kinematics.load(ROBOTS / "fanuc_crx10ia" / "crx10ia.urdf")
    T = crx.placement("ee_link", {"J1": 0.3, "J2": 0.8, "J3": -0.4, "J4": 0.5, "J5": 0.9, "J6": -0.2})
    a, b = solve(crx, "ee_link", T, {}, "crx"), solve(crx, "ee_link", T, {}, "all")
    assert sum(s["exact"] for s in a["solutions"]) == sum(s["exact"] for s in b["solutions"]) >= 4
    assert a["info"]["method"] == "1-D search"
    out = solve(ur5e, "tool0", ur5e.placement("tool0", {}), {}, "crx")  # not this layout: no solution, a reason
    assert out["solutions"] == [] and "not an offset-wrist arm" in out["log"]
