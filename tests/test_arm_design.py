"""Arm design (studio/arm_design.py) on the vendored industrial arms (the library examples/robots, the world examples/industrial_arms): axis geometry, DH
parameters against the published ones, kinematic families, analytical IK (EAIK) checked with Pinocchio, and the
vendoring tool."""

import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pinocchio")
pytest.importorskip("eaik")

from studio.arm_design import ArmDesign  # noqa: E402
from studio.kinematics import Kinematics  # noqa: E402

ARMS = Path(__file__).parents[1] / "examples" / "robots"  # the robot library
WORLD = Path(__file__).parents[1] / "examples" / "industrial_arms"


def _design(folder, urdf, frame="tool0"):
    return ArmDesign(Kinematics.load(ARMS / folder / urdf), frame)


@pytest.mark.parametrize("folder,urdf,dh", [
    # published values (mm): a1, a2, a3, d4, d6
    ("fanuc_lrmate200id", "lrmate200id.urdf", (50, 330, 35, 335, 80)),
    ("abb_irb1200", "irb1200_5_90.urdf", (0, 448, 42, 451, 82)),
    ("kuka_kr6r900", "kr6r900sixx.urdf", (25, 455, 35, 420, 80)),
])
def test_industrial_layout(folder, urdf, dh):
    d = _design(folder, urdf)
    rows = d.dh()
    a = [abs(1000 * r["a"]) for r in rows]
    dd = [abs(1000 * r["d"]) for r in rows]
    assert (a[1], a[2], a[3], dd[3], dd[5]) == pytest.approx(dh, abs=0.5)
    kinds = [p["kind"] for p in d.pairs()]
    assert kinds[1] == "parallel" and kinds[3] == kinds[4] == "intersecting"  # axes 2 || 3; wrist axes meet
    assert d.wrist()["spherical"]
    f = d.family()
    assert f["family"] == "6R-SPHERICAL_SECOND_TWO_PARALLEL" and f["closed_form"] and f["spherical_wrist"]


def test_ur5e_layout():
    d = _design("ur5e", "ur5e.urdf")
    kinds = [p["kind"] for p in d.pairs()]
    assert kinds[1:3] == ["parallel", "parallel"]  # axes 2 || 3 || 4
    assert not d.wrist()["spherical"] and d.wrist()["residual"] > 0.04
    f = d.family()
    assert f["family"] == "6R-THREE_INNER_PARALLEL" and f["closed_form"]
    rows = d.dh()
    assert (1000 * rows[2]["a"], 1000 * rows[3]["a"]) == pytest.approx((425, 392.2), abs=0.5)


def test_fr3_is_redundant():
    d = _design("franka_fr3", "fr3.urdf", "fr3_hand_tcp")
    assert len(d.joints) == 7 and any("redundant" in f for f in d.features())
    f = d.family()
    assert f["closed_form"] and f["held"] == "fr3_joint7" and not f["spherical_wrist"]


@pytest.mark.parametrize("folder,urdf,frame", [("fanuc_lrmate200id", "lrmate200id.urdf", "tool0"),
                                               ("ur5e", "ur5e.urdf", "tool0"),
                                               ("franka_fr3", "fr3.urdf", "fr3_hand_tcp")])
def test_all_solutions_are_exact(folder, urdf, frame):
    d = _design(folder, urdf, frame)
    rng = np.random.default_rng(1)
    for _ in range(5):
        q = d._random(rng)
        T = d.kin.placement(frame, q)
        sols = d.solve_all(T)
        exact = [s for s in sols if s["exact"]]
        assert exact, "the configuration that made the target must be among the solutions"
        for s in exact:
            got = d.kin.placement(frame, s["values"])
            assert np.linalg.norm(got[:3, 3] - T[:3, 3]) < 1e-9
        if len(d.joints) == 6:
            assert len(exact) <= 8
        # the original configuration is one of them, for a 6-axis arm (modulo a turn: a joint with a range over
        # 360 degrees, like FANUC's J6, reaches the same pose at q and q - 2 pi; one of them is listed)
        if len(d.joints) == 6:
            turn = lambda a: abs((a + np.pi) % (2 * np.pi) - np.pi)  # noqa: E731
            assert min(max(turn(s["values"][n] - q[n]) for n in d.joints) for s in exact) < 1e-6


def test_benchmark():
    b = _design("abb_irb1200", "irb1200_5_90.urdf").benchmark(10)
    assert b["analytical"]["success"] == 1.0 and b["analytical"]["error_mm"] < 1e-6
    assert b["numerical"]["success"] >= 0.8 and b["analytical"]["ms"] < b["numerical"]["ms"]


# ---- the app on the example world ------------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_example_world():
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    path = WORLD / "project.yaml"
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False)
    try:
        app.start()
        assert app.scene is not None, app.error
        robots = [e for e, x in app.scene["elements"].items() if x["type"] == "robot"]
        assert len(robots) == 6
        for eid in robots:  # every arm starts in the same task pose: tool 0.45 m ahead, 0.45 m up
            frame = app._tips(eid)[0]
            k = app.kinematics(eid, frame)
            base = app._root_world(eid)[:3, 3]
            assert np.asarray(k["position"]) - base == pytest.approx([0.45, 0.0, 0.45], abs=1e-3), eid
        sols = app.ik_all("abb_irb1200", "tool0", np.asarray(app.kinematics("abb_irb1200", "tool0")["world"]))
        assert sum(s["exact"] and s["within_limits"] for s in sols) >= 2
        app.set_joint_values("abb_irb1200", sols[-1]["values"], check=False)
        app.show_axis_lines("kuka_kr6r900", "tool0")
        assert len(app._axis_nodes) == 2  # the axes and the wrist centre
        arms = app.compare_arms(5)
        assert {a["element"] for a in arms} == set(robots) and all("benchmark" in a for a in arms)
    finally:
        app.close()


def test_vendor_tool(tmp_path):
    """A model from a ROS-like package becomes a self-contained folder that loads without the package."""
    pkg = tmp_path / "src" / "demo_desc"
    (pkg / "meshes").mkdir(parents=True)
    (pkg / "urdf").mkdir()
    (pkg / "package.xml").write_text("<package><name>demo_description</name><license>BSD</license></package>")
    import trimesh

    trimesh.creation.box(extents=[0.1, 0.1, 0.1]).export(pkg / "meshes" / "b.stl")
    (pkg / "urdf" / "r.urdf").write_text("<robot name='r'><link name='a'><visual><geometry>"
                                         "<mesh filename='package://demo_description/meshes/b.stl'/></geometry></visual></link></robot>")
    out = tmp_path / "vendored"
    r = subprocess.run([sys.executable, str(Path(__file__).parents[1] / "tools" / "vendor_model.py"),
                        str(pkg / "urdf" / "r.urdf"), str(out), "--name", "r"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = (out / "r.urdf").read_text()
    assert "meshes/demo_description/meshes/b.stl" in text and "package://" not in text
    assert (out / "meshes" / "demo_description" / "meshes" / "b.stl").exists()
    assert "BSD" in (out / "SOURCE.md").read_text()
    import yaml

    meta = yaml.safe_load((out / "robot.yaml").read_text())  # a robot library entry
    assert meta["file"] == "r.urdf" and meta["license"] == "BSD"
    import shutil

    shutil.rmtree(tmp_path / "src")  # without the package it still loads
    from studio.urdf.prepare import prepare

    assert not prepare(out / "r.urdf").missing


def test_crx_offset_wrist():
    """FANUC CRX-10iA: no spherical wrist and no closed form; the 1-D search finds every solution (4, 8, 12 or 16),
    each exact, and always the configuration that made the target."""
    d = _design("fanuc_crx10ia", "crx10ia.urdf", "ee_link")
    kinds = [p["kind"] for p in d.pairs()]
    assert kinds == ["intersecting", "parallel", "intersecting", "intersecting", "intersecting"]  # J2 || J3
    w = d.wrist()
    assert not w["spherical"] and w["residual"] == pytest.approx(0.075, abs=1e-6)  # J4-5 and J5-6 points 150 mm apart
    f = d.family()
    assert not f["closed_form"] and f["solver"] == "1D search"
    rows = d.dh()
    assert 1000 * rows[2]["a"] == pytest.approx(540) and abs(1000 * rows[3]["d"]) == pytest.approx(540)
    assert abs(1000 * rows[4]["d"]) == pytest.approx(150)  # the wrist offset
    rng = np.random.default_rng(5)
    turn = lambda a: abs((a + np.pi) % (2 * np.pi) - np.pi)  # noqa: E731
    for _ in range(15):
        q = d._random(rng)
        T = d.kin.placement("ee_link", q)
        sols = [s for s in d.solve_all(T) if s["exact"]]
        assert len(sols) in (4, 8, 12, 16)
        assert all(s["position_error"] < 1e-9 and s["rotation_error"] < 1e-9 for s in sols)
        assert min(max(turn(s["values"][n] - q[n]) for n in d.joints) for s in sols) < 1e-6


def test_drag_modes():
    """Joint drag mode keeps the selection on clicks; the IK target with the analytical solver sends every solution
    while dragging, the arm follows it exactly, and a typed target moves the handle (no drift)."""
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.kinematics import target_matrix
    from studio.project import load_project

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    path = WORLD / "project.yaml"
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False)
    q = app.subscribe()
    try:
        app.start()
        app.select(("joint", ("abb_irb1200", "joint_2")))
        link = next(i for i, b in enumerate(app.scene["bodies"]) if b["name"] == "abb_irb1200/link_4")
        app.set_display(drag_lock=True, ring_size=0.6)
        app._clicked(link)
        assert app.sel == ("joint", ("abb_irb1200", "joint_2")) and app.display["ring_size"] == 0.6
        app.set_display(drag_lock=False)
        app._clicked(link)
        assert app.sel == ("link", link)

        app.show_ik_target("kuka_kr6r900", "tool0", True, False, "all")
        g = app._ik_gizmo
        start = np.asarray(g.position, float)

        class Ev:
            phase = "update"

        for k in range(3):
            g.position = tuple(start + [0.0, 0.02 * (k + 1), -0.01 * (k + 1)])
            for cb in g._impl_aux.update_cb:
                cb(Ev)
        events = []
        while not q.empty():
            events.append(q.get_nowait())
        ik = [e for e in events if e["type"] == "ik"]
        assert ik and ik[-1]["solutions"] and ik[-1]["result"]["converged"]
        assert ik[-1]["target"]["pos"] == pytest.approx(list(np.asarray(g.position, float)))
        tool = app._root_world("kuka_kr6r900") @ app.kin("kuka_kr6r900").placement("tool0", app._values("kuka_kr6r900"))
        assert tool[:3, 3] == pytest.approx(np.asarray(g.position, float), abs=1e-9)  # the arm is at the handle
        app.move_ik_target(target_matrix([0.4, 0.1, 0.5], None, tool))
        assert np.asarray(app._ik_gizmo.position) == pytest.approx([0.4, 0.1, 0.5])
    finally:
        app.close()


def test_joint_handle():
    """The Explore drag handle: dragging it about the joint axis turns the joint by the swept angle (accumulated
    over updates, past 180 degrees), within the limits; the handle returns to the lever on release."""
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    path = WORLD / "project.yaml"
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False)
    try:
        app.start()
        app.set_display(check=False)
        key = ("ur5e", "shoulder_pan_joint")
        app.select(("joint", key))
        ring = app._ring
        p, axis, lever = app._lever(key)
        assert np.linalg.norm(lever - p) >= app.display["ring_size"] - 1e-9
        q0 = app.q[key]

        def drag(points, end=True):
            for k, x in enumerate(points):
                ring.position = tuple(x)

                class Ev:
                    phase = "start" if k == 0 else ("end" if end and k == len(points) - 1 else "update")

                for cb in ring._impl_aux.update_cb:
                    cb(Ev)

        def turned(deg):
            a = np.radians(deg)
            k = axis
            v = lever - p
            return p + v * np.cos(a) + np.cross(k, v) * np.sin(a) + k * (k @ v) * (1 - np.cos(a))

        drag([lever] + [turned(d) for d in (10, 20, 30)])
        assert app.q[key] == pytest.approx(q0 + np.radians(30), abs=1e-6)
        assert app._ring is not ring and app._drag is None  # a new handle, on the lever
        ring = app._ring
        p, axis, lever = app._lever(key)
        drag([lever] + [turned(d) for d in range(-40, -241, -40)])  # past 180 degrees, in steps
        assert app.q[key] == pytest.approx(q0 + np.radians(30 - 240), abs=1e-6)
        slide_free = [k for k, j in app.joint_info.items() if j["type"] == "slide"]
        if slide_free:  # the FR3 fingers: a slide joint moves by the handle's travel along its axis
            key = slide_free[0]
            app.select(("joint", key))
            ring = app._ring
            p, axis, lever = app._lever(key)
            q0 = app.q[key]
            drag([lever, lever + 0.01 * axis])
            lo, hi = app.limits(*key)
            assert app.q[key] == pytest.approx(min(max(q0 + 0.01, lo), hi), abs=1e-6)
    finally:
        app.close()


def test_lrmate_catalogue():
    """FANUC LR Mate 200iD against its catalogue (LR Mate iD(J)-07c): J3 is not stopped by its own neighbour (the
    convex hulls of link_2 / link_3 overlap at the joint by design; the false stop was at 23 degrees), and the
    operating space of the J5 axis centre: reach 717 mm in front, 617 behind, 997 mm high, 277 mm below the base."""
    from studio.library import library_dirs
    from studio.project import Project, RobotElement, worker_payload
    from studio.workers.builtin_worker import BuiltinWorker

    from studio.project import GroundElement

    p = Project(name="t", elements=[GroundElement(id="ground"),
                                    RobotElement(id="r", asset="lib://fanuc_lrmate200id", base="fixed")])
    payload = worker_payload(p, WORLD, library=library_dirs([WORLD.parent]))
    w = BuiltinWorker()
    scene = w.build(payload)
    w.joint_interfaces(scene["bodies"])
    names = w.body_names
    assert (names.index("r/link_2"), names.index("r/link_3")) in w.ignored
    r = w.free_range("r", "joint_3")
    assert r["lo"] == pytest.approx(np.radians(-70)) and r["hi"] == pytest.approx(np.radians(205))
    robot = next(e for e in payload["elements"] if e["type"] == "robot")
    d = ArmDesign(Kinematics.load(robot["asset"]), "tool0")
    names, values = d.workspace_samples(2000)  # every joint over its limits, plus the arm plane's boundary
    assert names == d.joints and values.shape == (2000 + 61 * 61, 6)
    lo = np.array([d.kin.by_name[n]["lower"] for n in names])
    hi = np.array([d.kin.by_name[n]["upper"] for n in names])
    assert np.all(values >= lo - 1e-9) and np.all(values <= hi + 1e-9)
    free = w.contact_free("r", names, values.tolist())
    assert len(free) == len(values) and 0.8 * len(free) < sum(free) < len(free)  # some fold into themselves
    e = d.workspace(values, free, "j5")
    mm = [1000 * e["dims"][k] for k in ("max_front", "max_back", "top", "bottom", "axis2_height")]
    assert mm == pytest.approx([717, 617, 997, -277, 330], abs=1.0)  # the catalogue's figures, to a millimetre
    assert e["kept"] == sum(free) and 1.2 < e["volume"] < 1.6
    assert e["dims"]["bottom"] < 0  # self-collision only: the wrist goes below the base plane
    tool = d.workspace(values, free, "frame")
    assert tool["dims"]["max_front"] > e["dims"]["max_front"]  # the tool reaches past the wrist
    floor = w.contact_free("r", names, values.tolist(), world=True)
    assert sum(floor) < sum(free)  # the floor removes more
    assert d.workspace(values, floor, "j5")["dims"]["bottom"] > -0.05  # nothing far below the floor


def test_joint_limit_report():
    """Checks step 4: each joint's limits, value, effort and velocity (URDF), the contact-free range when asked;
    issues for zero effort limits (the ROS-Industrial support packages) and a value outside the limits."""
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    path = WORLD / "project.yaml"
    app = StudioApp(cfg, load_project(path), path, port=_free_port(), verbose=False)
    try:
        app.start()
        rep = app.run_checks("fanuc_lrmate200id")
        rows = {(r["element"], r["name"]): r for r in rep["joints"]}
        j1 = rows[("fanuc_lrmate200id", "joint_1")]
        assert np.degrees(j1["range"]) == pytest.approx([-170, 170]) and j1["velocity"] == pytest.approx(np.radians(450))
        assert j1["free"] and j1["usable"] == pytest.approx(1.0)  # the catalogue's 340 degrees, all free
        assert "free" not in rows[("ur5e", "shoulder_pan_joint")]  # only the robot asked for
        assert rows[("ur5e", "elbow_joint")]["effort"] == 150
        limits = [i for i in rep["issues"] if i["category"] == "limits"]
        assert any("joint_2: effort limit 0" in i["message"] and i["element"] == "fanuc_lrmate200id" for i in limits)
        app.q[("ur5e", "elbow_joint")] = 4.0  # outside -180..180 degrees
        rep = app.run_checks()
        assert any(i["severity"] == "error" and "elbow_joint: at" in i["message"] for i in rep["issues"])
    finally:
        app.close()
