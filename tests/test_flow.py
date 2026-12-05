"""Material flow (studio/workers/flow.py, MuJoCo): conveyors carry parcels at their motor's speed, curved ones round the
curve, a diverter pushes them off, an elevator lifts them, a wheel sorter steers them, sources spawn and chutes count,
sensors see them, and the commands change it all while running. Needs the MuJoCo venv (~/.venv-robot or
STUDIO_TEST_MUJOCO_PYTHON)."""

import os
from pathlib import Path

import numpy as np
import pytest

from studio.project import Project, worker_payload
from studio.worker_client import WorkerClient
from studio.workers.shapes import arc_sweep, expand

MUJOCO_PY = Path(os.environ.get("STUDIO_TEST_MUJOCO_PYTHON", "~/.venv-robot/bin/python")).expanduser()
needs_mujoco = pytest.mark.skipif(not MUJOCO_PY.exists(), reason=f"no MuJoCo venv at {MUJOCO_PY}")


def _gen(eid, kind, pos=(0, 0, 0), yaw=0.0, **params):
    return {"id": eid, "type": "generator", "kind": kind, "params": params,
            "pose": {"pos": list(pos), "rpy_deg": [0, 0, yaw]}}


def _project(*elements) -> dict:
    p = Project.model_validate({"name": "flow", "simulator": "mujoco",
                                "elements": [{"id": "ground", "type": "ground"}, *elements]})
    return worker_payload(p, Path.cwd())


def _run(w, seconds: float) -> dict:
    r = None
    for _ in range(int(round(seconds / 0.002 / 50))):
        r = w.request({"op": "step", "n": 50})
        assert not r["unstable"]
    return r


def _parcels(scene: dict, r: dict, below=-5.0):
    """Positions of the parcels in play (parked ones sit far under the floor)."""
    idx = [i for i, b in enumerate(scene["bodies"]) if "/parcel" in b["name"]]
    pos = np.asarray(r["poses"]["pos"])[idx]
    return pos[pos[:, 2] > below]


def test_curved_geometry():
    for start, end in ((-90, 0), (180, 90)):
        parts = expand(_gen("c", "curved_belt", pos=(4, 1, 0), radius=1.0, start_deg=start, end_deg=end))
        belts = [q for q in parts if q["role"] == "surface"]
        first, last = np.asarray(belts[0]["pos"]), np.asarray(belts[-1]["pos"])
        a0, a1 = np.radians(start), np.radians(end)
        assert np.linalg.norm(first[:2] - (np.array([4, 1]) + [np.cos(a0), np.sin(a0)])) < 0.1  # starts at start_deg
        assert np.linalg.norm(last[:2] - (np.array([4, 1]) + [np.cos(a1), np.sin(a1)])) < 0.1
        assert arc_sweep({"start_deg": start, "end_deg": end})[2] == (1.0 if end > start else -1.0)
    parts = expand(_gen("r", "curved_roller", radius=2.0, pitch=0.1))
    # rollers carry as a belt does: the belt's segments are the surface, not drawn; the rollers are drawn only
    surface = [q for q in parts if q["role"] == "surface"]
    assert surface and all(q["collide"] and not q["draw"] for q in surface)
    rollers = [q for q in parts if "/roller" in q["name"]]
    assert len(rollers) == int(np.pi / 2 * 2.0 / 0.1) and not any(q["collide"] for q in rollers)
    for q in rollers:  # each roller along its radius: its axis (local z) points away from the centre
        w, x, y, z = q["quat"]
        axis = np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])
        radial = np.asarray(q["pos"][:2]) / np.linalg.norm(q["pos"][:2])
        assert abs(abs(axis[:2] @ radial) - 1) < 1e-6


@needs_mujoco
def test_belt_speed_source_chute_sensor():
    proj = _project(_gen("src", "source", pos=(0.1, 0, 0), interval=2.0, jitter=0.0, pool=6, max_length=0.3, max_width=0.3),
                    _gen("belt", "belt", length=3.0, speed=0.8, accel=4.0),
                    _gen("eye", "ir_sensor", pos=(2.0, 0, 0)),
                    _gen("bin", "chute", pos=(3.05, 0, 0), length=1.0, width=1.0, mode="delete"))
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        scene = w.request({"op": "build", "project": proj})["scene"]
        assert scene["capabilities"]["flow"] and scene["flow"]["sensors"]["eye"]
        _run(w, 1.4)
        a = _parcels(scene, w.request({"op": "step", "n": 1}))
        r = _run(w, 0.5)
        b = _parcels(scene, r)
        assert len(a) == len(b) == 1 and (b[0, 0] - a[0, 0]) / 0.5 == pytest.approx(0.8, rel=0.05)  # at belt speed
        r = _run(w, 12)
        u = r["flow"]["units"]
        assert u["bin"]["count"] >= 4 and u["eye"]["edges"] >= u["bin"]["count"]
        assert u["src"]["spawned"] == u["bin"]["count"] + u["src"]["active"]
        # stop the belt: what is on it stops (friction), the source keeps its area clear
        w.request({"op": "command", "command": {"element": "belt", "run": False}})
        _run(w, 3.0)
        a = _parcels(scene, w.request({"op": "step", "n": 1}))
        b = _parcels(scene, _run(w, 1.0))
        assert np.abs(b - a).max() < 1e-3, (a, b)
        assert w.request({"op": "command", "command": {}})["flow"]["units"]["src"]["blocked"]
        with pytest.raises(Exception, match="no motors"):
            w.request({"op": "command", "command": {"element": "ground", "speed": 1}})


@needs_mujoco
@pytest.mark.parametrize("start,end", [(-90, 0), (90, 0)])
def test_curved_belt_carries_round(start, end):
    # a curved belt from start_deg to end_deg (radius 1 about the origin), a source on a short straight belt feeding it
    a0 = np.radians(start)
    p0 = np.array([np.cos(a0), np.sin(a0)])
    heading = 0.0  # the straight belt runs along +x into the curve's start (tangent there)
    proj = _project(_gen("src", "source", pos=(p0[0] - 1.2, p0[1], 0), interval=30, pool=1, max_length=0.25, max_width=0.25),
                    _gen("feed", "belt", pos=(p0[0] - 1.3, p0[1], 0), yaw=heading, length=1.3, speed=0.6),
                    _gen("curve", "curved_belt", radius=1.0, start_deg=start, end_deg=end, speed=0.6))
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        scene = w.request({"op": "build", "project": proj})["scene"]
        idx = next(i for i, b in enumerate(scene["bodies"]) if b["name"] == "src/parcel0")
        track = []  # (angle on the circle, radius, yaw) while the parcel rides the curve
        for _ in range(60):
            r = _run(w, 0.1)
            x, q = np.asarray(r["poses"]["pos"][idx]), np.asarray(r["poses"]["quat"][idx])
            radius, angle = np.hypot(x[0], x[1]), np.degrees(np.arctan2(x[1], x[0]))
            if x[2] > 0.7 and abs(radius - 1) < 0.35 and min(start, end) - 2 < angle < max(start, end) + 2:
                track.append((angle, radius, np.degrees(2 * np.arctan2(q[3], q[0]))))
        a, rad, yaw = np.array(track).T
        sign = np.sign(end - start)
        assert np.all(np.diff(a) * sign > 0)                      # round the curve, the way it runs
        assert abs(a[-1] - a[0]) > 0.8 * abs(end - start)          # most of the way
        assert np.all(np.abs(rad - 1.0) < 0.06)                    # on the centre line: smooth, no drifting out
        turn = (yaw[-1] - yaw[0] + 180) % 360 - 180
        assert turn == pytest.approx(a[-1] - a[0], abs=8)          # the parcel turns with the curve


@needs_mujoco
def test_diverter_elevator_sorter_and_keep_chute():
    proj = _project(_gen("div", "diverter", pos=(0, 0, 0), push_speed=1.0),
                    _gen("lift", "elevator", pos=(0, 3, 0), levels=3, level_height=0.8),
                    _gen("sort", "wheel_sorter", pos=(0, 6, 0), rows=4, columns=3),
                    _gen("bin", "chute", pos=(0, 9, 0), mode="keep", capacity=2))
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        w.request({"op": "build", "project": proj})
        cmd = lambda **c: w.request({"op": "command", "command": c})["flow"]["units"]  # noqa: E731
        cmd(element="div", push=True)
        cmd(element="lift", level=2)
        cmd(element="sort", steer=30)
        cmd(element="sort", row=0, steer=-20)
        u = _run(w, 4.0)["flow"]["units"]
        assert u["div"]["stroke"] == pytest.approx(1.0)
        assert u["lift"]["level"] == pytest.approx(2.0)
        assert u["sort"]["steer"] == pytest.approx([-20, 30, 30, 30])
        cmd(element="lift", level=0.5)
        assert _run(w, 3.0)["flow"]["units"]["lift"]["level"] == pytest.approx(0.5)  # 1.5 levels of 0.8 m at 0.5 m/s
        u = cmd(element="bin", empty=True)
        assert u["bin"]["inside"] == 0 and not u["bin"]["full"]
        w.request({"op": "reset"})
        u = w.request({"op": "command", "command": {}})["flow"]["units"]
        assert u["div"]["stroke"] == 0 and u["lift"]["level"] == 0 and u["sort"]["steer"] == [0, 0, 0, 0]


@needs_mujoco
def test_example_line_runs():
    """examples/conveyor_line: parcels go round, the photo-eye's every second one is pushed into the reject chute,
    the elevator cycles and the rest reach the upper chute."""
    from studio.project import load_project

    path = Path(__file__).parents[1] / "examples" / "conveyor_line" / "project.yaml"
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        w.request({"op": "build", "project": worker_payload(load_project(path), path.parent)}, timeout=120)
        r = _run(w, 75)
        u = r["flow"]["units"]
        assert r["flow"]["controller"]["error"] is None
        assert u["eye_2"]["edges"] >= 10 and u["chute_reject"]["count"] >= 4
        assert abs(u["chute_reject"]["count"] - u["eye_2"]["edges"] // 2) <= 1  # every second one, down the slide
        assert u["chute_out"]["count"] + u["chute_side"]["count"] >= 3 and u["banner_1"]["edges"] >= 4
        assert u["chute_side"]["count"] >= 1  # the wheel sorter's side chute
        assert u["scan_1"]["measured"]["length"] > 0.15


@needs_mujoco
def test_controller_and_measuring_curtain(tmp_path):
    """A project's controller (step(io) every frame): a block pushes the diverter on a sensor, io.later and io.note
    work, a top-down light curtain measures a parcel of known size; a broken controller is reported, the scene runs."""
    (tmp_path / "ctrl.py").write_text(
        "from studio.workers.controls import DivertOnSensor\n"
        "LOGIC = [DivertOnSensor('div', 'eye', every=1, delay=1.3, hold=0.8)]\n"
        "def step(io):\n"
        "    for b in LOGIC: b.step(io)\n"
        "    m = io.measured('scan')\n"
        "    if m: io.memory['m'] = m; io.note('scan', last=m['length'])\n")
    p = Project.model_validate({"name": "c", "simulator": "mujoco", "controller": "ctrl.py", "elements": [
        {"id": "ground", "type": "ground"},
        _gen("src", "source", pos=(0.1, 0, 0), interval=30, pool=1, min_length=0.40, max_length=0.40,
             min_width=0.30, max_width=0.30, min_height=0.2, max_height=0.2, yaw_jitter_deg=0),
        _gen("belt", "belt", length=1.95, speed=0.6),
        _gen("scan", "laser_banner", pos=(1.975, 0, 0), mount="top", span=0.6, beams=31, beam_bottom=0.6, beam_top=1.3),
        _gen("belt2", "belt", pos=(2.0, 0, 0), length=1.5, speed=0.6),
        _gen("eye", "ir_sensor", pos=(3.2, 0, 0)),
        _gen("div", "diverter", pos=(3.5, 0, 0), push_speed=1.0)]})
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        scene = w.request({"op": "build", "project": worker_payload(p, tmp_path)})["scene"]
        assert not scene["warnings"]
        r = _run(w, 8.0)
        u, c = r["flow"]["units"], r["flow"]["controller"]
        assert c["error"] is None and c["running"]
        m = u["scan"]["measured"]
        assert m["length"] == pytest.approx(0.40, abs=0.03) and m["width"] == pytest.approx(0.30, abs=0.03)
        assert u["scan"]["notes"]["last"] == pytest.approx(m["length"])
        assert (u["div"]["notes"]["pushes"], u["eye"]["edges"]) == (1, 1), (u["div"], u["eye"])
    (tmp_path / "ctrl.py").write_text("def step(io):\n    io.command('nope', run=True)\n")
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        w.request({"op": "build", "project": worker_payload(p, tmp_path)})
        c = _run(w, 0.5)["flow"]["controller"]
        assert "nope" in c["error"] and not c["running"]


@needs_mujoco
def test_polygon_belt_carries_along_its_travel():
    proj = _project(_gen("src", "source", pos=(0.1, 0, 0), interval=30, pool=1, max_length=0.25, max_width=0.25),
                    _gen("feed", "belt", length=1.0, speed=0.5),
                    _gen("tri", "polygon_belt", pos=(1.0, 0, 0), outline="0,-0.3 1.5,-0.3 1.5,0.3 0,0.3",
                         travel_deg=30, speed=0.5))
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        scene = w.request({"op": "build", "project": proj})["scene"]
        a = _parcels(scene, _run(w, 2.6))[0]
        b = _parcels(scene, _run(w, 0.6))[0]
        v = (b - a)[:2] / 0.6
        assert np.degrees(np.arctan2(v[1], v[0])) == pytest.approx(30, abs=4) and np.hypot(*v) == pytest.approx(0.5, rel=0.1)


@needs_mujoco
def test_several_controllers_run_together(tmp_path):
    """The project's controllers run in order each frame, each with its own io.memory; a broken one stops alone; a
    switched-off one is not loaded; the joint hold is a built-in entry, not a file."""
    for name, body in (("a.py", "def step(io):\n    io.memory['n'] = io.memory.get('n', 0) + 1\n"
                                "    io.note('belt', a=io.memory['n'])\n"),
                       ("b.py", "def step(io):\n    io.memory['n'] = io.memory.get('n', 0) + 10\n"
                                "    io.note('belt', b=io.memory['n'])\n"
                                "    if io.memory['n'] == 10:\n        io.warn('first scan')\n        io.debug('detail')\n"),
                       ("bad.py", "def step(io):\n    raise RuntimeError('boom')\n"),
                       ("off.py", "def step(io):\n    raise RuntimeError('should not run')\n")):
        (tmp_path / name).write_text(body)
    p = Project.model_validate({"name": "c", "simulator": "mujoco", "controllers": [
        {"use": "joint_hold", "params": {"kp": 100}}, {"use": "a.py"}, {"use": "bad.py"}, {"use": "b.py"},
        {"use": "off.py", "enabled": False}],
        "elements": [{"id": "ground", "type": "ground"}, _gen("belt", "belt", length=1.0)]})
    assert p.hold() == {"kp": 100, "kd": 8.0} and p.controller_files() == ["a.py", "bad.py", "b.py"]
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        w.request({"op": "build", "project": worker_payload(p, tmp_path)})
        r = _run(w, 0.2)
        ctrls = r["flow"]["controllers"]
        assert [Path(c["file"]).name for c in ctrls] == ["a.py", "bad.py", "b.py"]
        assert [c["running"] for c in ctrls] == [True, False, True] and "boom" in ctrls[1]["error"]
        notes = r["flow"]["units"]["belt"]["notes"]
        assert notes["b"] == 10 * notes["a"]  # each its own memory
        # each its own log, with levels; a controller's error lands in its log; clear_log empties one
        assert [(e["level"], e["text"]) for e in ctrls[2]["log"]] == [("warn", "first scan"), ("debug", "detail")]
        assert ctrls[0]["log"] == [] and ctrls[1]["log"][-1]["level"] == "error" and "boom" in ctrls[1]["log"][-1]["text"]
        f = w.request({"op": "command", "command": {"clear_log": ctrls[2]["file"]}})["flow"]["controllers"]
        assert f[2]["log"] == [] and f[1]["log"]


@needs_mujoco
def test_catch_up_per_conveyor_live_traction_and_chute_rates():
    """A conveyor's own catch-up time: a short one carries a dropped parcel further in the same time; traction,
    catch-up and grip change live by command; a chute's rates count and reset; the scene lists its parcels (drawn as
    one instanced node); a roller conveyor collides on a flat surface that is not drawn."""
    def run(catch_up):
        payload = _project(_gen("src", "source", pos=(0.1, 0, 0), interval=100, pool=1, min_length=0.3, max_length=0.3,
                                min_width=0.3, max_width=0.3, min_height=0.2, max_height=0.2, yaw_jitter_deg=0),
                           _gen("belt", "belt", length=6.0, speed=1.0, accel=100.0, catch_up=catch_up),
                           _gen("bin", "chute", pos=(6.05, 0, 0)))
        with WorkerClient("mujoco", MUJOCO_PY) as w:
            scene = w.request({"op": "build", "project": payload})["scene"]
            body = scene["parcels"][0]["body"]
            assert scene["parcels"][0]["size"] == pytest.approx([0.3, 0.3, 0.2])
            r = _run(w, 1.0)
            x = r["poses"]["pos"][body][0]
            st = w.request({"op": "command", "command": {"element": "belt", "traction": "friction", "catch_up": 0.2,
                                                         "grip": 0.3}})["flow"]["units"]["belt"]
            assert (st["traction"], st["catch_up"], st["grip"]) == ("friction", 0.2, 0.3)
            w.request({"op": "command", "command": {"element": "belt", "traction": "kinematic"}})
            r = _run(w, 9.0)
            stats = r["flow"]["units"]["bin"]["stats"]
            reset = w.request({"op": "command", "command": {"element": "bin", "reset_count": True}})["flow"]["units"]["bin"]["stats"]
            return x, stats, reset
    x_fast, stats, reset = run(0.05)
    x_slow, _, _ = run(1.0)
    assert x_fast > x_slow + 0.15, (x_fast, x_slow)  # the same 1 s: the quick one is already at speed
    assert stats["total"] == 1 and stats["last_min"] == 1 and stats["per_min"] > 5 and stats["per_hour"] == pytest.approx(60 * stats["per_min"], rel=1e-3)
    assert reset["total"] == 0
    rollers = expand(_gen("r", "roller", length=2.0))
    surface = [q for q in rollers if q["role"] == "surface"]
    assert len(surface) == 1 and surface[0]["collide"] and not surface[0]["draw"] and surface[0]["size"][0] == pytest.approx(2.0)
    assert all(not q["collide"] for q in rollers if "/roller" in q["name"])
