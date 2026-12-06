"""Material flow (studio/workers/flow.py, MuJoCo): conveyors carry parcels at their motor's speed, curved ones round the
curve, a diverter pushes them off, an elevator lifts them, a wheel sorter steers them, sources spawn and chutes count,
sensors see them, and the commands change it all while running. Needs the MuJoCo venv (studio.toml's, or
STUDIO_TEST_MUJOCO_PYTHON)."""

import os
from pathlib import Path

import numpy as np
import pytest

from studio.project import Project, worker_payload
from studio.worker_client import WorkerClient
from studio.workers.shapes import arc_sweep, expand

from _env import MUJOCO_PY  # noqa: E402  (STUDIO_TEST_MUJOCO_PYTHON, else studio.toml's)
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
def test_scans_every_scan_period_paced_to_the_wall_clock(tmp_path):
    """The controllers run once per scan (physics.mujoco.scan in whole timesteps), counted across step calls, not
    once per call; with pace, each scan waits for its simulated time on the wall clock, so a call of 0.2 s of steps
    takes 0.2 s and the controller sees io.t at the scan period."""
    import time

    (tmp_path / "ctrl.py").write_text(
        "import time\n"
        "def step(io):\n"
        "    io.memory.setdefault('scans', []).append((io.t, time.monotonic()))\n"
        "    s = io.memory['scans']\n"
        "    io.note('belt', n=len(s), t0=s[0][0], t1=s[-1][0], w0=s[0][1], w1=s[-1][1])\n")
    p = Project.model_validate({"name": "c", "simulator": "mujoco", "controller": "ctrl.py",
                                "physics": {"mujoco": {"timestep": 0.002, "scan": 0.004}},
                                "elements": [{"id": "ground", "type": "ground"}, _gen("belt", "belt", length=1.0)]})
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        w.request({"op": "build", "project": worker_payload(p, tmp_path)})
        for n in (3, 1, 5, 1):  # 10 steps over four calls: 5 scans, at 4, 8, 12, 16 and 20 ms
            notes = w.request({"op": "step", "n": n})["flow"]["units"]["belt"]["notes"]
        assert notes["n"] == 5 and (notes["t0"], notes["t1"]) == (pytest.approx(0.004), pytest.approx(0.020))
        t = time.monotonic()
        r = w.request({"op": "step", "n": 100, "pace": {"wall": t, "speed": 1.0}})
        took = time.monotonic() - t
        notes = r["flow"]["units"]["belt"]["notes"]
        assert r["timing"]["scans"] == 50 and notes["n"] == 55
        assert 0.19 < took < 0.3, took  # 0.2 s of simulated time, in real time
        # the last scan (simulated 0.22 s) ran when 0.2 s had passed since the call's start (simulated 0.02 s)
        assert notes["w1"] - t == pytest.approx(0.2, abs=0.01)
        r = w.request({"op": "step", "n": 100, "pace": {"wall": time.monotonic() - 10.0, "speed": 1.0}})
        assert r["timing"]["wait_ms"] == 0.0  # behind the wall clock: nothing waits


@needs_mujoco
@pytest.mark.parametrize("example,frames", [("long_line", 900), ("conveyor_line", 1200)])
def test_c_traction_matches_numpy(example, frames):
    """The traction in C (studio/workers/flowkern.c, compiled on first use) gives the numpy code's velocities, forces
    and parcels per conveyor, state by state: curves, a diverter's pushes, the friction traction; and the IO bridge's
    parcels_on formatted in C is the arrays rounded."""
    import json
    import subprocess

    root = Path(__file__).parents[1]
    r = subprocess.run([str(MUJOCO_PY), str(root / "tests" / "_kernel_check.py"),
                        str(root / "examples" / example / "project.yaml"), str(frames)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["kernel"], "flowkern.c did not build (a C compiler?)"
    assert out["states"] >= 50 and out["parcels"] > 0, out
    assert out["dqvel"] < 1e-12 and out["dxfrc"] < 1e-9 and out["touch"] == 0, out
    assert out["parcels_on"] <= 0.5e-4 + 1e-9, out


@needs_mujoco
@pytest.mark.parametrize("example,frames,start", [("pallet_line", 150, 0), ("long_line", 600, 400)])
def test_bridge_binary_inputs_match_json(example, frames, start):
    """The IO bridge's binary frames (studio/bridge_codec.py), decoded, are its JSON inputs to the JSON's rounding,
    scan after scan, on a running line (tests/_bridge_check.py in the MuJoCo venv)."""
    import json
    import subprocess

    root = Path(__file__).parents[1]
    r = subprocess.run([str(MUJOCO_PY), str(root / "tests" / "_bridge_check.py"),
                        str(root / "examples" / example / "project.yaml"), str(frames), str(start)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["scans"] >= 30 and out["layouts"] >= 1 and not out["diffs"], out
    if example == "long_line":
        assert out["parcel_rows"] > 0, out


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


def test_pallet_grid():
    from studio.workers.shapes import EQUIPMENT_DEFAULTS, pallet_grid

    p = {**EQUIPMENT_DEFAULTS["pallet"], "length": 0.6, "width": 0.8, "box_length": 0.25, "box_width": 0.18,
         "box_height": 0.2, "layers": 3}
    grid = np.asarray(pallet_grid(p))
    assert len(grid) == 3 * 2 * 4  # 2 along x, 4 along y, 3 layers
    assert np.all(grid[:, 0] - 0.125 >= 0) and np.all(grid[:, 0] + 0.125 <= 0.6)  # on the pallet
    assert np.all(np.abs(grid[:, 1]) + 0.09 <= 0.4)
    assert sorted(set(np.round(grid[:, 2], 3))) == pytest.approx([0.144 + 0.1 + 0.002 + 0.2 * k for k in range(3)])
    turned = np.asarray(pallet_grid({**p, "length": 0.76, "width": 0.76, "box_length": 0.37, "box_width": 0.25}))
    assert set(turned[:, 3]) == {0.0, 90.0}  # as many fit turned: every other layer is (they interlock)


def _fastmq() -> bool:
    try:
        import fastmq  # noqa: F401
    except ImportError:
        return False
    return hasattr(fastmq, "Publisher")


needs_fastmq = pytest.mark.skipif(not _fastmq(), reason="no fastmq Python binding (uv pip install ./fastmq)")


@pytest.fixture(autouse=False)
def link_ns(monkeypatch):
    """A namespace of the test's own for the robot topics; its shared-memory segments removed afterwards."""
    from studio import robot_link as rl

    ns = f"test{os.getpid()}"
    monkeypatch.setenv("STUDIO_LINK_NS", ns)
    yield ns
    import fastmq

    for kind in rl.KINDS:
        fastmq.unlink(rl.topic("arm", kind, ns))


@needs_fastmq
def test_robot_link_reattaches_and_drops_stale_messages(link_ns):
    """A reader attaches when its writer is there and re-attaches when the writer is replaced (a restart); a new
    writer starts empty, so nothing from before reaches the reader."""
    from studio import robot_link as rl

    name = rl.topic("arm", "status")
    r = rl.Reader(name)
    assert not r.connected and r.latest() is None
    w = rl.Writer(name)
    assert w.send({"n": 1}) and w.send({"n": 2})
    assert r.connected and r.latest() == {"n": 2}
    w.send({"n": 3})
    w.close()
    w2 = rl.Writer(name)  # the program restarted: a fresh topic
    w2.send({"n": 10})
    assert r.drain() == [{"n": 10}]
    w2.close()


@needs_mujoco
@needs_fastmq
def test_external_robot_follows_joint_commands(link_ns):
    """A robot with control: external is the program's: its joints follow the commands (with the velocity between
    them), not gravity; the state topic reports them."""
    from studio import library as lib
    from studio import robot_link as rl

    ns = link_ns
    p = Project.model_validate({"name": "arm", "simulator": "mujoco", "elements": [
        {"id": "ground", "type": "ground"},
        {"id": "arm", "type": "robot", "asset": "lib://ur5e", "base": "fixed", "control": "external"}]})
    root = Path(__file__).parents[1] / "examples" / "pallet_line"  # a project folder: the library is beside it
    proj = worker_payload(p, root, library=lib.library_dirs(project_dir=root))
    with WorkerClient("mujoco", MUJOCO_PY, env={**os.environ, "STUDIO_LINK_NS": ns}) as w:
        w.request({"op": "build", "project": proj}, timeout=120)
        state = rl.Reader(rl.topic("arm", "state"))
        r = w.request({"op": "step", "n": 50})
        assert r["flow"]["robots"]["arm"]["tool"] == "tool0" and not r["flow"]["robots"]["arm"]["connected"]
        cmd = rl.Writer(rl.topic("arm", "command"))  # the program, played by the test
        assert w.request({"op": "command", "command": {}})["flow"]["robots"]["arm"]["connected"]
        assert max(abs(v) for v in r["joints"]["arm"].values()) < 1e-6  # held where it starts, not falling
        st = state.latest(timeout=1.0)
        assert st["holding"] is False and set(st["joints"]) == set(r["joints"]["arm"])
        t = st["t"]
        cmd.send({"t": t, "q": {"shoulder_lift_joint": -1.0, "elbow_joint": 0.5}, "dq": {"elbow_joint": 1.0},
                  "grip": False})
        r = w.request({"op": "step", "n": 25})  # 0.05 s later: the velocity carried it on
        j = r["joints"]["arm"]
        assert j["shoulder_lift_joint"] == pytest.approx(-1.0, abs=1e-6)
        assert j["elbow_joint"] == pytest.approx(0.5 + 0.05, abs=0.005)
        r = w.request({"op": "step", "n": 200})  # past the hold: it stops where the extrapolation ended
        assert r["joints"]["arm"]["elbow_joint"] == pytest.approx(0.5 + rl.HOLD, abs=0.005)
        cmd.close()


@needs_mujoco
@needs_fastmq
def test_pallet_cell_with_inner_bridge_external_plc_and_robot_program(link_ns, monkeypatch):
    """examples/pallet_line as a real cell, in three processes: the simulator (the MuJoCo worker) with the inner
    controller io_bridge forwarding the signals; the PLC program (plc.py, an external controller) asking for picks and
    places; the robot program (an external controller) planning them and streaming joint commands. The studio's
    process manager starts the two external ones. Lockstep (the bridge and the arm), so it is repeatable. Boxes come
    off the pallet, stand upright on the belt along its travel, and the chute stacks them."""
    import time

    from studio import library as lib
    from studio.external import ExternalControllers
    from studio.project import load_project

    path = Path(__file__).parents[1] / "examples" / "pallet_line" / "project.yaml"
    project = load_project(path)
    proj = worker_payload(project, path.parent, library=lib.library_dirs(project_dir=path.parent))
    for e in proj["elements"]:
        if e["id"] == "arm":
            e["sync"] = "lockstep"
    proj["controller_params"] = {f: {"lockstep": 1.0} for f in proj["controller_files"]}
    ext = ExternalControllers(ask=False)
    try:
        with WorkerClient("mujoco", MUJOCO_PY, env={**os.environ, "STUDIO_LINK_NS": link_ns}) as w:
            scene = w.request({"op": "build", "project": proj}, timeout=120)["scene"]
            ext.sync(project, path)
            assert sorted(ext.state()["procs"]) == ["plc.py", "studio:robot_program"]
            t0 = time.monotonic()
            while True:
                r = w.request({"op": "step", "n": 1})
                fl = r["flow"]
                if fl["robots"]["arm"]["connected"] and any("PLC connected" in x["text"] for c in fl["controllers"] for x in c["log"]):
                    break
                assert time.monotonic() - t0 < 60, ext.state()
                time.sleep(0.05)
            r = _run(w, 40)
            fl = r["flow"]
            u, arm = fl["units"], fl["robots"]["arm"]
            errors = [x["text"] for c in fl["controllers"] for x in c["log"] if x["level"] == "error"]
            plc_log = ext.state()["procs"]["plc.py"]["log"]
            assert not errors and not [x for x in plc_log if x["level"] == "error"], (errors, plc_log)
            assert arm["status"].get("state") != "error", arm
            placed = u["pallet_in"]["notes"].get("placed", 0)  # the PLC's note, through the bridge
            assert placed >= 5 and u["pallet_in"]["on_pallet"] <= 24 - placed
            assert u["pallet_out"]["stacked"] >= 3
            idx = [i for i, b in enumerate(scene["bodies"]) if "/parcel" in b["name"]]
            pos = np.asarray(r["poses"]["pos"])[idx]
            quat = np.asarray(r["poses"]["quat"])[idx]
            belt = (pos[:, 2] > 0.7) & (pos[:, 2] < 1.0) & (np.abs(pos[:, 1] + 0.85) < 0.3) & (pos[:, 0] > -0.5) & (pos[:, 0] < 4.9)
            assert belt.sum() >= 1
            for p_, q_ in zip(pos[belt], quat[belt]):
                assert p_[2] == pytest.approx(0.75 + 0.1, abs=0.02)  # standing on the belt
                w_, x_, y_, z_ = q_
                yaw = np.degrees(np.arctan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_)))
                assert min(abs(yaw) % 180, 180 - abs(yaw) % 180) < 5  # along the travel (x)
            assert ext.state()["procs"]["plc.py"]["state"] == "running"
    finally:
        ext.close()
    import fastmq

    from studio import robot_link as rl

    for kind in ("inputs", "outputs"):
        fastmq.unlink(rl.topic(rl.BRIDGE, kind, link_ns))


def test_external_controllers_run_as_processes(tmp_path, monkeypatch):
    """The studio's process manager: an entry's command line, its output as a log by level (sim-time lines from
    io.log, plain lines, a traceback), restart on a changed entry, stop when the entry goes."""
    import sys
    import time

    from studio.external import ExternalControllers, command_of

    proj_file = tmp_path / "project.yaml"
    proj_file.write_text("schema_version: 1\nname: x\n")
    (tmp_path / "plc.py").write_text("def step(io):\n    pass\n")
    (tmp_path / "tool.py").write_text(
        "import sys, time\nprint('  1.50 WARN  low pressure', flush=True)\nprint('hello', flush=True)\n"
        "print('Error: boom', flush=True)\ntime.sleep(30)\n")
    py = sys.executable
    assert command_of("studio:robot_program", "--robot arm", proj_file) == [py, "-m", "studio.robot_program", str(proj_file), "--robot", "arm"]
    assert command_of("plc.py", "", proj_file)[:4] == [py, "-m", "studio.external_controller", str(tmp_path / "plc.py")]
    assert command_of("tool.py", "-v", proj_file) == [py, str(tmp_path / "tool.py"), "-v"]
    assert command_of("./drv --fast", "-x", proj_file) == ["./drv", "--fast", "-x"]
    assert command_of("studio:fieldbus_gateway", "--port 5001", proj_file) == [py, "-m", "studio.fieldbus.gateway", str(proj_file), "--port", "5001"]
    assert command_of("studio:plc_mock", "", proj_file) == [py, "-m", "studio.fieldbus.plc_mock", str(proj_file)]

    def project(entries):
        return Project.model_validate({"name": "x", "controllers": entries})

    ext = ExternalControllers(ask=False)
    try:
        ext.sync(project([{"use": "tool.py", "type": "external"}, {"use": "plc.py"}]), proj_file)
        assert list(ext.state()["procs"]) == ["tool.py"]  # the inner one is not a process
        t0 = time.monotonic()
        while len(ext.state()["procs"]["tool.py"]["log"]) < 4 and time.monotonic() - t0 < 10:
            time.sleep(0.05)
        log = ext.state()["procs"]["tool.py"]["log"]
        got = [(x["level"], x["text"]) for x in log[1:4]]
        assert got == [("warn", "low pressure"), ("info", "hello"), ("error", "Error: boom")], log
        assert log[1]["t"] == 1.5 and log[1]["sim"]
        pid = ext.state()["procs"]["tool.py"]["pid"]
        ext.sync(project([{"use": "tool.py", "type": "external", "args": "-v"}]), proj_file)  # changed: restarted
        assert ext.state()["procs"]["tool.py"]["pid"] not in (None, pid)
        ext.action("tool.py", "stop")
        assert ext.state()["procs"]["tool.py"]["state"] == "stopped"
        ext.sync(project([]), proj_file)  # gone: stopped and forgotten
        assert ext.state()["procs"] == {}
        ext.sync(project([{"use": "tool.py", "type": "external"}]), None)  # not saved: nothing runs, and why
        assert ext.state()["procs"] == {} and "save the project" in ext.state()["note"]
    finally:
        ext.close()


def test_external_controllers_stop_all_and_close(tmp_path):
    """Stop all (the panel's button): every running one stops, together, and stays stopped through the next sync (an
    edit); close (another project opens, or the project does not build): stopped and forgotten, with the reason."""
    import os
    import time

    from studio.external import ExternalControllers

    proj_file = tmp_path / "project.yaml"
    proj_file.write_text("schema_version: 1\nname: x\n")
    for k in ("a", "b"):
        (tmp_path / f"{k}.py").write_text("import time\nwhile True:\n    time.sleep(1)\n")  # ends only when stopped
    proj = Project.model_validate({"name": "x", "controllers": [{"use": "a.py", "type": "external"}, {"use": "b.py", "type": "external"}]})
    ext = ExternalControllers(ask=False)
    try:
        ext.sync(proj, proj_file)
        pids = [p["pid"] for p in ext.state()["procs"].values()]
        assert len(pids) == 2 and all(pids)
        t0 = time.monotonic()
        assert ext.stop_all() == 2
        assert time.monotonic() - t0 < 2.0  # together: one wait, not one per process
        assert {p["state"] for p in ext.state()["procs"].values()} == {"stopped"}
        for pid in pids:
            try:
                os.kill(pid, 0)
                raise AssertionError(f"{pid} still runs")
            except ProcessLookupError:
                pass
        ext.sync(proj, proj_file)  # an edit: the ones stopped by hand stay stopped
        assert {p["state"] for p in ext.state()["procs"].values()} == {"stopped"}
        ext.action("a.py", "start")
        assert ext.state()["procs"]["a.py"]["state"] == "running"
        ext.close("the project did not build")
        assert ext.state() == {"note": "the project did not build", "procs": {}, "pending": {}, "inner_pending": {}}
    finally:
        ext.close()


def test_two_external_controllers_of_one_program_are_two_processes(tmp_path):
    """Two clients of the fieldbus (studio:plc_mock twice, each its channel): keys "use" and "use#2", each its own
    process; switching the first off leaves the second running under its key."""
    from studio.external import ExternalControllers

    proj_file = tmp_path / "project.yaml"
    proj_file.write_text("schema_version: 1\nname: x\n")
    (tmp_path / "a.py").write_text("import time\nwhile True:\n    time.sleep(1)\n")
    ctrls = [{"use": "a.py", "type": "external", "args": "--channel one"}, {"use": "a.py", "type": "external", "args": "--channel two"}]
    proj = Project.model_validate({"name": "x", "controllers": ctrls})
    ext = ExternalControllers(ask=False)
    try:
        assert [k for k, _ in ext.keyed(proj)] == ["a.py", "a.py#2"]
        ext.sync(proj, proj_file)
        procs = ext.state()["procs"]
        assert set(procs) == {"a.py", "a.py#2"} and procs["a.py"]["pid"] != procs["a.py#2"]["pid"]
        assert procs["a.py#2"]["args"] == "--channel two"
        pid2 = procs["a.py#2"]["pid"]
        ext.sync(Project.model_validate({"name": "x", "controllers": [{**ctrls[0], "enabled": False}, ctrls[1]]}), proj_file)
        procs = ext.state()["procs"]
        assert set(procs) == {"a.py#2"} and procs["a.py#2"]["pid"] == pid2 and procs["a.py#2"]["state"] == "running"
        ext.action("a.py#2", "stop")
        assert ext.state()["procs"]["a.py#2"]["state"] == "stopped"
    finally:
        ext.close()


@pytest.mark.skipif(not MUJOCO_PY.exists(), reason="no MuJoCo venv")
def test_opening_another_project_stops_the_external_controllers(tmp_path):
    """Opening another project stops the last one's external controllers before it builds, and a project that does
    not build leaves none running (it used to return before the sync, the last project's PLC still running)."""
    import os
    import socket
    import time

    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    def project(folder, body):
        (tmp_path / folder).mkdir()
        f = tmp_path / folder / "project.yaml"
        f.write_text(f"schema_version: 1\nname: {folder}\nsimulator: mujoco\n{body}")
        return f

    a = project("a", "controllers:\n  - {use: loop.py, type: external}\nelements:\n  - {id: ground, type: ground}\n")
    (tmp_path / "a" / "loop.py").write_text("import time\nwhile True:\n    time.sleep(1)\n")
    broken = project("broken", "elements:\n  - {id: r, type: robot, asset: /nonexistent/robot.urdf}\n")
    plain = project("plain", "elements:\n  - {id: ground, type: ground}\n")

    def alive(pid):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    def started():
        t0 = time.monotonic()
        while time.monotonic() - t0 < 10:
            p = app.external.state()["procs"].get("loop.py")
            if p and p["state"] == "running":
                return p["pid"]
            time.sleep(0.05)
        raise AssertionError(app.external.state())

    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    cfg = AppConfig(simulators={"mujoco": SimulatorConfig(python=str(MUJOCO_PY)), "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(a), a, port=port, verbose=False, workspaces=[tmp_path])
    app.external.ask = False
    try:
        app.start()
        pid = started()
        app.open(str(broken))
        assert app.error and app.external.state()["procs"] == {} and not alive(pid)
        assert "did not build" in app.external.state()["note"]
        app.open(str(a))
        pid = started()
        app.open(str(plain))
        assert app.error is None and app.external.state()["procs"] == {} and not alive(pid)
        app.open(str(a))
        pid = started()
        app.external.action("loop.py", "stop")  # stopped by hand: a sync leaves it so, a reload starts it again
        app.reload()  # re-reads the files: a new process (it reads its own files, e.g. a fieldbus config, at start)
        pid2 = started()
        assert pid2 != pid and not alive(pid)
        app.reload()
        assert started() != pid2 and not alive(pid2)
    finally:
        app.close()


def test_external_controllers_ask_first_stop_their_children_and_survive_bad_bytes(tmp_path):
    """A project's commands start only once allowed (remembered per entry); the studio's robot program needs no
    approval. Stop ends what the process started too. Output that is not UTF-8 keeps its log going."""
    import os
    import signal
    import time

    from studio.external import ExternalControllers

    proj_file = tmp_path / "project.yaml"
    proj_file.write_text("schema_version: 1\nname: x\n")
    child_pid = tmp_path / "child.pid"
    (tmp_path / "tool.py").write_text(
        "import subprocess, sys, time\n"
        f"c = subprocess.Popen(['sleep', '60']); open({str(child_pid)!r}, 'w').write(str(c.pid))\n"
        "sys.stdout.buffer.write(b'bad \\xff\\xfe bytes\\n'); sys.stdout.flush()\n"
        "print('still here', flush=True)\ntime.sleep(60)\n")
    project = Project.model_validate({"name": "x", "controllers": [{"use": "tool.py", "type": "external"}]})
    trust = tmp_path / "trusted.json"

    def wait_for(cond, what):
        t0 = time.monotonic()
        while not cond():
            assert time.monotonic() - t0 < 15, what
            time.sleep(0.05)

    ext = ExternalControllers(trust_file=trust)
    try:
        ext.sync(project, proj_file)
        st = ext.state()
        assert st["procs"] == {} and list(st["pending"]) == ["tool.py"] and "tool.py" in st["pending"]["tool.py"]["cmd"]
        assert "not started" in st["note"]
        ext.action("tool.py", "approve")
        assert ext.state()["pending"] == {} and ext.state()["procs"]["tool.py"]["state"] == "running"
        wait_for(lambda: any(x["text"] == "still here" for x in ext.state()["procs"]["tool.py"]["log"]), "its log")
        texts = [x["text"] for x in ext.state()["procs"]["tool.py"]["log"]]
        assert any(t.startswith("bad ") and "\ufffd" in t for t in texts), texts
        wait_for(child_pid.exists, "the child's pid")
        child = int(child_pid.read_text())
        ext.action("tool.py", "stop")
        wait_for(lambda: not _alive(child), "the child stopped with its parent")
    finally:
        ext.close()
    ext = ExternalControllers(trust_file=trust)  # remembered: a new studio starts it without asking
    try:
        ext.sync(project, proj_file)
        assert ext.state()["pending"] == {} and ext.state()["procs"]["tool.py"]["state"] == "running"
        other = Project.model_validate({"name": "x", "controllers": [{"use": "tool.py", "type": "external", "args": "-v"},
                                                                      {"use": "studio:robot_program", "type": "external",
                                                                       "args": "--robot arm"}]})
        ext.sync(other, proj_file)  # other arguments: asked again (and the old one stopped); the robot program not
        assert list(ext.state()["pending"]) == ["tool.py"] and "tool.py" not in ext.state()["procs"]
        assert "studio:robot_program" in ext.state()["procs"]
    finally:
        ext.close()
    if child_pid.exists() and _alive(int(child_pid.read_text())):
        os.kill(int(child_pid.read_text()), signal.SIGKILL)


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"  # a zombie is gone
    except OSError:
        return False


@needs_mujoco
def test_pallet_without_a_robot_refill_and_a_full_stack():
    """A pallet keeps its boxes until a gripper takes them; refill and reset by command. A stacking chute whose
    pallet has room for one layer is full when it is, and the next parcels pile up."""
    proj = _project(_gen("pal", "pallet", pos=(0, 3, 0), refill=0.0),
                    _gen("src", "source", pos=(0.1, 0, 0), interval=1.0, jitter=0.0, pool=12, min_length=0.3,
                         max_length=0.3, min_width=0.25, max_width=0.25, min_height=0.2, max_height=0.2),
                    _gen("belt", "belt", length=2.0, speed=1.0, accel=4.0),
                    _gen("bin", "chute", pos=(2.6, 0, 0), length=0.72, width=0.65, wall=0.3, slide=0.6,
                         entry_height=0.75, mode="keep", stack="pallet", stack_height=0.25, capacity=20))
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        w.request({"op": "build", "project": proj})
        r = _run(w, 14)
        u = r["flow"]["units"]
        assert u["pal"]["on_pallet"] == u["pal"]["active"] == 27  # 3 x 3 a layer, still there
        # 0.64 x 0.57 of pallet: two 0.3 x 0.25 boxes a row, two rows, one layer
        assert u["bin"]["stacked"] == 4 and u["bin"]["stack_full"] and u["bin"]["full"]
        assert u["bin"]["count"] >= 4 and u["bin"]["inside"] >= 1  # the next ones in the bin, not on the pallet
        u = w.request({"op": "command", "command": {"element": "bin", "empty": True}})["flow"]["units"]
        assert u["bin"]["stacked"] == 0 and not u["bin"]["full"]
        u = w.request({"op": "command", "command": {"element": "pal", "refill": True}})["flow"]["units"]
        assert u["pal"]["pallets"] == 2


def test_chute_walls_can_be_left_out():
    """A chute with walls of 0 height is a table (no zero-size boxes); open_side leaves one wall out to pick from."""
    walls = lambda **p: [q for q in expand(_gen("c", "chute", **p)) if "/wall" in q["name"]]  # noqa: E731
    assert len(walls()) == 4 and walls(wall=0.0) == []
    three = walls(open_side="left")
    assert len(three) == 3 and all(q["pos"][1] < 0.3 for q in three)  # no wall at +y
    assert len(walls(open_side="entry", slide=0.5)) == 3  # the slide's end is open anyway: entry adds nothing
    assert all(min(q["size"]) > 0 for q in expand(_gen("c", "chute", wall=0.0, height=0.6)) if q["type"] == "box")


@needs_mujoco
def test_a_chute_without_walls_builds_and_counts():
    proj = _project(_gen("src", "source", pos=(0.1, 0, 0), interval=1.5, jitter=0.0, pool=4, max_length=0.3, max_width=0.3),
                    _gen("belt", "belt", length=2.0, speed=0.8, accel=4.0),
                    _gen("table", "chute", pos=(2.05, 0, 0), length=1.2, width=1.0, height=0.6, wall=0.0, mode="keep"),
                    _gen("bin", "chute", pos=(2.05, 3, 0), wall=0.3, open_side="far"))
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        w.request({"op": "build", "project": proj})
        u = _run(w, 6.0)["flow"]["units"]
        assert u["table"]["count"] >= 1 and u["table"]["inside"] >= 1  # landed on the table and counted there


@needs_mujoco
def test_chute_rates_keep_counting_past_the_kept_times():
    """The chute keeps its last 20000 times; the total and the averages still count every parcel since the reset."""
    import subprocess

    code = ("from studio.workers.flow import _rates; "
            "r = _rates([float(t) for t in range(3500, 3600)], 0.0, 3600.0, trimmed=29900); "
            "assert r['total'] == 30000 and r['per_hour'] == 30000.0 and r['last_min'] == 59, r")
    r = subprocess.run([str(MUJOCO_PY), "-c", code], capture_output=True, text=True, timeout=120,
                       cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr


def test_a_projects_own_python_waits_for_approval_too(tmp_path):
    """An inner controller file of the project, and a PLC mock running a program file, are asked about like any
    command; the studio's own (studio:fieldbus.py, the gateway, a PLC mock without a program) are not. Listing the
    IK solvers reads their files without running them."""
    from studio import ik_plugins
    from studio.external import ExternalControllers

    proj_file = tmp_path / "project.yaml"
    proj_file.write_text("schema_version: 1\nname: x\n")
    (tmp_path / "logic.py").write_text("def step(io):\n    pass\n")
    project = Project.model_validate({"name": "x", "controllers": [
        {"use": "logic.py"}, {"use": "studio:fieldbus.py"},
        {"use": "studio:plc_mock", "type": "external", "args": "--config f.yaml --channel plc --program plc.py", "enabled": False}]})
    ext = ExternalControllers(trust_file=tmp_path / "trusted.json")
    try:
        assert ext.untrusted_inner(project, proj_file) == ["logic.py"]
        assert ext.state()["inner_pending"]["logic.py"]["file"] == str(tmp_path / "logic.py")
        ext.action("logic.py", "approve")
        assert ext.untrusted_inner(project, proj_file) == [] and ext.state()["inner_pending"] == {}
        moved = tmp_path / "copy" / "project.yaml"  # the same files elsewhere (a download): asked again
        assert ext.untrusted_inner(project, moved) == ["logic.py"]
        plc = project.controllers[2]
        assert not ext._is_trusted(proj_file, plc)
        assert ext._is_trusted(proj_file, plc.model_copy(update={"args": "--config f.yaml --channel plc"}))
        ext.trust(proj_file, plc.use, plc.args)  # saved in the Fieldbus tab: allowed
        assert ext._is_trusted(proj_file, plc)
    finally:
        ext.close()

    solvers = tmp_path / "ik_solvers"
    solvers.mkdir()
    marker = tmp_path / "ran"
    (solvers / "mine.py").write_text(f'NAME = "Mine"\nDESCRIPTION = ("two " "parts")\nopen({str(marker)!r}, "w")\n'
                                     "def solve(problem):\n    return None\n")
    (solvers / "broken.py").write_text("def solve(:\n")
    got = {e["name"]: e for e in ik_plugins.discover([solvers])}
    assert got["Mine"]["description"] == "two parts" and got["Mine"]["error"] is None and not marker.exists()
    assert got["broken"]["error"].startswith("SyntaxError")


@needs_mujoco
def test_an_edit_redraws_only_what_changed(tmp_path):
    """After an edit the 3D view keeps every frame and every mesh whose GLB is the same (found by body name): moving a
    sensor sends no mesh, a longer belt only its own; removing an element (the bodies renumbered) leaves the same
    nodes a full redraw draws, each mesh tied to its own body."""
    import shutil
    import socket
    import sys

    from studio.app import StudioApp, _node
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "conveyor_line", tmp_path / "line")
    path = tmp_path / "line" / "project.yaml"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(python=str(MUJOCO_PY)),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=port, verbose=False)
    sc = app.server.scene
    sent = []
    add_glb = sc.add_glb
    sc.add_glb = lambda name, data, *a, **k: (sent.append(name), add_glb(name, data, *a, **k))[1]
    try:
        app.load()
        total = len(sent)
        assert total > 20 and app.error is None
        el = lambda i: next(e for e in app.project.elements if e.id == i)  # noqa: E731
        sent.clear()
        app.edit({"action": "update", "id": "eye_1", "changes": {"pose": {"pos": [3.3, 0, 0]}}})
        assert app.error is None and sent == []
        sent.clear()
        app.edit({"action": "update", "id": "belt_in", "changes": {"params": {**el("belt_in").params, "length": 3.7}}})
        assert sent and all("belt_in" in n for n in sent) and len(sent) < total / 2, sent
        app.edit({"action": "remove", "id": "belt_in"})
        assert app.error is None
        names = set(sc._handle_from_node_name)
        for h in app.meshes["visual"] + app.meshes["collision"]:
            kind, body = app._mesh_body[id(h)]
            assert h.name.startswith(_node(app.scene["bodies"][body]["name"]) + "/"), (h.name, body)
        app._drawn_frames, app._drawn_meshes = {}, {}  # a full redraw for comparison
        app._draw(app.scene)
        assert set(sc._handle_from_node_name) == names
    finally:
        app.external.close()
        app.server.stop()
        if app.worker:
            app.worker.close()


@needs_mujoco
def test_control_panel_buttons_and_lamps(tmp_path):
    """A control panel: a press holds a button for press_time (or until released), a controller reads the buttons
    and lights the lamps (start latches running, stop drops it), the app gets each button's and lamp's place."""
    (tmp_path / "ctrl.py").write_text(
        "def step(io):\n"
        "    b = io.state('panel')['buttons']\n"
        "    if b['start']: io.memory['run'] = True\n"
        "    if b['stop']: io.memory['run'] = False\n"
        "    io.command('panel', led='running', lit=io.memory.get('run', False))\n")
    p = Project.model_validate({"name": "c", "simulator": "mujoco", "controller": "ctrl.py", "elements": [
        {"id": "ground", "type": "ground"},
        _gen("panel", "control_panel", pos=(1, 0, 0), buttons="start:green, stop:red, e_stop:red", leds="running, fault:red",
             press_time=0.2)]})
    with WorkerClient("mujoco", MUJOCO_PY) as w:
        scene = w.request({"op": "build", "project": worker_payload(p, tmp_path)})["scene"]
        pan = scene["flow"]["panels"]["panel"]
        assert [b["name"] for b in pan["buttons"]] == ["start", "stop", "e_stop"] and [b["name"] for b in pan["leds"]] == ["running", "fault"]
        assert all(0.9 < b["pos"][0] < 1.2 and b["pos"][2] > 0.9 for b in pan["buttons"])  # on its face, in the world
        u = _run(w, 0.1)["flow"]["units"]["panel"]
        assert u["buttons"] == {"start": False, "stop": False, "e_stop": False} and u["leds"] == {"running": False, "fault": False}
        u = w.request({"op": "command", "command": {"element": "panel", "press": "start"}})["flow"]["units"]["panel"]
        assert u["buttons"]["start"] and u["presses"]["start"] == 1
        u = _run(w, 0.1)["flow"]["units"]["panel"]
        assert u["buttons"]["start"] and u["leds"]["running"]
        u = _run(w, 0.3)["flow"]["units"]["panel"]
        assert not u["buttons"]["start"] and u["leds"]["running"]  # released after press_time; the lamp stays (latched)
        w.request({"op": "command", "command": {"element": "panel", "press": "stop", "seconds": 0}})
        u = _run(w, 1.0)["flow"]["units"]["panel"]
        assert u["buttons"]["stop"] and not u["leds"]["running"]  # held until released
        w.request({"op": "command", "command": {"element": "panel", "release": "stop"}})
        u = w.request({"op": "command", "command": {"element": "panel", "led": "fault"}})["flow"]["units"]["panel"]
        assert not u["buttons"]["stop"] and u["leds"]["fault"]
        from studio.worker_client import WorkerError

        with pytest.raises(WorkerError, match="no button 'nope'"):
            w.request({"op": "command", "command": {"element": "panel", "press": "nope"}})


@needs_mujoco
def test_control_panel_in_the_3d_view(tmp_path):
    """The 3D view draws a control panel's buttons and lamps as nodes of their own: a click on a button (_press)
    presses it (sunk in), a lamp lit from Explore turns bright; the same nodes, changed in place."""
    import shutil
    import socket
    import sys

    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project

    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "conveyor_line", tmp_path / "line")
    path = tmp_path / "line" / "project.yaml"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(python=str(MUJOCO_PY)),
                                "isaac": SimulatorConfig()})
    app = StudioApp(cfg, load_project(path), path, port=port, verbose=False)
    try:
        app.load()
        app.edit({"action": "add", "kind": "control_panel", "pos": [0.0, -2.0, 0.0]})
        assert app.error is None
        pid = next(e.id for e in app.project.elements if getattr(e, "kind", None) == "control_panel")
        nodes = app._panel_nodes[pid]
        assert set(nodes) == {"button_start", "button_stop", "button_reset", "led_running", "led_fault"}
        start, fault = nodes["button_start"], nodes["led_fault"]
        up, dark = np.array(start.position), tuple(fault.color)
        app._press(pid, "start")
        assert app.flow["units"][pid]["buttons"]["start"] and app.flow["units"][pid]["presses"]["start"] == 1
        assert app._panel_nodes[pid]["button_start"] is start and np.array(start.position)[2] != up[2]
        app.command({"element": pid, "led": "fault", "lit": True})
        assert app._panel_nodes[pid]["led_fault"] is fault and tuple(fault.color) != dark
        app._press(pid, "nope")  # said as a toast, not raised in viser's thread
    finally:
        app.external.close()
        app.server.stop()
        if app.worker:
            app.worker.close()
