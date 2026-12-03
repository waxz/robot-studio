"""`studio doctor --smoke`: the runner (with fake smoke programs) and, when the venv exists, the real MuJoCo test."""

import sys
from pathlib import Path

import pytest

from studio.config import SimulatorConfig
from studio.doctor import checks
from studio.doctor.checks import Check, _smoke_checks, run_smoke

FAKE = {
    "pass.py": 'print("noise"); print(\'STUDIO_SMOKE {"ok": true, "steps": [{"name": "a", "ok": true, '
               '"detail": "fine", "seconds": 0.1}, {"name": "b", "ok": true, "detail": "skipped: no GPU", '
               '"seconds": 0}]}\')',
    "fail.py": 'print(\'STUDIO_SMOKE {"ok": false, "steps": [{"name": "a", "ok": false, "detail": "boom", '
               '"seconds": 0.1}]}\')',
    "crash.py": 'raise SystemExit("cannot start the simulator")',
    "noisy.py": 'print("Error: libxml2.so.2: cannot open shared object file"); '
                'print("Extension python module: \'omni.x\' in \'/p\' failed to load"); '
                'print("Extension python module: \'omni.x\' in \'/p\' failed to load"); '
                'print(\'STUDIO_SMOKE {"ok": true, "steps": []}\')',
    "hang.py": "import time; time.sleep(30)",
    "gif.py": 'import sys; p = sys.argv[sys.argv.index("--gif") + 1]; open(p, "wb").write(b"GIF89a"); '
              'import json; print("STUDIO_SMOKE " + json.dumps({"ok": True, "steps": ['
              '{"name": "physics", "ok": True, "detail": "fine", "seconds": 0},'
              '{"name": "render", "ok": True, "detail": "1 frame: " + p, "seconds": 0, "optional": True}]}))',
    "badgif.py": 'print(\'STUDIO_SMOKE {"ok": true, "steps": [{"name": "render", "ok": false, '
                 '"detail": "no EGL", "seconds": 0, "optional": true}]}\')',
}


@pytest.fixture
def fake_smoke(tmp_path, monkeypatch):
    d = tmp_path / "smoke"
    d.mkdir()
    for name, src in FAKE.items():
        (d / name).write_text(src)
    monkeypatch.setattr(checks, "SMOKE_DIR", d)
    monkeypatch.setattr(checks, "LOG_DIR", tmp_path / "logs")
    return tmp_path


def test_smoke_pass_and_skip(fake_smoke):
    out = run_smoke("mujoco", sys.executable, "pass.py", timeout=30)
    assert [c.status for c in out] == ["ok", "info"]
    assert (fake_smoke / "logs" / "mujoco_smoke.log").read_text().count("noise") == 1


def test_smoke_failed_step(fake_smoke):
    (c,) = run_smoke("mujoco", sys.executable, "fail.py", timeout=30)
    assert c.status == "fail" and "boom" in c.message and "mujoco_smoke.log" in c.fix[0]


def test_smoke_crash_and_timeout(fake_smoke):
    (c,) = run_smoke("isaac", sys.executable, "crash.py", timeout=30)
    assert c.status == "fail" and "cannot start the simulator" in c.message
    (c,) = run_smoke("isaac", sys.executable, "hang.py", timeout=1)
    assert c.status == "fail" and "timed out" in c.message


def test_smoke_skipped_without_eula_or_packages(fake_smoke, monkeypatch):
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    spec = {"smoke": {"script": "pass.py"}, "eula_env": "OMNI_KIT_ACCEPT_EULA"}
    (c,) = _smoke_checks("isaac", sys.executable, spec, SimulatorConfig(accept_eula=False), [])
    assert c.status == "warn" and "EULA" in c.message
    missing = [Check(id="isaac.package.isaacsim", status="fail", message="")]
    (c,) = _smoke_checks("isaac", sys.executable, spec, SimulatorConfig(accept_eula=True), missing)
    assert c.status == "warn" and "packages" in c.message
    out = _smoke_checks("isaac", sys.executable, spec, SimulatorConfig(accept_eula=True), [])
    assert [c.status for c in out] == ["ok", "info"]


ROBOT_PY = Path("~/.venv-robot/bin/python").expanduser()


@pytest.mark.skipif(not ROBOT_PY.exists(), reason="no MuJoCo venv at ~/.venv-robot")
def test_real_mujoco_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "LOG_DIR", tmp_path)
    out = run_smoke("mujoco", str(ROBOT_PY), "mujoco_smoke.py", timeout=300, gif=True)
    assert all(c.status in ("ok", "info") for c in out), [c.message for c in out]
    assert (tmp_path / "mujoco_smoke.gif").stat().st_size > 10_000
    assert any("MjSpec.attach" in c.message for c in out)


def test_smoke_log_warnings_from_rules(fake_smoke):
    from studio.doctor import load_rules

    rules = load_rules()["simulators"]["isaac"]["smoke"]["log_warnings"]
    out = run_smoke("isaac", sys.executable, "noisy.py", timeout=30, log_warnings=rules)
    msgs = sorted(c.message for c in out)
    assert msgs == ["Isaac extension omni.x failed to load", "missing system library libxml2.so.2"]
    assert all(c.status == "warn" for c in out)


def test_smoke_gif(fake_smoke):
    physics, render = run_smoke("mujoco", sys.executable, "gif.py", timeout=30, gif=True)
    gif = fake_smoke / "logs" / "mujoco_smoke.gif"
    assert gif.exists() and render.file == str(gif) and physics.file is None
    (c,) = run_smoke("mujoco", sys.executable, "badgif.py", timeout=30, gif=True)
    assert c.status == "warn"  # rendering is optional: the physics may still be fine
    assert not gif.exists()  # the old GIF was removed, never shown as if it were new
