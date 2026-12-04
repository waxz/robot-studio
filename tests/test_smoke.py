"""M0 smoke tests: config, probe, rules, doctor end to end. Fast: no torch import, no real simulator venv needed."""

import json
import sys

import pytest

from studio import cli
from studio.config import AppConfig, SimulatorConfig, load_config, write_template
from studio.doctor import format_report, load_rules, run_doctor
from studio.doctor.checks import _package_checks, _torch_checks, run_probe, torch_wheel, version_tuple
from studio.doctor.system import parse_driver_cuda, parse_nvidia_smi_query


def test_config_defaults_and_template(tmp_path):
    assert AppConfig().server.port == 8090
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml")
    p = write_template(tmp_path / "studio.toml")
    cfg, src = load_config(p)
    assert src == p
    assert cfg.server.host == "127.0.0.1"
    assert cfg.simulator("mujoco").python is None
    assert cfg.simulator("isaac").python is None
    with pytest.raises(FileExistsError):
        write_template(p)


def test_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text("[server]\nprot = 1\n")
    with pytest.raises(Exception):
        load_config(p)


def test_probe_current_interpreter():
    out = run_probe(sys.executable, ["pydantic", "surely-not-a-package"], import_torch=False)
    assert out["python"].startswith(f"{sys.version_info.major}.{sys.version_info.minor}")
    assert out["packages"]["pydantic"]
    assert out["packages"]["surely-not-a-package"] is None


def test_probe_missing_interpreter():
    assert "error" in run_probe("/nonexistent/python", [], import_torch=False)


def test_parsers_and_versions():
    gpus = parse_nvidia_smi_query("NVIDIA GeForce RTX 3070, 8192, 595.99.02, 8.6\n")
    assert gpus == [{"name": "NVIDIA GeForce RTX 3070", "vram_gb": 8.0, "driver": "595.99.02",
                     "compute_capability": "8.6"}]
    assert parse_driver_cuda("| Driver Version: 595.99.02   CUDA Version: 13.2 |") == "13.2"
    assert version_tuple("2.14.1+cu130") == (2, 14, 1)
    assert version_tuple("3.2.0rc1") == (3, 2, 0)
    rules = load_rules()
    assert torch_wheel("13.2", rules) == "cu130"
    assert torch_wheel("12.9", rules) == "cu128"
    assert torch_wheel(None, rules) == "cpu"


def test_rules_flag_missing_and_old_packages():
    spec = load_rules()["simulators"]["mujoco"]["required"]
    fmt = {"python": "/venv/bin/python", "torch_wheel": "cu130"}
    missing = _package_checks("mujoco", {"packages": {"mujoco": None, "numpy": "2.0"}}, spec, True, fmt)
    assert [c.status for c in missing][:2] == ["fail", "ok"]
    # the worker's mesh loaders are required too: absent from this probe, so missing
    assert {c.message.split()[0]: c.status for c in missing[2:]} == {p: "fail" for p in ("trimesh", "pillow", "pycollada", "mjviser")}
    assert "/venv/bin/python" in missing[0].fix[0]
    old = _package_checks("mujoco", {"packages": {"mujoco": "3.1.6", "numpy": "2.0"}}, spec, True, fmt)
    assert old[0].status == "fail" and "< 3.2.0" in old[0].message


def test_torch_newer_than_driver_fails():
    probe = {"torch": {"cuda_build": "13.0", "cuda_available": False, "device": None}}
    checks = _torch_checks("mujoco", probe, {"driver_cuda": "12.4", "gpus": [{}]})
    assert {c.id: c.status for c in checks} == {"mujoco.torch.driver": "fail", "mujoco.torch.cuda": "fail"}


def test_doctor_end_to_end():
    cfg = AppConfig(simulators={"mujoco": SimulatorConfig(python=sys.executable), "isaac": SimulatorConfig()})
    report = run_doctor(cfg, import_torch=False)
    ids = {c.id: c for c in report.checks}
    assert ids["studio.python"].status == "ok"
    assert ids["mujoco.python"].status == "ok"
    assert ids["isaac.python"].status == "info"  # not configured
    assert "os" in report.system and "gpus" in report.system
    text = format_report(report)
    assert "System" in text and "mujoco" in text


def test_cli_doctor_json(tmp_path, capsys):
    p = write_template(tmp_path / "studio.toml")
    code = cli.main(["--config", str(p), "doctor", "--json", "--no-import", "--only", "studio"])
    data = json.loads(capsys.readouterr().out)
    assert code in (0, 1)
    assert data["config_file"] == str(p)
    assert any(c["id"] == "studio.python" for c in data["checks"])
