"""Doctor checks: probe each environment and compare the facts with the rules file."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from importlib import resources
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from studio.config import SIMULATORS, AppConfig
from studio.doctor import system

Status = Literal["ok", "info", "warn", "fail"]
PROBE = Path(__file__).with_name("probe.py")


class Check(BaseModel):
    id: str  # e.g. "mujoco.package.mujoco"
    status: Status
    message: str
    fix: list[str] = Field(default_factory=list)
    file: str | None = None  # a file this check produced for a person to look at, e.g. the smoke test GIF


class Report(BaseModel):
    config_file: str | None
    system: dict
    environments: dict[str, dict]  # name -> probe output, or {"error": ...}
    checks: list[Check]

    @property
    def worst(self) -> Status:
        order = ["ok", "info", "warn", "fail"]
        return max((c.status for c in self.checks), key=order.index, default="ok")


def load_rules(path: Path | str | None = None) -> dict:
    if path:
        return yaml.safe_load(Path(path).read_text())
    return yaml.safe_load(resources.files("studio.doctor").joinpath("rules/default.yaml").read_text())


def version_tuple(v: str | None) -> tuple[int, ...]:
    """Leading numeric release: "2.14.1+cu130" -> (2, 14, 1), "3.2.0rc1" -> (3, 2, 0)."""
    m = re.match(r"\d+(?:\.\d+)*", (v or "").strip())
    return tuple(int(x) for x in m.group(0).split(".")) if m else ()


def run_probe(python: Path | str, packages: list[str], import_torch: bool = True, timeout: float = 180) -> dict:
    cmd = [str(python), "-I", str(PROBE), *packages]
    if import_torch:
        cmd.append("--import-torch")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return {"error": f"interpreter not found: {python}"}
    except subprocess.TimeoutExpired:
        return {"error": f"probe timed out after {timeout:.0f} s"}
    lines = r.stdout.strip().splitlines()
    if r.returncode != 0 or not lines:
        return {"error": (r.stderr.strip().splitlines() or ["probe failed"])[-1]}
    return json.loads(lines[-1])


def torch_wheel(driver_cuda: str | None, rules: dict) -> str:
    have = version_tuple(driver_cuda)
    for min_cuda, tag in rules.get("torch_cuda_wheels", []):
        if have and have >= version_tuple(min_cuda):
            return tag
    return "cpu"


def _package_checks(env: str, probe: dict, spec: dict, required: bool, fmt: dict) -> list[Check]:
    out = []
    for name, rule in (spec or {}).items():
        rule = rule or {}
        have = probe["packages"].get(name)
        why = f" ({rule['why']})" if rule.get("why") else ""
        fix = [rule["install"].format(**fmt)] if rule.get("install") else []
        cid = f"{env}.package.{name}"
        if have is None:
            status = "fail" if required else "info"
            out.append(Check(id=cid, status=status, message=f"{name} not installed{why}", fix=fix))
        elif rule.get("min") and version_tuple(have) < version_tuple(rule["min"]):
            status = "fail" if required else "warn"
            out.append(Check(id=cid, status=status, message=f"{name} {have} < {rule['min']}{why}", fix=fix))
        else:
            out.append(Check(id=cid, status="ok", message=f"{name} {have}"))
    return out


def _torch_checks(env: str, probe: dict, sysinfo: dict) -> list[Check]:
    t = probe.get("torch")
    if not t:
        return []
    cid = f"{env}.torch.cuda"
    if "error" in t:
        return [Check(id=cid, status="fail", message=f"import torch failed: {t['error']}")]
    if not t["cuda_build"]:
        status = "warn" if sysinfo["gpus"] else "info"
        return [Check(id=cid, status=status, message="torch is a CPU-only build")]
    out = []
    drv = sysinfo.get("driver_cuda")
    if drv and version_tuple(t["cuda_build"])[:2] > version_tuple(drv)[:2]:
        out.append(Check(id=f"{env}.torch.driver", status="fail",
                         message=f"torch is built for CUDA {t['cuda_build']}, the driver supports only up to {drv}",
                         fix=["install a torch build for an older CUDA, or a newer NVIDIA driver"]))
    if t["cuda_available"]:
        out.append(Check(id=cid, status="ok", message=f"torch CUDA {t['cuda_build']} on {t['device']}"))
    else:
        out.append(Check(id=cid, status="fail", message=f"torch CUDA {t['cuda_build']} build, but no GPU is usable"))
    return out


def _gpu_checks(env: str, spec: dict, sysinfo: dict) -> list[Check]:
    if not spec.get("gpu_required"):
        return []
    gpus = sysinfo["gpus"]
    if not gpus:
        return [Check(id=f"{env}.gpu", status="fail", message="an NVIDIA GPU is required, none found")]
    g = max(gpus, key=lambda g: g["vram_gb"] or 0)
    out = []
    vram, lo, hi = g["vram_gb"] or 0, spec.get("min_vram_gb", 0), spec.get("recommended_vram_gb", 0)
    status = "fail" if vram < lo else "warn" if vram < hi else "ok"
    note = {"fail": f", minimum {lo} GB", "warn": f", {hi} GB recommended", "ok": ""}[status]
    out.append(Check(id=f"{env}.gpu.vram", status=status, message=f"{g['name']} with {vram:g} GB{note}"))
    cc = spec.get("min_compute_capability")
    if cc and version_tuple(g["compute_capability"]) < version_tuple(cc):
        out.append(Check(id=f"{env}.gpu.arch", status="fail",
                         message=f"compute capability {g['compute_capability']} < {cc} (RTX GPU needed)"))
    return out


def _eula_check(env: str, spec: dict, sim_cfg) -> list[Check]:
    var = spec.get("eula_env")
    if not var:
        return []
    if sim_cfg.accept_eula or os.environ.get(var, "").upper() == "YES":
        return [Check(id=f"{env}.eula", status="ok", message="NVIDIA Omniverse EULA accepted")]
    return [Check(id=f"{env}.eula", status="warn", message="NVIDIA Omniverse EULA not accepted yet",
                  fix=[f"set accept_eula = true under [simulators.{env}] in studio.toml, or export {var}=YES"])]


def _system_checks(sysinfo: dict, rules: dict) -> list[Check]:
    r = rules.get("system", {})
    out = []
    ram = sysinfo.get("ram_gb")
    if ram is not None:
        ok = ram >= r.get("min_ram_gb", 0)
        out.append(Check(id="system.ram", status="ok" if ok else "warn",
                         message=f"{ram:g} GB RAM" + ("" if ok else f", {r['min_ram_gb']} GB recommended")))
    for label, free in sysinfo["disk_free_gb"].items():
        if free is None:
            continue
        ok = free >= r.get("min_free_disk_gb", 0)
        out.append(Check(id=f"system.disk.{label}", status="ok" if ok else "warn",
                         message=f"{free:g} GB free ({label})"))
    if not sysinfo["nvidia_smi"]:
        out.append(Check(id="system.driver", status="warn", message="nvidia-smi not found: no NVIDIA driver",
                         fix=[rules.get("driver_install", "")] if rules.get("driver_install") else []))
    else:
        out.append(Check(id="system.driver", status="ok",
                         message=f"driver {sysinfo['gpus'][0]['driver'] if sysinfo['gpus'] else '?'}, "
                                 f"CUDA {sysinfo['driver_cuda']}"))
    return out


SMOKE_DIR = Path(__file__).with_name("smoke")
SMOKE_MARK = "STUDIO_SMOKE "
LOG_DIR = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "robot_studio" / "doctor"


def run_smoke(env: str, python: str, script: str, timeout: float, extra_env: dict | None = None,
              log_warnings: list[dict] | None = None, gif: bool = False) -> list[Check]:
    """Run a smoke program (studio/doctor/smoke/<script>) with the simulator's interpreter, one Check per step.

    The full output goes to ~/.cache/robot_studio/doctor/<env>_smoke.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"{env}_smoke.log"
    cmd = [python, "-I", str(SMOKE_DIR / script)]
    gif_path = LOG_DIR / f"{env}_smoke.gif"
    if gif:
        gif_path.unlink(missing_ok=True)  # never show a GIF from an earlier run
        cmd += ["--gif", str(gif_path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=LOG_DIR,
                           env={**os.environ, **(extra_env or {})})
        out, err, note = r.stdout, r.stderr, f"exit code {r.returncode}"
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        note = f"timed out after {timeout:.0f} s"
    log.write_text(f"$ {' '.join(cmd)}\n# {note}\n--- stdout\n{out}\n--- stderr\n{err}")
    warnings = []
    for rule in log_warnings or []:
        for m in dict.fromkeys(mm.group(1) for mm in re.finditer(rule["pattern"], out + "\n" + err)):
            fix = [rule["fix"].format(m)] if rule.get("fix") else []
            warnings.append(Check(id=f"{env}.smoke.log", status="warn", message=rule["message"].format(m),
                                  fix=fix + [f"see the full log: {log}"]))
    lines = [ln for ln in out.splitlines() if ln.startswith(SMOKE_MARK)]
    if not lines:
        last = (err.strip().splitlines() or [note])[-1]
        return [Check(id=f"{env}.smoke", status="fail", message=f"smoke test gave no result ({note}): {last}",
                      fix=[f"see the full log: {log}"])] + warnings
    result = json.loads(lines[-1][len(SMOKE_MARK):])
    checks = []
    for i, st in enumerate(result["steps"]):
        skipped = st["ok"] and str(st["detail"]).startswith("skipped")
        status = "info" if skipped else "ok" if st["ok"] else "warn" if st.get("optional") else "fail"
        checks.append(Check(id=f"{env}.smoke.{i}", status=status,
                            message=f"smoke: {st['name']}: {st['detail']} ({st['seconds']:g} s)",
                            fix=[] if st["ok"] else [f"see the full log: {log}"],
                            file=str(gif_path) if st["ok"] and str(gif_path) in str(st["detail"]) else None))
    return checks + warnings


def _smoke_checks(env: str, python: str, spec: dict, sim_cfg, checks_so_far: list[Check],
                  gif: bool = False) -> list[Check]:
    smoke = spec.get("smoke")
    if not smoke:
        return []
    if any(c.id.startswith(f"{env}.package.") and c.status == "fail" for c in checks_so_far):
        return [Check(id=f"{env}.smoke", status="warn", message="smoke test skipped: required packages are missing")]
    extra = {}
    var = spec.get("eula_env")
    if var:
        if not (sim_cfg.accept_eula or os.environ.get(var, "").upper() == "YES"):
            return [Check(id=f"{env}.smoke", status="warn", message="smoke test skipped: EULA not accepted")]
        extra[var] = "YES"
    return run_smoke(env, python, smoke["script"], float(smoke.get("timeout", 300)), extra,
                     smoke.get("log_warnings"), gif=gif)


def run_doctor(cfg: AppConfig, config_file: Path | None = None, rules: dict | None = None,
               import_torch: bool = True, only: list[str] | None = None, smoke: bool = False,
               gif: bool = False) -> Report:
    """only: names of environments to check ("studio", "mujoco", "isaac"); None = all.
    smoke: also run each simulator's smoke program (Isaac Sim: about 10 s, minutes on its first start).
    gif: the smoke programs also render a GIF to look at (implies smoke)."""
    smoke = smoke or gif
    rules = rules or load_rules()
    sysinfo = system.collect({f"workspace {w}": w for w in cfg.server.workspaces})
    checks = _system_checks(sysinfo, rules)
    envs: dict[str, dict] = {}
    wheel = torch_wheel(sysinfo["driver_cuda"], rules)

    targets: list[tuple[str, str | None, dict]] = [("studio", sys.executable, rules.get("studio", {}))]
    for name in SIMULATORS:
        p = cfg.simulator(name).python_path()
        targets.append((name, str(p) if p else None, rules.get("simulators", {}).get(name, {})))

    for env, python, spec in targets:
        if only and env not in only:
            continue
        if python is None:
            checks.append(Check(id=f"{env}.python", status="info", message="not configured",
                                fix=[f'set python = "<venv>/bin/python" under [simulators.{env}] in studio.toml']))
            continue
        names = list({**(spec.get("required") or {}), **(spec.get("optional") or {})})
        probe = run_probe(python, names, import_torch=import_torch and env != "studio")
        envs[env] = probe
        if "error" in probe:
            checks.append(Check(id=f"{env}.python", status="fail", message=probe["error"]))
            continue
        checks.append(Check(id=f"{env}.python", status="ok", message=f"Python {probe['python']} ({python})"))
        fmt = {"python": python, "torch_wheel": wheel}
        checks += _package_checks(env, probe, spec.get("required"), True, fmt)
        checks += _package_checks(env, probe, spec.get("optional"), False, fmt)
        checks += _torch_checks(env, probe, sysinfo)
        checks += _gpu_checks(env, spec, sysinfo)
        checks += _eula_check(env, spec, cfg.simulator(env)) if env in SIMULATORS else []
        if smoke and env in SIMULATORS:
            checks += _smoke_checks(env, python, spec, cfg.simulator(env), checks, gif=gif)

    return Report(config_file=str(config_file) if config_file else None, system=sysinfo,
                  environments=envs, checks=checks)
