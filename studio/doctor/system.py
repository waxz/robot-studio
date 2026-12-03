"""Machine facts: OS, CPU, RAM, disk, NVIDIA GPU and driver, CUDA toolkit. Every field may be None."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path


def _run(cmd: list[str], timeout: float = 15) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def _os_name() -> str:
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip('"')
    except OSError:
        pass
    return f"{platform.system()} {platform.release()}"


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _ram_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 2**20, 1)
    except (OSError, ValueError):
        pass
    return None


def parse_nvidia_smi_query(text: str) -> list[dict]:
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        name, mem_mib, driver, cc = parts
        try:
            vram = round(float(mem_mib) / 1024, 1)
        except ValueError:
            vram = None
        gpus.append({"name": name, "vram_gb": vram, "driver": driver, "compute_capability": cc})
    return gpus


def parse_driver_cuda(text: str) -> str | None:
    m = re.search(r"CUDA Version:\s*([\d.]+)", text)
    return m.group(1) if m else None


def _gpu() -> dict:
    q = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"])
    header = _run(["nvidia-smi"])
    nvcc = _run(["nvcc", "--version"]) or _run(["/usr/local/cuda/bin/nvcc", "--version"])
    m = re.search(r"release ([\d.]+)", nvcc or "")
    return {
        "nvidia_smi": q is not None,
        "gpus": parse_nvidia_smi_query(q) if q else [],
        "driver_cuda": parse_driver_cuda(header) if header else None,
        "nvcc": m.group(1) if m else None,
    }


def disk_free_gb(path: str | Path) -> float | None:
    p = Path(path).expanduser()
    while not p.exists() and p != p.parent:  # a workspace may not exist yet: use its nearest parent
        p = p.parent
    try:
        return round(shutil.disk_usage(p).free / 2**30, 1)
    except OSError:
        return None


def collect(paths: dict[str, str] | None = None) -> dict:
    """paths: label -> path whose free disk space to report (home is always included)."""
    disks = {"home": disk_free_gb("~")}
    for label, p in (paths or {}).items():
        disks[label] = disk_free_gb(p)
    return {
        "os": _os_name(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "cpu": _cpu_model(),
        "cpu_threads": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "disk_free_gb": disks,
        **_gpu(),
    }
