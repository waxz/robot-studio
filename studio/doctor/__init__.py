"""`studio doctor`: check the machine and each simulator's environment."""

from studio.doctor.checks import Check, Report, load_rules, run_doctor

__all__ = ["Check", "Report", "load_rules", "run_doctor", "format_report"]

MARK = {"ok": "ok  ", "info": "info", "warn": "WARN", "fail": "FAIL"}


def format_report(report: Report, verbose: bool = False) -> str:
    s = report.system
    lines = ["System"]
    lines.append(f"  {s['os']}, kernel {s['kernel']}, {s['arch']}")
    lines.append(f"  CPU: {s['cpu']} ({s['cpu_threads']} threads), RAM: {s['ram_gb']} GB")
    for g in s["gpus"]:
        lines.append(f"  GPU: {g['name']}, {g['vram_gb']} GB, compute {g['compute_capability']}, driver {g['driver']}")
    lines.append(f"  driver CUDA: {s['driver_cuda']}, CUDA toolkit (nvcc): {s['nvcc']}")
    lines.append(f"  config: {report.config_file or 'built-in defaults (run `studio config init`)'}")

    groups: dict[str, list] = {}
    for c in report.checks:
        groups.setdefault(c.id.split(".")[0], []).append(c)
    for group, checks in groups.items():
        lines.append("")
        lines.append(group)
        for c in checks:
            if c.status == "ok" and not verbose and c.id.split(".")[1] == "package":
                continue
            lines.append(f"  [{MARK[c.status]}] {c.message}")
            for f in c.fix:
                lines.append(f"         fix: {f}")
            if c.file:
                lines.append(f"         open: {c.file}")
        if not verbose:
            n_ok = sum(c.status == "ok" and c.id.split(".")[1] == "package" for c in checks)
            if n_ok:
                names = ", ".join(c.message for c in checks if c.status == "ok" and c.id.split(".")[1] == "package")
                lines.append(f"  [{MARK['ok']}] {names}")
    counts = {k: sum(c.status == k for c in report.checks) for k in ("fail", "warn")}
    lines += ["", f"{counts['fail']} failed, {counts['warn']} warnings"]
    return "\n".join(lines)
