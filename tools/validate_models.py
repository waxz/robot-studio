"""Validate open-source robot models from GitHub with the built-in loader (tools/models.yaml).

    ~/.venv-studio/bin/python tools/validate_models.py                      # clone what is missing, check all
    ~/.venv-studio/bin/python tools/validate_models.py --mujoco ~/.venv-robot/bin/python --html /tmp/models.html

Each model: loaded without ROS (xacro expanded, packages found in its repository), then `studio check`. With
--mujoco, the same prepared URDF is compiled by MuJoCo (the MuJoCo worker) and compared: total mass of the compiled
model, and every link's position at the initial pose.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio.urdf.validate import html_report, named, validate  # noqa: E402

CACHE = Path("~/.cache/robot_studio/models").expanduser()


def clone(name: str, spec: dict) -> Path:
    dest = CACHE / name
    if dest.exists():
        return dest
    CACHE.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "-q", "--depth", "1"]
    if spec.get("branch"):
        cmd += ["-b", spec["branch"]]
    if spec.get("sparse"):
        cmd += ["--filter=blob:none", "--sparse"]
    subprocess.run([*cmd, spec["url"], str(dest)], check=True)
    if spec.get("sparse"):
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", *spec["sparse"]], check=True)
    return dest


def mujoco_compare(python: str, report: dict) -> dict:
    from studio.worker_client import WorkerClient

    project = {"elements": [{"id": "robot", "type": "robot", "asset": report["model"]["urdf"], "base": "fixed",
                             "pose": {}, "initial_joints": {}}]}
    with WorkerClient("mujoco", python) as w:
        scene = w.request({"op": "build", "project": project}, timeout=600)["scene"]
    names = [b["name"].split("/", 1)[1] for b in scene["bodies"][1:]]
    return {"mass": scene["elements"]["robot"]["mass"], "links": len(names),
            "pos": dict(zip(names, np.asarray(scene["poses"]["pos"])[1:].tolist()))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--catalog", default=str(Path(__file__).with_name("models.yaml")))
    ap.add_argument("--only", action="append", help="model names containing this text")
    ap.add_argument("--mujoco", metavar="PYTHON", help="also compile each model with MuJoCo (that venv's python)")
    ap.add_argument("--html", help="write an HTML report")
    ap.add_argument("--json", help="write the reports as JSON")
    args = ap.parse_args()
    cat = yaml.safe_load(Path(args.catalog).read_text())
    reports, rows = [], []
    for m in cat["models"]:
        if args.only and not any(o.lower() in m["name"].lower() for o in args.only):
            continue
        root = clone(m["repo"], cat["repos"][m["repo"]])
        mirror = {"frame": m["mirror"], "normal": "y"} if m.get("mirror") else None
        try:
            r = validate(root / m["file"], m.get("args"), None, None, mirror)
        except Exception as e:
            print(f"{m['name']:22s} FAILED {type(e).__name__}: {e}")
            rows.append((m["name"], "load failed"))
            continue
        r["model"]["name"] = m["name"]
        cmp = ""
        if args.mujoco:
            try:
                mj = mujoco_compare(args.mujoco, r)
                from studio.workers.builtin_worker import BuiltinWorker

                w = BuiltinWorker()
                sc = w.build({"elements": [{"id": "robot", "type": "robot", "asset": r["model"]["urdf"], "pose": {}}]})
                mine = {b["name"].split("/", 1)[1]: p for b, p in zip(sc["bodies"][1:], np.asarray(sc["poses"]["pos"])[1:])}
                common = [n for n in mine if n in mj["pos"]]
                dpos = max((float(np.linalg.norm(np.asarray(mine[n]) - np.asarray(mj["pos"][n]))) for n in common), default=0.0)
                r["mujoco"] = {"mass": mj["mass"], "links": mj["links"], "max_link_offset": dpos}
                cmp = f" | MuJoCo {mj['mass']:8.3f} kg, {mj['links']:3d} bodies, FK Δ {dpos:.1e} m"
            except Exception as e:
                r["mujoco"] = {"error": str(e)}
                cmp = f" | MuJoCo failed: {str(e).splitlines()[0][:80]}"
        s = r["summary"]
        print(f"{m['name']:22s} {r['model']['links']:3d} links {r['model']['dof']:2d} DoF {r['model']['mass']:8.3f} kg "
              f"| {s['error']} err {s['warning']:2d} warn {s['info']:2d} notes | {r['seconds']:5.1f} s{cmp}")
        for i in r["issues"]:
            if i["severity"] != "info":
                print(f"{'':24s}{i['severity']}: [{i['category']}] {named(i)}")
        reports.append(r)
    if args.html:
        Path(args.html).write_text(html_report(reports))
        print(f"HTML: {args.html}")
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
