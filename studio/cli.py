"""Command-line interface: `studio doctor`, `studio config`. More commands arrive with later milestones."""

from __future__ import annotations

import argparse
import sys

from studio import __version__
from studio.config import DEFAULT_PATH, load_config, write_template


def _doctor(args) -> int:
    from studio.doctor import format_report, load_rules, run_doctor

    cfg, cfg_file = load_config(args.config)
    report = run_doctor(cfg, cfg_file, rules=load_rules(args.rules), import_torch=not args.no_import,
                        only=args.only or None, smoke=args.smoke, gif=args.gif)
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(format_report(report, verbose=args.verbose))
    return 1 if report.worst == "fail" else 0


def _config(args) -> int:
    if args.action == "init":
        try:
            p = write_template(args.config, force=args.force)
        except FileExistsError as e:
            print(f"{e} exists; use --force to overwrite", file=sys.stderr)
            return 1
        print(f"wrote {p}")
        return 0
    cfg, cfg_file = load_config(args.config)
    print(f"# {cfg_file or 'built-in defaults; no file at ' + str(DEFAULT_PATH)}")
    print(cfg.model_dump_json(indent=2))
    return 0


def _xacro_args(items: list[str] | None) -> dict[str, str]:
    out = {}
    for item in items or []:
        k, sep, v = item.partition(":=")
        if not sep:
            k, sep, v = item.partition("=")
        if not sep or not k:
            raise SystemExit(f"xacro argument '{item}': write NAME:=VALUE")
        out[k.strip()] = v.strip()
    return out


def _check(args) -> int:
    """Validate robot models without a simulator; exit 1 if any has an error."""
    import json
    from pathlib import Path

    from studio.urdf.validate import html_report, text_report, validate

    cfg, _ = load_config(args.config)
    packages = list(args.package_path or []) + list(cfg.ros.package_paths)
    mirror = {"frame": args.mirror_frame or None, "normal": args.mirror_normal} if (args.mirror_frame or args.mirror_normal) else None
    initial = {}
    for item in args.joint or []:
        k, _, v = item.partition("=")
        initial[k] = float(v)
    reports = []
    for model in args.models:
        try:
            reports.append(validate(Path(model), _xacro_args(args.arg), packages, initial or None, mirror))
        except Exception as e:  # a model that does not load is a result too
            reports.append({"model": {"source": str(Path(model).resolve()), "name": Path(model).name, "xacro": False,
                                      "args": {}, "packages": {}, "links": 0, "dof": 0, "mass": 0.0, "joints": {},
                                      "mimic": 0, "root": None, "visual_parts": 0, "collision_parts": 0,
                                      "looks": {"textured": 0, "colored": 0, "default": 0}},
                            "summary": {"error": 1, "warning": 0, "info": 0}, "contacts": [], "seconds": 0,
                            "issues": [{"severity": "error", "category": "load", "message": f"{type(e).__name__}: {e}"}]})
    if args.html:
        Path(args.html).write_text(html_report(reports))
    if args.json:
        print(json.dumps(reports if len(reports) > 1 else reports[0], indent=1, default=str))
    else:
        print("\n\n".join(text_report(r) for r in reports))
        if args.html:
            print(f"\nHTML report: {args.html}")
    return 1 if any(r["summary"]["error"] for r in reports) else 0


def _serve(args) -> int:
    from pathlib import Path

    from studio.app import StudioApp
    from studio.project import load_project, quick_project

    cfg, _ = load_config(args.config)
    if bool(args.project) == bool(args.robot):
        print("give a project file or --robot FILE (not both)", file=sys.stderr)
        return 2
    if args.project:
        path = Path(args.project).expanduser()
        if path.is_dir():
            path = path / "project.yaml"
        project = load_project(path)
    else:
        path, project = None, quick_project(args.robot, simulator=args.simulator, xacro_args=_xacro_args(args.arg),
                                            packages=args.package_path)
    from studio.web import StudioWeb

    host = args.host or cfg.server.host
    port = args.port or cfg.server.port
    import socket

    with socket.socket() as sock:  # the 3D view (viser) on an internal port, reached through the page's port
        sock.bind(("127.0.0.1", 0))
        internal = sock.getsockname()[1]
    app = StudioApp(cfg, project, path, host="127.0.0.1", port=internal, verbose=False)
    web = StudioWeb(app, host, port)  # one port: the page, the panel API and the 3D view under /viser/
    web.start()
    print(f"Robot Studio: {web.url}  (Ctrl-C to stop)")
    app.start()
    try:
        import time

        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        web.stop()
        app.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="studio", description="Robot Studio")
    p.add_argument("--version", action="version", version=f"robot-studio {__version__}")
    p.add_argument("--config", help=f"app config file (default {DEFAULT_PATH})")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="check the machine and the simulator environments")
    d.add_argument("--json", action="store_true", help="machine-readable report")
    d.add_argument("-v", "--verbose", action="store_true", help="list every installed package")
    d.add_argument("--only", action="append", choices=["studio", "mujoco", "isaac"], help="check only this environment")
    d.add_argument("--smoke", action="store_true",
                   help="also run a small program in each simulator (MuJoCo: seconds, Isaac Sim: a minute or more)")
    d.add_argument("--gif", action="store_true",
                   help="with the smoke test, render a GIF of each simulation to look at (implies --smoke)")
    d.add_argument("--no-import", action="store_true", help="do not import torch (faster, no CUDA check)")
    d.add_argument("--rules", help="rules file (default: the built-in studio/doctor/rules/default.yaml)")
    d.set_defaults(func=_doctor)

    s = sub.add_parser("serve", help="start the web UI")
    s.add_argument("project", nargs="?", help="project.yaml, or a folder containing one")
    s.add_argument("--robot", help="view a single robot file (URDF/MJCF) on a ground plane, without a project")
    s.add_argument("--simulator", default="builtin", choices=["builtin", "mujoco", "isaac"],
                   help="with --robot (builtin: plain Python, no simulator needed; no physics)")
    s.add_argument("--arg", action="append", metavar="NAME:=VALUE", help="with --robot: a xacro argument")
    s.add_argument("--package-path", action="append", metavar="DIR", help="with --robot: a folder with ROS packages")
    s.add_argument("--host", help="default: [server] host in studio.toml (127.0.0.1)")
    s.add_argument("--port", type=int, help="default: [server] port in studio.toml (8090)")
    s.set_defaults(func=_serve)

    k = sub.add_parser("check", help="validate URDF / xacro robot models (no simulator needed)")
    k.add_argument("models", nargs="+", help="URDF or xacro files")
    k.add_argument("--arg", action="append", metavar="NAME:=VALUE", help="xacro argument (repeat)")
    k.add_argument("--package-path", action="append", metavar="DIR",
                   help="folder with ROS packages, searched below (repeat); besides ROS_PACKAGE_PATH, "
                        "AMENT_PREFIX_PATH and the model's own repository")
    k.add_argument("--joint", action="append", metavar="NAME=VALUE", help="joint value of the pose checked (rad, m)")
    k.add_argument("--mirror-frame", help="also check mirror symmetry about a plane through this link")
    k.add_argument("--mirror-normal", choices=["x", "y", "z"], help="the plane's normal in that link (default y)")
    k.add_argument("--json", action="store_true", help="machine-readable report")
    k.add_argument("--html", metavar="FILE", help="also write an HTML report")
    k.set_defaults(func=_check)

    c = sub.add_parser("config", help="show or create the app config")
    c.add_argument("action", choices=["show", "init"])
    c.add_argument("--force", action="store_true")
    c.set_defaults(func=_config)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
