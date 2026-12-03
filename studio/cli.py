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
        path, project = None, quick_project(args.robot, simulator=args.simulator)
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
    s.add_argument("--simulator", default="mujoco", choices=["mujoco", "isaac"], help="with --robot")
    s.add_argument("--host", help="default: [server] host in studio.toml (127.0.0.1)")
    s.add_argument("--port", type=int, help="default: [server] port in studio.toml (8090)")
    s.set_defaults(func=_serve)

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
