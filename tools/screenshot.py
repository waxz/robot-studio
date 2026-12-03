"""Visual check of the web UI: start the studio on a project, open it in headless Chromium, save a screenshot.

    pip install playwright && python -m playwright install chromium      (once; the ".[visual]" extra)
    ~/.venv-studio/bin/python tools/screenshot.py examples/anymal_d /tmp/anymal.png --camera 1.9,-1.9,1.2

Software WebGL (SwiftShader) works without a display; the page shows a "software rendering" notice, ignore it.
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from studio.app import StudioApp
from studio.config import load_config
from studio.project import load_project


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", help="project.yaml or its folder")
    ap.add_argument("out", help="PNG to write")
    ap.add_argument("--camera", default="1.9,-1.9,1.2", help="camera position x,y,z")
    ap.add_argument("--look-at", default="0,0,0.35", help="camera target x,y,z")
    ap.add_argument("--size", default="1400x850")
    ap.add_argument("--wait", type=float, default=5.0, help="seconds for meshes to arrive before the shot")
    ap.add_argument("--simulator", choices=["mujoco", "isaac"], help="override the project's simulator")
    ap.add_argument("--select", help="link to select first, as ELEMENT/LINK (highlight and details)")
    ap.add_argument("--joint", help="joint to select, as ELEMENT/JOINT (controls and drag ring)")
    ap.add_argument("--search", help="text for the explorer's search box")
    ap.add_argument("--isolate", action="store_true", help="isolate the selection")
    ap.add_argument("--type", help="explorer type filter: All, Links, Joints")
    ap.add_argument("--checks", action="store_true", help="run the physical-property checks first")
    ap.add_argument("--tab", action="append", default=[], help="click this tab before the shot (Explore, Checks, "
                                                               "Scene, Report, Charts); repeatable")
    ap.add_argument("--move", action="append", default=[], help="ELEMENT/JOINT=VALUE (rad or m), in order")
    args = ap.parse_args()

    path = Path(args.project).expanduser()
    path = path / "project.yaml" if path.is_dir() else path
    cfg, _ = load_config()
    project = load_project(path)
    if args.simulator:
        project = project.model_copy(update={"simulator": args.simulator})
    app = StudioApp(cfg, project, path, host="127.0.0.1", port=_free_port(), verbose=False)
    app.start()
    if app.scene is None:
        print("the scene did not build: see the error in the page", file=sys.stderr)
    else:
        for move in args.move:
            target, value = move.split("=")
            element, joint = target.split("/", 1)
            app.move_joint(element, joint, float(value))
        if args.select:
            names = [b["name"] for b in app.scene["bodies"]]
            app.select_body(names.index(args.select))
        if args.joint:
            element, joint = args.joint.split("/", 1)
            app.select_joint(element, joint)
        if args.search:
            app.search.value = args.search
            app._render_results()
        if args.type:
            app.type_filter = args.type
            app._render_results()
        if args.checks:
            app.run_checks()
        if args.isolate:
            app.isolate = True
            app._apply_visibility()
            app._rebuild_editor()
    width, height = (int(v) for v in args.size.split("x"))
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader",
                                              "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": width, "height": height})
            errors: list[str] = []
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(app.url)
            t0 = time.time()
            while not app.server.get_clients():
                if time.time() - t0 > 30:
                    print("the page never connected to the studio", file=sys.stderr)
                    return 1
                time.sleep(0.2)
            client = next(iter(app.server.get_clients().values()))
            client.camera.position = tuple(float(v) for v in args.camera.split(","))
            client.camera.look_at = tuple(float(v) for v in args.look_at.split(","))
            page.wait_for_timeout(int(args.wait * 1000))
            for tab in args.tab:
                page.get_by_role("tab", name=tab).click()
                page.wait_for_timeout(1500)
            page.screenshot(path=args.out)
            browser.close()
        for e in errors:
            print(f"browser console error: {e}", file=sys.stderr)
        print(args.out)
        return 0
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
