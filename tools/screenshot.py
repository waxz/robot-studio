"""Visual check of the studio: start it on a project, open the page in headless Chromium, save a screenshot.

    pip install playwright && python -m playwright install chromium      (once; the ".[visual]" extra)
    ~/.venv-studio/bin/python tools/screenshot.py examples/anymal_d /tmp/studio.png --checks --tab Checks

Software WebGL (SwiftShader) works without a display; the 3D view shows a "software rendering" notice, ignore it.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from studio.app import StudioApp
from studio.config import load_config
from studio.project import load_project
from studio.web import StudioWeb


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", help="project.yaml or its folder")
    ap.add_argument("out", help="PNG to write")
    ap.add_argument("--simulator", choices=["builtin", "mujoco", "isaac"], help="override the project's simulator")
    ap.add_argument("--camera", default="1.6,-1.7,1.1", help="camera position x,y,z")
    ap.add_argument("--look-at", default="0,0,0.4", help="camera target x,y,z")
    ap.add_argument("--size", default="1600x950")
    ap.add_argument("--move", action="append", default=[], help="ELEMENT/JOINT=VALUE (rad or m), in order")
    ap.add_argument("--select", help="link to select, as ELEMENT/LINK")
    ap.add_argument("--joint", help="joint to select, as ELEMENT/JOINT")
    ap.add_argument("--isolate", action="store_true")
    ap.add_argument("--checks", action="store_true", help="run the checks first")
    ap.add_argument("--mirror-frame", help="link to use as the mirror frame, as ELEMENT/LINK")
    ap.add_argument("--tab", help="panel tab to show: Explore, Designer, Project, Checks, Kinematics")
    ap.add_argument("--search", help="text for the explorer's search box")
    ap.add_argument("--type", help="explorer type: All, Links, Joints")
    ap.add_argument("--wait", type=float, default=6.0, help="seconds for the 3D view to load")
    ap.add_argument("--play", type=float, default=0.0, help="run the physics this many seconds first")
    ap.add_argument("--limp", action="store_true", help="with --play: joints not held")
    ap.add_argument("--edit", action="append", default=[], help="a project edit as JSON (studio/editing.py), in order")
    ap.add_argument("--element", help="element to select (robot, prop, generated shape)")
    ap.add_argument("--ik", help="ELEMENT/FRAME=x,y,z: solve IK to this position (orientation kept) before the screenshot")
    ap.add_argument("--ik-target", help="ELEMENT/FRAME: show the draggable IK target")
    ap.add_argument("--before", action="append", default=[], help="JavaScript to run before the clicks (e.g. pick a solver)")
    ap.add_argument("--keep-notice", action="store_true", help="keep viser's 'software WebGL' notice in the picture")
    ap.add_argument("--click", action="append", default=[], help="CSS selector to click in the panel (after --tab), in order")
    ap.add_argument("--click-wait", type=float, default=4.0, help="seconds after each --click")
    ap.add_argument("--eval", action="append", default=[], help="JavaScript to evaluate before the screenshot (printed)")
    ap.add_argument("--scroll", help="CSS selector to scroll into view in the panel before the screenshot")
    args = ap.parse_args()

    path = Path(args.project).expanduser()
    path = path / "project.yaml" if path.is_dir() else path
    cfg, _ = load_config()
    project = load_project(path)
    if args.simulator:
        project = project.model_copy(update={"simulator": args.simulator})
    from studio.workspace import resolve

    app = StudioApp(cfg, project, path, host="127.0.0.1", port=_free_port(), verbose=False,  # internal
                    workspaces=resolve(path).workspaces)
    web = StudioWeb(app, "127.0.0.1", _free_port())  # one port: page, API and the 3D view under /viser/
    web.start()
    app.start()
    width, height = (int(v) for v in args.size.split("x"))
    try:
        if app.scene is None:
            print(f"the scene did not build: {app.error}", file=sys.stderr)
        names = [b["name"] for b in app.scene["bodies"]] if app.scene else []
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": width, "height": height})
            errors: list[str] = []
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(f"{e}\n{getattr(e, 'stack', '')}"))
            page.goto(web.url)
            t0 = time.time()
            while not app.server.get_clients():
                if time.time() - t0 > 40:
                    print("the 3D view never connected", file=sys.stderr)
                    return 1
                time.sleep(0.2)
            client = next(iter(app.server.get_clients().values()))
            client.camera.position = tuple(float(v) for v in args.camera.split(","))
            client.camera.look_at = tuple(float(v) for v in args.look_at.split(","))
            for e in args.edit:
                app.edit(json.loads(e))
            if args.element:
                app.select(("robot", args.element))
            for move in args.move:
                target, value = move.split("=")
                element, joint = target.split("/", 1)
                app.move_joint(element, joint, float(value))
            if args.play:
                app.set_sim(hold=not args.limp)
                app.play()
                time.sleep(args.play)
                app.pause()
            if args.ik:
                import numpy as np

                from studio.kinematics import target_matrix

                key, xyz = args.ik.split("=")
                element, frame = key.split("/", 1)
                cur = app._root_world(element) @ app.kin(element).placement(frame, app._values(element))
                six = len(app.kin(element).chain(frame)) >= 6  # fewer joints: position only
                r = app.solve_ik(element, frame, target_matrix([float(v) for v in xyz.split(",")], None, cur), six)
                print(f"IK: converged {r['converged']}, {1000 * r['position_error']:.2f} mm", file=sys.stderr)
            if args.ik_target:
                element, frame = args.ik_target.split("/", 1)
                app.show_ik_target(element, frame)
            if args.mirror_frame:
                app.set_mirror(frame=names.index(args.mirror_frame), enabled=True)
            if args.checks:
                app.run_checks()
            if args.select:
                app.select_body(names.index(args.select))
            if args.joint:
                element, joint = args.joint.split("/", 1)
                app.select_joint(element, joint)
            if args.isolate:
                app.set_isolate(True)
            page.wait_for_timeout(int(args.wait * 1000))
            if args.type:
                page.click(f"#type-seg button:has-text('{args.type}')")
            if args.search:
                page.fill("#search", args.search)
            if args.tab:
                page.click(f".tab:has-text('{args.tab}')")
            page.wait_for_timeout(1500)
            for js in args.before:
                page.evaluate(js)
                page.wait_for_timeout(1500)
            for sel in args.click:
                page.click(sel)
                page.wait_for_timeout(int(args.click_wait * 1000))
            for js in args.eval:
                print(f"eval {js}: {page.evaluate(js)}", file=sys.stderr)
            if args.scroll:
                page.eval_on_selector(args.scroll, "e => e.scrollIntoView({block: 'start'})")
                page.wait_for_timeout(800)
            if not args.keep_notice:  # headless Chromium renders in software; viser says so in a corner notice
                for frame in page.frames:
                    try:
                        frame.evaluate("""() => document.querySelectorAll('div').forEach((d) => {
                            if (d.textContent.startsWith('Software WebGL rendering') && d.closest('[class*=Notification]'))
                                d.closest('[class*=Notification]').remove(); })""")
                    except Exception:
                        pass
                page.wait_for_timeout(300)
            page.screenshot(path=args.out, timeout=180000)  # software WebGL can take a while
            browser.close()
        for e in errors:
            print(f"browser error: {e}", file=sys.stderr)
        print(args.out)
        return 0
    finally:
        web.stop()
        app.close()


if __name__ == "__main__":
    sys.exit(main())
