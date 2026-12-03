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
    args = ap.parse_args()

    path = Path(args.project).expanduser()
    path = path / "project.yaml" if path.is_dir() else path
    cfg, _ = load_config()
    app = StudioApp(cfg, load_project(path), path, host="127.0.0.1", port=_free_port(), verbose=False)
    app.start()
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
