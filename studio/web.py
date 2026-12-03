"""The studio's web panel: a page with the 3D view (viser, in an iframe) on the left and the studio's own panel on the
right, a JSON API for the panel's actions, and server-sent events for what changes (a click in the 3D view, joint
values, contacts, reports). Standard library only; plotly.js is served from the plotly package.

    GET  /                       the page
    GET  /static/<file>          studio/web/<file>; /static/plotly.min.js from the plotly package
    GET  /api/config             {"viser_port"}
    GET  /api/state              everything the panel shows (StudioApp.state)
    GET  /api/events             server-sent events: state, selection, joints, display, mirror, report
    POST /api/select             {"selection": {"kind": "robot"|"link"|"joint", ...} | null}
    POST /api/joint              {"element", "name", "value"}            value in rad or m
    POST /api/free_range         {"element", "name"}
    POST /api/display            {"visual"?, "collision"?, "frames"?, "check"?, "ring"?}
    POST /api/isolate            {"on": bool}
    POST /api/mirror             {"frame"?: body index, "normal"?: "x"|"y"|"z", "tolerance"?: m}
    POST /api/checks             run the physical-property checks
    POST /api/sim                {"action"?: "play"|"pause"|"step", "gravity"?, "g"?, "hold"?, "kp"?, "kd"?,
                                 "realtime"?}
    POST /api/reset              joints back to the initial pose (and the physics to time 0)
    POST /api/reload             re-read the project file and rebuild
"""

from __future__ import annotations

import json
import mimetypes
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from studio.worker_client import WorkerError

STATIC = Path(__file__).with_name("web")


def _plotly_js() -> Path | None:
    try:
        import plotly

        p = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        return p if p.exists() else None
    except ImportError:
        return None


class StudioWeb:
    def __init__(self, app, host: str = "127.0.0.1", port: int = 8090):
        self.app = app
        handler = type("Handler", (_Handler,), {"app": app})
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class _Handler(BaseHTTPRequestHandler):
    app = None  # set by StudioWeb
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # quiet
        pass

    # ---- helpers -----------------------------------------------------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    # ---- GET ---------------------------------------------------------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._file(STATIC / "index.html")
        if path == "/static/plotly.min.js":
            p = _plotly_js()
            return self._file(p) if p else self._send(404, b"plotly not installed", "text/plain")
        if path.startswith("/static/"):
            p = (STATIC / path[len("/static/"):]).resolve()
            if STATIC.resolve() not in p.parents:
                return self._send(403, b"forbidden", "text/plain")
            return self._file(p)
        if path == "/api/config":
            return self._json({"viser_port": self.app.server.get_port()})
        if path == "/api/state":
            return self._json(self.app.state())
        if path == "/api/events":
            return self._events()
        self._send(404, b"not found", "text/plain")

    def _file(self, p: Path) -> None:
        if not p.exists() or not p.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        self._send(200, p.read_bytes(), ctype)

    def _events(self) -> None:
        q = self.app.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(b"retry: 2000\n\n")
            self.wfile.flush()
            while True:
                try:
                    event = q.get(timeout=15)
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.app.unsubscribe(q)

    # ---- POST --------------------------------------------------------------------------------------------------------
    def do_POST(self):
        app = self.app
        path = self.path.split("?", 1)[0]
        try:
            data = self._body()
            if path == "/api/select":
                app.select(app.selection_from_json(data.get("selection")))
                return self._json({"ok": True})
            if path == "/api/joint":
                r = app.move_joint(data["element"], data["name"], float(data["value"]))
                return self._json({"ok": True, "value": app.q[(data["element"], data["name"])],
                                   "limit": app.last_limit, "checked": r.get("collision_checked", False)})
            if path == "/api/free_range":
                r = app.free_range(data["element"], data["name"])
                return self._json({"ok": True, **{k: v for k, v in r.items() if k != "ok"}})
            if path == "/api/display":
                app.set_display(**data)
                return self._json({"ok": True, "display": app.display})
            if path == "/api/isolate":
                app.set_isolate(bool(data.get("on")))
                return self._json({"ok": True})
            if path == "/api/mirror":
                app.set_mirror(data.get("frame"), data.get("normal"), data.get("tolerance"))
                return self._json({"ok": True, "mirror": app.mirror})
            if path == "/api/checks":
                app.run_checks()
                return self._json({"ok": True})
            if path == "/api/sim":
                action = data.get("action")
                if action == "play":
                    app.play()
                elif action == "pause":
                    app.pause()
                    app.emit("sim", sim=app.sim)
                elif action == "step":
                    app.step_once()
                settings = {k: v for k, v in data.items() if k != "action"}
                if settings:
                    app.set_sim(**settings)
                return self._json({"ok": True, "sim": app.sim})
            if path == "/api/reset":
                app.reset_joints()
                return self._json({"ok": True})
            if path == "/api/reload":
                app.reload()
                return self._json({"ok": True})
            return self._json({"ok": False, "error": "unknown action"}, 404)
        except WorkerError as e:
            return self._json({"ok": False, "error": str(e), "detail": e.detail}, 500)
        except Exception as e:  # report, keep serving
            return self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)
