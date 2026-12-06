"""The studio's web panel: a page with the 3D view (viser, in an iframe) on the left and the studio's own panel on the
right, a JSON API for the panel's actions, and server-sent events for what changes (a click in the 3D view, joint
values, contacts, reports). Standard library only; plotly.js is served from the plotly package.

One port: viser runs on an internal port (127.0.0.1 only) and is reached through this server under /viser/. Plain
requests are forwarded with "Connection: close" (so a reused browser connection never carries a panel request to
viser); the websocket upgrade is passed through byte for byte. viser's client connects its websocket to its own page
URL, so /viser/ works without changes to viser. The proxy marks the websocket (X-Studio-Proxy, a secret of this run);
viser closes one without it (StudioApp.guard_viser), so its internal port is no way around the sign-in.

Only this machine's own pages may use it. Every request must name the server by an IP address or "localhost" in its
Host header (a DNS-rebinding page names it by its own domain), and a request from a page must come from this
server's own origin (Origin header); a POST to /api/ must also carry the session's token (X-Studio-Token), which the
page gets in a <meta> tag when it loads. A page on another site therefore cannot change the project, start external
controllers or read the state, even while the studio runs on 127.0.0.1.

Local means the request came from this machine (a loopback peer address), names it by address or as localhost, and
carries no proxy's forwarding header (X-Forwarded-For, Forwarded, X-Real-IP, CF-Connecting-IP). Anything else (another
machine on the network when bound to 0.0.0.0, a proxy) needs the access key; a proxy must pass the browser's Host
or a forwarding header, or it looks local. Reached by a domain name (a reverse proxy or a tunnel that keeps the public
Host): only the names in [server] allowed_hosts, and every request then needs the access key, a cookie set by signing in at /login (the studio runs
commands on this machine, so a public URL must never open it without one). Put an access layer of the proxy's own in
front as well where it has one (Cloudflare Access).

    GET  /                       the page
    GET  /login, POST /login     sign in (a domain name, another machine): the access key -> a session cookie
    GET  /logout                 its session ended
    *    /viser/...              the 3D view (viser), proxied
    GET  /static/<file>          studio/web/<file>; /static/plotly.min.js from the plotly package
    GET  /api/config             {"viser_path"}
    GET  /api/state              everything the panel shows (StudioApp.state)
    GET  /api/projects           the projects in the workspaces (the project switcher)
    GET  /api/library            the robot library (lib://NAME): entries and the folders searched
    GET  /api/events             server-sent events: state, selection, joints, display, mirror, report
    POST /api/select             {"selection": {"kind": "robot"|"link"|"joint", ...} | null}
    POST /api/joint              {"element", "name", "value"}            value in rad or m
    POST /api/free_range         {"element", "name"}
    POST /api/display            {"visual"?, "collision"?, "frames"?, "check"?, "ring"?}
    POST /api/isolate            {"on": bool}
    POST /api/mirror             {"frame"?: body index, "normal"?: "x"|"y"|"z", "tolerance"?: m, "enabled"?: bool}
    POST /api/checks             {"free_ranges"?: element}: the physical-property checks and joint limits
    POST /api/sim                {"action"?: "play"|"pause"|"step", "gravity"?, "g"?, "hold"?, "kp"?, "kd"?,
                                 "realtime"?}
    POST /api/reset              joints back to the initial pose (and the physics to time 0)
    POST /api/reload             re-read the project file and rebuild
    GET  /api/drawings           DXF / DWG files in the project folder (for a layout)
    POST /api/tool               the Designer tab's click tools: {mode: select|line|rect|circle|arc|trim|extend|erase
                                 (sketch), pick (with target {sketch, kind, index, which}: move one point),
                                 place|conveyor|curve|along|polygon|shape (equipment, with kind, yaw, reverse), point};
                                 {input: "x,y" | "@dx,dy" | "len<angle"}: a typed point; {finish, close?} (close: a
                                 line chain back to its start); {cancel}: drop the piece in progress; {snaps, grid};
                                 {} stops it
    POST /api/controllers        the controllers to choose from: built in (joint hold), the project's step(io) files,
                                 the workspace's controllers/ folder; and which the project uses
    POST /api/walls              {sketch, items?: [{kind: line|arc, index}], height, thickness}: walls on sketch
                                 lines (wall) and arcs (curved_wall), all of the sketch without items; one undo step
    POST /api/browse             {path?}: a folder's subfolders and DXF / DWG files (the import dialog)
    POST /api/layout_preview     {id, units?}: an imported drawing uncropped (line pieces, colours, extents), its crop
                                 and pose: its crop and placement dialog
    POST /api/upload_drawing?name=FILE  the file's bytes from the browser: saved in drawings/, added as a layout
    POST /api/import_drawing     {path, copy}: a floor plan as a layout; from outside the project copied into drawings/
    POST /api/hover              {u, v}: the pointer over the 3D view (0..1) while a tool is on: the snapped point,
                                 drawn live with its guide lines and a preview
    POST /api/view               {view: top|front|side|iso|fit|focus}: every browser's camera (focus: the selection)
    POST /api/sketch             the sketch manager: {activate: id} | {new: true} | {select: {sketch, kind, index}}
    POST /api/command            equipment (MuJoCo flow): {element, speed|run|push|stroke|level|steer|wheel_speed (row)|on|
                                 interval|empty|reset_count}, or {clear: true}
    POST /api/place              {element, layout, index, rotate}: move an element onto a block reference of a layout
    POST /api/edit               one project edit (studio/editing.py): add, update, remove, duplicate, physics, project
    POST /api/undo, /api/redo    step through the edits
    POST /api/save               {"path"?}: the project file (another path = save as)
    POST /api/open               {"path"}: another project file (or its folder), inside the workspaces
    POST /api/new                {"name", "workspace"?, "simulator"?}: a new project folder, opened
    POST /api/kinematics         {"element", "frame"}: DoF, Jacobian, singular values at the current pose (Pinocchio)
    POST /api/ik                 {"element", "frame", "pos", "rpy_deg"?, "orientation"?, "check"?, "solver"?}: solve
                                 with any solver (num, all, or file:...), apply the best solution
    POST /api/design             {"element", "frame"}: the arm's axis geometry, DH, wrist, kinematic family, reach
    POST /api/ik_all             {"element", "frame", "pos", "rpy_deg"?}: every analytical IK solution (not applied)
    GET  /api/ik_solvers         your IK solvers (ik_solvers/ in the workspaces) and the examples
    POST /api/ik_solve           {"element", "frame", "pos", "rpy_deg"?, "solver", "orientation"?}: run, verify
    POST /api/ik_bench           {"element", "frame", "solver", "n"?, "orientation"?}: random reachable targets
    POST /api/new_controller     controller.py in the project folder, from the template; the project uses it
    POST /api/external           an external controller's process: {use, action: start | stop | restart | clear_log};
                                 {action: stop_all}: every running one
    POST /api/ik_new_solver      {"name"}: a new solver file from the example, in the workspace
    POST /api/fieldbus           the Fieldbus tab: {op: load | preview | save | generate, model?, file?, ...}
    POST /api/joints             {"element", "values": {joint: value}, "check"?}: several joints at once
    POST /api/compare            {"n"?}: every arm in the scene: design and IK benchmark (numerical, analytical)
    POST /api/envelope           {"element", "frame", "n"?, "collision"?, "floor"?, "point"?: j5|frame, "show"?}:
                                 the operating space (every joint over its limits, collision-free)
    POST /api/axis_lines         {"element", "frame"} | {"element": null}: the joint axes as lines in the 3D view
    POST /api/ik_target          {"element", "frame", "orientation"?, "check"?} | {"element": null}: the 3D target
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import mimetypes
import os
import queue
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pydantic import ValidationError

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
    def __init__(self, app, host: str = "127.0.0.1", port: int = 8090, allowed_hosts=(), access_key: str | None = None):
        self.app = app
        self.token = secrets.token_urlsafe(32)  # the page's key to POST /api/ (see the module's docstring)
        self.allowed_hosts = frozenset(h.strip().lower() for h in allowed_hosts if h.strip())
        # by a domain name (allowed_hosts) or from another machine (bound off loopback): the key to sign in with; made
        # here when none is configured
        self.access_key = access_key or (secrets.token_urlsafe(24) if self.allowed_hosts or not _loopback(host) else None)
        self.viser_secret = secrets.token_urlsafe(24)  # the proxy's mark on the 3D view's websocket (app.guard_viser)
        guard = getattr(app, "guard_viser", None)
        if callable(guard):
            guard(self.viser_secret)
        handler = type("Handler", (_Handler,), {"app": app, "token": self.token, "lock": threading.RLock(),
                                                "viser_secret": self.viser_secret,
                                                "sessions_scope": id(self),
                                                "allowed_hosts": self.allowed_hosts, "access_key": self.access_key})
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


def _host_name(host: str | None) -> str:
    return (host or "").rsplit(":", 1)[0].strip("[]").lower() if not (host or "").endswith("]") else host.strip("[]").lower()


def _loopback(address: str) -> bool:
    try:
        return ipaddress.ip_address(address.strip("[]").removeprefix("::ffff:")).is_loopback
    except ValueError:
        return address.lower() == "localhost"


FORWARDED = ("X-Forwarded-For", "Forwarded", "X-Real-IP", "CF-Connecting-IP")  # a proxy's: the request is not local


def _socket_uid(client_port: int, server_port: int) -> int | None:
    """Linux: the user that owns a loopback connection's client socket (its local port the client's, its remote port
    ours), from /proc/net/tcp; None where that cannot be read."""
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(name) as f:
                next(f, None)
                for line in f:
                    p = line.split()
                    if (len(p) > 7 and int(p[1].rsplit(":", 1)[1], 16) == client_port
                            and int(p[2].rsplit(":", 1)[1], 16) == server_port):
                        return int(p[7])
        except (OSError, ValueError):
            continue
    return None


def _host_ok(host: str | None) -> bool:
    """A Host header that names this machine by address or as localhost (not a domain a rebinding page controls)."""
    if not host:
        return True  # not a browser (HTTP/1.0 clients); browsers always send it
    name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
    name = name.strip("[]").lower()
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


# The requests that change the project, the scene or the processes run one at a time (the server answers each request
# on a thread of its own): two quick edits, an open during a save, two Plays never interleave. Pointer moves, selection
# and the read-only calls are not held up behind them.
SERIAL = {"/api/fieldbus", "/api/edit", "/api/undo", "/api/redo", "/api/save", "/api/open", "/api/new", "/api/reload", "/api/reset",
          "/api/sim", "/api/place", "/api/walls", "/api/import_drawing", "/api/upload_drawing", "/api/new_controller",
          "/api/external", "/api/command", "/api/paste_at", "/api/sketch", "/api/tool", "/api/ik_new_solver"}
MAX_JSON = 16 * 1024 * 1024  # a panel request is small; a drawing goes through /api/upload_drawing


# ---- signing in (a domain name, another machine) ----------------------------------------------------------------------
SESSION_S = 30 * 24 * 3600  # a session cookie's life
FAILS_PER_MIN = 20          # wrong keys a minute, from everyone together; then sign-in waits
_SESSIONS: dict[int, dict[str, float]] = {}  # per server (its id): session token -> until (time.time())
_FAILS: list[float] = []
_SESSIONS_LOCK = threading.Lock()

_LOGIN_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robot Studio: Sign in</title>
<style>
  :root { --bg: #f4f5f7; --fg: #1f2937; --card: #ffffff; --line: #d1d5db; --muted: #6b7280; --btn: #111827;
          --btn-hover: #374151; --code: #f3f4f6; --err: #b91c1c; --err-bg: #fef2f2; --err-line: #fecaca; }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #111318; --fg: #e5e7eb; --card: #1b1e25; --line: #374151; --muted: #9ca3af; --btn: #2563eb;
            --btn-hover: #1d4ed8; --code: #262a33; --err: #fca5a5; --err-bg: #2a1215; --err-line: #7f1d1d; }
  }
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); display: flex;
         align-items: center; justify-content: center; min-height: 100vh; margin: 0; padding: 16px; }
  .card { background: var(--card); padding: 32px; border-radius: 12px; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
          width: 100%; max-width: 380px; }
  h3 { margin: 0 0 20px; font-size: 20px; font-weight: 600; letter-spacing: -0.01em; }
  input { width: 100%; padding: 10px 12px; font-size: 15px; color: var(--fg); background: var(--card);
          border: 1px solid var(--line); border-radius: 8px; outline: none; transition: border-color 0.15s, box-shadow 0.15s; }
  input:focus { border-color: #2563eb; box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15); }
  button { width: 100%; margin-top: 12px; padding: 10px; font-size: 15px; font-weight: 500; color: #ffffff;
           background: var(--btn); border: none; border-radius: 8px; cursor: pointer; transition: background 0.15s; }
  button:hover { background: var(--btn-hover); }
  .error { margin-top: 12px; padding: 8px 12px; font-size: 13px; color: var(--err); background: var(--err-bg);
           border: 1px solid var(--err-line); border-radius: 6px; }
  .hint { margin: 18px 0 0; font-size: 13px; line-height: 1.5; color: var(--muted); }
  code { background: var(--code); padding: 2px 5px; border-radius: 4px; font-size: 12px; }
</style>
</head>
<body>
<div class="card">
  <h3>Robot Studio</h3>
  <form method="post" action="/login">
    <input type="password" name="key" placeholder="Access key" autocomplete="current-password" required autofocus>
    <button type="submit">Sign in</button>
  </form>
  {error}
  <p class="hint">The key is printed where the studio was started (or <code>[server] access_key</code>).</p>
</div>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    app = None  # set by StudioWeb
    token = ""  # set by StudioWeb
    allowed_hosts: frozenset = frozenset()  # set by StudioWeb: domain names, each needing the access key
    access_key: str | None = None
    KEY_COOKIE = "studio_session"
    sessions_scope = 0  # set by StudioWeb: its sessions
    viser_secret = ""  # set by StudioWeb: sent to viser with the proxied requests
    lock = None  # set by StudioWeb: see SERIAL
    protocol_version = "HTTP/1.1"
    timeout = 120  # s: a connection that sends nothing for this long is closed (a slow or stalled client)

    def _guard(self, api_post: bool = False) -> bool:
        """True when the request may go on; otherwise answered with 403. See the module's docstring."""
        host = self.headers.get("Host")
        domain = not _host_ok(host)  # named by a domain: one of allowed_hosts
        if domain and _host_name(host) not in self.allowed_hosts:
            self._send(403, b"forbidden: unknown Host", "text/plain")
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in (f"http://{host}".lower(), f"https://{host}".lower()):
            self._send(403, b"forbidden: cross-origin request", "text/plain")
            return False
        remote = domain or not self._local_peer()  # by a domain, from another machine or through a proxy: signed in
        if remote and not self.access_key:
            self._send(403, b"forbidden: not from this machine and its user (start the studio with an access key to allow it)",
                       "text/plain")
            return False
        if remote and not self._signed_in():
            if self.path.split("?", 1)[0] == "/login":
                return True  # the sign-in page itself
            if self.command == "GET" and self.path.split("?", 1)[0] in ("/", "/index.html"):
                self.send_response(303)
                self.send_header("Location", "/login")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
            self._send(401, b"sign in first: /login", "text/plain")
            return False
        if api_post and not hmac.compare_digest(self.headers.get("X-Studio-Token", ""), self.token):
            self._send(403, b"forbidden: missing or wrong X-Studio-Token", "text/plain")
            return False
        return True

    def _local_peer(self) -> bool:
        """From this machine, by this user: a loopback peer, no proxy's header, and (Linux) a socket of the user the
        studio runs as (another account on a shared machine signs in like a remote one)."""
        if not _loopback(str(self.client_address[0])) or any(self.headers.get(h) for h in FORWARDED):
            return False
        if not hasattr(self, "_peer_uid"):  # once a connection
            self._peer_uid = _socket_uid(self.client_address[1], self.server.server_address[1]) if hasattr(os, "getuid") else None
        return self._peer_uid is None or self._peer_uid == os.getuid()

    def _length(self, limit: int) -> int:
        """The request body's length (ValueError when it is not a number, negative or over limit)."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0 or n > limit:
            self.close_connection = True  # its body is not read
            raise ValueError(f"a request body of {self.headers.get('Content-Length')} bytes (at most {limit})")
        return n

    def _session(self) -> str:
        from http.cookies import CookieError, SimpleCookie

        try:
            c = SimpleCookie(self.headers.get("Cookie") or "")
        except CookieError:
            return ""
        return c[self.KEY_COOKIE].value if self.KEY_COOKIE in c else ""

    def _signed_in(self) -> bool:
        """A session cookie made at sign-in (a random token, never the key itself), not expired."""
        if not self.access_key:
            return False
        got, now = self._session(), time.time()
        with _SESSIONS_LOCK:
            until = _SESSIONS.get(self.sessions_scope, {}).get(got)
            return until is not None and until > now

    def _https(self) -> bool:
        """The browser's side is HTTPS (a tunnel or proxy says so, or it is reached by its domain name)."""
        return self.headers.get("X-Forwarded-Proto", "").lower() == "https" or not _host_ok(self.headers.get("Host"))

    def _logout(self) -> None:
        with _SESSIONS_LOCK:
            _SESSIONS.get(self.sessions_scope, {}).pop(self._session(), None)
        self.send_response(303)
        self.send_header("Set-Cookie", f"{self.KEY_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict")
        self.send_header("Location", "/login")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _login(self) -> None:
        """GET: the sign-in form; POST (key=...): the key checked, a session cookie (30 days), back to the page. Wrong
        keys: a second each, and at most FAILS_PER_MIN a minute from everyone together (guessing in parallel)."""
        from urllib.parse import parse_qs

        error = ""
        if self.command == "POST":
            try:
                n = self._length(4096)
            except ValueError as e:
                return self._send(413, str(e).encode(), "text/plain")
            key = parse_qs(self.rfile.read(n).decode(errors="replace")).get("key", [""])[0] if n else ""
            now = time.time()
            with _SESSIONS_LOCK:
                _FAILS[:] = [t for t in _FAILS if t > now - 60.0]
                locked = len(_FAILS) >= FAILS_PER_MIN
            if locked:
                error = "Too many wrong keys: wait a minute."
            elif self.access_key and hmac.compare_digest(key.encode(), self.access_key.encode()):
                token = secrets.token_urlsafe(32)
                with _SESSIONS_LOCK:
                    s = _SESSIONS.setdefault(self.sessions_scope, {})
                    for k in [k for k, until in s.items() if until <= now]:
                        del s[k]
                    s[token] = now + SESSION_S
                self.send_response(303)
                self.send_header("Set-Cookie", f"{self.KEY_COOKIE}={token}; Path=/; Max-Age={SESSION_S}; HttpOnly; "
                                 + ("Secure; " if self._https() else "") + "SameSite=Strict")
                self.send_header("Location", "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            else:
                with _SESSIONS_LOCK:
                    _FAILS.append(now)
                time.sleep(1.0)  # a wrong key: slowly
                error = "Wrong key."
        page = _LOGIN_PAGE.replace("{error}", f"<div class='error'>{error}</div>" if error else "")
        self._send(401 if error else 200, page.encode(), "text/html; charset=utf-8")

    def log_message(self, *args):  # quiet
        pass

    # ---- helpers -----------------------------------------------------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "SAMEORIGIN")  # no other site frames it (the 3D view is our own frame)
        self.send_header("Content-Security-Policy", "frame-ancestors 'self'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _body(self) -> dict:
        n = self._length(MAX_JSON)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    # ---- GET ---------------------------------------------------------------------------------------------------------
    # ---- the 3D view: viser behind /viser/ ---------------------------------------------------------------------------
    def _proxy_viser(self) -> None:
        """Forward this request to viser; a websocket upgrade stays open and is piped both ways."""
        rest = self.path[len("/viser"):] or "/"
        if not rest.startswith("/"):
            rest = "/" + rest
        upgrade = self.headers.get("Upgrade", "").lower() == "websocket"
        try:
            upstream = socket.create_connection(("127.0.0.1", self.app.server.get_port()), timeout=10)
        except OSError as e:
            return self._send(502, f"3D view unavailable: {e}".encode(), "text/plain")
        upstream.settimeout(None)
        lines = [f"{self.command} {rest} {self.request_version}"]
        for k, v in self.headers.items():
            if k.lower() == "x-studio-proxy":
                continue  # only ours
            if k.lower() == "host":
                v = f"127.0.0.1:{self.app.server.get_port()}"
            if k.lower() == "connection" and not upgrade:
                continue
            lines.append(f"{k}: {v}")
        if self.viser_secret:
            lines.append(f"X-Studio-Proxy: {self.viser_secret}")
        if not upgrade:
            lines.append("Connection: close")
        upstream.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
        try:
            n = self._length(MAX_JSON)
        except ValueError as e:
            upstream.close()
            return self._send(413, str(e).encode(), "text/plain")
        if n:
            upstream.sendall(self.rfile.read(n))
        client = self.connection
        if upgrade:
            client.settimeout(None)  # the 3D view's websocket: open as long as the page is

        def pipe(src, dst):
            try:
                while True:
                    data = src.recv(65536)
                    if not data:
                        break
                    dst.sendall(data)
            except OSError:
                pass
            finally:
                for sock in (src, dst):
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

        t = threading.Thread(target=pipe, args=(client, upstream), daemon=True)
        if upgrade:
            t.start()
        pipe(upstream, client)
        upstream.close()
        self.close_connection = True

    def do_GET(self):
        if not self._guard():
            return
        path = self.path.split("?", 1)[0]
        if path == "/login":
            return self._login()
        if path == "/logout":
            return self._logout()
        if path == "/viser" and self.headers.get("Upgrade", "").lower() == "websocket":
            return self._proxy_viser()  # viser's client opens its websocket at its page URL without the slash
        if path == "/viser":
            self.send_response(301)
            self.send_header("Location", "/viser/" + (self.path[6:] if "?" in self.path else ""))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path.startswith("/viser/"):
            return self._proxy_viser()
        if path in ("/", "/index.html"):  # the page, with this session's token for the API
            page = (STATIC / "index.html").read_bytes().replace(
                b'<meta charset="utf-8">', b'<meta charset="utf-8">\n  <meta name="studio-token" content="'
                + self.token.encode() + b'">', 1)
            return self._send(200, page, "text/html; charset=utf-8")
        if path == "/static/plotly.min.js":
            p = _plotly_js()
            return self._file(p) if p else self._send(404, b"plotly not installed", "text/plain")
        if path.startswith("/static/"):
            p = (STATIC / path[len("/static/"):]).resolve()
            if STATIC.resolve() not in p.parents:
                return self._send(403, b"forbidden", "text/plain")
            return self._file(p)
        if path == "/api/config":
            return self._json({"viser_path": "/viser/"})
        if path == "/api/ik_solvers":
            return self._json(self.app.ik_solvers())
        if path == "/api/drawings":
            return self._json({"ok": True, "files": self.app.drawing_files()})
        if path == "/api/library":
            return self._json(self.app.library())
        if path == "/api/projects":
            return self._json(self.app.projects())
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
        if not self._guard(api_post=path.startswith("/api/")):
            self.close_connection = True  # its body is not read
            return
        if path == "/login":
            return self._login()
        if path.startswith("/viser/"):
            return self._proxy_viser()
        if path in SERIAL:
            with self.lock:
                return self._post(app, path)
        return self._post(app, path)

    def _post(self, app, path: str):
        try:
            if path == "/api/upload_drawing":  # the file's bytes (not JSON), its name in ?name=: saved, added
                from urllib.parse import parse_qs, urlparse

                name = (parse_qs(urlparse(self.path).query).get("name") or [""])[0]
                try:
                    n = self._length(200 * 1024 * 1024)
                except ValueError:
                    raise ValueError("a drawing over 200 MB: copy it into the project folder instead") from None
                rel = app.upload_drawing(name, self.rfile.read(n))
                return self._json({"ok": True, "file": rel, "id": app.project.elements[-1].id})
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
                app.set_mirror(data.get("frame"), data.get("normal"), data.get("tolerance"), data.get("enabled"))
                return self._json({"ok": True, "mirror": app.mirror})
            if path == "/api/checks":
                app.run_checks(data.get("free_ranges"))
                return self._json({"ok": True})
            if path == "/api/sim":
                action = data.get("action")
                if action == "play":
                    app.play()
                elif action == "pause":
                    app.stop()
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
            if path == "/api/sketch":  # the sketch manager: activate, new, select
                app.sketch_action(data)
                return self._json({"ok": True})
            if path == "/api/view":
                app.set_view(data.get("view", "fit"))
                return self._json({"ok": True})
            if path == "/api/tool":  # the Layout tab: a click tool in the 3D view, typed points, snaps; {} stops it
                if data.get("finish"):
                    app.finish_tool(close=bool(data.get("close")))
                    return self._json({"ok": True, "tool": app.tool})
                if "reverse" in data and not data.get("mode"):  # the along / shape tools' direction (a preview turns)
                    app.set_reverse(bool(data["reverse"]))
                    return self._json({"ok": True, "tool": app.tool})
                if data.get("cancel"):
                    return self._json({"ok": True, "cancelled": app.cancel_tool(), "tool": app.tool})
                if data.get("input") is not None:
                    return self._json({"ok": True, "tool": app.tool_input(str(data["input"]))})
                if "snaps" in data or "grid" in data:
                    settings = app.set_snaps(data.get("snaps"), data.get("grid"))
                    if not data.get("mode"):
                        return self._json({"ok": True, "tool": app.tool, "settings": settings})
                if data.get("mode"):
                    return self._json({"ok": True, "tool": app.start_tool(data["mode"], data.get("kind"),
                                                                         float(data.get("yaw") or 0), bool(data.get("reverse")),
                                                                         target=data.get("target"))})
                app.stop_tool()
                return self._json({"ok": True, "tool": None})
            if path == "/api/fieldbus":  # the Fieldbus tab: {op: load|preview|save|generate, model, file, ...}
                return self._json({"ok": True, **app.fieldbus(data)})
            if path == "/api/external":  # an external controller (a process): {use, action: start|stop|restart|clear_log}
                return self._json({"ok": True, "external": app.external_action(data.get("use"), data.get("action", "restart"))})
            if path == "/api/controllers":  # the controller menu: built in, the project's files, the workspace's
                return self._json({"ok": True, **app.controllers_available()})
            if path == "/api/paste_at":  # a copy of an element at a point (no preview): {element, x, y, turn?}
                return self._json({"ok": True, "id": app.paste(data["element"], [float(data["x"]), float(data["y"])],
                                                            float(data.get("turn", 0.0)))})
            if path == "/api/layout_preview":  # a drawing's dialog: all of it, its crop and pose
                return self._json({"ok": True, **app.layout_preview(data["id"], data.get("units"))})
            if path == "/api/walls":  # walls on sketch lines and arcs: {sketch, items?: [{kind, index}], height, thickness}
                n = app.walls_from_sketch(data["sketch"], data.get("items"), float(data.get("height", 1.0)),
                                          float(data.get("thickness", 0.1)))
                return self._json({"ok": True, "walls": n})
            if path == "/api/browse":  # the import dialog: a folder's subfolders and DXF / DWG files
                return self._json({"ok": True, **app.browse(data.get("path"))})
            if path == "/api/import_drawing":  # {path, copy}: a floor plan as a layout (copied into the project)
                rel = app.import_drawing(data["path"], bool(data.get("copy", True)))
                return self._json({"ok": True, "file": rel, "id": app.project.elements[-1].id})
            if path == "/api/hover" and data.get("down"):  # the pointer went down: pairs with viser's click
                app.pointer_down(float(data["u"]), float(data["v"]), data.get("size"))
                return self._json({"ok": True})
            if path == "/api/hover" and data.get("clear"):  # the pointer left the 3D view: no mark
                app.clear_hover()
                return self._json({"ok": True})
            if path == "/api/hover":  # the pointer over the 3D view while a tool is on: the snapped point
                return self._json({"ok": True, "hit": app.hover(float(data["u"]), float(data["v"]), data.get("size"))})
            if path == "/api/command":
                return self._json({"ok": True, "flow": app.command(data)})
            if path == "/api/place":
                app.place_at_insert(data["element"], data["layout"], int(data["index"]), bool(data.get("rotate", True)))
                return self._json({"ok": True, "error": app.error})
            if path == "/api/edit":
                app.edit(data)
                return self._json({"ok": True, "error": app.error})
            if path == "/api/undo":
                app.undo()
                return self._json({"ok": True})
            if path == "/api/redo":
                app.redo()
                return self._json({"ok": True})
            if path == "/api/save":
                return self._json({"ok": True, "path": str(app.save(data.get("path") or None))})
            if path == "/api/kinematics":
                return self._json({"ok": True, "result": app.kinematics(data["element"], data["frame"])})
            if path == "/api/ik":
                from studio.kinematics import target_matrix

                current = app._root_world(data["element"]) @ app.kin(data["element"]).placement(
                    data["frame"], app._values(data["element"]))
                target = target_matrix(data["pos"], data.get("rpy_deg"), current)
                app.move_ik_target(target)  # the 3D target shows what was solved
                r = app.solve_ik(data["element"], data["frame"], target, bool(data.get("orientation", True)),
                                 data.get("check"), solver=data.get("solver", "num"))
                return self._json({"ok": True, "result": r})
            if path == "/api/ik_target":
                app.show_ik_target(data.get("element"), data.get("frame"), bool(data.get("orientation", True)),
                                   bool(data.get("check", False)), data.get("solver", "num"))
                return self._json({"ok": True})
            if path == "/api/design":
                return self._json({"ok": True, "result": app.design_report(data["element"], data["frame"])})
            if path == "/api/ik_all":
                from studio.kinematics import target_matrix

                current = app._root_world(data["element"]) @ app.kin(data["element"]).placement(
                    data["frame"], app._values(data["element"]))
                target = target_matrix(data["pos"], data.get("rpy_deg"), current)
                app.move_ik_target(target)
                return self._json({"ok": True, "solutions": app.ik_all(data["element"], data["frame"], target)})
            if path == "/api/ik_solve":  # your solver: run once, verify, do not apply
                from studio.kinematics import target_matrix

                current = app._root_world(data["element"]) @ app.kin(data["element"]).placement(
                    data["frame"], app._values(data["element"]))
                target = target_matrix(data["pos"], data.get("rpy_deg"), current)
                app.move_ik_target(target)
                return self._json({"ok": True, **app.ik_plugin(data["element"], data["frame"], target, data["solver"],
                                                               bool(data.get("orientation", True)))})
            if path == "/api/ik_bench":
                return self._json({"ok": True, **app.ik_benchmark(data["element"], data["frame"], data["solver"],
                                                                  int(data.get("n", 30)),
                                                                  bool(data.get("orientation", True)))})
            if path == "/api/new_controller":
                return self._json({"ok": True, "path": str(app.new_controller(data.get("source")))})
            if path == "/api/ik_new_solver":
                return self._json({"ok": True, "path": str(app.new_ik_solver(data.get("name") or "my solver"))})
            if path == "/api/joints":
                r = app.set_joint_values(data["element"], {k: float(v) for k, v in data["values"].items()},
                                         data.get("check"))
                return self._json({"ok": True, "limited": bool(r.get("limited"))})
            if path == "/api/compare":
                return self._json({"ok": True, "arms": app.compare_arms(int(data.get("n", 30)))})
            if path == "/api/envelope":
                if not data.get("element"):
                    app.show_envelope("")  # no region: the 3D points go
                    return self._json({"ok": True})
                return self._json({"ok": True, "result": app.envelope(
                    data["element"], data["frame"], int(data.get("n", 8000)), bool(data.get("collision", True)),
                    bool(data.get("floor")), data.get("point", "j5"), bool(data.get("show")))})
            if path == "/api/axis_lines":
                app.show_axis_lines(data.get("element"), data.get("frame"))
                return self._json({"ok": True})
            if path == "/api/new":
                p = app.new_project(data["name"], data.get("workspace"), data.get("simulator", "builtin"))
                return self._json({"ok": True, "path": str(p)})
            if path == "/api/open":
                app.open(data["path"])
                return self._json({"ok": True})
            return self._json({"ok": False, "error": "unknown action"}, 404)
        except WorkerError as e:
            return self._json({"ok": False, "error": str(e), "detail": e.detail}, 500)
        except ValidationError as e:  # an edit that would make an invalid project: say which field
            msg = "; ".join(f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()[:4])
            return self._json({"ok": False, "error": msg}, 400)
        except Exception as e:  # report, keep serving
            return self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)
