"""Workspaces: scanning for projects, what `studio serve TARGET` opens, remembering the last project, creating
projects, and the app keeping opens and saves inside the workspaces."""

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from studio import workspace as wsmod
from studio.project import GroundElement, Project, save_project
from studio.workspace import inside, new_project, remember, remembered, resolve, scan, slug

ASSETS = Path(__file__).parent / "assets"


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr(wsmod, "LAST", tmp_path / "cache" / "last_projects.json")
    root = tmp_path / "ws"
    for rel, name in (("alpha", "Alpha"), ("group/beta", "Beta")):
        (root / rel).mkdir(parents=True)
        save_project(Project(name=name, elements=[GroundElement(id="ground")]), root / rel / "project.yaml")
    (root / "broken").mkdir()
    (root / "broken" / "project.yaml").write_text("name: [unclosed")
    (root / "alpha" / "meshes" / "deep").mkdir(parents=True)  # skipped folders
    (root / "alpha" / "meshes" / "deep" / "project.yaml").write_text("name: hidden")
    (root / ".hidden").mkdir()
    (root / ".hidden" / "project.yaml").write_text("name: hidden")
    (root / "a" / "b" / "c" / "d").mkdir(parents=True)  # too deep
    (root / "a" / "b" / "c" / "d" / "project.yaml").write_text("name: deep")
    return root


def test_scan(ws):
    found = scan([ws])
    assert [p["rel"] for p in found] == ["alpha", "broken", "group/beta"]
    by = {p["rel"]: p for p in found}
    assert by["alpha"]["name"] == "Alpha" and by["alpha"]["simulator"] == "builtin" and by["alpha"]["elements"] == 1
    assert by["broken"]["error"]  # listed, with the reason
    assert scan([ws / "missing"]) == []


def test_resolve(ws):
    t = resolve(ws)
    assert t.workspaces == [ws.resolve()] and t.project is None
    t = resolve(ws / "alpha")  # a project folder: its parent is the workspace
    assert t.workspaces == [ws.resolve()] and t.project == (ws / "alpha" / "project.yaml").resolve()
    t = resolve(ws / "group" / "beta" / "project.yaml")
    assert t.workspaces == [(ws / "group").resolve()]
    assert resolve(None, [str(ws), str(ws / "nope")]).workspaces == [ws.resolve()]
    with pytest.raises(FileNotFoundError):
        resolve(ws / "nope")


def test_remember_and_new(ws):
    assert remembered([ws]) is None
    remember(ws / "group" / "beta" / "project.yaml", [ws])
    assert remembered([ws]) == (ws / "group" / "beta" / "project.yaml").resolve()
    assert slug("My Robot / Test!") == "my_robot_test"
    p1 = new_project(ws, "My Robot")
    p2 = new_project(ws, "My Robot")  # a second one does not overwrite
    assert p1.parent.name == "my_robot" and p2.parent.name == "my_robot_1"
    assert "My Robot" in p1.read_text()
    assert inside(p1, [ws]) and not inside(ws.parent / "elsewhere", [ws])


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_app_switches_projects(ws):
    from studio.app import StudioApp
    from studio.config import AppConfig, SimulatorConfig
    from studio.project import load_project
    from studio.web import StudioWeb

    cfg = AppConfig(simulators={"builtin": SimulatorConfig(python=sys.executable), "mujoco": SimulatorConfig(),
                                "isaac": SimulatorConfig()})
    first = ws / "alpha" / "project.yaml"
    app = StudioApp(cfg, load_project(first), first, port=_free_port(), verbose=False, workspaces=[ws])
    web = StudioWeb(app, "127.0.0.1", _free_port())
    web.start()
    try:
        app.start()
        import urllib.request

        def call(path, body=None):
            req = urllib.request.Request(web.url + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", "X-Studio-Token": web.token})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                return json.loads(e.read())

        listing = call("/api/projects")
        assert listing["workspaces"] == [str(ws.resolve())] and listing["current"] == str(first.resolve())
        assert {p["name"] for p in listing["projects"]} >= {"Alpha", "Beta"}
        beta = next(p["path"] for p in listing["projects"] if p["name"] == "Beta")
        assert call("/api/open", {"path": beta})["ok"] and app.project.name == "Beta"
        assert remembered([ws]) == Path(beta)
        outside = ASSETS / "project.yaml"  # a real project, but outside the workspace
        r = call("/api/open", {"path": str(outside)})
        assert not r["ok"] and "outside the workspaces" in r["error"] and app.project.name == "Beta"
        r = call("/api/save", {"path": str(ASSETS / "copy.yaml")})
        assert not r["ok"] and not (ASSETS / "copy.yaml").exists()
        r = call("/api/new", {"name": "Fresh one", "simulator": "builtin"})
        assert r["ok"] and app.project.name == "Fresh one" and Path(r["path"]).parent.parent == ws.resolve()
        assert app.scene is not None and "ground" in app.scene["elements"]
        assert call("/api/state")["workspaces"] == [str(ws.resolve())]

        # only this machine's own page may use the API (studio/web.py): another site's page, a DNS-rebinding name,
        # a POST without the token are refused; the page carries the token
        def status(path, headers, body=b"{}"):
            req = urllib.request.Request(web.url + path, data=body, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                return e.code

        edit = "/api/edit"
        good = {"Content-Type": "application/json", "X-Studio-Token": web.token}
        assert status(edit, {"Content-Type": "text/plain"}) == 403  # a simple cross-site request: no token
        assert status(edit, {**good, "X-Studio-Token": "guess"}) == 403
        assert status(edit, {**good, "Origin": "https://evil.example"}) == 403
        assert status(edit, {**good, "Host": "evil.example:80"}) == 403
        assert status("/api/state", {"Host": "rebind.evil.example"}, None) == 403
        assert status(edit, {**good, "Origin": web.url}) != 403  # let through (the empty edit itself is invalid)
        host = web.url.split("//")[1]
        assert status(edit, {**good, "Host": "localhost:" + host.split(":")[1]}) != 403
        with urllib.request.urlopen(web.url + "/", timeout=60) as r:
            assert f'<meta name="studio-token" content="{web.token}">' in r.read().decode()

        # a controller is copied only from the studio's controllers, a workspace or the project: not any file
        secret = ws.parent / "not_a_controller.py"  # outside the workspace
        secret.write_text("SECRET = 1\n")
        try:
            r = call("/api/new_controller", {"source": str(secret)})
            assert not r["ok"] and "not a controller" in r["error"]
        finally:
            secret.unlink()
        assert call("/api/new_controller", {"source": "studio:io_bridge.py"})["ok"]  # one the studio ships
        # save never overwrites a file that is not a project
        notes = Path(app.project_path).parent / "notes.yaml"
        notes.write_text("just: notes\n")
        r = call("/api/save", {"path": str(notes)})
        assert not r["ok"] and "not a studio project" in r["error"] and notes.read_text() == "just: notes\n"
    finally:
        web.stop()
        app.close()


def test_cli_projects(ws):
    r = subprocess.run([sys.executable, "-m", "studio.cli", "projects", str(ws), "--json"], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert {p["rel"] for p in json.loads(r.stdout)} == {"alpha", "broken", "group/beta"}
    r = subprocess.run([sys.executable, "-m", "studio.cli", "projects", str(ws)], capture_output=True, text=True,
                       timeout=60)
    assert "group/beta" in r.stdout and "ERROR" in r.stdout


def test_allowed_host_needs_the_access_key():
    """Reached by a domain name (a tunnel, a reverse proxy): only the allowed names, and only after signing in with the
    access key (a cookie); the page itself then carries the API token as usual."""
    import http.client
    import socket

    from studio.web import StudioWeb

    class App:  # the guard and the sign-in answer before any of the app is used
        def state(self):
            return {}

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    web = StudioWeb(App(), "127.0.0.1", port, allowed_hosts=["Studio.Example.com"], access_key="k" * 24)
    web.start()
    try:
        def req(method, path, host="studio.example.com", body=None, headers=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            c.request(method, path, body=body, headers={"Host": host, **(headers or {})})
            r = c.getresponse()
            out = (r.status, dict(r.getheaders()), r.read())
            c.close()
            return out

        assert req("GET", "/", host="other.example.com")[0] == 403  # not an allowed name
        code, h, _ = req("GET", "/")
        assert code == 303 and h["Location"] == "/login"
        assert req("GET", "/api/state")[0] == 401 and req("GET", "/viser/")[0] == 401
        assert req("GET", "/login")[0] == 200
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        assert req("POST", "/login", body="key=guess", headers=form)[0] == 401
        assert req("POST", "/login", body="key=x", headers={**form, "Origin": "https://evil.example"})[0] == 403
        code, h, _ = req("POST", "/login", body="key=" + "k" * 24, headers={**form, "Origin": "https://studio.example.com"})
        sc = h["Set-Cookie"]
        assert code == 303 and sc.startswith("studio_session=") and "HttpOnly" in sc and "Secure" in sc  # by its domain: https
        assert "k" * 24 not in sc  # a session token, never the key
        cookie = {"Cookie": sc.split(";")[0]}
        code, _, page = req("GET", "/", headers=cookie)
        assert code == 200 and web.token.encode() in page
        assert req("GET", "/", headers={"Cookie": "studio_session=wrong"})[0] == 303
        assert req("GET", "/", headers={"Cookie": "studio_session=" + "k" * 24})[0] == 303  # the key is no cookie
        assert req("GET", "/logout", headers=cookie)[0] == 303 and req("GET", "/", headers=cookie)[0] == 303
        assert req("GET", "/api/state", host=f"127.0.0.1:{port}")[0] == 200  # this machine: no sign-in
        other = StudioWeb(App(), "127.0.0.1", 0, allowed_hosts=["a.example"])
        assert other.access_key and len(other.access_key) >= 24  # none given: one is made
        other.httpd.server_close()
    finally:
        web.stop()


def test_only_this_machine_skips_the_sign_in():
    """Local is the peer's address and no proxy's header, not the Host header: a proxy that sends Host: 127.0.0.1
    (nginx's default) with X-Forwarded-For, or another machine, needs the key; bodies are bounded; no framing."""
    import http.client
    import os
    import socket

    from studio.web import StudioWeb

    class App:
        def state(self):
            return {}

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    def req(port, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request(method, path, body=body, headers={"Host": f"127.0.0.1:{port}", **(headers or {})})
        r = c.getresponse()
        out = (r.status, dict(r.getheaders()), r.read())
        c.close()
        return out

    web = StudioWeb(App(), "127.0.0.1", port)  # no key: only this machine
    web.start()
    try:
        code, h, _ = req(port, "GET", "/api/state")
        assert code == 200 and h["X-Frame-Options"] == "SAMEORIGIN" and "frame-ancestors 'self'" in h["Content-Security-Policy"]
        assert req(port, "GET", "/api/state", headers={"X-Forwarded-For": "203.0.113.9"})[0] == 403
        from studio import web as web_mod

        real = web_mod._socket_uid
        c = socket.create_connection(("127.0.0.1", port))
        assert real(c.getsockname()[1], port) == os.getuid()  # this user's own connection
        c.close()
        web_mod._socket_uid = lambda *_: os.getuid() + 1  # another account on this machine: not local
        try:
            assert req(port, "GET", "/api/state")[0] == 403
        finally:
            web_mod._socket_uid = real
        assert req(port, "GET", "/", headers={"Forwarded": "for=203.0.113.9"})[0] == 403
    finally:
        web.stop()
    web = StudioWeb(App(), "127.0.0.1", 0, access_key="k" * 24)  # with a key: a proxied request signs in
    web.start()
    p = web.httpd.server_address[1]
    try:
        code, h, _ = req(p, "GET", "/", headers={"X-Forwarded-For": "203.0.113.9"})
        assert code == 303 and h["Location"] == "/login"
        form = {"Content-Type": "application/x-www-form-urlencoded", "X-Forwarded-For": "203.0.113.9"}
        code, h, _ = req(p, "POST", "/login", body="key=" + "k" * 24, headers=form)
        assert code == 303 and "Secure" not in h["Set-Cookie"]  # plain http (an IP address): a Secure cookie would not come back
        import time

        from studio import web as web_mod

        web_mod._FAILS[:] = [time.time()] * web_mod.FAILS_PER_MIN  # guessed too often: even the right key waits
        try:
            code, _, page = req(p, "POST", "/login", body="key=" + "k" * 24, headers=form)
            assert code == 401 and b"Too many" in page
        finally:
            web_mod._FAILS.clear()
        assert req(p, "GET", "/api/state", headers={"X-Forwarded-For": "203.0.113.9", "Cookie": h["Set-Cookie"].split(";")[0]})[0] == 200
        c = socket.create_connection(("127.0.0.1", p), timeout=10)  # a negative length: refused, not read to EOF
        c.sendall(f"POST /login HTTP/1.1\r\nHost: x.example\r\nX-Forwarded-For: 1.2.3.4\r\nContent-Length: -1\r\n\r\n".encode())
        assert c.recv(200).split(b"\r\n")[0].endswith(b"403 Forbidden")  # an unknown Host: before any read
        c.close()
        c = socket.create_connection(("127.0.0.1", p), timeout=10)
        c.sendall(f"POST /login HTTP/1.1\r\nHost: 127.0.0.1:{p}\r\nX-Forwarded-For: 1.2.3.4\r\nContent-Length: -1\r\n\r\n".encode())
        assert c.recv(200).split(b"\r\n")[0].endswith(b"413 Request Entity Too Large")
        c.close()
    finally:
        web.stop()
