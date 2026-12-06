"""External controllers: the project's standalone processes beside the simulation (a robot program, a PLC program,
any command), started and stopped by the studio, their output kept as a log (the Project tab shows it by level).

An entry `{use, type: external, args, enabled}` runs as
  studio:robot_program      python -m studio.robot_program PROJECT ARGS          (args: --robot ID ...)
  studio:fieldbus_gateway   python -m studio.fieldbus.gateway PROJECT ARGS       (args: --config fieldbus.yaml)
  studio:plc_mock           python -m studio.fieldbus.plc_mock PROJECT ARGS      (args: --config F --channel C --program F)
  a .py file with step(io)  python -m studio.external_controller FILE --project PROJECT ARGS   (a PLC: via the IO bridge)
  another .py file          python FILE ARGS
  anything else             the command itself, ARGS after it (a C++ program speaking fastmq ...)
in the project's folder, with STUDIO_PROJECT (the project file) and STUDIO_LINK_NS (the topics' prefix) set. The
processes run as long as the project is open and their entry enabled, through rebuilds and resets (they re-attach to
the simulation's topics by themselves); a changed entry restarts its process. They read the project file: save it
for them to see an edit.

A line "<t> <LEVEL> <text>" (as studio.external_controller prints) is logged at that level and simulated time;
other lines at info (a traceback, "Error" lines: error), at seconds since the process started.

They run commands on this machine, so a project's entries start only once the user has allowed them: each entry
(the project file, its `use` and `args`) is asked about once in the Project tab and remembered in
~/.config/robot_studio/trusted_controllers.json. The studio's own programs need no approval (the robot program, the
fieldbus gateway, the PLC mock without a --program); a PLC mock running a program file does, and so does an inner
controller file of the project (Python run in the simulation: the build leaves it out until it is allowed). The
Fieldbus tab's own entries are allowed by saving them there. A process runs in
a process group of its own, which Stop ends as a whole (what it started too), and it dies with the studio
(studio/_launch.py sets the parent-death signal, then runs the command).
"""

from __future__ import annotations

import ast
import collections
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(DEBUG|INFO|WARN|ERROR)\s+(.*)$")


FIELDBUS = {"studio:fieldbus_gateway": "studio.fieldbus.gateway", "studio:plc_mock": "studio.fieldbus.plc_mock"}
BUILTIN_PROGRAMS = ("studio:robot_program", "studio:robot_program.py", *FIELDBUS)  # the studio's own: no approval needed


def _trust_file() -> Path:
    from studio.config import DEFAULT_PATH

    return DEFAULT_PATH.with_name("trusted_controllers.json")


def _launched(cmd: list[str]) -> list[str]:
    """The command run through studio/_launch.py, which makes it die with the studio (Linux): the parent-death signal
    is set in the child itself rather than with preexec_fn, which is unsafe in a process with threads."""
    if not sys.platform.startswith("linux"):
        return cmd
    return [sys.executable, "-m", "studio._launch", *cmd]


class _Spawner:
    """Starts every process from one long-lived thread: the parent-death signal fires when the *thread* that started
    a child ends, and a web request's thread ends with the request."""

    def __init__(self):
        import queue

        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, name="external-spawner", daemon=True).start()

    def _run(self) -> None:
        while True:
            fn, done, box = self._q.get()
            try:
                box["value"] = fn()
            except BaseException as e:  # handed back to the caller
                box["error"] = e
            done.set()

    def call(self, fn):
        done, box = threading.Event(), {}
        self._q.put((fn, done, box))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box["value"]


_spawner: _Spawner | None = None


def _popen(*args, **kw) -> subprocess.Popen:
    global _spawner
    if _spawner is None:
        _spawner = _Spawner()
    return _spawner.call(lambda: subprocess.Popen(*args, **kw))


def _has_step(path: Path) -> bool:
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except (OSError, SyntaxError, ValueError):
        return False
    return any(isinstance(n, ast.FunctionDef) and n.name == "step" for n in tree.body)


def command_of(use: str, args: str, project: Path) -> list[str]:
    """The command line of an external controller entry."""
    from studio.project import resolve_controller

    extra = shlex.split(args or "")
    py = sys.executable
    if use in ("studio:robot_program", "studio:robot_program.py"):
        return [py, "-m", "studio.robot_program", str(project), *extra]
    if use in FIELDBUS:  # the fieldbus on TCP (studio/fieldbus)
        return [py, "-m", FIELDBUS[use], str(project), *extra]
    if use.endswith(".py"):
        path = resolve_controller(use, project.parent)
        if _has_step(path):
            return [py, "-m", "studio.external_controller", str(path), "--project", str(project), *extra]
        return [py, str(path), *extra]
    return [*shlex.split(use), *extra]


class Process:
    def __init__(self, key: str, use: str, args: str, cmd: list[str], cwd: Path, env: dict, on_change):
        self.key, self.use, self.args, self.cmd = key, use, args, cmd
        self.cwd, self.env, self._on_change = cwd, env, on_change
        self.log: collections.deque = collections.deque(maxlen=1000)
        self.proc: subprocess.Popen | None = None
        self.started = 0.0
        self.returncode: int | None = None
        self.state = "stopped"  # running | exited | stopped | failed

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        self.returncode = None
        self.started = time.monotonic()
        try:
            env = {**self.env, "STUDIO_PARENT_PID": str(os.getpid())}
            self.proc = _popen(_launched(self.cmd), cwd=self.cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", bufsize=1,
                               start_new_session=True)
        except OSError as e:
            self.state = "failed"
            self._add("error", f"could not start {shlex.join(self.cmd)}: {e}")
            return
        self.state = "running"
        self._add("info", f"started (pid {self.proc.pid}): {shlex.join(self.cmd)}", sim=False)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc: subprocess.Popen) -> None:
        tb = False
        try:
            for raw in proc.stdout:
                line = raw.rstrip("\n")
                m = LINE.match(line)
                if m:
                    self._add(m.group(2).lower(), m.group(3), t=float(m.group(1)))
                    tb = False
                    continue
                if line.startswith("Traceback"):
                    tb = True
                low = line.lower()
                level = "error" if tb or re.search(r"\berror\b", low) else "warn" if re.search(r"\bwarn(ing)?\b", low) else "info"
                self._add(level, line, sim=False)
        except Exception as e:  # never leave the process unwatched (its pipe would fill and block it)
            self._add("error", f"its output could not be read: {e}", sim=False)
            for _ in proc.stdout:  # keep draining
                pass
        code = proc.wait()
        if proc is self.proc:
            self.returncode = code
            if self.state == "running":
                self.state = "exited"
            self._add("error" if code not in (0, -15) else "info", f"exited with code {code}", sim=False)

    def _add(self, level: str, text: str, t: float | None = None, sim: bool = True) -> None:
        if t is None:
            t = time.monotonic() - self.started
            sim = False
        self.log.append({"t": round(t, 3), "level": level, "text": text, "sim": sim})
        self._on_change()

    @staticmethod
    def _signal_group(p: subprocess.Popen, sig: int) -> None:
        """The process and everything it started (its own process group: start_new_session)."""
        try:
            os.killpg(p.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def stop(self) -> None:
        p = self.proc
        if p is None:
            return
        if p.poll() is not None:
            if self.state == "running":
                self.state = "stopped"
            self._signal_group(p, signal.SIGKILL)  # it ended: what it started may still run
            return
        self.state = "stopped"
        self._signal_group(p, signal.SIGTERM)
        try:
            p.wait(3)
        except subprocess.TimeoutExpired:
            pass
        self._signal_group(p, signal.SIGKILL)  # the stragglers (and the process itself if it did not stop)
        try:
            p.wait(3)
        except subprocess.TimeoutExpired:
            pass

    def info(self) -> dict:
        return {"key": self.key, "use": self.use, "args": self.args, "cmd": shlex.join(self.cmd), "state": self.state,
                "pid": self.proc.pid if self.proc is not None and self.state == "running" else None,
                "returncode": self.returncode, "log": list(self.log)[-300:]}


class ExternalControllers:
    """The project's external controllers as processes. sync() makes them match the project: start the enabled ones,
    stop the ones gone or switched off, restart the ones whose entry changed."""

    def __init__(self, on_change=None, ask: bool = True, trust_file: Path | None = None):
        """ask: start a project's commands only once the user has allowed them (see the module's docstring); False
        runs them all (tests, scripts). trust_file: where the allowed entries are remembered."""
        self.procs: dict[str, Process] = {}
        self._on_change = on_change or (lambda: None)
        self._lock = threading.Lock()
        self.note = ""  # why nothing runs (the project is not saved, ...)
        self.ask = ask
        self.trust_file = trust_file or _trust_file()
        self.pending: dict[str, dict] = {}  # entries waiting for the user's approval: key -> {use, args, cmd}
        self.inner_pending: dict[str, dict] = {}  # inner controller files waiting for it: use -> {use, file}
        self._inner_where = Path.cwd() / "(unsaved)"  # the project file they were asked about for
        self._last = None  # the last sync's arguments: approving an entry syncs again
        import atexit

        atexit.register(self.close)  # the studio exits normally: its controllers stop with it

    @staticmethod
    def key(use: str) -> str:
        return use

    @staticmethod
    def keyed(project) -> list[tuple[str, object]]:
        """The project's external controllers (on or off) with their keys: the use, and for a second entry of the
        same use "use#2" (two clients of the fieldbus, each its own process); the web UI numbers them the same."""
        out, seen = [], {}
        for c in project.controllers:
            if c.type != "external":
                continue
            seen[c.use] = seen.get(c.use, 0) + 1
            out.append((c.use if seen[c.use] == 1 else f"{c.use}#{seen[c.use]}", c))
        return out

    # ---- approval: a project's commands run only once allowed --------------------------------------------------
    @staticmethod
    def _entry_id(project_path: Path, use: str, args: str) -> str:
        return hashlib.sha256(json.dumps([str(Path(project_path).resolve()), use, args or ""]).encode()).hexdigest()

    def _trusted_ids(self) -> set[str]:
        try:
            return set(json.loads(self.trust_file.read_text()).get("allowed", []))
        except (OSError, ValueError, AttributeError):
            return set()

    def _is_trusted(self, project_path: Path, c) -> bool:
        if not self.ask:
            return True
        if c.use in BUILTIN_PROGRAMS and not (c.use == "studio:plc_mock" and "--program" in (c.args or "")):
            return True  # the studio's own code (a PLC mock's --program file is not)
        return self._entry_id(project_path, c.use, c.args) in self._trusted_ids()

    def trust(self, project_path: Path, use: str, args: str = "") -> None:
        """Allow an entry the user made in the studio itself (the Fieldbus tab's): it starts without asking."""
        if self.ask:
            self._trust(project_path, use, args)

    def untrusted_inner(self, project, project_path: Path | None) -> list[str]:
        """The project's enabled inner controller files (not the studio's own) not allowed yet; kept as pending."""
        self.inner_pending = {}
        if not self.ask:
            return []
        where = self._inner_where = Path(project_path) if project_path else Path.cwd() / "(unsaved)"
        ids = self._trusted_ids()
        for use in project.controller_files():
            if use.startswith("studio:") or self._entry_id(where, "inner:" + use, "") in ids:
                continue
            from studio.project import resolve_controller

            self.inner_pending[use] = {"use": use, "file": str(resolve_controller(use, where.parent))}
        return list(self.inner_pending)

    def _trust(self, project_path: Path, use: str, args: str) -> None:
        ids = self._trusted_ids() | {self._entry_id(project_path, use, args)}
        self.trust_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.trust_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"allowed": sorted(ids)}, indent=1))
        os.chmod(tmp, 0o600)
        tmp.replace(self.trust_file)

    def sync(self, project, project_path: Path | None, simulator_ok: bool = True) -> None:
        with self._lock:
            self._last = (project, project_path, simulator_ok)
            want = {k: c for k, c in self.keyed(project) if c.enabled} if project_path and simulator_ok else {}
            self.note = "" if project_path else "save the project: an external controller reads its file"
            if project_path and not simulator_ok:
                self.note = "external controllers run beside MuJoCo: switch the simulator to MuJoCo"
            self.pending = {}
            for key, c in list(want.items()):
                if not self._is_trusted(Path(project_path), c):
                    try:
                        cmd = shlex.join(command_of(c.use, c.args, Path(project_path)))
                    except (ValueError, OSError) as e:
                        cmd = f"{c.use} {c.args or ''} ({e})"
                    self.pending[key] = {"use": c.use, "args": c.args or "", "cmd": cmd}
                    del want[key]  # not started (and stopped below if it ran with other arguments)
            if self.pending:
                n = len(self.pending)
                self.note = (f"{n} external controller{'s' if n > 1 else ''} not started: {'they run commands' if n > 1 else 'it runs a command'}"
                             " on this machine. Check and allow it (once for this project).")
            for key in list(self.procs):
                p = self.procs[key]
                c = want.get(key)
                if c is None or p.args != c.args or p.cwd != Path(project_path).parent:
                    p.stop()
                    if c is None:
                        del self.procs[key]
            for key, c in want.items():
                p = self.procs.get(key)
                if p is not None and p.args == c.args and p.cwd == Path(project_path).parent:
                    if p.state == "running" or p.state in ("exited", "failed", "stopped") and p.proc is not None:
                        continue  # running, or ended / stopped by hand: left as it is
                self.procs[key] = self._new(key, c.use, c.args, Path(project_path))
                self.procs[key].start()

    def _new(self, key: str, use: str, args: str, project_path: Path) -> Process:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(STUDIO_ROOT), *[x for x in [env.get("PYTHONPATH")] if x]])
        env["PYTHONUNBUFFERED"] = "1"
        env["STUDIO_PROJECT"] = str(project_path)
        from studio.robot_link import namespace

        env["STUDIO_LINK_NS"] = namespace()
        return Process(key, use, args, command_of(use, args, project_path), project_path.parent, env,
                       self._on_change)

    def action(self, use: str, what: str) -> None:
        key = self.key(use)
        if what == "approve" and use in self.inner_pending:  # an inner file: remembered; the caller builds again
            self._trust(self._inner_where, "inner:" + use, "")
            del self.inner_pending[use]
            return
        if what == "approve":  # the user allows this entry: remembered, then started
            entry, last = self.pending.get(key), self._last
            if entry is None or last is None:
                raise KeyError(f"'{use}' is not waiting for approval")
            self._trust(Path(last[1]), entry["use"], entry["args"])
            self.sync(*last)
            self._on_change()
            return
        p = self.procs.get(key)
        if p is None:
            raise KeyError(f"'{use}' is not a running external controller of this project (enabled, project saved?)")
        if what == "start":
            p.start()
        elif what == "stop":
            p.stop()
        elif what == "restart":
            p.stop()
            p.start()
        elif what == "clear_log":
            p.log.clear()
        else:
            raise ValueError(f"unknown action '{what}' (start, stop, restart, clear_log)")
        self._on_change()

    def state(self) -> dict:
        return {"note": self.note, "procs": {k: p.info() for k, p in self.procs.items()},
                "pending": dict(self.pending), "inner_pending": dict(self.inner_pending)}

    @staticmethod
    def _stop_each(procs) -> None:
        """Stop them all at once (each may wait up to 3 s for its process to end, then kill it)."""
        ts = [threading.Thread(target=p.stop, daemon=True) for p in procs]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    def stop_all(self) -> int:
        """Stop every running one, kept as stopped (an edit's sync leaves them so; Start or Restart runs one again).
        How many were running."""
        with self._lock:
            running = [p for p in self.procs.values() if p.proc is not None and p.proc.poll() is None]
            self._stop_each(running)
        self._on_change()
        return len(running)

    def close(self, note: str = "") -> None:
        """Stop them all and forget them: the studio exits, another project opens, or the project did not build."""
        with self._lock:
            self._stop_each(list(self.procs.values()))
            self.procs.clear()
            self.pending = {}
            self.note = note
