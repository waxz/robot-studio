"""External controllers: the project's standalone processes beside the simulation (a robot program, a PLC program,
any command), started and stopped by the studio, their output kept as a log (the Project tab shows it by level).

An entry `{use, type: external, args, enabled}` runs as
  studio:robot_program      python -m studio.robot_program PROJECT ARGS          (args: --robot ID ...)
  a .py file with step(io)  python -m studio.external_controller FILE --project PROJECT ARGS   (a PLC: via the IO bridge)
  another .py file          python FILE ARGS
  anything else             the command itself, ARGS after it (a C++ program speaking fastmq ...)
in the project's folder, with STUDIO_PROJECT (the project file) and STUDIO_LINK_NS (the topics' prefix) set. The
processes run as long as the project is open and their entry enabled, through rebuilds and resets (they re-attach to
the simulation's topics by themselves); a changed entry restarts its process. They read the project file: save it
for them to see an edit.

A line "<t> <LEVEL> <text>" (as studio.external_controller prints) is logged at that level and simulated time;
other lines at info (a traceback, "Error" lines: error), at seconds since the process started.
"""

from __future__ import annotations

import ast
import collections
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(DEBUG|INFO|WARN|ERROR)\s+(.*)$")


def _die_with_parent() -> None:
    """In the child, before it runs: the kernel sends it SIGTERM when the studio dies (killed, crashed), so no
    controller outlives it (Linux; elsewhere the studio's own exit stops them)."""
    try:
        import ctypes
        import signal

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGTERM))  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass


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
            self.proc = _popen(self.cmd, cwd=self.cwd, env=self.env, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
                                         preexec_fn=_die_with_parent if sys.platform.startswith("linux") else None)
        except OSError as e:
            self.state = "failed"
            self._add("error", f"could not start {shlex.join(self.cmd)}: {e}")
            return
        self.state = "running"
        self._add("info", f"started (pid {self.proc.pid}): {shlex.join(self.cmd)}", sim=False)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc: subprocess.Popen) -> None:
        tb = False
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

    def stop(self) -> None:
        p = self.proc
        if p is None or p.poll() is not None:
            if self.state == "running":
                self.state = "stopped"
            return
        self.state = "stopped"
        p.terminate()
        try:
            p.wait(3)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(3)

    def info(self) -> dict:
        return {"key": self.key, "use": self.use, "args": self.args, "cmd": shlex.join(self.cmd), "state": self.state,
                "pid": self.proc.pid if self.proc is not None and self.state == "running" else None,
                "returncode": self.returncode, "log": list(self.log)[-300:]}


class ExternalControllers:
    """The project's external controllers as processes. sync() makes them match the project: start the enabled ones,
    stop the ones gone or switched off, restart the ones whose entry changed."""

    def __init__(self, on_change=None):
        self.procs: dict[str, Process] = {}
        self._on_change = on_change or (lambda: None)
        self._lock = threading.Lock()
        self.note = ""  # why nothing runs (the project is not saved, ...)
        import atexit

        atexit.register(self.close)  # the studio exits normally: its controllers stop with it

    @staticmethod
    def key(use: str) -> str:
        return use

    def sync(self, project, project_path: Path | None, simulator_ok: bool = True) -> None:
        with self._lock:
            want = {self.key(c.use): c for c in project.external_controllers()} if project_path and simulator_ok else {}
            self.note = "" if project_path else "save the project: an external controller reads its file"
            if project_path and not simulator_ok:
                self.note = "external controllers run beside MuJoCo: switch the simulator to MuJoCo"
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
                self.procs[key] = self._new(c.use, c.args, Path(project_path))
                self.procs[key].start()

    def _new(self, use: str, args: str, project_path: Path) -> Process:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(STUDIO_ROOT), *[x for x in [env.get("PYTHONPATH")] if x]])
        env["PYTHONUNBUFFERED"] = "1"
        env["STUDIO_PROJECT"] = str(project_path)
        from studio.robot_link import namespace

        env["STUDIO_LINK_NS"] = namespace()
        return Process(self.key(use), use, args, command_of(use, args, project_path), project_path.parent, env,
                       self._on_change)

    def action(self, use: str, what: str) -> None:
        p = self.procs.get(self.key(use))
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
        return {"note": self.note, "procs": {k: p.info() for k, p in self.procs.items()}}

    def close(self) -> None:
        with self._lock:
            for p in self.procs.values():
                p.stop()
            self.procs.clear()
