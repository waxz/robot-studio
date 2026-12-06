"""Start a simulator worker in its own venv and talk to it (studio side of studio/protocol.py)."""

from __future__ import annotations

import os
import sys
import subprocess
import threading
import time
from pathlib import Path

from studio import protocol
from studio.config import AppConfig

WORKERS = {"builtin": Path(__file__).with_name("workers") / "builtin_worker.py",
           "mujoco": Path(__file__).with_name("workers") / "mujoco_worker.py",
           "isaac": Path(__file__).with_name("workers") / "isaac_worker.py"}
LOG_DIR = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "robot_studio" / "workers"


class WorkerError(RuntimeError):
    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.detail = detail


class WorkerClient:
    """One worker process. Thread-safe: requests from GUI callbacks are serialized."""

    def __init__(self, simulator: str, python: str | Path, start_timeout: float = 60.0, env: dict | None = None):
        if simulator not in WORKERS:
            raise WorkerError(f"no worker for simulator '{simulator}'")
        self.simulator = simulator
        self.python = str(Path(python).expanduser())
        self.log = LOG_DIR / f"{simulator}.log"
        self._lock = threading.Lock()
        self._submitted: dict | None = None  # a request sent by submit(), its reply not read yet
        self._kept: dict | None = None       # its reply, read by a request() that came in between
        self._env = env or {}
        self._start(start_timeout)

    @classmethod
    def from_config(cls, cfg: AppConfig, simulator: str) -> "WorkerClient":
        sim = cfg.simulator(simulator)
        python = sim.python_path()
        if simulator == "builtin" and python is None:  # plain Python: the studio's own interpreter
            python = Path(sys.executable)
        if python is None:
            raise WorkerError(f"no Python configured for '{simulator}': set python under [simulators.{simulator}] "
                              f"in studio.toml (`studio config init`, then `studio doctor`)")
        env, timeout = {}, 60.0
        if simulator == "isaac" and sim.physx and (sim.accept_eula or os.environ.get("OMNI_KIT_ACCEPT_EULA") == "YES"):
            # Isaac Sim starts with the worker: about 10 s, minutes the first time (shader caches)
            env, timeout = {"STUDIO_ISAAC_PHYSX": "1", "OMNI_KIT_ACCEPT_EULA": "YES"}, 900.0
        return cls(simulator, python, start_timeout=timeout, env=env)

    def _start(self, timeout: float) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        listener, key = protocol.listen()
        host, port = listener.address
        self._logf = self.log.open("w")
        self.proc = subprocess.Popen(
            [self.python, "-I", str(WORKERS[self.simulator]), "--address", f"{host}:{port}"],
            stdout=self._logf, stderr=subprocess.STDOUT, env={**os.environ, **self._env, protocol.AUTHKEY_ENV: key})
        accepted: dict = {}
        t = threading.Thread(target=lambda: accepted.update(conn=protocol.no_delay(listener.accept())), daemon=True)
        t.start()
        deadline = time.monotonic() + timeout
        while t.is_alive():
            if self.proc.poll() is not None:
                listener.close()
                self._logf.close()
                raise WorkerError(f"{self.simulator} worker exited with code {self.proc.returncode}", self.log_tail())
            if time.monotonic() > deadline:
                self.proc.kill()
                listener.close()
                self._logf.close()
                raise WorkerError(f"{self.simulator} worker did not connect within {timeout:.0f} s", self.log_tail())
            t.join(0.05)
        listener.close()
        self.conn = accepted["conn"]
        self.info = self.request({"op": "ping"})

    def log_tail(self, n: int = 30) -> str:
        try:
            return "\n".join(self.log.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def request(self, msg: dict, timeout: float = 300.0) -> dict:
        with self._lock:
            self._take_submitted(timeout)  # the worker answers in order: a submitted request's reply comes first
            self._send(msg)
            reply = self._recv(msg, timeout)
        return self._checked(reply)

    def submit(self, msg: dict) -> None:
        """Send a request and return at once; collect() takes its reply. One at a time. The play loop sends the next
        frame's steps this way before it draws the last one, so the worker is never idle while the app updates the
        browser. A request() meanwhile keeps the submitted one's reply aside for collect()."""
        with self._lock:
            if self._submitted is not None:
                raise WorkerError("a submitted request is still waiting to be collected")
            self._send(msg)
            self._submitted, self._kept = msg, None

    def collect(self, timeout: float = 300.0) -> dict:
        with self._lock:
            if self._submitted is None:
                raise WorkerError("nothing submitted to collect")
            self._take_submitted(timeout)
            reply, self._submitted, self._kept = self._kept, None, None
        return self._checked(reply)

    @property
    def submitted(self) -> bool:
        return self._submitted is not None

    def _take_submitted(self, timeout: float) -> None:
        """Read the submitted request's reply off the connection, once, into _kept (collect() hands it over)."""
        if self._submitted is not None and self._kept is None:
            try:
                self._kept = self._recv(self._submitted, timeout)
            except WorkerError as e:
                self._kept = {"ok": False, "error": str(e), "traceback": e.detail}

    def _send(self, msg: dict) -> None:
        if self.proc.poll() is not None:
            raise WorkerError(f"{self.simulator} worker is not running (exit code {self.proc.returncode})",
                              self.log_tail())
        try:
            self.conn.send(msg)
        except (EOFError, OSError) as e:
            raise WorkerError(f"{self.simulator} worker connection lost: {e}", self.log_tail()) from e

    def _recv(self, msg: dict, timeout: float) -> dict:
        try:
            if not self.conn.poll(timeout):
                raise WorkerError(f"{self.simulator} worker did not answer '{msg.get('op')}' in {timeout:.0f} s")
            return self.conn.recv()
        except (EOFError, OSError) as e:
            raise WorkerError(f"{self.simulator} worker connection lost: {e}", self.log_tail()) from e

    @staticmethod
    def _checked(reply: dict) -> dict:
        if not reply.get("ok"):
            raise WorkerError(reply.get("error", "unknown worker error"), reply.get("traceback", ""))
        return reply

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                with self._lock:
                    self.conn.send({"op": "shutdown"})
                    self.conn.poll(5) and self.conn.recv()
        except (EOFError, OSError):
            pass
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._logf.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
