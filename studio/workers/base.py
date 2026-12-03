"""Worker base class and request loop. Runs inside a simulator's venv: standard library and numpy only here."""

from __future__ import annotations

import argparse
import sys
from abc import ABC, abstractmethod

from studio import protocol


class SimWorker(ABC):
    simulator: str = ""
    formats: set[str] = set()  # asset file types this simulator loads, e.g. {"urdf", "mjcf"}

    @abstractmethod
    def version(self) -> str: ...

    @abstractmethod
    def build(self, project: dict) -> dict:
        """Compile the project's scene; return a protocol SCENE."""

    @abstractmethod
    def set_joints(self, element: str, joints: dict[str, float]) -> dict:
        """Set joint positions of one element (kinematics only); return POSES."""

    @abstractmethod
    def reset(self) -> dict:
        """Back to the initial state of the last build; return POSES."""

    def handle(self, msg: dict) -> dict:
        op = msg.get("op")
        if op == "ping":
            return {"ok": True, "simulator": self.simulator, "version": self.version(),
                    "protocol": protocol.PROTOCOL_VERSION}
        if op == "build":
            return {"ok": True, "scene": self.build(msg["project"])}
        if op == "set_joints":
            return {"ok": True, "poses": self.set_joints(msg["element"], msg["joints"])}
        if op == "reset":
            return {"ok": True, "poses": self.reset()}
        raise ValueError(f"unknown op {op!r}")


def serve(worker: SimWorker, argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--address", required=True, help="host:port of the studio")
    args = p.parse_args(argv)
    conn = protocol.connect(args.address)
    print(f"{worker.simulator} worker connected to {args.address}", file=sys.stderr, flush=True)
    while True:
        try:
            msg = conn.recv()
        except EOFError:  # the studio went away
            return
        if msg.get("op") == "shutdown":
            conn.send({"ok": True})
            return
        try:
            reply = worker.handle(msg)
        except Exception as e:  # report to the studio, keep serving
            reply = protocol.error_reply(e)
            print(reply["traceback"], file=sys.stderr, flush=True)
        conn.send(reply)
