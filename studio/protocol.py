"""Studio <-> simulator worker protocol (docs/design.md section 2).

Standard library only: this module is imported by workers inside the simulators' own venvs, which must not need any
extra package. Transport: `multiprocessing.connection` over a local TCP socket with an authentication key. Messages
are dicts of plain Python values and numpy arrays (both sides have numpy).

Requests (studio -> worker), each answered by exactly one reply:
    {"op": "ping"}                                   -> {"ok": True, "simulator": str, "version": str}
    {"op": "build", "project": dict}                 -> {"ok": True, "scene": SCENE}
    {"op": "set_joints", "element": id, "joints": {name: value}}   kinematics only, no physics step
                                                     -> {"ok": True, "poses": POSES}
    {"op": "reset"}                                  -> {"ok": True, "poses": POSES}
    {"op": "shutdown"}                               -> {"ok": True}
Failure: {"ok": False, "error": str, "traceback": str}

SCENE:
    simulator, version: str
    bodies: list of {"name", "element" (id or None for the world), "parent" (index), "mass", "subtree_mass",
                     "joints": [names]}
    meshes: list of {"body": index, "kind": "visual" | "collision", "glb": bytes}   geometry in the body frame
    planes: list of {"element": id, "pos": [3], "quat": [4]}                        infinite ground planes
    poses: POSES
    elements: {id: {"type", "mass", "source_mass", "root_body", "joints": [JOINT], "nq", "nv", "nu", ...}}
    total_mass: float
    warnings: list of {"element": id or None, "message": str}
JOINT: {"name", "type": "free" | "ball" | "slide" | "hinge", "range": [lo, hi] or None, "value": float or None}
POSES: {"pos": float32 [nbody, 3], "quat": float32 [nbody, 4] (w, x, y, z)}, world frame, Z up
"""

from __future__ import annotations

import os
import secrets
import traceback
from multiprocessing.connection import Client, Connection, Listener

AUTHKEY_ENV = "STUDIO_WORKER_AUTHKEY"
PROTOCOL_VERSION = 1


def new_authkey() -> str:
    return secrets.token_hex(16)


def listen() -> tuple[Listener, str]:
    """Studio side: a listener on a free local port and the key the worker must present."""
    key = new_authkey()
    return Listener(("127.0.0.1", 0), authkey=key.encode()), key


def connect(address: str) -> Connection:
    """Worker side: connect back to the studio. The key comes from the environment, never the command line."""
    host, port = address.rsplit(":", 1)
    return Client((host, int(port)), authkey=os.environ[AUTHKEY_ENV].encode())


def error_reply(e: BaseException) -> dict:
    return {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
