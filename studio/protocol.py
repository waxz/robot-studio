"""Studio <-> simulator worker protocol (docs/design.md section 2).

Standard library only: this module is imported by workers inside the simulators' own venvs, which must not need any
extra package. Transport: `multiprocessing.connection` over a local TCP socket with an authentication key. Messages
are dicts of plain Python values and numpy arrays (both sides have numpy).

Requests (studio -> worker), each answered by exactly one reply:
    {"op": "ping"}                                   -> {"ok": True, "simulator": str, "version": str}
    {"op": "build", "project": dict}                 -> {"ok": True, "scene": SCENE}
    {"op": "set_joints", "element": id, "joints": {name: value}, "check": bool}
        kinematics only, no physics step. With check (and capabilities.collision), a move that creates a contact the
        robot did not have before stops at the last contact-free point (bisection along the move):
                                                     -> {"ok": True, "poses": POSES, "values": {name: value reached},
                                                         "limited": {name: {"requested": v, "contacts": [PAIR]}},
                                                         "collision_checked": bool}
    {"op": "free_range", "element": id, "joint": name, "steps": int}
        the interval around the joint's current value it can move through without a new contact, other joints fixed
                                                     -> {"ok": True, "lo", "hi", "limits": [lo, hi],
                                                         "blocked_lo": [PAIR], "blocked_hi": [PAIR], "collision_checked"}
    {"op": "body_mesh", "body": index}               -> {"ok": True, "vertices": float32 [n, 3], "faces": int32 [m, 3]}
        the body's visual geometry (collision if it has none) in its own frame, untextured: for highlighting
    {"op": "reset"}                                  -> {"ok": True, "poses": POSES}
    {"op": "shutdown"}                               -> {"ok": True}
Failure: {"ok": False, "error": str, "traceback": str}

SCENE:
    simulator, version: str
    bodies: list of {"name", "element" (id or None for the world), "parent" (index), "mass", "subtree_mass",
                     "com": [3] and "inertia": [3] (principal moments) in the body frame, "joints": [names],
                     "group": int (bodies rigidly joined together share it)}
    meshes: list of {"body": index, "kind": "visual" | "collision", "glb": bytes}   geometry in the body frame
    planes: list of {"element": id, "pos": [3], "quat": [4]}                        infinite ground planes
    poses: POSES
    elements: {id: {"type", "mass", "source_mass", "root_body", "joints": [JOINT], "nq", "nv", "nu", ...}}
              props and generators: {"type": "prop"|"generator", "mass" (dynamic bodies only), "bodies": [int],
              "root_body", "dynamic", "joints": []}; each primitive is a body of its own
    total_mass: float
    warnings: list of {"element": id or None, "message": str}
    capabilities: {"collision": bool, "physics": bool, "note": str}
JOINT: {"name", "type": "free" | "ball" | "slide" | "hinge", "range": [lo, hi] or None, "value": float or None,
        "body": index of the body it moves, "axis": [3] and "pos": [3] of the joint in that body's frame}
PAIR: [body name, body name] of a contact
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
    return no_delay(Client((host, int(port)), authkey=os.environ[AUTHKEY_ENV].encode()))


def no_delay(conn: Connection) -> Connection:
    """TCP_NODELAY on the connection's socket. A Connection writes a message as a length header and its payload; with
    Nagle's algorithm on, the payload waits for the header's ACK, which the other side delays (about 40 ms on Linux):
    every request and reply paid 40 ms (tools/bench_flow.py: 42 ms of a frame's 175 ms)."""
    import socket

    try:
        sock = socket.socket(fileno=os.dup(conn.fileno()))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.close()  # the duplicate only: the option belongs to the socket, the Connection keeps its own descriptor
    except OSError:
        pass
    return conn


def error_reply(e: BaseException) -> dict:
    return {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
