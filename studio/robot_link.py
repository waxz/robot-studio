"""The link between the simulator, the line's controller and an external robot program: fastmq shared-memory topics
(github.com/waxz/fastmq, its Python binding), JSON messages. Used by the MuJoCo worker (studio/workers/flow.py) and
by robot programs (studio/robot_program.py, or your own).

A robot element with `control: external` is moved by a robot program, a separate process, as a real robot's
controller moves it: the simulator executes joint commands and reports back; the program does the IK and the motion
planning. Per robot `rid` there are four topics (`topic(rid, kind)`):

  state   simulator -> program, after every scan (physics.mujoco.scan: 4 ms of simulated time by default)
          {"t": simulated s, "joints": {name: rad}, "velocities": {name: rad/s}, "tool": {"pos": [x, y, z],
           "quat": [w, x, y, z]} (world), "holding": bool, "paused": bool, "sync": "free" | "lockstep"}
  command program -> simulator, as often as it likes (each reply to a state, at least)
          {"t": simulated s the values are for, "q": {name: rad}, "dq": {name: rad/s}, "grip": bool,
           "ack": the state's t it answers}
          The simulator follows q + dq * (now - t) (a first-order hold, at most HOLD s ahead) at every physics step;
          grip: the suction gripper takes the box under the tool / lets it go.
  task    controller -> program: {"id": n, "op": "pick" | "place" | "home" | "stop", ...}
          pick:  {"pos": [x, y, z] the point to grip (a box's top centre), "yaw_deg": the box's yaw}
          place: {"pos": [x, y, z] where that point goes, "yaw_deg": the box's yaw there}
  status  program -> controller: {"id": the task, "state": "idle" | "busy" | "done" | "error", "message": str,
          "t": simulated s, "queue": tasks waiting}; repeated about 5 times a second while nothing changes

The IO bridge (the inner controller studio/controllers/io_bridge.py) has two more, `topic(BRIDGE, ...)`:

  inputs  simulator -> PLC, every scan: a binary frame and, when it changes, its layout (studio/bridge_codec.py), or
          with the bridge's json param {"t", "units", "pallets", "parcels_on", "robots"} (the bridge's docstring)
  outputs PLC -> simulator: {"ack", "commands": [{"element", ...}], "notes": {id: {...}}}

The task and status topics are an external controller's (a PLC program, studio/external_controller.py): each topic
has one reader, so the simulator does not read them; the program also puts its status into its commands.

A topic has one writer and one reader. A writer starts a fresh segment (no stale messages from an earlier run); a
reader re-attaches when its writer has gone (closed, crashed) and a new one is there, so either side can restart.
"""

from __future__ import annotations

import json
import os
import re

MAX_SIZE = 4096   # bytes a message
CAPACITY = 64     # messages a topic holds unread
HOLD = 0.1        # s: how far ahead of a command the simulator extrapolates it with its velocity
KINDS = ("state", "command", "task", "status", "inputs", "outputs")
BRIDGE = "plc"          # the IO bridge's topics: topic(BRIDGE, "inputs") (simulator -> PLC), "outputs" (PLC -> simulator)
BRIDGE_SIZE = 65536     # a frame's signals (the pallets' boxes, the parcels on the conveyors) need more than MAX_SIZE
BRIDGE_CAPACITY = 16


def namespace() -> str:
    """Topics are prefixed with this (STUDIO_LINK_NS, default "studio"): two studios on one machine use two."""
    return os.environ.get("STUDIO_LINK_NS", "studio")


def topic(robot: str, kind: str, ns: str | None = None) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown topic kind '{kind}' ({', '.join(KINDS)})")
    return re.sub(r"[^A-Za-z0-9_]", "_", f"{ns or namespace()}_{robot}_{kind}")


class Writer:
    """The writing end of a topic: JSON messages; send() never blocks (False when the reader has not kept up)."""

    def __init__(self, name: str, max_size: int = MAX_SIZE, capacity: int = CAPACITY):
        import fastmq

        self.name, self.max_size = name, max_size
        fastmq.unlink(name)  # fresh: a reader attached to an old segment sees its writer gone and re-attaches
        self._pub = fastmq.Publisher(name, max_size=max_size, capacity=capacity, policy=fastmq.WaitPolicy.NonBlocking)

    def send(self, msg: dict) -> bool:
        if self._pub is None:
            return False
        return self.send_json(json.dumps(msg, separators=(",", ":")).encode())

    def send_json(self, data: bytes) -> bool:
        """A message already encoded (JSON bytes): the IO bridge puts its inputs together from cached parts."""
        if self._pub is None:
            return False
        if len(data) > self.max_size:
            raise ValueError(f"{self.name}: a message of {len(data)} bytes (at most {self.max_size})")
        return self._pub.publish(data, timeout=0)

    def close(self) -> None:
        """Gone: its reader re-attaches to the next writer (the segment is left for it to see that)."""
        self._pub = None


class Reader:
    """The reading end of a topic. fastmq's subscriber reconnects by itself: made before its writer, it attaches when
    the writer comes; when the writer starts over (a fresh segment), it follows."""

    def __init__(self, name: str, max_size: int = MAX_SIZE, capacity: int = CAPACITY, raw: bool = False):
        import fastmq

        self.name, self._size, self.raw = name, (max_size, capacity), raw  # raw: messages as bytes, not JSON
        self._sub = fastmq.Subscriber(name, max_size=max_size, capacity=capacity, connect_timeout=0.0,
                                      policy=fastmq.WaitPolicy.Hybrid, reconnect=True)

    @property
    def connected(self) -> bool:
        """Its writer is there and running."""
        return self._sub is not None and self._sub.publisher_alive

    def receive(self, timeout: float = 0.0) -> dict | bytes | None:
        """The next message (waiting up to `timeout` s, for the writer too), or None."""
        if self._sub is None:
            return None
        try:
            m = self._sub.receive(timeout=timeout)
        except RuntimeError:  # a corrupted slot: skip it with a fresh attachment
            self.__init__(self.name, *self._size, raw=self.raw)
            return None
        return None if m is None else (m.data if self.raw else json.loads(m.data))

    def drain(self) -> list:
        """Every message waiting, oldest first (no waiting)."""
        out = []
        while (m := self.receive(0.0)) is not None:
            out.append(m)
        return out

    def latest(self, timeout: float = 0.0):
        """The newest message waiting (the older ones dropped); waits up to `timeout` s if there is none."""
        msgs = self.drain()
        if not msgs and timeout > 0:
            m = self.receive(timeout)
            msgs = [m] if m is not None else []
            msgs += self.drain()
        return msgs[-1] if msgs else None

    def close(self) -> None:
        self._sub = None
