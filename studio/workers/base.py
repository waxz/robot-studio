"""Worker base class and request loop. Runs inside a simulator's venv: standard library and numpy only here."""

from __future__ import annotations

import argparse
import sys
from abc import ABC, abstractmethod

import numpy as np

from studio import protocol


class SimWorker(ABC):
    simulator: str = ""
    formats: set[str] = set()  # asset file types this simulator loads, e.g. {"urdf", "mjcf"}
    PACES = False  # step() takes pace={"wall", "speed"} and runs its steps in real time (MuJoCo: the line's scans)

    @abstractmethod
    def version(self) -> str: ...

    @abstractmethod
    def build(self, project: dict) -> dict:
        """Compile the project's scene; return a protocol SCENE."""

    @abstractmethod
    def set_joints(self, element: str, joints: dict[str, float], check: bool = False) -> dict:
        """Set joint positions of one element (kinematics only); {"poses", "values", "limited", "collision_checked"}."""

    @abstractmethod
    def free_range(self, element: str, joint: str, steps: int = 180) -> dict:
        """Contact-free interval of one joint around its current value."""

    @abstractmethod
    def body_mesh(self, body: int) -> dict:
        """{"vertices", "faces"} of a body in its frame, for highlighting."""

    def step(self, n: int, hold: dict | None = None, targets: dict | None = None) -> dict:
        """Advance the physics n steps. hold: {"kp", "kd"} holds the robots' joints at their targets (PD on the
        joints), None lets them go limp. targets: {element: {joint: value}} changes targets."""
        raise NotImplementedError(f"physics stepping is not available for {self.simulator} yet")

    def physics(self, settings: dict) -> dict:
        """Change physics settings, e.g. {"gravity": [x, y, z]}."""
        raise NotImplementedError(f"physics settings are not available for {self.simulator} yet")

    def inspect(self, mirror: dict | None = None, gravity: float = 9.81, efforts: dict | None = None) -> dict:
        """Physical-property checks of the current scene (studio/workers/inspect.py). mirror: {"frame": body index,
        "normal": "x" | "y" | "z", "tolerance": m}. gravity: m/s² for the static joint torques."""
        from studio.workers.inspect import analyze

        joints = self.inspect_joints()
        for j in joints:  # limits from the robot file where the simulator has none
            if not j.get("effort"):
                j["effort"] = (efforts or {}).get(j["element"], {}).get(j["name"])
        return analyze(*self.inspect_data(), mirror=mirror, joints=joints, gravity=gravity)

    def inspect_joints(self) -> list[dict]:
        """Hinge and slide joints of the robots at the current pose, for the static torques: [{"element", "name",
        "type", "body" (child body index), "anchor" (world), "axis" (world), "effort" (limit or None), "mimic"}]."""
        return []

    def inspect_data(self) -> tuple[list[dict], list[dict], dict]:
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> dict:
        """Back to the initial state of the last build; return POSES."""

    def handle(self, msg: dict) -> dict:
        op = msg.get("op")
        if op == "ping":
            return {"ok": True, "simulator": self.simulator, "version": self.version(),
                    "protocol": protocol.PROTOCOL_VERSION}
        if op == "build":
            scene = self.build(msg["project"])
            if isinstance(self, ContactLimits):
                self.joint_interfaces(scene["bodies"])
            return {"ok": True, "scene": scene}
        if op == "set_joints":
            return {"ok": True, **self.set_joints(msg["element"], msg["joints"], bool(msg.get("check")))}
        if op == "free_range":
            return {"ok": True, **self.free_range(msg["element"], msg["joint"], int(msg.get("steps", 180)))}
        if op == "body_mesh":
            return {"ok": True, **self.body_mesh(int(msg["body"]))}
        if op == "inspect":
            return {"ok": True, "report": self.inspect(msg.get("mirror"), float(msg.get("gravity") or 9.81),
                                                       msg.get("efforts"))}
        if op == "step":
            # a worker that paces its steps to the wall clock (MuJoCo's line scans) gets the schedule; others run them
            pace = {"pace": msg["pace"]} if msg.get("pace") and self.PACES else {}
            return {"ok": True, **self.step(int(msg.get("n", 1)), msg.get("hold"), msg.get("targets"), **pace)}
        if op == "physics":
            return {"ok": True, **self.physics(msg)}
        if op == "contact_free" and isinstance(self, ContactLimits):
            return {"ok": True, "free": self.contact_free(msg["element"], msg["joints"], msg["values"],
                                                          bool(msg.get("world")))}
        if op == "reset":
            return {"ok": True, "poses": self.reset()}
        if op == "command" and hasattr(self, "command"):  # equipment motors, sources, chutes (MuJoCo material flow)
            return {"ok": True, **self.command(msg.get("command") or {})}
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


class ContactLimits:
    """Joint moves limited by contacts, the same rules for every simulator (docs/design.md 3.6).

    A worker provides `_contacts()` -> {(body, body): depth in m} at the current joint values, `_joint_get`,
    `_joint_set`, `_joint_limits`, `_body_name` and `_element_of_body`; `self.allowed` is set at build time with
    `_initial_overlaps()`. Rules: a move may not create a contact or deepen an existing one by more than DEEPER,
    compared with before the move; overlaps between a robot's own bodies in its initial pose are allowed up to their
    initial depth."""

    PENETRATION = 1e-4  # m: shallower contacts are touching, not colliding
    DEEPER = 2e-3  # m
    PATH_STEP = 0.02  # rad or m: moves are checked along their path (a foot must not pass through the floor)
    allowed: dict = {}
    ignored: set = set()  # joint interfaces: never checked

    def joint_interfaces(self, bodies: list[dict]) -> set:
        """Pairs of links joined directly by a joint (counting the links welded to each) that already overlap in
        the initial pose: a joint's housing in its neighbour's. They are never checked (MoveIt disables 'adjacent'
        and 'default' pairs the same way). Measuring how deep they go is meaningless: the convex hulls the
        simulators collide change shape as the joint turns (FANUC LR Mate 200iD: link_2 / link_3 overlap 107 mm at
        J3 = 0 and 121 mm at 30 degrees, so J3 stopped at 23 degrees, though its real range is 420 degrees). Joined
        links that start apart (ANYmal's base and hip drives) are still checked."""
        group = [b.get("group", i) for i, b in enumerate(bodies)]
        joined = set()
        for i, b in enumerate(bodies):
            p = b.get("parent", 0)
            if i and p != i and group[p] != group[i] and b.get("element") is not None:
                joined.add(frozenset((group[i], group[p])))

        def adjacent(a: int, c: int) -> bool:
            return group[a] == group[c] or frozenset((group[a], group[c])) in joined

        # overlapping, not just touching: a joined pair that only touches at the start can still collide
        self.ignored = {pair for pair, depth in self.allowed.items() if depth > self.PENETRATION and adjacent(*pair)}
        return self.ignored

    def _initial_overlaps(self) -> dict:
        return {p: d for p, d in self._contacts().items()
                if self._element_of_body(p[0]) is not None and self._element_of_body(p[0]) == self._element_of_body(p[1])}

    def _new_contacts(self, before: dict) -> dict:
        out = {}
        for pair, depth in self._contacts().items():
            if depth <= self.PENETRATION or pair in self.ignored:
                continue
            known = pair in before or pair in self.allowed
            if depth > max(before.get(pair, 0.0), self.allowed.get(pair, 0.0)) + (self.DEEPER if known else 0.0):
                out[pair] = depth
        return out

    def _pair_names(self, pairs) -> list[list[str]]:
        return sorted([self._body_name(a), self._body_name(b)] for a, b in pairs)

    def checked_move(self, element: str, joints: dict[str, float]) -> tuple[dict, dict]:
        """Move joints along the straight path; stop at the last contact-free point. Returns (values, limited)."""
        start = {n: self._joint_get(element, n) for n in joints}
        before = self._contacts()

        def at(f: float) -> None:
            for n, v in joints.items():
                self._joint_set(element, n, start[n] + f * (float(v) - start[n]))

        span = max(abs(float(v) - start[n]) for n, v in joints.items()) if joints else 0.0
        steps = max(1, int(np.ceil(span / self.PATH_STEP)))
        limited, done = {}, 1.0
        for k in range(1, steps + 1):
            at(k / steps)
            blocking = self._new_contacts(before)
            if blocking:  # bisection inside the blocked step
                lo, hi = (k - 1) / steps, k / steps
                for _ in range(12):
                    mid = (lo + hi) / 2
                    at(mid)
                    found = self._new_contacts(before)
                    if found:
                        hi, blocking = mid, found
                    else:
                        lo = mid
                done = lo
                limited = {n: {"requested": float(v), "contacts": self._pair_names(blocking)} for n, v in joints.items()}
                break
        at(done)
        return {n: self._joint_get(element, n) for n in joints}, limited

    def contact_free(self, element: str, joints: list[str], values: list[list[float]], world: bool = False) -> list[bool]:
        """For each configuration (values of `joints`), whether the element is free of self-collision: no contact
        between two of its own bodies beyond what is allowed or ignored. `world`: contacts with the world (the
        floor) count too. Other elements never count (an operating space is the robot alone). The joints are
        restored."""
        start = {n: self._joint_get(element, n) for n in joints}
        out = []
        contacts = getattr(self, "_contacts_of", None)  # a worker may check one element's bodies only (faster)
        query = (lambda: contacts(element, world)) if contacts else self._contacts
        try:
            for row in values:
                for n, v in zip(joints, row):
                    self._joint_set(element, n, float(v))
                hit = False
                for (a, b), depth in query().items():
                    if (pair := (a, b)) in self.ignored or depth <= self.PENETRATION:
                        continue
                    ea, eb = self._element_of_body(a), self._element_of_body(b)
                    if not ((ea == element and eb == element) or
                            (world and {ea, eb} == {element, None})):
                        continue
                    if depth > self.allowed.get(pair, 0.0) + (self.DEEPER if pair in self.allowed else 0.0):
                        hit = True
                        break
                out.append(not hit)
        finally:
            for n, v in start.items():
                self._joint_set(element, n, v)
            self._contacts()
        return out

    def sweep_range(self, element: str, joint: str, steps: int = 180) -> dict:
        """Sweep one joint from its value to each limit; stop at the first new contact (other joints fixed)."""
        q0 = self._joint_get(element, joint)
        limits = list(self._joint_limits(element, joint))
        limits = [max(limits[0], q0 - 2 * np.pi), min(limits[1], q0 + 2 * np.pi)]  # "unlimited" joints: one turn
        # as fine as a checked move: with a fixed 180 steps, +-540 degrees meant 6 degree steps that can miss a contact
        steps = max(steps, int(np.ceil(max(limits[1] - q0, q0 - limits[0]) / self.PATH_STEP)))
        before = self._contacts()
        out = {"limits": limits, "collision_checked": True}
        for side, end in (("lo", limits[0]), ("hi", limits[1])):
            reached, blocked = end, []
            for k in range(1, steps + 1):
                self._joint_set(element, joint, q0 + (end - q0) * k / steps)
                found = self._new_contacts(before)
                if found:
                    reached, blocked = q0 + (end - q0) * (k - 1) / steps, self._pair_names(found)
                    break
            out[side], out[f"blocked_{side}"] = float(reached), blocked
        self._joint_set(element, joint, q0)
        self._contacts()  # leave the contact state at the restored pose
        return out
