"""Reusable control blocks for a project's controller (the PLC program of a conveyor line).

A controller is a Python file in the project's list (`controllers: [{use: controller.py}]`; several run in order). The MuJoCo worker calls its
`step(io)` once per scan (physics.mujoco.scan: 4 ms of simulated time by default) while the simulation plays, after the sensors are read, like a
PLC scan; `reset(io)`, if there is one, when the simulation starts over. Everything it can read and do is on `io`
(studio/workers/flow.py, ControllerIO):

    io.t                          simulated time, s
    io.state(id)                  an element's live state: speeds, stroke, level, counts, a sensor's beams ...
    io.ids(*kinds)                the line's equipment ids (all, or of these kinds: "belt", "ir_sensor", "chute" ...)
    io.blocked(sensor)            a sensor sees a parcel now
    io.new_edges(sensor)          parcels the sensor started seeing since the last scan
    io.measured(sensor)           a top-down laser banner's last parcel: {"width", "length"} (or None)
    io.parcels_on(id)             positions of the parcels on a conveyor, in its own frame (x along it)
    io.command(id, **cmd)         what the panel sends: speed, run, push, stroke, level, steer (+ row), wheel_speed,
                                  on, interval, empty ...
    io.later(seconds, id, **cmd)  the same, after a delay
    io.note(id, **values)         show values in that element's live block (a phase, a count)
    io.memory                     a dict kept between scans (cleared on reset)
    io.log(*text, level="info")   a line in the controller's log (its details card shows it, filtered by level);
    io.debug / io.info / io.warn / io.error(*text)    the same at that level
    io.element(id)                an element: kind, pos, yaw_deg, params (defaults filled in)
    io.to_world(id, [x, y, z])    a point in an element's frame (a conveyor's: x along it) in the world
    io.pallet(id)                 the boxes on a pallet, the top one first: id, pos, top (its top centre), yaw_deg, size
    io.robot(id)                  a robot moved by its robot program (control: external): .connected, .status,
                                  .joints, .tool, .holding. Its tasks come from an external controller (a PLC:
                                  studio/external_controller.py, whose io adds .request, .done, .failed)
    io.params                     the controller's own params (its entry in the project)

The blocks below are such logic, packaged: list them in the controller and step them all:

    from studio.workers.controls import DivertOnSensor, ElevatorCycle
    LOGIC = [DivertOnSensor("diverter_1", "eye_2", every=2, delay=1.9, hold=0.9),
             ElevatorCycle("lift_1", infeed="belt_2")]

    def step(io):
        for block in LOGIC:
            block.step(io)

(A controller that defines LOGIC and no reset() gets each block's reset() called for it.)
"""

from __future__ import annotations


class DivertOnSensor:
    """A pusher diverter pushes every `every`-th parcel the sensor sees, `delay` s after it starts seeing it, for
    `hold` s.

    With `confirm` (a sensor at the diverter): each parcel the first sensor sees is queued with its decision (push or
    not), and the decision is carried out when the confirm sensor sees that parcel arrive (`delay` after that). A fixed
    delay from the first sensor misses when parcels queue up between the two (a stopped conveyor further on); the
    queue keeps their order instead (one lane: they cannot overtake)."""

    def __init__(self, diverter: str, sensor: str, every: int = 1, delay: float = 0.3, hold: float = 0.8,
                 confirm: str | None = None):
        self.diverter, self.sensor, self.every, self.delay, self.hold = diverter, sensor, max(1, int(every)), delay, hold
        self.confirm = confirm
        self.reset()

    def reset(self, io=None) -> None:
        self.seen = 0
        self.pushes = 0
        self.queue: list[bool] = []

    def _push(self, io) -> None:
        io.later(self.delay, self.diverter, push=True)
        io.later(self.delay + self.hold, self.diverter, push=False)
        self.pushes += 1

    def step(self, io) -> None:
        for _ in range(io.new_edges(self.sensor)):
            self.seen += 1
            divert = self.seen % self.every == 0
            if self.confirm:
                self.queue.append(divert)
            elif divert:
                self._push(io)
        if self.confirm:
            for _ in range(io.new_edges(self.confirm)):
                if self.queue and self.queue.pop(0):
                    self._push(io)
        io.note(self.diverter, logic=f"pushes every {self.every}. parcel on {self.sensor}" +
                (f", when {self.confirm} sees it" if self.confirm else ""),
                pushes=self.pushes, **({"queued": len(self.queue)} if self.confirm else {}))


class SteerOnSensor:
    """A wheel sorter turns its rows to `angle` for every `every`-th parcel the sensor sees, `delay` s after, for
    `hold` s, then back to straight on."""

    def __init__(self, sorter: str, sensor: str, angle: float = 30.0, every: int = 1, delay: float = 0.2,
                 hold: float = 1.0):
        self.sorter, self.sensor, self.angle = sorter, sensor, angle
        self.every, self.delay, self.hold = max(1, int(every)), delay, hold
        self.reset()

    def reset(self, io=None) -> None:
        self.seen = 0

    def step(self, io) -> None:
        for _ in range(io.new_edges(self.sensor)):
            self.seen += 1
            if self.seen % self.every == 0:
                io.later(self.delay, self.sorter, steer=self.angle)
                io.later(self.delay + self.hold, self.sorter, steer=0.0)
        io.note(self.sorter, logic=f"steers every {self.every}. parcel on {self.sensor} to {self.angle:g}°",
                sorted=self.seen // self.every)


class ElevatorCycle:
    """load (level 0, deck running) -> a parcel past `load_at` of the deck: lift to the top level, the deck and the
    `infeed` conveyor stopped -> unload (deck running) -> the deck empty for `settle` s: lower -> load."""

    def __init__(self, elevator: str, infeed: str | None = None, top: int | None = None, load_at: float = 0.55,
                 settle: float = 0.8):
        self.elevator, self.infeed, self.top, self.load_at, self.settle = elevator, infeed, top, load_at, settle
        self.reset()

    def reset(self, io=None) -> None:
        self.phase, self.empty_since = "load", None

    def step(self, io) -> None:
        s = io.state(self.elevator)
        level = s["level"]
        top = self.top if self.top is not None else s["levels"] - 1
        on_deck = io.parcels_on(self.elevator)
        if self.phase == "load":
            io.command(self.elevator, level=0, run=abs(level) < 0.005)
            if self.infeed:
                io.command(self.infeed, run=True)
            if abs(level) < 0.005 and any(p[0] > self.load_at * s["length"] for p in on_deck):
                self.phase = "lift"
        if self.phase == "lift":
            io.command(self.elevator, run=False, level=top)
            if self.infeed:
                io.command(self.infeed, run=False)
            if abs(level - top) < 0.005:
                self.phase, self.empty_since = "unload", None
        if self.phase == "unload":
            io.command(self.elevator, run=True)
            if on_deck:
                self.empty_since = None
            elif self.empty_since is None:
                self.empty_since = io.t
            elif io.t - self.empty_since > self.settle:
                self.phase = "lower"
        if self.phase == "lower":
            io.command(self.elevator, run=False, level=0)
            if abs(level) < 0.005:
                self.phase = "load"
        io.note(self.elevator, logic=f"cycle{' · infeed ' + self.infeed if self.infeed else ''}", phase=self.phase,
                loaded=bool(on_deck))


class MergeGate:
    """A side induction merging onto a main conveyor: a parcel at the `gate` sensor waits (the `hold` conveyors stop)
    until the main conveyor is clear around the merge point: no parcel on it between `merge_at - before` and
    `merge_at + after` metres along it (zipper merging, so parcels do not collide where the lines meet)."""

    def __init__(self, gate: str, hold: list[str], main: str, merge_at: float, before: float = 0.9,
                 after: float = 0.4):
        self.gate, self.hold, self.main = gate, list(hold), main
        self.merge_at, self.before, self.after = merge_at, before, after

    def reset(self, io=None) -> None:
        pass

    def step(self, io) -> None:
        busy = any(self.merge_at - self.before <= p[0] <= self.merge_at + self.after for p in io.parcels_on(self.main))
        wait = io.blocked(self.gate) and busy
        for conveyor in self.hold:
            io.command(conveyor, run=not wait)
        io.note(self.gate, merge=f"onto {self.main} at {self.merge_at:.2f} m: {'waiting' if wait else 'free'}")


class RunWhen:
    """A conveyor runs only while `condition(io)` holds (e.g. a chute not full): an interlock."""

    def __init__(self, conveyor: str, condition, label: str = ""):
        self.conveyor, self.condition, self.label = conveyor, condition, label

    def reset(self, io=None) -> None:
        pass

    def step(self, io) -> None:
        ok = bool(self.condition(io))
        io.command(self.conveyor, run=ok)
        io.note(self.conveyor, interlock=f"{self.label or 'condition'}: {'ok' if ok else 'stopped'}")
