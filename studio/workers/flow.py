"""Material flow in MuJoCo: motors, conveyors that carry parcels, moving equipment, parcel sources, chutes, sensors.

The equipment is the generated shapes of studio/workers/shapes.py; their parts are tagged (a conveying "surface", a
moving `group`, drawn-only). This module runs inside the MuJoCo worker, between its physics steps:

  motors     each conveyor has a belt motor (m/s, ramped at `accel`, as plc_simulator's drive.py); a diverter also a
             stroke motor (the pusher), an elevator a lift motor (levels), a wheel sorter a steer motor per row
             (degrees) and a drive motor per wheel (m/s)
  traction   the conveying surfaces are slippery (geom priority, friction ~0): the traction is the only drive.
             "kinematic" (the default, plc_simulator's): a parcel on conveyors takes their surface velocity, eased in
             over 0.1 s, turns with a curve and stays upright; smooth and stable. "friction" (physics.mujoco.traction):
             it is pulled towards the surface velocity by at most mu * m * g, so it slips on a fast start; roll and
             pitch damped. Either way a parcel on two conveyors takes each one's share, and gravity, falls and the
             collisions between parcels are MuJoCo's; a parcel a machine pushes is left to the push.
  moving     the pusher plate, the elevator carriage (with its deck) and each sorter wheel are mocap bodies placed by
             their motors every step: they push and lift parcels by contact
  sources    a pool of parcels (MuJoCo cannot add bodies while running), each a box of a random size and mass within
             the source's ranges, parked under the floor (no contacts, no gravity) until spawned into the source's
             area, every interval +- jitter, while that area is clear
  pallets    a loaded pallet is a source too: its boxes stacked in layers (held still: no contacts, no gravity) until
             a robot's gripper takes one; an empty pallet is replaced after `refill` seconds
  robots     a robot with `control: external` is moved by a robot program, a separate process (ExternalArm below,
             studio/robot_link.py): the simulator executes its joint commands and its suction gripper and reports
             its state; the IK and the motion planning are the program's. Its tasks come from an external
             controller (a PLC program, studio/external_controller.py), not from here
  chutes     a parcel landing in the bin is counted; mode "delete" returns it to the pool, "keep" leaves it and the
             chute is full at its capacity until emptied; "keep" with `stack: pallet` stacks each one on a pallet in
             the bin (rows, then layers; no robot), full when the stack is
  sensors    rays that see only parcels (geom group 3): an IR photo-eye one beam, a laser banner a curtain of beams;
             blocked state and rising edges

Commands change the motors and the rest while running (studio app: POST /api/command). The line's logic, the PLC
program, is the project's controller: a Python file whose step(io) runs once per scan (physics.mujoco.scan) after the sensors
(ControllerIO below; reusable blocks and the full list in studio/workers/controls.py).
"""

from __future__ import annotations

import bisect
import os
import operator

import numpy as np

import mujoco

from studio.workers.shapes import (CONVEYORS, FLOW_KINDS, GENERATOR_DEFAULTS, Y_AXIS, _quat_mul, arc_sweep, chute_stacks, pallet_grid,
                                   panel_layout, pusher_geometry, rpy_quat, sensor_beams,
                                   chute_catch_height)

_ACTIVE = operator.itemgetter("active")  # a pool slot's flag
POOLED = ("source", "pallet")  # the kinds that have parcels of their own
PARCEL_GROUP = 3
PARK_Z = -50.0
TAU = 0.03            # s, friction traction: how quickly it brings a parcel to the surface velocity (then capped)
HANDOFF = 0.1         # s, kinematic traction: a parcel takes a new surface velocity over about this long (a
                      # conveyor's `catch_up`; the friction model scales its 0.03 s by catch_up / HANDOFF)
SURFACE_FRICTION = [0.001, 0.005, 0.0001]
CARDBOARD = [(0.78, 0.60, 0.40), (0.70, 0.52, 0.33), (0.85, 0.70, 0.50), (0.62, 0.47, 0.32), (0.90, 0.80, 0.62)]


def params(el: dict) -> dict:
    return {**GENERATOR_DEFAULTS[el["kind"]], **(el.get("params") or {})}


def pool_specs(el: dict) -> list[dict]:
    """The parcels a source can have out at once: random sizes (full extents) and masses within its ranges, seeded.
    A pallet's: a full pallet's boxes and `spare` more (out on the line while the next pallet is loaded), one size."""
    p = params(el)
    if el["kind"] == "pallet":
        n = len(pallet_grid(p)) + max(0, int(p["spare"]))
        return [{"size": [float(p["box_length"]), float(p["box_width"]), float(p["box_height"])], "mass": float(p["mass"]),
                 "rgba": [*CARDBOARD[k % len(CARDBOARD)], 1.0]} for k in range(n)]
    rng = np.random.default_rng(int(p["seed"]))
    out = []
    for k in range(max(1, int(p["pool"]))):
        size = [rng.uniform(p["min_length"], max(p["min_length"], p["max_length"])),
                rng.uniform(p["min_width"], max(p["min_width"], p["max_width"])),
                rng.uniform(p["min_height"], max(p["min_height"], p["max_height"]))]
        out.append({"size": size, "mass": float(rng.uniform(p["min_mass"], max(p["min_mass"], p["max_mass"]))),
                    "rgba": [*CARDBOARD[k % len(CARDBOARD)], 1.0]})
    return out


def _frame(el: dict) -> tuple[np.ndarray, np.ndarray, list]:
    pose = el.get("pose") or {}
    q = rpy_quat(pose.get("rpy_deg", [0, 0, 0]))
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R, np.asarray(pose.get("pos", [0, 0, 0]), float), q


class Motor:
    """A set value approached at `rate` per second (speed motors: m/s²; position motors: units per second)."""

    def __init__(self, value: float, rate: float, actual: float | None = None):
        self.init = (float(value), actual)
        self.rate = max(float(rate), 1e-6)
        self.reset()

    def reset(self) -> None:
        self.set = self.init[0]
        self.actual = self.init[0] if self.init[1] is None else float(self.init[1])

    def step(self, dt: float) -> None:
        e = self.set - self.actual  # plain floats: dozens of motors every physics step
        if e:
            lim = self.rate * dt
            self.actual += lim if e > lim else (-lim if e < -lim else e)


class Unit:
    """One flow element: its frame, numbers, motors, moving bodies, and what it keeps (counts, parcels)."""

    def __init__(self, el: dict):
        self.id, self.kind = el["id"], el["kind"]
        self.p = params(el)
        self.R, self.t, self.q = _frame(el)
        self.mu = float(el.get("friction", 0.8))  # grip: the friction traction's limit, mu * m * g
        self.mode = str(self.p.get("traction", "project"))   # kinematic | friction | project (the project's)
        self.catch_up = max(0.005, float(self.p.get("catch_up", HANDOFF)))  # s to the surface's speed
        self.mocap: list[tuple[int, np.ndarray, list, str]] = []  # (mocap id, local pos, local quat, group)
        self.motors: dict[str, Motor] = {}
        self.run = True
        p = self.p
        if self.kind in CONVEYORS:
            self.motors["belt"] = Motor(p["speed"], p["accel"], actual=0.0)
        if self.kind == "diverter":
            self.pusher = pusher_geometry(p)
            self.motors["stroke"] = Motor(float(np.clip(p["stroke"], 0, 1)), p["push_speed"] / self.pusher["travel"])
        if self.kind == "elevator":
            levels = max(2, int(p["levels"]))
            self.motors["lift"] = Motor(float(np.clip(p["platform"], 0, levels - 1)), p["lift_speed"] / p["level_height"])
        if self.kind == "wheel_sorter":
            self.rows, self.cols = max(1, int(p["rows"])), max(1, int(p["columns"]))
            for i in range(self.rows):
                self.motors[f"steer{i}"] = Motor(p["steer_deg"], p["steer_rate"])
                for j in range(self.cols):
                    self.motors[f"wheel{i}_{j}"] = Motor(p["speed"], p["accel"], actual=0.0)
            del self.motors["belt"]
        if self.kind == "control_panel":
            lay = panel_layout(p)
            self.buttons = [b["name"] for b in lay["buttons"]]
            self.leds = [b["name"] for b in lay["leds"]]
        if self.kind in ("curved_belt", "curved_roller"):
            self.a0, self.sweep, self.sign = arc_sweep(p)
            self.rc = max(p["radius"], p["width"] / 2 + 0.05)
        # sources, chutes, sensors
        self.slots: list[dict] = []
        self.error: str | None = None  # what is wrong with it (a pallet's robot that is not there): shown, kept
        self.inside: set[int] = set()
        self.reset()

    # the parcels on this conveyor at the last step: built from the traction's (parcel, conveyor) pairs when asked for
    _touch: set | None = None
    _touch_src: tuple | None = None  # (parcels, conveyors, this one's index): the pairs, parcels ascending

    @property
    def touch(self) -> set[int]:
        if self._touch is None:
            self._touch = set(self.touch_array().tolist())
        return self._touch

    @touch.setter
    def touch(self, value) -> None:
        self._touch, self._touch_src = set(value), None

    def touch_array(self) -> np.ndarray:
        """touch as an ascending array of parcel indices."""
        if self._touch_src is not None:
            pp, uu, i = self._touch_src
            return pp[uu == i]
        return np.array(sorted(self._touch or ()), np.int64)

    def reset(self) -> None:
        for m in self.motors.values():
            m.reset()
        self._placed = None  # the moving parts placed again
        self.run = True
        self.on = True
        self.next = 0.3
        self.spawned = self.count = self.edges = 0
        self.times: list[float] = []              # a chute: when each parcel was counted (since the last reset)
        self.since = 0.0                          # ... and when counting started
        self.trimmed = 0                          # ... and how many were counted before the oldest time kept
        self.blocked = False
        self.full = False
        self.inside = set()
        self.beam_state: list[bool] = [False] * len(getattr(self, "beams", ()))  # all clear (the beams: at the build)
        self.rng = np.random.default_rng(int(self.p.get("seed", 1)) + 7)
        self.touch = set()                        # parcels on this conveyor (last step; a property, built on use)
        self.notes: dict = {}                     # what the controller shows in this element's live block
        self.measure: dict | None = None          # a top-down banner's last parcel
        self.passing: dict | None = None          # ... and the one under it now
        self.stack: list[int] = []                # a pallet, a stacking chute: the parcels on its pallet (bottom first)
        self.glides: list[dict] = []              # a stacking chute: parcels on their way to their place in the stack
        self.cursor = {"x": 0.0, "y": 0.0, "row": 0.0, "z": 0.0, "layer": 0.0}  # ... where the next one goes
        self.stack_full = False
        self.picked = self.pallets = 0            # a pallet: boxes taken off, pallets loaded
        self.refill_at: float | None = None
        self.held: dict[str, float] = {}          # a control panel: buttons down, until (s; inf: until released)
        self.presses = {b: 0 for b in getattr(self, "buttons", ())}   # ... how often each was pressed
        self.lit = {n: False for n in getattr(self, "leds", ())}      # ... its lamps

    # ---- frames ------------------------------------------------------------------------------------------------
    def local(self, x: np.ndarray) -> np.ndarray:
        return self.R.T @ (x - self.t)

    def world_dir(self, v: np.ndarray) -> np.ndarray:
        return self.R @ v

    def stats(self) -> dict:
        return _rates(self.times, self.since, getattr(self, "now", 0.0), self.trimmed)

    # ---- the conveying surface ---------------------------------------------------------------------------------
    def surface_velocity(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """World velocity of the surface at world point x, and its turn rate about z (curved conveyors)."""
        loc = self.local(x)
        if self.kind == "wheel_sorter":
            i = int(np.clip(loc[0] / self.p["length"] * self.rows, 0, self.rows - 1))
            j = int(np.clip((loc[1] + self.p["width"] / 2) / self.p["width"] * self.cols, 0, self.cols - 1))
            a = np.radians(self.motors[f"steer{i}"].actual)
            v = self.motors[f"wheel{i}_{j}"].actual
            return self.world_dir(np.array([v * np.cos(a), v * np.sin(a), 0.0])), 0.0
        speed = self.motors["belt"].actual
        if self.kind in ("curved_belt", "curved_roller"):
            w = self.sign * speed / self.rc
            return self.world_dir(np.array([-w * loc[1], w * loc[0], 0.0])), w
        if self.kind == "polygon_belt":
            a = np.radians(self.p["travel_deg"])
            return self.world_dir(np.array([speed * np.cos(a), speed * np.sin(a), 0.0])), 0.0
        return self.world_dir(np.array([speed, 0.0, 0.0])), 0.0

    def uniform_velocity(self) -> np.ndarray | None:
        """The surface's world velocity when it is the same at every point (a straight belt or roller conveyor), else
        None (curves, wheel sorters: per point, surface_velocities)."""
        if self.kind in ("wheel_sorter", "curved_belt", "curved_roller"):
            return None
        speed = self.motors["belt"].actual
        if self.kind == "polygon_belt":
            a = np.radians(self.p["travel_deg"])
            return self.world_dir(np.array([speed * np.cos(a), speed * np.sin(a), 0.0]))
        return self.world_dir(np.array([speed, 0.0, 0.0]))

    def surface_velocities(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """surface_velocity for many world points at once (n, 3): velocities (n, 3) and turn rates (n,)."""
        n = len(X)
        if self.kind == "wheel_sorter":  # per row and wheel: point by point
            out = [self.surface_velocity(x) for x in X]
            return np.array([o[0] for o in out]).reshape(n, 3), np.array([o[1] for o in out], float)
        speed = self.motors["belt"].actual
        if self.kind in ("curved_belt", "curved_roller"):
            w = self.sign * speed / self.rc
            loc = (X - self.t) @ self.R  # each row: R.T @ (x - t)
            v = np.stack([-w * loc[:, 1], w * loc[:, 0], np.zeros(n)], axis=1)
            return v @ self.R.T, np.full(n, w)
        if self.kind == "polygon_belt":
            a = np.radians(self.p["travel_deg"])
            v = self.world_dir(np.array([speed * np.cos(a), speed * np.sin(a), 0.0]))
        else:
            v = self.world_dir(np.array([speed, 0.0, 0.0]))
        return np.tile(v, (n, 1)), np.zeros(n)

    # ---- moving parts --------------------------------------------------------------------------------------------
    def place_mocap(self, d) -> None:
        """The moving parts (a pusher's plate, a lift's carriage, a sorter's wheels) where their motors are; only when
        a motor moved (a wheel sorter has a mocap body per wheel: thirty every step otherwise)."""
        if not self.mocap:
            return
        key = tuple(m.actual for m in self.motors.values())
        if key == getattr(self, "_placed", None):
            return
        self._placed = key
        p = self.p
        row_q: dict = {}
        for mid, pos, quat, group in self.mocap:
            off = np.zeros(3)
            q = quat
            if group == "plate":
                g = self.pusher
                off[1] = g["plate_y"](self.motors["stroke"].actual) - g["plate_y"](p["stroke"])
            elif group == "carriage":
                off[2] = (self.motors["lift"].actual - float(np.clip(p["platform"], 0, max(2, int(p["levels"])) - 1))) * p["level_height"]
            elif group.startswith("wheel:"):
                i = int(group.split(":")[1])
                q = row_q.get(i)
                if q is None:
                    q = row_q[i] = _quat_mul(rpy_quat([0, 0, self.motors[f"steer{i}"].actual]), Y_AXIS)
            d.mocap_pos[mid] = self.t + self.R @ (pos + off)
            d.mocap_quat[mid] = _quat_mul(self.q, q)

    # ---- state ---------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        out: dict = {"kind": self.kind}
        if "belt" in self.motors:
            m = self.motors["belt"]
            out.update(speed=m.actual, set=m.set, run=self.run)
        if self.kind in CONVEYORS:
            out.update(traction=self.mode, catch_up=self.catch_up, grip=self.mu)
        if self.kind == "diverter":
            out.update(stroke=self.motors["stroke"].actual, stroke_set=self.motors["stroke"].set)
        if self.kind == "elevator":
            out.update(level=self.motors["lift"].actual, level_set=self.motors["lift"].set, on_deck=len(self.touch),
                       levels=max(2, int(self.p["levels"])), length=self.p["length"])
        if self.kind == "wheel_sorter":
            out.update(steer=[self.motors[f"steer{i}"].actual for i in range(self.rows)],
                       steer_set=[self.motors[f"steer{i}"].set for i in range(self.rows)],
                       wheels=[[self.motors[f"wheel{i}_{j}"].actual for j in range(self.cols)] for i in range(self.rows)],
                       run=self.run)
        if self.kind == "source":
            out.update(on=self.on, spawned=self.spawned, active=sum(map(_ACTIVE, self.slots)),
                       pool=len(self.slots), blocked=self.blocked)
        if self.kind == "pallet":
            out.update(on=self.on, on_pallet=len(self.stack), picked=self.picked, pallets=self.pallets,
                       active=sum(map(_ACTIVE, self.slots)), pool=len(self.slots),
                       refill_in=None if self.refill_at is None else max(0.0, round(self.refill_at - getattr(self, "now", 0.0), 1)),
                       error=self.error)
        if self.kind == "chute":
            out.update(count=self.count, inside=len(self.inside), full=self.full, mode=self.p["mode"],
                       capacity=int(self.p["capacity"]), stats=self.stats())
            if chute_stacks(self.p):
                out.update(stacked=len(self.stack), stack_full=self.stack_full)
        if self.kind in ("ir_sensor", "laser_banner"):
            out.update(blocked=any(self.beam_state), beams=list(self.beam_state), edges=self.edges)
        if self.kind == "laser_banner" and self.p["mount"] == "top":
            out.update(measured=self.measure)
        if self.kind == "control_panel":
            out.update(buttons={b: b in self.held for b in self.buttons}, leds=dict(self.lit), presses=dict(self.presses))
        if self.notes:
            out["notes"] = dict(self.notes)
        return out


def _rates(times: list[float], since: float, now: float, trimmed: int = 0) -> dict:
    """Throughput: the counts since `since` (per minute and per hour, averaged over the time counted) and in the last
    minute. trimmed: the counts older than the first of `times` (dropped to keep the list short)."""
    span = max(now - since, 1e-9)
    n = len(times) + trimmed
    return {"total": n, "per_min": round(60.0 * n / span, 2), "per_hour": round(3600.0 * n / span, 1),
            "last_min": len(times) - bisect.bisect_right(times, now - 60.0), "seconds": round(span, 1)}  # times ascending


class ControllerIO:
    """What a project's controller sees and does (studio/workers/controls.py has the list and examples)."""

    def __init__(self, flow: "Flow"):
        self._f = flow
        self.memory: dict = {}
        self.params: dict = {}  # the running controller's params (the project's entry for it)
        self.lines: list[str] = []
        self.nlines = 0  # lines logged ever (the list keeps the last 50)
        self._sink: dict | None = None  # the controller running now: its own log
        self._queue: list[tuple[float, str, dict]] = []
        self._rows: dict = {}  # _pallet_rows' indices per pallet
        self._edges_seen: dict[str, int] = {}

    def _unit(self, eid: str) -> Unit:
        u = self._f.units.get(eid)
        if u is None:
            raise KeyError(f"no conveyor, source, chute or sensor '{eid}'")
        return u

    @property
    def t(self) -> float:
        return float(self._f.d.time)

    def state(self, eid: str) -> dict:
        return self._unit(eid).state()

    def ids(self, *kinds: str) -> list[str]:
        """The line's equipment ids (conveyors, sources, chutes, sensors), or only those of these kinds."""
        return [u.id for u in self._f.order if not kinds or u.kind in kinds]

    def blocked(self, sensor: str) -> bool:
        return any(self._unit(sensor).beam_state)

    def new_edges(self, sensor: str) -> int:
        u = self._unit(sensor)
        n = u.edges - self._edges_seen.get(sensor, 0)  # since the last scan (the first: since the reset)
        self._edges_seen[sensor] = u.edges
        return max(0, n)

    def measured(self, sensor: str) -> dict | None:
        return self._unit(sensor).measure

    def parcels_on(self, eid: str) -> list[list[float]]:
        return self._parcels_on_array(eid).tolist()

    def _parcels_on_json(self, eids: list[str], digits: int = 4) -> list[str] | None:
        """parcels_on for each of these conveyors as JSON, rounded, in one C call (the IO bridge, every scan); None
        when the traction did not run in C at the last step."""
        f = self._f
        ck = f._ck
        pairs = ck.get("pairs") if ck is not None else None
        if pairs is None:
            return None
        pp, uu, npairs = pairs
        idx = ck.setdefault("conv_idx", {})
        key = tuple(eids)
        if key not in idx:
            pos = {u.id: i for i, u in enumerate(f.order)}
            idx[key] = np.array([pos[e] for e in eids], np.int32)
        conv = idx[key]
        cap = 48 * 3 * max(1, npairs) + 4 * len(eids) + 16
        buf, offs = ck.get("json_buf"), ck.get("json_offs")
        if buf is None or len(buf) < cap:
            import ctypes

            buf = ck["json_buf"] = ctypes.create_string_buffer(2 * cap)
        if offs is None or len(offs) < len(eids) + 1:
            offs = ck["json_offs"] = np.zeros(len(eids) + 1, np.int32)
        fixed = ck.get("pon_args")
        if fixed is None:  # pointers fixed for the build
            fixed = ck["pon_args"] = (ck["uR"].ctypes.data, ck["ut"].ctypes.data, f.d.xipos.ctypes.data,
                                      ck["p_body"].ctypes.data)
        n = ck["lib"].parcels_on_json(pp.ctypes.data, uu.ctypes.data, npairs, conv.ctypes.data, len(eids), *fixed,
                                      digits, buf, len(buf), offs.ctypes.data)
        if n < 0:
            return None
        import ctypes

        raw = ctypes.string_at(buf, n).decode()  # (buf.raw copies the whole buffer)
        o = offs[:len(eids) + 1].tolist()
        return [raw[o[k]:o[k + 1]] for k in range(len(eids))]

    def _parcels_on_rows(self, eids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """parcels_on for each of these conveyors as numbers (the IO bridge's binary format, every scan): (counts (k,)
        int32, rows (sum of counts, 3)), conveyor after conveyor; in one C call when the traction ran in C."""
        f = self._f
        ck = f._ck
        pairs = ck.get("pairs") if ck is not None else None
        if pairs is not None:
            pp, uu, npairs = pairs
            idx = ck.setdefault("conv_idx", {})
            key = tuple(eids)
            if key not in idx:
                pos = {u.id: i for i, u in enumerate(f.order)}
                idx[key] = np.array([pos[e] for e in eids], np.int32)
            conv = idx[key]
            out = np.empty((max(1, npairs), 3))
            counts = np.zeros(len(eids), np.int32)
            fixed = ck.get("pon_args")
            if fixed is None:
                fixed = ck["pon_args"] = (ck["uR"].ctypes.data, ck["ut"].ctypes.data, f.d.xipos.ctypes.data,
                                          ck["p_body"].ctypes.data)
            n = ck["lib"].parcels_on_rows(pp.ctypes.data, uu.ctypes.data, npairs, conv.ctypes.data, len(eids), *fixed,
                                          out.ctypes.data, len(out), counts.ctypes.data)
            if n >= 0:
                return counts, out[:n]
        arrs = [self._parcels_on_array(e) for e in eids]
        return (np.array([len(a) for a in arrs], np.int32),
                np.concatenate(arrs) if arrs else np.zeros((0, 3)))

    def _parcels_on_array(self, eid: str) -> np.ndarray:
        """parcels_on as an array (n, 3): the IO bridge formats it without a Python float per value."""
        u = self._unit(eid)
        ks = u.touch_array()
        if not len(ks):
            return np.zeros((0, 3))
        return (self._f.d.xipos[self._f.p_body[ks]] - u.t) @ u.R  # each row: u.local

    def robots(self) -> list[str]:
        """The ids of the robots moved by robot programs (control: external)."""
        return list(self._f.arms)

    def robot(self, rid: str) -> "RobotIO":
        """A robot moved by a robot program (`control: external`): its joints, tool and gripper (the simulator's),
        and its program (connected, status, request a pick or a place)."""
        arm = self._f.arms.get(rid)
        if arm is None:
            raise KeyError(f"no robot '{rid}' with control: external")
        return arm.io

    def pallet(self, eid: str) -> list[dict]:
        """The boxes on a pallet (or a stacking chute's), the one to take first first (the top layer, last stacked):
        [{"id", "pos": centre, "top": top centre, "yaw_deg", "size": [l, w, h]}], world, metres. (What a camera on
        the cell would report; it is the simulation's ground truth here.)"""
        ids, pos, top, yaw, size = self._pallet_rows(eid)
        return [{"id": k, "pos": p, "top": t, "yaw_deg": y, "size": s}
                for k, p, t, y, s in zip(ids, pos.tolist(), top.tolist(), yaw.tolist(), size.tolist())]

    def _pallet_index(self, eid: str) -> tuple[list[int], np.ndarray]:
        """The boxes on a pallet, top first, and their qpos indices (n, 7): kept while the stack is the same."""
        stack = self._unit(eid).stack
        key = tuple(stack)
        rows = self._rows.get(eid)
        if rows is None or rows[0] != key:
            ids = [int(k) for k in reversed(stack)]
            q = np.array([self._f.parcels[k]["q"] for k in ids], int).reshape(-1)
            rows = (key, ids, q[:, None] + np.arange(7))
            self._rows[eid] = rows
        return rows[1], rows[2]

    def _pallet_key(self, eid: str) -> bytes:
        """Changes when the pallet's boxes do (which, where): the IO bridge sends the same list again without
        building it."""
        ids, qi = self._pallet_index(eid)
        return np.asarray(ids, np.int64).tobytes() + self._f.d.qpos[qi].tobytes()

    def _pallet_rows(self, eid: str) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """pallet() as arrays, a row a box (the IO bridge sends them every scan): ids, centres, top centres, yaws
        (degrees), sizes."""
        f = self._f
        ids, qi = self._pallet_index(eid)
        if not ids:
            z = np.zeros((0, 3))
            return ids, z, z, np.zeros(0), z
        half = np.array([f.parcels[k]["half"] for k in ids], float)  # a slot's size changes when it is spawned again
        Q = f.d.qpos[qi]  # (n, 7): position, quaternion
        pos = Q[:, :3]
        w, x, y, z = Q[:, 3], Q[:, 4], Q[:, 5], Q[:, 6]
        n = w * w + x * x + y * y + z * z  # mju_quat2Mat normalizes: so do these
        zaxis = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), w * w - x * x - y * y + z * z], axis=1) / n[:, None]
        yaw = np.degrees(np.arctan2(2 * (x * y + w * z), w * w + x * x - y * y - z * z))
        return ids, pos, pos + zaxis * half[:, 2:3], yaw, 2 * half

    def element(self, eid: str) -> dict:
        """An element of the project: its kind, position, yaw (degrees) and parameters (defaults filled in)."""
        el = self._f.elements.get(eid)
        if el is None:
            raise KeyError(f"no element '{eid}'")
        pose = el.get("pose") or {}
        return {"type": el.get("type"), "kind": el.get("kind"), "pos": list(pose.get("pos", [0, 0, 0])),
                "yaw_deg": float((pose.get("rpy_deg") or [0, 0, 0])[2]),
                "params": params(el) if el.get("type") == "generator" else {}}

    def to_world(self, eid: str, local) -> list[float]:
        """A point in an element's frame (a conveyor's: x along it from its start, y across, z up from the floor)
        in the world."""
        el = self._f.elements.get(eid)
        if el is None:
            raise KeyError(f"no element '{eid}'")
        R, t, _ = _frame(el)
        return (t + R @ np.asarray(local, float)).tolist()

    def command(self, eid: str, **cmd) -> None:
        self._f.command({"element": eid, **cmd})

    def later(self, seconds: float, eid: str, **cmd) -> None:
        self._queue.append((self.t + float(seconds), eid, cmd))

    def note(self, eid: str, **values) -> None:
        self._unit(eid).notes.update(values)

    LEVELS = ("debug", "info", "warn", "error")

    def log(self, *text, level: str = "info") -> None:
        """A line in the log: the shared one, and the calling controller's own (with its time and level)."""
        level = level if level in self.LEVELS else "info"
        msg = " ".join(str(x) for x in text)
        self.lines.append(f"{self.t:8.2f}  " + ("" if level == "info" else level.upper() + " ") + msg)
        self.nlines += 1
        del self.lines[:-50]
        if self._sink is not None:
            self._sink["log"].append({"t": round(self.t, 3), "level": level, "text": msg})
            del self._sink["log"][:-200]

    def debug(self, *text) -> None:
        self.log(*text, level="debug")

    def info(self, *text) -> None:
        self.log(*text, level="info")

    def warn(self, *text) -> None:
        self.log(*text, level="warn")

    def error(self, *text) -> None:
        self.log(*text, level="error")

    def _due(self) -> None:
        now = self.t
        due = [q for q in self._queue if q[0] <= now]
        self._queue = [q for q in self._queue if q[0] > now]
        for _, eid, cmd in sorted(due, key=lambda q: q[0]):
            self.command(eid, **cmd)

    def reset(self) -> None:
        self.memory.clear()
        self._queue.clear()
        self._edges_seen.clear()
        self.lines.clear()


def load_controller(path: str):
    """The controller module (reloaded every build), or raise with the reason."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(f"studio_controller_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "step", None)):
        raise ValueError(f"{path}: no step(io) function")
    return mod


class Flow:
    """Everything above for one scene. Built after the model compiles, from the generator elements and their bodies."""

    def __init__(self, m, d, elements: list[dict], parts: dict[str, list[tuple[int, dict]]],
                 parcels: dict[str, list[dict]], traction: str = "kinematic", controllers: list[str] | None = None,
                 controller_params: dict[str, dict] | None = None):
        """parts: element id -> [(body id, shape)]; parcels: source id -> [{"body", "size", "mass"}];
        controllers: Python files with step(io) (studio/workers/controls.py), run in order every scan, each with its
        own io.memory (the log and the commands are shared)."""
        self.m, self.d = m, d
        self.traction = traction
        self._groups_key, self._groups = b"", None  # _contact_groups' last
        self.elements = {e["id"]: e for e in elements}
        self.io = ControllerIO(self)
        self.ctrls: list[dict] = []
        for f in controllers or []:
            c = {"file": f, "mod": None, "error": None, "memory": {}, "log": [], "steps": 0,
                 "params": dict((controller_params or {}).get(f, {}))}
            try:
                c["mod"] = load_controller(f)
            except Exception as e:  # a broken controller must not stop the scene: say why
                import traceback

                c["error"] = "".join(traceback.format_exception_only(type(e), e)).strip()
                c["log"].append({"t": 0.0, "level": "error", "text": f"not loaded: {c['error']}"})
            self.ctrls.append(c)
        self.machine = np.zeros(m.ngeom, bool)  # geoms of moving machines that push (a diverter's plate)
        self.units: dict[str, Unit] = {}
        ngeom = m.ngeom
        self.surface_unit = np.full(ngeom, -1, np.int32)  # geom -> index into self.order
        self.order: list[Unit] = []
        for el in elements:
            if el.get("type") != "generator" or el.get("kind") not in FLOW_KINDS:
                continue
            u = Unit(el)
            self.units[u.id] = u
            self.order.append(u)
            for body, shape in parts.get(u.id, []):
                if shape.get("group") and int(m.body_mocapid[body]) >= 0:
                    u.mocap.append((int(m.body_mocapid[body]), np.asarray(shape["local"]["pos"], float),
                                    shape["local"]["quat"], shape["group"]))
                if shape.get("group") and shape.get("role") != "surface":
                    self.machine[int(m.body_geomadr[body]):int(m.body_geomadr[body] + m.body_geomnum[body])] = True
                if shape.get("role") == "surface":
                    for g in range(int(m.body_geomadr[body]), int(m.body_geomadr[body] + m.body_geomnum[body])):
                        self.surface_unit[g] = len(self.order) - 1
            if u.kind in ("ir_sensor", "laser_banner"):
                u.beams = [(u.t + u.R @ np.asarray(a), u.R @ (np.asarray(b) - np.asarray(a))) for a, b in sensor_beams(u.kind, u.p)]
                u.beam_state = [False] * len(u.beams)
        # parcels: every pool slot, and geom -> parcel index
        self.parcels: list[dict] = []
        self.parcel_of = np.full(ngeom, -1, np.int32)
        for sid, slots in parcels.items():
            u = self.units.get(sid)
            for k, s in enumerate(slots):
                b = s["body"]
                jnt = int(m.body_jntadr[b])
                slot = {"body": b, "q": int(m.jnt_qposadr[jnt]), "v": int(m.jnt_dofadr[jnt]),
                        "geom": int(m.body_geomadr[b]), "half": np.asarray(s["size"], float) / 2, "mass": s["mass"],
                        "park": np.array([0.4 * len(self.parcels), 0.0, PARK_Z]), "active": False, "held": False, "source": sid,
                        "izz": s["mass"] * (s["size"][0] ** 2 + s["size"][1] ** 2) / 12}
                self.parcel_of[slot["geom"]] = len(self.parcels)
                self.parcels.append(slot)
                if u is not None:
                    u.slots.append(slot)
        for k, s_ in enumerate(self.parcels):
            s_["i"] = k
        self.p_body = np.array([s_["body"] for s_ in self.parcels], np.int64)  # per parcel: its body, its velocity's
        self.p_v = np.array([s_["v"] for s_ in self.parcels], np.int64)        # first index in qvel, active or not
        self.p_active = np.zeros(len(self.parcels), bool)
        self._free_at = None
        self.p_qz = np.array([s_["q"] + 2 for s_ in self.parcels], np.int64)  # per parcel: its height in qpos
        self.geomgroup = np.zeros(6, np.uint8)
        self.geomgroup[PARCEL_GROUP] = 1
        self.arms: dict[str, ExternalArm] = {}  # robots moved by a robot program
        self.warnings: list[str] = []
        for el in elements:
            if el.get("type") == "robot" and el.get("control") == "external":
                try:
                    self.arms[el["id"]] = ExternalArm(self, el)
                except (ValueError, ImportError) as e:  # no fastmq, no such tool: said, the scene still runs
                    self.warnings.append(f"{el['id']}: {e}")
        self._ck = self._kernel_setup()
        self.reset()

    def _kernel_setup(self) -> dict | None:
        """The traction in C (flowkern.c, studio/workers/ckernel.py): its tables and buffers, made once per build; the
        pointers to MuJoCo's arrays are fixed for the model's life. None: the numpy code instead."""
        import ctypes

        from studio.workers import ckernel

        lib = ckernel.load()
        if lib is None or not self.parcels or not self.order or os.environ.get("STUDIO_NO_CKERNEL"):
            return None
        nu, n = len(self.order), len(self.parcels)
        kind = np.full(nu, 2, np.int32)  # 0 straight, 1 curved, 2 per point (Python's)
        udir, coef = np.zeros((nu, 2)), np.zeros(nu)
        uR = np.ascontiguousarray([u.R.ravel() for u in self.order], np.float64)
        ut = np.ascontiguousarray([u.t for u in self.order], np.float64)
        for i, u in enumerate(self.order):
            if "belt" not in u.motors or u.kind == "wheel_sorter":
                continue
            if u.kind in ("curved_belt", "curved_roller"):
                kind[i], coef[i] = 1, u.sign / u.rc
            else:
                a = np.radians(u.p["travel_deg"]) if u.kind == "polygon_belt" else 0.0
                kind[i], udir[i] = 0, (u.R @ np.array([np.cos(a), np.sin(a), 0.0]))[:2]
        cap = n * ckernel.SLOTS
        ck = {"lib": lib, "kind": kind, "udir": np.ascontiguousarray(udir), "coef": coef, "uR": uR, "ut": ut,
              "speed": np.zeros(nu), "ukin": np.zeros(nu, np.uint8), "catch": np.zeros(nu),
              "belts": [(i, u.motors["belt"]) for i, u in enumerate(self.order) if "belt" in u.motors],
              "p_v": self.p_v.astype(np.int32), "p_body": self.p_body.astype(np.int32),
              "machine": self.machine.astype(np.uint8), "work": np.zeros((n, 1 + 2 * ckernel.SLOTS), np.int32),
              "touched": np.zeros(n, np.int32), "pushed": np.zeros(n, np.uint8), "cap": cap,
              "pp": np.zeros(cap, np.int32), "uu": np.zeros(cap, np.int32), "cnt": np.zeros(cap, np.int32),
              "fri": np.zeros(n, np.int32), "counts": np.zeros(3, np.int32)}
        a = lambda k: ck[k].ctypes.data  # noqa: E731
        c = ck["counts"].ctypes.data
        # the arguments after the contacts and the step's numbers, fixed for this build (flowkern.c's traction)
        ck["head"] = (a("p_v"), a("p_body"), self.d.qvel.ctypes.data, self.d.xmat.ctypes.data, self.d.xipos.ctypes.data)
        ck["mid"] = (self.parcel_of.ctypes.data, self.surface_unit.ctypes.data, a("machine"), a("kind"), a("ukin"),
                     a("speed"), a("udir"), a("coef"), a("catch"), a("uR"), a("ut"))
        ck["tail"] = (a("work"), a("touched"), a("pushed"), cap, a("pp"), a("uu"), a("cnt"), c, a("fri"), c + 4, c + 8)
        assert self.parcel_of.dtype == np.int32 and self.surface_unit.dtype == np.int32
        ck["c_double"] = ctypes.c_double
        return ck

    def close(self) -> None:
        """The scene is being replaced: let go of the robots' topics (their programs re-attach to the next), and the
        controllers' (their close(io), if they have one: the IO bridge's topics)."""
        for arm in self.arms.values():
            arm.close()
        for c in self.ctrls:
            if c["mod"] is not None and hasattr(c["mod"], "close"):
                self._call(c, "close")

    # ---- life cycle ----------------------------------------------------------------------------------------------
    def reset(self) -> None:
        for u in self.order:
            u.reset()
            u.place_mocap(self.d)
        for s in self.parcels:
            self._park(s)
        for u in self.order:
            if u.kind == "pallet":
                self._load_pallet(u)
        for arm in self.arms.values():
            arm.reset()
        self.io.reset()
        for c in self.ctrls:
            c["memory"].clear()
            c["steps"] = 0
            c["log"] = [x for x in c.get("log", []) if x["level"] == "error" and not c["mod"]]  # a load error stays
            self._call(c, "reset")

    def _call(self, c: dict, name: str) -> None:
        """Run a controller's reset or step; an error stops it (until the next build) and is shown."""
        mod = c["mod"]
        if mod is None:
            return
        self.io.memory = c["memory"]
        self.io.params = c.get("params", {})
        self.io._sink = c
        c.setdefault("log", [])
        c["steps"] = c.get("steps", 0) + (name == "step")
        try:
            fn = getattr(mod, name, None)
            if fn is not None:
                fn(self.io)
            elif name == "reset":
                for block in getattr(mod, "LOGIC", []):
                    if hasattr(block, "reset"):
                        block.reset(self.io)
        except Exception:
            import traceback

            c["error"] = traceback.format_exc(limit=4)
            c["mod"] = None
            self.io.log(f"stopped by an error in {name}(): " + c["error"].strip().splitlines()[-1], level="error")
        finally:
            self.io._sink = None

    def _park(self, s: dict) -> None:
        m, d = self.m, self.d
        d.qpos[s["q"]:s["q"] + 3] = s["park"]
        d.qpos[s["q"] + 3:s["q"] + 7] = [1, 0, 0, 0]
        d.qvel[s["v"]:s["v"] + 6] = 0
        self._collide(s, 0)
        m.body_gravcomp[s["body"]] = 1.0
        d.xfrc_applied[s["body"]] = 0
        s["active"] = False
        s["held"] = False
        if hasattr(self, "p_active"):
            self.p_active[s["i"]] = False
            self._free_at = None  # the sensors' gathered positions: out of date

    def _collide(self, s: dict, on: int) -> None:
        """Contacts on or off; the broad phase also keeps a per-body mask, made from the geoms when compiled."""
        m = self.m
        m.geom_contype[s["geom"]] = m.geom_conaffinity[s["geom"]] = on
        if hasattr(m, "body_contype"):
            m.body_contype[s["body"]] = m.body_conaffinity[s["body"]] = on

    def _activate(self, s: dict, pos, quat) -> None:
        m, d = self.m, self.d
        d.qpos[s["q"]:s["q"] + 3] = pos
        d.qpos[s["q"] + 3:s["q"] + 7] = quat
        d.qvel[s["v"]:s["v"] + 6] = 0
        self._collide(s, 1)
        m.body_gravcomp[s["body"]] = 0.0
        s["active"] = True
        s["held"] = False
        self.p_active[s["i"]] = True
        self._free_at = None  # the sensors' gathered positions: out of date

    def _hold(self, s: dict, pos, quat) -> None:
        """Out of the pool but held still where it is put: on a pallet's stack, at a robot's tool, gliding onto a
        stack. No contacts and no gravity: nothing moves it but the code that holds it."""
        m, d = self.m, self.d
        d.qpos[s["q"]:s["q"] + 3] = pos
        d.qpos[s["q"] + 3:s["q"] + 7] = quat
        d.qvel[s["v"]:s["v"] + 6] = 0
        self._collide(s, 0)
        m.body_gravcomp[s["body"]] = 1.0
        d.xfrc_applied[s["body"]] = 0
        s["active"] = s["held"] = True
        self.p_active[s["i"]] = False
        self._free_at = None  # the sensors' gathered positions: out of date

    # ---- pallets: loaded, unloaded by a robot; stacked in a chute -------------------------------------------------------
    def _load_pallet(self, u: Unit) -> None:
        """A full pallet: the free parcels of its pool stacked on it, bottom layer first (fewer if the rest are out)."""
        free = [s for s in u.slots if not s["active"]]
        grid = pallet_grid(u.p)
        u.stack = []
        for (x, y, z, turn), s in zip(grid, free):
            self._hold(s, u.t + u.R @ np.array([x, y, z]), _quat_mul(u.q, rpy_quat([0, 0, turn])))
            u.stack.append(s["i"])
        if u.stack:
            u.pallets += 1
        u.refill_at = None

    def _pallet(self, u: Unit, t: float) -> None:
        u.now = t
        if u.stack:
            return
        if u.refill_at is None and float(u.p["refill"]) > 0:
            u.refill_at = t + float(u.p["refill"])
        if u.refill_at is not None and t >= u.refill_at and u.on:
            self._load_pallet(u)

    def _pack(self, u: Unit, size) -> list[float] | None:
        """Where the next parcel goes on a chute's pallet (in the chute's frame): rows along x, then the next row along
        y, then the next layer on the tallest of the last; None when it does not fit under stack_height."""
        p, c, gap = u.p, u.cursor, 0.01
        PL, PW = p["length"] - 0.08, p["width"] - 0.08
        ln, w, h = size
        for _ in range(4):
            if c["x"] + ln <= PL + 1e-9 and c["y"] + w <= PW + 1e-9:
                if c["z"] + h > p["stack_height"] + 1e-9:
                    return None
                pos = [0.04 + c["x"] + ln / 2, -PW / 2 + c["y"] + w / 2, p["height"] + 0.03 + p["pallet_height"] + c["z"] + h / 2 + 0.002]
                c["x"] += ln + gap
                c["row"], c["layer"] = max(c["row"], w), max(c["layer"], h)
                return pos
            if c["x"] > 0:  # the next row
                c["y"] += c["row"] + gap
                c["x"] = c["row"] = 0.0
            elif c["y"] > 0:  # the next layer
                c["z"] += c["layer"]
                c["x"] = c["y"] = c["row"] = c["layer"] = 0.0
            else:
                return None  # larger than the pallet
        return None

    def _stack_on(self, u: Unit, s: dict, t: float) -> bool:
        """A parcel arrived in a stacking chute: it glides to its place on the pallet (0.6 s), long side along x."""
        size = 2 * s["half"]
        turn = size[0] < size[1]
        local = self._pack(u, [max(size[0], size[1]), min(size[0], size[1]), size[2]])
        if local is None:
            return False
        q = _quat_mul(u.q, rpy_quat([0, 0, 90.0 if turn else 0.0]))
        a = self.d.qpos[s["q"]:s["q"] + 3].copy()
        self._hold(s, a, q)
        u.stack.append(s["i"])
        u.glides.append({"i": s["i"], "a": a, "b": u.t + u.R @ np.asarray(local), "t0": t, "T": 0.6})
        return True

    def _glide(self, u: Unit, t: float) -> None:
        d = self.d
        for g in list(u.glides):
            s = self.parcels[g["i"]]
            if not s["held"]:  # emptied meanwhile
                u.glides.remove(g)
                continue
            a = min(1.0, (t - g["t0"]) / g["T"])
            sm = a * a * (3 - 2 * a)
            d.qpos[s["q"]:s["q"] + 3] = g["a"] + (g["b"] - g["a"]) * sm + np.array([0, 0, 0.25 * np.sin(np.pi * a)])
            if a >= 1.0:
                u.glides.remove(g)

    # ---- every physics step ------------------------------------------------------------------------------------------
    def before_step(self, dt: float) -> None:
        for u in self.order:
            for mtr in u.motors.values():
                mtr.step(dt)
            u.place_mocap(self.d)
            if u.kind == "laser_banner" and u.p["mount"] == "top":  # a measuring curtain scans at the physics rate,
                if u.passing is not None or any(u.beam_state) or self._near(u):  # while a parcel is near it
                    self._sense(u)
        for arm in self.arms.values():
            arm.before_step()
        self._traction(dt)

    def _traction(self, dt: float) -> None:
        """Each parcel on conveyors: carried as the conveyor it touches most says (its traction, else the project's).
        Arrays over the contacts and the parcels: a long line has hundreds of parcels and a thousand contacts at every
        physics step (tools/bench_flow.py)."""
        d = self.d
        if len(self.p_body):
            d.xfrc_applied[self.p_body[self.p_active]] = 0
        if self._ck is not None and self._traction_c(dt):
            return
        g_ = self._contact_groups()
        for i, unit in enumerate(self.order):  # read only (parcels_on, an elevator's deck): the cached sets
            unit.touch = g_["touch"].get(i, set()) if g_ else set()
        if g_ is None:
            return
        pp, uu, cnt, pushed, main_p, main_u = (g_[k] for k in ("pp", "uu", "cnt", "pushed", "main_p", "main_u"))
        is_kin = np.array([(self.traction if u_.mode == "project" else u_.mode) == "kinematic" for u_ in self.order])
        kin_rows = is_kin[main_u]
        kin = main_p[kin_rows].astype(np.int64)
        fri = main_p[~kin_rows].tolist()
        if len(kin):
            self._kinematic_many(kin, pp, uu, cnt, pushed, dt)
        if fri:
            self._friction(fri, pp, uu, cnt)

    def _traction_c(self, dt: float) -> bool:
        """_traction in C (flowkern.c): False when it cannot (a kinematic parcel on a wheel sorter, more pairs than
        its buffer), nothing changed then and the numpy code runs."""
        ck, d = self._ck, self.d
        n = d.ncon
        if not n:
            for unit in self.order:
                unit.touch = ()
            ck["pairs"] = (ck["pp"][:0], ck["uu"][:0], 0)
            return True
        geom = d.contact.geom
        sp = ck["speed"]
        for i, mtr in ck["belts"]:
            sp[i] = mtr.actual
        ck["ukin"][:] = [(self.traction if u.mode == "project" else u.mode) == "kinematic" for u in self.order]
        ck["catch"][:] = [u.catch_up for u in self.order]
        ret = ck["lib"].traction(n, geom.ctypes.data, geom.strides[0] // 4, *ck["mid"], *ck["head"], dt, *ck["tail"])
        npairs, nfri, npushed = ck["counts"].tolist()
        if npushed:
            ck["pushed"][:] = 0
        if ret != 0:
            ck["pairs"] = None
            return False
        pp32, uu, cnt = ck["pp"][:npairs].copy(), ck["uu"][:npairs].copy(), ck["cnt"][:npairs].copy()
        pp = pp32.astype(np.int64)
        ck["pairs"] = (pp32, uu, npairs)  # for parcels_on_json (the IO bridge, at the scan)
        for i, unit in enumerate(self.order):  # built when read (parcels_on, an elevator's deck)
            unit._touch, unit._touch_src = None, (pp, uu, i)
        if nfri:
            self._friction(ck["fri"][:nfri].tolist(), pp, uu, cnt)
        return True

    def _friction(self, fri: list[int], pp: np.ndarray, uu: np.ndarray, cnt: np.ndarray) -> None:
        """The friction traction for the parcels whose main conveyor has it: pulled towards the surface's velocity by a
        force of at most grip mu m g (its share), turned likewise, rocking damped."""
        m, d = self.m, self.d
        g = float(np.linalg.norm(m.opt.gravity))
        friction: dict[int, dict[int, int]] = {}
        sel = np.isin(pp, fri)
        for pi, ui, k in zip(pp[sel].tolist(), uu[sel].tolist(), cnt[sel].tolist()):
            friction.setdefault(pi, {})[ui] = k
        for pi, per_unit in friction.items():
            s = self.parcels[pi]
            b = s["body"]
            x = d.xipos[b]
            v = d.qvel[s["v"]:s["v"] + 3]
            wz = float((d.xmat[b].reshape(3, 3) @ d.qvel[s["v"] + 3:s["v"] + 6])[2])
            total = sum(per_unit.values())
            force = np.zeros(3)
            torque = 0.0
            for ui, k in per_unit.items():
                unit = self.order[ui]
                share = k / total
                vs, ws = unit.surface_velocity(x)
                tau = unit.catch_up * TAU / HANDOFF  # its catch-up time, scaled as the friction model's own 0.03 s
                f = s["mass"] * (vs[:2] - v[:2]) / tau
                cap = unit.mu * s["mass"] * g * share
                norm = float(np.hypot(*f))
                if norm > cap:
                    f *= cap / norm
                force[:2] += f
                t = s["izz"] * (ws - wz) / tau
                tcap = cap * 0.25 * float(np.hypot(s["half"][0], s["half"][1]))
                torque += float(np.clip(t, -tcap, tcap))
            d.xfrc_applied[b, :3] = force
            d.xfrc_applied[b, 5] = torque
            # the surfaces are frictionless (the traction drives): nothing would stop a box rocking on its edges, which
            # real contact friction does. Damp the parcel's roll and pitch while it rests on a conveyor.
            w_world = d.xmat[b].reshape(3, 3) @ d.qvel[s["v"] + 3:s["v"] + 6]
            ixy = s["mass"] * (s["half"][2] ** 2 + max(s["half"][0], s["half"][1]) ** 2) / 3
            d.xfrc_applied[b, 3:5] = -ixy * w_world[:2] / TAU

    def _contact_groups(self) -> dict | None:
        """The contacts grouped for the traction: the (parcel, conveyor) pairs touching and their contact counts, the
        parcels a machine pushes, the conveyor each parcel touches most, each conveyor's parcels. None without one.
        Kept while the contacting geom pairs are the last step's (most steps: boxes resting on the same rollers)."""
        d = self.d
        n = d.ncon
        if not n or not self.order:
            return None
        pairs = d.contact.geom  # (ncon, 2)
        key = pairs.tobytes()
        if key == self._groups_key:
            return self._groups
        g1, g2 = pairs[:, 0], pairs[:, 1]
        p = np.concatenate([self.parcel_of[g1], self.parcel_of[g2]])
        u = np.concatenate([self.surface_unit[g2], self.surface_unit[g1]])
        mach = np.concatenate([self.machine[g2], self.machine[g1]])
        ok = (p >= 0) & (u >= 0)
        groups = None
        if ok.any():
            nu = len(self.order)
            code, cnt = np.unique(p[ok].astype(np.int64) * nu + u[ok], return_counts=True)  # (parcel, unit), contacts
            pp, uu = code // nu, code % nu
            order = np.lexsort((-cnt, pp))  # the conveyor each parcel touches most: its traction decides
            first = np.ones(len(order), bool)
            first[1:] = pp[order][1:] != pp[order][:-1]
            groups = {"pp": pp, "uu": uu, "cnt": cnt, "pushed": np.unique(p[(p >= 0) & mach]),
                      "main_p": pp[order][first], "main_u": uu[order][first],  # main_p ascending (lexsort's key)
                      "touch": {int(ui): set(pp[uu == ui].tolist()) for ui in np.unique(uu)},
                      "kin": {}}  # _kinematic_many's arrays, per set of kinematic parcels
        self._groups_key, self._groups = key, groups
        return groups

    def _kinematic_many(self, kin: np.ndarray, pp: np.ndarray, uu: np.ndarray, cnt: np.ndarray, pushed: np.ndarray,
                        dt: float) -> None:
        """_kinematic for many parcels at once: each takes its conveyors' surface velocity (weighted by their shares of
        its contacts) over their catch-up time, turns with a curve, and stays upright."""
        d = self.d
        cache = self._groups["kin"] if self._groups is not None else {}
        ck = kin.tobytes()
        if ck not in cache:  # which pairs, which rows, the shares, the indices: fixed while the contacts are
            kin = kin[~np.isin(kin, pushed)]  # a parcel a machine pushes is left to the push
            sel = np.isin(pp, kin)
            w = cnt[sel].astype(float)
            pp_, uu_ = pp[sel], uu[sel]  # ascending in parcel (np.unique's codes): each kin row's pairs together
            slot = np.searchsorted(kin, pp_)  # kin is sorted (_traction's main_p is): each pair's row
            tot = np.bincount(slot, weights=w, minlength=len(kin))
            vi = self.p_v[kin]
            cache[ck] = {"kin": kin, "pp": pp_, "uu": uu_, "share": (w / tot[slot])[:, None] if len(w) else w,
                         "starts": np.flatnonzero(np.r_[True, slot[1:] != slot[:-1]]) if len(slot) else slot,
                         "units": np.unique(uu_).tolist(), "vi": vi, "wi": vi[:, None] + np.arange(3, 6),
                         "bodies": self.p_body[kin]}
        c_ = cache[ck]
        kin, pp, uu, vi = c_["kin"], c_["pp"], c_["uu"], c_["vi"]
        if not len(kin):
            return
        # per conveyor touched: its surface velocity (x, y), turn rate, catch-up time; curves and wheel sorters per point
        tab = np.zeros((len(self.order), 4))
        varying = []
        for i in c_["units"]:
            unit = self.order[i]
            v = unit.uniform_velocity()
            if v is None:
                varying.append(i)
            else:
                tab[i, :2] = v[:2]
            tab[i, 3] = unit.catch_up
        F = tab[uu]  # a row a (parcel, conveyor) pair
        for ui in varying:
            rows = np.flatnonzero(uu == ui)
            Vv, Wv = self.order[ui].surface_velocities(d.xipos[self.p_body[pp[rows]]])
            F[rows, :2], F[rows, 2] = Vv[:, :2], Wv
        # each parcel: its pairs' rows weighted by their shares of its contacts (the rows are contiguous per parcel)
        vsx, vsy, ws, catch = np.add.reduceat(F * c_["share"], c_["starts"], axis=0).T
        k = np.minimum(1.0, dt / catch)
        q = d.qvel
        vx, vy = q[vi], q[vi + 1]
        c, sn = np.cos(ws * dt), np.sin(ws * dt)  # on a curve: turn the velocity with the surface first (no drift out)
        vx, vy = c * vx - sn * vy, sn * vx + c * vy
        q[vi] = vx + (vsx - vx) * k
        q[vi + 1] = vy + (vsy - vy) * k
        R = d.xmat[c_["bodies"]].reshape(-1, 3, 3)
        ww = np.einsum("nij,nj->ni", R, q[c_["wi"]])  # angular velocity in the world
        ww[:, :2] = 0.0  # upright on a conveyor
        ww[:, 2] += (ws - ww[:, 2]) * k
        q[c_["wi"]] = np.einsum("nji,nj->ni", R, ww)  # back to the body frame (R transposed)

    def _kinematic(self, touches: dict[int, dict[int, int]], pushed: set, dt: float) -> None:
        """plc_simulator's kinematic traction: a parcel on conveyors takes their surface velocity (each its share),
        eased in over HANDOFF seconds, turns with a curve, and stays upright (no roll or pitch on a conveyor). Gravity,
        falling and the collisions between parcels stay MuJoCo's; a parcel a machine pushes is left to the push."""
        d = self.d
        for pi, per_unit in touches.items():
            if pi in pushed:
                continue
            s = self.parcels[pi]
            b, v = s["body"], s["v"]
            x = d.xipos[b]
            total = sum(per_unit.values())
            vs, ws, catch = np.zeros(3), 0.0, 0.0
            for ui, n in per_unit.items():
                unit = self.order[ui]
                a, w = unit.surface_velocity(x)
                vs += a * n / total
                ws += w * n / total
                catch += unit.catch_up * n / total  # each conveyor's own catch-up time, by its share
            k = min(1.0, dt / catch)
            if ws:  # on a curve: turn the velocity with the surface first (centripetal), or the easing lags and drifts out
                c, sn = np.cos(ws * dt), np.sin(ws * dt)
                vx, vy = d.qvel[v], d.qvel[v + 1]
                d.qvel[v], d.qvel[v + 1] = c * vx - sn * vy, sn * vx + c * vy
            d.qvel[v:v + 2] += (vs[:2] - d.qvel[v:v + 2]) * k
            R = d.xmat[b].reshape(3, 3)
            w_world = R @ d.qvel[v + 3:v + 6]
            w_world[:2] = 0.0
            w_world[2] += (ws - w_world[2]) * k
            d.qvel[v + 3:v + 6] = R.T @ w_world

    # ---- once per scan (every scan_steps physics steps; mujoco_worker.step) --------------------------------------------
    def after_steps(self) -> None:
        d = self.d
        t = float(d.time)
        for u in self.order:
            if u.kind == "source":
                self._spawn(u, t)
            elif u.kind == "pallet":
                self._pallet(u, t)
            elif u.kind == "chute":
                self._chute(u)
            elif u.kind == "ir_sensor" or (u.kind == "laser_banner" and u.p["mount"] != "top"):
                if any(u.beam_state) or self._near(u):  # nothing near and nothing seen: the beams stay clear
                    self._sense(u)
            elif u.kind == "control_panel" and u.held:  # a click's press ends after press_time
                u.held = {b: until for b, until in u.held.items() if until > t}
        self.io._due()  # commands the controller asked for earlier
        for c in self.ctrls:  # the controllers' scan, after the sensors
            self._call(c, "step")
        if len(self.p_qz):  # fell off the world (the parked ones are far below: not these)
            z = d.qpos[self.p_qz]
            for k in np.flatnonzero((z < -2.0) & (z > PARK_Z + 1.0)).tolist():
                if self.parcels[k]["active"]:
                    self._park(self.parcels[k])
        if self.arms:  # carried boxes where the tools are now; then each robot's state to its program
            self.settle()
            for arm in self.arms.values():
                arm.publish()

    def settle(self) -> None:
        """The robots exactly on their references (a step's integration leaves them a little off) and the boxes they
        carry at their tools: after a scan, and after a step call that ended between scans (the poses sent back)."""
        if not self.arms:
            return
        for arm in self.arms.values():
            arm.follow()
        mujoco.mj_kinematics(self.m, self.d)
        for arm in self.arms.values():
            arm.carry()

    def _spawn(self, u: Unit, t: float) -> None:
        p = u.p
        if not u.on or t < u.next:
            return
        L, W, h = p["length"], p["width"], p["height"]
        # any free parcel (active, not held) in the area above the source, all at once (each row: u.local): a source
        # waiting for its area to clear tries every scan, and a dense line keeps it waiting (a loop the PLC tops up)
        lx = (self._free()[1] - u.t) @ u.R
        u.blocked = bool(np.any((lx[:, 0] >= -0.05) & (lx[:, 0] <= L + 0.05) & (np.abs(lx[:, 1]) <= W / 2 + 0.05)
                                & (lx[:, 2] >= h - 0.15) & (lx[:, 2] <= h + p["max_height"] + 0.6)))
        if u.blocked:
            return  # the area is not clear: try again next frame
        free = [s for s in u.slots if not s["active"]]
        if not free:
            return
        s = free[0]
        yaw = u.rng.uniform(-p["yaw_jitter_deg"], p["yaw_jitter_deg"])
        local = np.array([L / 2, 0.0, h + s["half"][2] + 0.01])
        self._activate(s, u.t + u.R @ local, _quat_mul(u.q, rpy_quat([0, 0, yaw])))
        u.spawned += 1
        u.next = t + max(0.05, p["interval"] + u.rng.uniform(-p["jitter"], p["jitter"]))

    def _chute(self, u: Unit) -> None:
        p = u.p
        u.now = float(self.d.time)
        if len(u.times) > 20000:  # an hour of a busy chute is plenty for the last minute; the total keeps counting
            u.trimmed += len(u.times) - 20000
            del u.times[:-20000]
        L, W, h = p["length"], p["width"], p["height"]
        stacks = chute_stacks(p)
        t = float(self.d.time)
        if u.glides:
            self._glide(u, t)
        top = h + chute_catch_height(p) + 0.02 + (p["pallet_height"] if stacks else 0.0)
        # the free parcels (not parked, not held: on a stack, this one's or another's, or at a robot's tool) inside the
        # chute's box, all at once; only the ones that just came in (and every one inside, deleting) one by one
        free, X = self._free()
        lx = (X - u.t) @ u.R  # each row: u.local
        ins = free[(lx[:, 0] >= 0) & (lx[:, 0] <= L) & (np.abs(lx[:, 1]) <= W / 2) & (lx[:, 2] >= h - 0.02)
                   & (lx[:, 2] <= top)].tolist()
        u.inside &= set(ins)  # left, parked or held: out
        for k in ins:
            if k in u.inside and p["mode"] != "delete":  # in already (switched to delete: those go too)
                continue
            s = self.parcels[k]
            if stacks and k not in u.inside and not u.stack_full:
                if self._stack_on(u, s, t):
                    u.count += 1
                    u.times.append(t)
                    continue
                u.stack_full = True  # no room on the pallet: it stays where it fell, and the next ones pile up
            u.count += 1
            u.times.append(t)
            if p["mode"] == "delete":
                u.inside.discard(k)
                self._park(s)
            else:
                u.inside.add(k)
        u.full = p["mode"] == "keep" and (len(u.inside) + len(u.stack) >= int(p["capacity"]) or u.stack_full)

    def _reach(self) -> float:
        """The largest half-diagonal a parcel can have (any source's or pallet's), and 2 cm."""
        r = getattr(self, "_reach_m", None)
        if r is None:
            r = max([float(np.linalg.norm(s["half"])) for s in self.parcels] + [0.0])
            for u in self.order:
                if u.kind == "source":
                    r = max(r, 0.5 * float(np.linalg.norm([u.p["max_length"], u.p["max_width"], u.p["max_height"]])))
            self._reach_m = r = r + 0.02
        return r

    def _near(self, u: Unit) -> bool:
        """An active parcel's centre within the box round a sensor's beams, widened by a parcel's largest
        half-diagonal: a parcel farther out cannot cross a beam, so skipping the rays then changes nothing (most
        sensors, most of the time: a ray is about 7 us)."""
        box = getattr(u, "sense_box", None)
        if box is None:
            pts = np.array([np.asarray(p, float) + k * np.asarray(v, float) for p, v in u.beams for k in (0.0, 1.0)])
            r = self._reach()
            u.sense_box = box = (pts.min(axis=0) - r, pts.max(axis=0) + r)
        X = self._free()[1]
        return bool(len(X)) and bool(np.any(np.all((X >= box[0]) & (X <= box[1]), axis=1)))

    def _free(self) -> tuple[np.ndarray, np.ndarray]:
        """The free parcels (active, not held): their indices and centres, gathered once per simulated instant for
        the sources, chutes and sensors (cleared when a parcel is activated, parked or held)."""
        t = float(self.d.time)
        c = self._free_at
        if c is None or c[0] != t:
            idx = np.flatnonzero(self.p_active) if len(self.p_body) else np.zeros(0, int)
            c = self._free_at = (t, idx, self.d.xipos[self.p_body[idx]] if len(idx) else np.zeros((0, 3)))
        return c[1], c[2]

    def _sense(self, u: Unit) -> None:
        gid = np.array([-1], np.int32)
        was = any(u.beam_state)
        state, hit = [], []
        rays = getattr(u, "_rays", None)
        if rays is None or rays[0] is not u.beams:  # each beam's start, unit direction and length, once
            rays = u._rays = (u.beams, [(np.asarray(p0, float), np.asarray(v, float) / float(np.linalg.norm(v)),
                                         float(np.linalg.norm(v))) for p0, v in u.beams])
        for p0, unit, length in rays[1]:
            dist = mujoco.mj_ray(self.m, self.d, p0, unit, self.geomgroup, 0, -1, gid)
            state.append(bool(0 <= dist <= length))
            if state[-1]:
                hit.append(int(gid[0]))
        u.beam_state = state
        if any(state) and not was:
            u.edges += 1
        if u.kind == "laser_banner" and u.p["mount"] == "top":
            self._measure(u, state, hit)

    def _measure(self, u: Unit, state: list[bool], hit: list[int]) -> None:
        """A top-down light curtain across the conveyor: while a parcel passes, its width is the spread of the blocked
        beams (to one beam pitch) and its length the distance it travels under them, from the speed of the parcel the
        beams hit (as an encoder on the conveyor would give)."""
        t = float(self.d.time)
        dt = t - getattr(u, "last_t", t)
        u.last_t = t
        n = len(state)
        pitch = u.p["span"] / max(n - 1, 1)
        if any(state):
            ys = [-u.p["span"] / 2 + k * pitch for k, b in enumerate(state) if b]
            if u.passing is None:
                u.passing = {"ymin": min(ys), "ymax": max(ys), "length": 0.0}
            g = u.passing
            g["ymin"], g["ymax"] = min(g["ymin"], min(ys)), max(g["ymax"], max(ys))
            speeds = []
            for geom in hit:
                k = self.parcel_of[geom] if 0 <= geom < len(self.parcel_of) else -1
                if k >= 0:
                    vel = self.d.qvel[self.parcels[k]["v"]:self.parcels[k]["v"] + 3]
                    speeds.append(abs(float(u.R[:, 0] @ vel)))  # along the travel (the sensor's x)
            if speeds:
                g["length"] += float(np.mean(speeds)) * dt
        elif u.passing is not None:
            g = u.passing
            u.measure = {"width": round(g["ymax"] - g["ymin"] + pitch, 4), "length": round(g["length"], 4),
                         "pitch": round(pitch, 4), "time": round(t, 2), "count": u.edges}
            u.passing = None

    # ---- commands and state ------------------------------------------------------------------------------------------
    def command(self, msg: dict) -> None:
        """{"element": id, ...}: speed, run, stroke / push, level, steer (+ row), wheel_speed (+ row), on, interval,
        empty, refill (a pallet), reset_count, a control panel's press (+ seconds; 0 held until release) / release
        and led + lit (or leds: {name: lit}); with no element: {"clear": true} parks every parcel (pallets reload)."""
        eid = msg.get("element")
        if not eid:
            if "clear_log" in msg:  # a controller's log emptied (its file; "*": every one)
                for c in self.ctrls:
                    if msg["clear_log"] in ("*", c["file"]):
                        c["log"] = []
            if msg.get("clear"):
                for arm in self.arms.values():
                    arm.held = None
                for s in self.parcels:
                    self._park(s)
                for u in self.order:
                    u.inside.clear()
                    u.full = False
                    u.stack, u.glides, u.stack_full = [], [], False
                    u.cursor = {"x": 0.0, "y": 0.0, "row": 0.0, "z": 0.0, "layer": 0.0}
                    if u.kind == "pallet":  # a fresh pallet
                        self._load_pallet(u)
            if "sources" in msg:
                for u in self.order:
                    if u.kind in POOLED:
                        u.on = bool(msg["sources"])
                        u.next = min(u.next, float(self.d.time) + 0.1)
            return
        u = self.units.get(eid)
        if u is None:
            raise ValueError(f"'{eid}' has no motors or flow (a conveyor, source, chute or sensor)")
        row = msg.get("row")
        rows = range(getattr(u, "rows", 0)) if row is None else [int(row)]
        if "run" in msg:
            u.run = bool(msg["run"])
        if "speed" in msg or "run" in msg:
            if "belt" in u.motors:
                if "speed" in msg:
                    u.speed_cmd = float(msg["speed"])
                u.motors["belt"].set = getattr(u, "speed_cmd", u.p["speed"]) if u.run else 0.0
        if u.kind == "wheel_sorter" and ("wheel_speed" in msg or "speed" in msg or "run" in msg):
            v = float(msg.get("wheel_speed", msg.get("speed", u.p["speed"])))
            for i in rows:
                for j in range(u.cols):
                    u.motors[f"wheel{i}_{j}"].set = v if u.run else 0.0
        if "steer" in msg and u.kind == "wheel_sorter":
            for i in rows:
                u.motors[f"steer{i}"].set = float(np.clip(msg["steer"], -60, 60))
        if "push" in msg and u.kind == "diverter":
            u.motors["stroke"].set = 1.0 if msg["push"] else 0.0
        if "stroke" in msg and u.kind == "diverter":
            u.motors["stroke"].set = float(np.clip(msg["stroke"], 0, 1))
        if "level" in msg and u.kind == "elevator":
            u.motors["lift"].set = float(np.clip(msg["level"], 0, max(2, int(u.p["levels"])) - 1))
        if "on" in msg and u.kind in POOLED:
            u.on = bool(msg["on"])
            u.next = min(u.next, float(self.d.time) + 0.1)
        if "interval" in msg and u.kind == "source":
            u.p["interval"] = max(0.1, float(msg["interval"]))
        if msg.get("empty") and u.kind == "chute":  # and a stacking chute's pallet taken away (a new one in its place)
            for k in list(u.inside) + list(u.stack):
                self._park(self.parcels[k])
            u.inside.clear()
            u.full = u.stack_full = False
            u.stack, u.glides = [], []
            u.cursor = {"x": 0.0, "y": 0.0, "row": 0.0, "z": 0.0, "layer": 0.0}
        if msg.get("refill") and u.kind == "pallet":  # a full pallet now (the boxes left on it go back first)
            for k in u.stack:
                self._park(self.parcels[k])
            self._load_pallet(u)
        if u.kind == "control_panel":  # press: a button down (seconds: for so long, 0 until release); led + lit
            t = float(self.d.time)
            if "press" in msg:
                b = self._panel_name(u, msg["press"], u.buttons, "button")
                s = float(msg.get("seconds", u.p["press_time"]))
                if b not in u.held:
                    u.presses[b] += 1
                u.held[b] = t + s if s > 0 else float("inf")
            if "release" in msg:
                u.held.pop(self._panel_name(u, msg["release"], u.buttons, "button"), None)
            if "led" in msg:
                u.lit[self._panel_name(u, msg["led"], u.leds, "lamp")] = bool(msg.get("lit", True))
            for n, v in (msg.get("leds") or {}).items():
                u.lit[self._panel_name(u, n, u.leds, "lamp")] = bool(v)
        if msg.get("reset_count") and u.kind in ("chute", "ir_sensor", "laser_banner", "source", "pallet"):
            u.count = u.edges = u.spawned = u.picked = u.pallets = 0
            u.times, u.since, u.trimmed = [], float(self.d.time), 0
        if u.kind in CONVEYORS:  # how it carries, live (the project keeps its own numbers)
            if msg.get("traction") in ("project", "kinematic", "friction"):
                u.mode = msg["traction"]
            if "catch_up" in msg:
                u.catch_up = max(0.005, float(msg["catch_up"]))
            if "grip" in msg:
                u.mu = max(0.0, float(msg["grip"]))

    @staticmethod
    def _panel_name(u: Unit, name, names: list[str], what: str) -> str:
        if name not in names:
            raise ValueError(f"{u.id} has no {what} {name!r} ({', '.join(names) or 'none'})")
        return name

    def scene_info(self) -> dict:
        """What the app draws once: each sensor's beams, each control panel's buttons and lamps, in the world."""
        panels = {}
        for u in self.order:
            if u.kind == "control_panel":
                lay = panel_layout(u.p)
                world = lambda x: (u.t + u.R @ np.asarray(x)).tolist()  # noqa: E731
                panels[u.id] = {"normal": (u.R @ np.asarray(lay["normal"])).tolist(),
                                "buttons": [{**b, "pos": world(b["pos"])} for b in lay["buttons"]],
                                "leds": [{**b, "pos": world(b["pos"])} for b in lay["leds"]]}
        return {"sensors": {u.id: [[p0.tolist(), (p0 + v).tolist()] for p0, v in u.beams]
                            for u in self.order if u.kind in ("ir_sensor", "laser_banner")},
                "panels": panels, "units": {u.id: u.kind for u in self.order}}

    def state(self) -> dict:
        return {"time": float(self.d.time), "parcels": sum(s["active"] for s in self.parcels),
                "units": {u.id: u.state() for u in self.order},
                "robots": {rid: arm.state() for rid, arm in self.arms.items()},
                "controllers": [{"file": c["file"], "running": c["mod"] is not None, "error": c["error"],
                                 "steps": c.get("steps", 0), "log": c.get("log", [])[-150:]} for c in self.ctrls],
                "log": self.io.lines[-12:],
                # the first one, as before the list (scripts read it)
                "controller": ({"file": self.ctrls[0]["file"], "running": self.ctrls[0]["mod"] is not None,
                                "error": self.ctrls[0]["error"], "log": self.io.lines[-12:]} if self.ctrls else None)}


def _rot_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).ravel())
    return q


def _quat_rot(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=np.float64))
    return R.reshape(3, 3)


class ExternalArm:
    """A robot moved by a robot program (studio/robot_program.py, or any process speaking studio/robot_link.py).
    The simulator does what a robot's drives and its gripper do, nothing more:

      joints   at every physics step they follow the latest command's reference q + dq * (t - t_cmd) (a first-order
               hold, at most robot_link.HOLD s ahead, then held), within their limits; kinematically (position
               servos that always keep up: gravity compensated), so the program's plan is what happens
      gripper  a suction cup at the tool body's origin: while the command says grip and nothing is held, the box
               whose top face is under the cup (within GRIP_REACH) is taken (off its pallet, if it was on one) and
               then follows the tool; grip off lets it go where it is
      state    after every scan: joints, velocities, the tool's pose, holding (the `state` topic)
      lockstep `sync: lockstep` on the robot: after publishing the state the simulator waits (up to 1 s) for the
               program's command answering it, so the two run in step (repeatable; for tests and slow programs)

    Tasks (pick, place) go from an external controller to the program directly; the simulator sees the program's
    status only as it comes with its commands (io.robot(rid).status, Explore)."""

    GRIP_REACH = 0.03  # m between the cup and a box's top face

    def __init__(self, flow: "Flow", el: dict):
        from studio import robot_link as rl

        m = flow.m
        self.flow, self.id = flow, el["id"]
        pre = self.id + "/"
        names = [m.body(b).name for b in range(m.nbody)]
        bodies = [b for b in range(m.nbody) if names[b].startswith(pre)]
        scalar = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        js = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in set(bodies) and int(m.jnt_type[j]) in scalar]
        self.names = [m.joint(j).name.split("/", 1)[-1] for j in js]
        self.qa = np.array([int(m.jnt_qposadr[j]) for j in js], int)
        self.da = np.array([int(m.jnt_dofadr[j]) for j in js], int)
        lim = np.array([bool(m.jnt_limited[j]) for j in js], bool)
        rng = np.array([m.jnt_range[j] for j in js]).reshape(-1, 2)
        self.lo, self.hi = np.where(lim, rng[:, 0], -np.inf), np.where(lim, rng[:, 1], np.inf)
        self.tool_name = tool_body(names, pre, str(el.get("tool") or ""))
        self.tb = names.index(pre + self.tool_name)
        for b in bodies:  # position servos that keep up: the joints are set, gravity does not pull them
            m.body_gravcomp[b] = 1.0
        self.sync = str(el.get("sync") or "free")
        self.home = flow.d.qpos[self.qa].copy()
        self.state_w = rl.Writer(rl.topic(self.id, "state"))
        self.cmd_r = rl.Reader(rl.topic(self.id, "command"))
        self.hold_s = rl.HOLD
        self.io = RobotIO(self)
        self.status: dict = {}
        self.reset()

    def close(self) -> None:
        for ch in (self.state_w, self.cmd_r):
            ch.close()

    def reset(self) -> None:
        self.q_cmd, self.dq_cmd, self.t_cmd = self.home.copy(), np.zeros(len(self.qa)), 0.0
        self.grip = False
        self.held: int | None = None
        self.commands = 0
        self._set(self.home, np.zeros(len(self.qa)))

    def _set(self, q, dq) -> None:
        d = self.flow.d
        d.qpos[self.qa] = q
        d.qvel[self.da] = dq

    # ---- every physics step ----------------------------------------------------------------------------------------
    def _take(self, c: dict) -> None:
        q, dq = c.get("q") or {}, c.get("dq") or {}
        for k, n in enumerate(self.names):
            if n in q:
                self.q_cmd[k] = float(q[n])
                self.dq_cmd[k] = float(dq.get(n, 0.0))
        self.t_cmd = float(c.get("t", self.flow.d.time))
        self.grip = bool(c.get("grip", self.grip))
        self.commands += 1
        if isinstance(c.get("status"), dict):
            self.status = c["status"]

    def follow(self) -> None:
        """The joints where the command's reference has them now."""
        t = float(self.flow.d.time)
        ahead = min(max(t - self.t_cmd, 0.0), self.hold_s)
        moving = t - self.t_cmd < self.hold_s
        q = np.clip(self.q_cmd + self.dq_cmd * ahead, self.lo, self.hi)
        self._set(q, self.dq_cmd if moving else 0.0)

    def before_step(self) -> None:
        for c in self.cmd_r.drain():
            self._take(c)
        self.follow()
        if self.grip and self.held is None:
            self._grip()
        elif not self.grip and self.held is not None:
            self._release()

    def _tool(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.flow.d
        return d.xpos[self.tb].copy(), d.xmat[self.tb].reshape(3, 3).copy()

    def _grip(self) -> None:
        f, d = self.flow, self.flow.d
        cup, _ = self._tool()
        best = None
        for s in f.parcels:
            if not s["active"] or s.get("by_arm"):
                continue
            c = d.qpos[s["q"]:s["q"] + 3]
            R = _quat_rot(d.qpos[s["q"] + 3:s["q"] + 7])
            lp = R.T @ (cup - c)  # the cup in the box's frame: over its top face, close to it
            h = s["half"]
            gap = abs(lp[2] - h[2])
            if abs(lp[0]) <= h[0] and abs(lp[1]) <= h[1] and gap <= self.GRIP_REACH and (best is None or gap < best[0]):
                best = (gap, s)
        if best is None:
            return
        s = best[1]
        for u in f.order:  # off its pallet (or a stacking chute's), out of a glide
            if s["i"] in u.stack:
                u.stack.remove(s["i"])
            u.glides = [g for g in u.glides if g["i"] != s["i"]]
            u.inside.discard(s["i"])
        f._hold(s, d.qpos[s["q"]:s["q"] + 3].copy(), d.qpos[s["q"] + 3:s["q"] + 7].copy())
        s["by_arm"] = self.id
        p, R = self._tool()
        Rp = _quat_rot(d.qpos[s["q"] + 3:s["q"] + 7])
        self.rel_R, self.rel_p = R.T @ Rp, R.T @ (d.qpos[s["q"]:s["q"] + 3] - p)
        self.held = s["i"]

    def _release(self) -> None:
        f, d = self.flow, self.flow.d
        s = f.parcels[self.held]
        s["by_arm"] = None
        f._activate(s, d.qpos[s["q"]:s["q"] + 3].copy(), d.qpos[s["q"] + 3:s["q"] + 7].copy())
        self.held = None

    # ---- every scan ------------------------------------------------------------------------------------------------
    def carry(self) -> None:
        """The held box at the tool (the poses are the frame's, after mj_kinematics)."""
        if self.held is None:
            return
        d = self.flow.d
        s = self.flow.parcels[self.held]
        if not s["active"]:  # cleared meanwhile
            self.held = None
            return
        p, R = self._tool()
        d.qpos[s["q"]:s["q"] + 3] = p + R @ self.rel_p
        d.qpos[s["q"] + 3:s["q"] + 7] = _rot_quat(R @ self.rel_R)
        d.qvel[s["v"]:s["v"] + 6] = 0

    def publish(self) -> None:
        d = self.flow.d
        t = float(d.time)
        p, R = self._tool()
        self.state_w.send({"t": t, "joints": dict(zip(self.names, d.qpos[self.qa].tolist())),
                           "velocities": dict(zip(self.names, d.qvel[self.da].tolist())),
                           "tool": {"name": self.tool_name, "pos": p.tolist(), "quat": _rot_quat(R).tolist()},
                           "holding": self.held is not None, "sync": self.sync})
        if self.sync == "lockstep" and self.cmd_r.connected:  # wait for the answer to this state
            import time

            end = time.monotonic() + 1.0
            while (left := end - time.monotonic()) > 0:
                c = self.cmd_r.receive(timeout=min(left, 0.05))
                if c is None:
                    continue
                self._take(c)
                if float(c.get("ack", -1.0)) >= t - 1e-9:
                    break

    def state(self) -> dict:
        return {"connected": self.cmd_r.connected, "holding": self.held is not None, "status": self.status,
                "commands": self.commands, "tool": self.tool_name, "sync": self.sync}


def tool_body(names: list[str], prefix: str, tool: str) -> str:
    """The robot's tool body: the one named (`tool`), else the first of tool0, tcp, ee_link, flange, else the last."""
    short = [n[len(prefix):] for n in names if n.startswith(prefix)]
    if tool:
        if tool not in short:
            raise ValueError(f"no body '{tool}' (its tool)")
        return tool
    return next((n for n in ("tool0", "tcp", "ee_link", "flange") if n in short), short[-1])


class RobotIO:
    """io.robot(rid) in an inner controller: the robot as the simulator has it (joints, tool, gripper) and whether
    its program is running. Asking it for a pick or a place is an external controller's (a PLC's) part:
    studio/external_controller.py, whose io.robot(rid) has request(), done(), failed()."""

    def __init__(self, arm: ExternalArm):
        self._a = arm

    @property
    def connected(self) -> bool:
        """Its program is running (it writes commands)."""
        return self._a.cmd_r.connected

    @property
    def status(self) -> dict:
        """The program's last status, as it came with its commands: {"id", "op", "state", "message", "queue"}."""
        return dict(self._a.status)

    @property
    def joints(self) -> dict:
        d = self._a.flow.d
        return dict(zip(self._a.names, d.qpos[self._a.qa].tolist()))

    @property
    def tool(self) -> dict:
        p, R = self._a._tool()
        return {"pos": p.tolist(), "quat": _rot_quat(R).tolist()}

    @property
    def holding(self) -> bool:
        return self._a.held is not None
