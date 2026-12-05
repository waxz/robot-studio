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
  chutes     a parcel landing in the bin is counted; mode "delete" returns it to the pool, "keep" leaves it and the
             chute is full at its capacity until emptied
  sensors    rays that see only parcels (geom group 3): an IR photo-eye one beam, a laser banner a curtain of beams;
             blocked state and rising edges

Commands change the motors and the rest while running (studio app: POST /api/command). The line's logic, the PLC
program, is the project's controller: a Python file whose step(io) runs once per frame after the sensors
(ControllerIO below; reusable blocks and the full list in studio/workers/controls.py).
"""

from __future__ import annotations

import numpy as np

import mujoco

from studio.workers.shapes import (GENERATOR_DEFAULTS, Y_AXIS, _quat_mul, arc_sweep, pusher_geometry,
                                   rpy_quat, sensor_beams)

CONVEYORS = {"belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter", "elevator"}
FLOW_KINDS = CONVEYORS | {"source", "chute", "ir_sensor", "laser_banner"}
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
    """The parcels a source can have out at once: random sizes (full extents) and masses within its ranges, seeded."""
    p = params(el)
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
        lim = self.rate * dt
        self.actual += float(np.clip(self.set - self.actual, -lim, lim))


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
        if self.kind in ("curved_belt", "curved_roller"):
            self.a0, self.sweep, self.sign = arc_sweep(p)
            self.rc = max(p["radius"], p["width"] / 2 + 0.05)
        # sources, chutes, sensors
        self.slots: list[dict] = []
        self.inside: set[int] = set()
        self.reset()

    def reset(self) -> None:
        for m in self.motors.values():
            m.reset()
        self.run = True
        self.on = True
        self.next = 0.3
        self.spawned = self.count = self.edges = 0
        self.times: list[float] = []              # a chute: when each parcel was counted (since the last reset)
        self.since = 0.0                          # ... and when counting started
        self.blocked = False
        self.full = False
        self.inside = set()
        self.beam_state: list[bool] = []
        self.rng = np.random.default_rng(int(self.p.get("seed", 1)) + 7)
        self.touch: set[int] = set()              # parcels on this conveyor (last step)
        self.notes: dict = {}                     # what the controller shows in this element's live block
        self.measure: dict | None = None          # a top-down banner's last parcel
        self.passing: dict | None = None          # ... and the one under it now

    # ---- frames ------------------------------------------------------------------------------------------------
    def local(self, x: np.ndarray) -> np.ndarray:
        return self.R.T @ (x - self.t)

    def world_dir(self, v: np.ndarray) -> np.ndarray:
        return self.R @ v

    def stats(self) -> dict:
        return _rates(self.times, self.since, getattr(self, "now", 0.0))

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
        if not self.mocap:
            return
        p = self.p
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
                q = _quat_mul(rpy_quat([0, 0, self.motors[f"steer{i}"].actual]), Y_AXIS)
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
            out.update(on=self.on, spawned=self.spawned, active=sum(s["active"] for s in self.slots),
                       pool=len(self.slots), blocked=self.blocked)
        if self.kind == "chute":
            out.update(count=self.count, inside=len(self.inside), full=self.full, mode=self.p["mode"],
                       capacity=int(self.p["capacity"]), stats=self.stats())
        if self.kind in ("ir_sensor", "laser_banner"):
            out.update(blocked=any(self.beam_state), beams=list(self.beam_state), edges=self.edges)
        if self.kind == "laser_banner" and self.p["mount"] == "top":
            out.update(measured=self.measure)
        if self.notes:
            out["notes"] = dict(self.notes)
        return out


def _rates(times: list[float], since: float, now: float) -> dict:
    """Throughput: the counts since `since` (per minute and per hour, averaged over the time counted) and in the last
    minute."""
    span = max(now - since, 1e-9)
    n = len(times)
    return {"total": n, "per_min": round(60.0 * n / span, 2), "per_hour": round(3600.0 * n / span, 1),
            "last_min": sum(1 for t in times if t > now - 60.0), "seconds": round(span, 1)}


class ControllerIO:
    """What a project's controller sees and does (studio/workers/controls.py has the list and examples)."""

    def __init__(self, flow: "Flow"):
        self._f = flow
        self.memory: dict = {}
        self.lines: list[str] = []
        self.nlines = 0  # lines logged ever (the list keeps the last 50)
        self._sink: dict | None = None  # the controller running now: its own log
        self._queue: list[tuple[float, str, dict]] = []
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
        u = self._unit(eid)
        return [u.local(self._f.d.xipos[self._f.parcels[k]["body"]]).tolist() for k in sorted(u.touch)]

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
                 parcels: dict[str, list[dict]], traction: str = "kinematic", controllers: list[str] | None = None):
        """parts: element id -> [(body id, shape)]; parcels: source id -> [{"body", "size", "mass"}];
        controllers: Python files with step(io) (studio/workers/controls.py), run in order every frame, each with its
        own io.memory (the log and the commands are shared)."""
        self.m, self.d = m, d
        self.traction = traction
        self.io = ControllerIO(self)
        self.ctrls: list[dict] = []
        for f in controllers or []:
            c = {"file": f, "mod": None, "error": None, "memory": {}, "log": [], "steps": 0}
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
                        "park": np.array([0.4 * len(self.parcels), 0.0, PARK_Z]), "active": False, "source": sid,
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
        self.geomgroup = np.zeros(6, np.uint8)
        self.geomgroup[PARCEL_GROUP] = 1
        self.reset()

    # ---- life cycle ----------------------------------------------------------------------------------------------
    def reset(self) -> None:
        for u in self.order:
            u.reset()
            u.place_mocap(self.d)
        for s in self.parcels:
            self._park(s)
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
        if hasattr(self, "p_active"):
            self.p_active[s["i"]] = False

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
        self.p_active[s["i"]] = True

    # ---- every physics step ------------------------------------------------------------------------------------------
    def before_step(self, dt: float) -> None:
        for u in self.order:
            for mtr in u.motors.values():
                mtr.step(dt)
            u.place_mocap(self.d)
            if u.kind == "laser_banner" and u.p["mount"] == "top":  # a measuring curtain scans at the physics rate
                self._sense(u)
        self._traction(dt)

    def _traction(self, dt: float) -> None:
        """Each parcel on conveyors: carried as the conveyor it touches most says (its traction, else the project's).
        Arrays over the contacts and the parcels: a long line has hundreds of parcels and a thousand contacts at every
        physics step (tools/bench_flow.py)."""
        m, d = self.m, self.d
        if len(self.p_body):
            d.xfrc_applied[self.p_body[self.p_active]] = 0
        for unit in self.order:
            unit.touch = set()
        n = d.ncon
        if not n or not self.order:
            return
        pairs = d.contact.geom  # (ncon, 2)
        g1, g2 = pairs[:, 0], pairs[:, 1]
        p = np.concatenate([self.parcel_of[g1], self.parcel_of[g2]])
        u = np.concatenate([self.surface_unit[g2], self.surface_unit[g1]])
        mach = np.concatenate([self.machine[g2], self.machine[g1]])
        pushed = np.unique(p[(p >= 0) & mach])
        ok = (p >= 0) & (u >= 0)
        if not ok.any():
            return
        nu = len(self.order)
        code, cnt = np.unique(p[ok].astype(np.int64) * nu + u[ok], return_counts=True)  # (parcel, unit) pairs, contacts
        pp, uu = code // nu, code % nu
        for ui in np.unique(uu):
            self.order[int(ui)].touch = set(pp[uu == ui].tolist())
        # the conveyor each parcel touches most: its traction decides
        order = np.lexsort((-cnt, pp))
        first = np.ones(len(order), bool)
        first[1:] = pp[order][1:] != pp[order][:-1]
        main = dict(zip(pp[order][first].tolist(), uu[order][first].tolist()))
        modes = {ui: (self.traction if self.order[ui].mode == "project" else self.order[ui].mode) for ui in set(main.values())}
        kin = np.array([pi for pi, ui in main.items() if modes[ui] == "kinematic"], np.int64)
        fri = [pi for pi, ui in main.items() if modes[ui] != "kinematic"]
        if len(kin):
            self._kinematic_many(kin, pp, uu, cnt, pushed, dt)
        if not fri:
            return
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

    def _kinematic_many(self, kin: np.ndarray, pp: np.ndarray, uu: np.ndarray, cnt: np.ndarray, pushed: np.ndarray,
                        dt: float) -> None:
        """_kinematic for many parcels at once: each takes its conveyors' surface velocity (weighted by their shares of
        its contacts) over their catch-up time, turns with a curve, and stays upright."""
        d = self.d
        kin = kin[~np.isin(kin, pushed)]  # a parcel a machine pushes is left to the push
        if not len(kin):
            return
        sel = np.isin(pp, kin)
        pp, uu, w = pp[sel], uu[sel], cnt[sel].astype(float)
        slot = np.searchsorted(kin, pp)  # kin is sorted (from a dict of sorted keys): each pair's row
        tot = np.bincount(slot, weights=w, minlength=len(kin))
        share = w / tot[slot]
        X = d.xipos[self.p_body[pp]]
        V, W = np.zeros((len(pp), 3)), np.zeros(len(pp))
        catch = np.zeros(len(pp))
        for ui in np.unique(uu):
            rows = uu == ui
            unit = self.order[int(ui)]
            V[rows], W[rows] = unit.surface_velocities(X[rows])
            catch[rows] = unit.catch_up
        vs = np.stack([np.bincount(slot, weights=V[:, k] * share, minlength=len(kin)) for k in range(2)], axis=1)
        ws = np.bincount(slot, weights=W * share, minlength=len(kin))
        k = np.minimum(1.0, dt / np.bincount(slot, weights=catch * share, minlength=len(kin)))
        vi = self.p_v[kin]
        vx, vy = d.qvel[vi], d.qvel[vi + 1]
        c, sn = np.cos(ws * dt), np.sin(ws * dt)  # on a curve: turn the velocity with the surface first (no drift out)
        vx, vy = c * vx - sn * vy, sn * vx + c * vy
        d.qvel[vi] = vx + (vs[:, 0] - vx) * k
        d.qvel[vi + 1] = vy + (vs[:, 1] - vy) * k
        R = d.xmat[self.p_body[kin]].reshape(-1, 3, 3)
        wl = np.stack([d.qvel[vi + 3], d.qvel[vi + 4], d.qvel[vi + 5]], axis=1)
        ww = np.einsum("nij,nj->ni", R, wl)  # angular velocity in the world
        ww[:, :2] = 0.0  # upright on a conveyor
        ww[:, 2] += (ws - ww[:, 2]) * k
        wl = np.einsum("nji,nj->ni", R, ww)  # back to the body frame (R transposed)
        d.qvel[vi + 3], d.qvel[vi + 4], d.qvel[vi + 5] = wl[:, 0], wl[:, 1], wl[:, 2]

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

    # ---- once per frame (after the steps) ------------------------------------------------------------------------------
    def after_steps(self) -> None:
        d = self.d
        t = float(d.time)
        for u in self.order:
            if u.kind == "source":
                self._spawn(u, t)
            elif u.kind == "chute":
                self._chute(u)
            elif u.kind == "ir_sensor" or (u.kind == "laser_banner" and u.p["mount"] != "top"):
                self._sense(u)
        self.io._due()  # commands the controller asked for earlier
        for c in self.ctrls:  # the controllers' scan, after the sensors
            self._call(c, "step")
        for s in self.parcels:  # fell off the world
            if s["active"] and d.qpos[s["q"] + 2] < -2.0:
                self._park(s)

    def _in_box(self, u: Unit, x, x0, x1, y0, y1, z0, z1) -> bool:
        lx = u.local(x)
        return x0 <= lx[0] <= x1 and y0 <= lx[1] <= y1 and z0 <= lx[2] <= z1

    def _spawn(self, u: Unit, t: float) -> None:
        p = u.p
        if not u.on or t < u.next:
            return
        L, W, h = p["length"], p["width"], p["height"]
        u.blocked = any(s["active"] and self._in_box(u, self.d.xipos[s["body"]], -0.05, L + 0.05, -W / 2 - 0.05, W / 2 + 0.05,
                                                     h - 0.15, h + p["max_height"] + 0.6) for s in self.parcels)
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
        if len(u.times) > 20000:  # an hour of a busy chute is plenty for the rates
            del u.times[:-20000]
        L, W, h, wall = p["length"], p["width"], p["height"], p["wall"]
        for k, s in enumerate(self.parcels):
            if not s["active"]:
                u.inside.discard(k)
                continue
            inside = self._in_box(u, self.d.xipos[s["body"]], 0, L, -W / 2, W / 2, h - 0.02, h + wall + 0.02)
            if inside and p["mode"] == "delete":
                u.count += 1
                u.times.append(float(self.d.time))
                self._park(s)
            elif inside and k not in u.inside:
                u.inside.add(k)
                u.count += 1
                u.times.append(float(self.d.time))
            elif not inside:
                u.inside.discard(k)
        u.full = p["mode"] == "keep" and len(u.inside) >= int(p["capacity"])

    def _sense(self, u: Unit) -> None:
        gid = np.array([-1], np.int32)
        was = any(u.beam_state)
        state, hit = [], []
        for p0, v in u.beams:
            length = float(np.linalg.norm(v))
            dist = mujoco.mj_ray(self.m, self.d, p0, v / length, self.geomgroup, 0, -1, gid)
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
        empty, reset_count; with no element: {"clear": true} parks every parcel."""
        eid = msg.get("element")
        if not eid:
            if "clear_log" in msg:  # a controller's log emptied (its file; "*": every one)
                for c in self.ctrls:
                    if msg["clear_log"] in ("*", c["file"]):
                        c["log"] = []
            if msg.get("clear"):
                for s in self.parcels:
                    self._park(s)
                for u in self.order:
                    u.inside.clear()
                    u.full = False
            if "sources" in msg:
                for u in self.order:
                    if u.kind == "source":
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
        if "on" in msg and u.kind == "source":
            u.on = bool(msg["on"])
            u.next = min(u.next, float(self.d.time) + 0.1)
        if "interval" in msg and u.kind == "source":
            u.p["interval"] = max(0.1, float(msg["interval"]))
        if msg.get("empty") and u.kind == "chute":
            for k in list(u.inside):
                self._park(self.parcels[k])
            u.inside.clear()
            u.full = False
        if msg.get("reset_count") and u.kind in ("chute", "ir_sensor", "laser_banner", "source"):
            u.count = u.edges = u.spawned = 0
            u.times, u.since = [], float(self.d.time)
        if u.kind in CONVEYORS:  # how it carries, live (the project keeps its own numbers)
            if msg.get("traction") in ("project", "kinematic", "friction"):
                u.mode = msg["traction"]
            if "catch_up" in msg:
                u.catch_up = max(0.005, float(msg["catch_up"]))
            if "grip" in msg:
                u.mu = max(0.0, float(msg["grip"]))

    def scene_info(self) -> dict:
        """What the app draws once: each sensor's beams in the world."""
        return {"sensors": {u.id: [[p0.tolist(), (p0 + v).tolist()] for p0, v in u.beams]
                            for u in self.order if u.kind in ("ir_sensor", "laser_banner")},
                "units": {u.id: u.kind for u in self.order}}

    def state(self) -> dict:
        return {"time": float(self.d.time), "parcels": sum(s["active"] for s in self.parcels),
                "units": {u.id: u.state() for u in self.order},
                "controllers": [{"file": c["file"], "running": c["mod"] is not None, "error": c["error"],
                                 "steps": c.get("steps", 0), "log": c.get("log", [])[-150:]} for c in self.ctrls],
                "log": self.io.lines[-12:],
                # the first one, as before the list (scripts read it)
                "controller": ({"file": self.ctrls[0]["file"], "running": self.ctrls[0]["mod"] is not None,
                                "error": self.ctrls[0]["error"], "log": self.io.lines[-12:]} if self.ctrls else None)}
