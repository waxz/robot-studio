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

Commands change the motors and the rest while running (studio app: POST /api/command). Two small automatic modes
stand in for a PLC: a diverter with a `trigger` (a sensor's id) pushes every `every`-th parcel that sensor sees,
`delay` s after it, for `hold` s; an elevator with auto "cycle" loads at level 0, stops its `infeed` conveyor, lifts,
unloads at the top level, and comes back down.
"""

from __future__ import annotations

import numpy as np

import mujoco

from studio.workers.shapes import (GENERATOR_DEFAULTS, Y_AXIS, _quat_mul, arc_sweep, pusher_geometry,
                                   rpy_quat, sensor_beams)

CONVEYORS = {"belt", "roller", "curved_belt", "curved_roller", "diverter", "wheel_sorter", "elevator"}
FLOW_KINDS = CONVEYORS | {"source", "chute", "ir_sensor", "laser_banner"}
PARCEL_GROUP = 3
PARK_Z = -50.0
TAU = 0.03            # s, friction traction: how quickly it brings a parcel to the surface velocity (then capped)
HANDOFF = 0.1         # s, kinematic traction: a parcel takes a new surface velocity over about this long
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
        self.mu = float(el.get("friction", 0.8))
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
        self.blocked = False
        self.full = False
        self.inside = set()
        self.beam_state: list[bool] = []
        self.rng = np.random.default_rng(int(self.p.get("seed", 1)) + 7)
        self.seen_edges = self.triggers = 0       # diverter auto
        self.push_at = self.retract_at = None
        self.phase, self.empty_since = "load", None  # elevator auto
        self.touch: set[int] = set()              # parcels on this conveyor (last step)

    # ---- frames ------------------------------------------------------------------------------------------------
    def local(self, x: np.ndarray) -> np.ndarray:
        return self.R.T @ (x - self.t)

    def world_dir(self, v: np.ndarray) -> np.ndarray:
        return self.R @ v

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
        return self.world_dir(np.array([speed, 0.0, 0.0])), 0.0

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
        if self.kind == "diverter":
            out.update(stroke=self.motors["stroke"].actual, stroke_set=self.motors["stroke"].set,
                       trigger=self.p["trigger"], pushes=self.triggers // max(1, int(self.p["every"])))
        if self.kind == "elevator":
            out.update(level=self.motors["lift"].actual, level_set=self.motors["lift"].set, phase=self.phase,
                       auto=self.p["auto"], on_deck=len(self.touch))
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
                       capacity=int(self.p["capacity"]))
        if self.kind in ("ir_sensor", "laser_banner"):
            out.update(blocked=any(self.beam_state), beams=list(self.beam_state), edges=self.edges)
        return out


class Flow:
    """Everything above for one scene. Built after the model compiles, from the generator elements and their bodies."""

    def __init__(self, m, d, elements: list[dict], parts: dict[str, list[tuple[int, dict]]],
                 parcels: dict[str, list[dict]], traction: str = "kinematic"):
        """parts: element id -> [(body id, shape)]; parcels: source id -> [{"body", "size", "mass"}]."""
        self.m, self.d = m, d
        self.traction = traction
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

    def _park(self, s: dict) -> None:
        m, d = self.m, self.d
        d.qpos[s["q"]:s["q"] + 3] = s["park"]
        d.qpos[s["q"] + 3:s["q"] + 7] = [1, 0, 0, 0]
        d.qvel[s["v"]:s["v"] + 6] = 0
        self._collide(s, 0)
        m.body_gravcomp[s["body"]] = 1.0
        d.xfrc_applied[s["body"]] = 0
        s["active"] = False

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

    # ---- every physics step ------------------------------------------------------------------------------------------
    def before_step(self, dt: float) -> None:
        for u in self.order:
            for mtr in u.motors.values():
                mtr.step(dt)
            u.place_mocap(self.d)
        self._traction(dt)

    def _traction(self, dt: float) -> None:
        m, d = self.m, self.d
        for s in self.parcels:
            if s["active"]:
                d.xfrc_applied[s["body"]] = 0
        for unit in self.order:
            unit.touch = set()
        n = d.ncon
        if not n or not self.order:
            return
        pairs = d.contact.geom  # (ncon, 2)
        g1, g2 = pairs[:, 0], pairs[:, 1]
        p = np.concatenate([self.parcel_of[g1], self.parcel_of[g2]])
        u = np.concatenate([self.surface_unit[g2], self.surface_unit[g1]])
        pushed = set(p[(p >= 0) & np.concatenate([self.machine[g2], self.machine[g1]])].tolist())
        ok = (p >= 0) & (u >= 0)
        if not ok.any():
            return
        g = float(np.linalg.norm(m.opt.gravity))
        touches: dict[int, dict[int, int]] = {}
        for pi, ui in zip(p[ok], u[ok]):
            touches.setdefault(int(pi), {}).setdefault(int(ui), 0)
            touches[int(pi)][int(ui)] += 1
            self.order[int(ui)].touch.add(int(pi))
        if self.traction == "kinematic":
            self._kinematic(touches, pushed, dt)
            return
        for pi, per_unit in touches.items():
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
                f = s["mass"] * (vs[:2] - v[:2]) / TAU
                cap = unit.mu * s["mass"] * g * share
                norm = float(np.hypot(*f))
                if norm > cap:
                    f *= cap / norm
                force[:2] += f
                t = s["izz"] * (ws - wz) / TAU
                tcap = cap * 0.25 * float(np.hypot(s["half"][0], s["half"][1]))
                torque += float(np.clip(t, -tcap, tcap))
            d.xfrc_applied[b, :3] = force
            d.xfrc_applied[b, 5] = torque
            # the surfaces are frictionless (the traction drives): nothing would stop a box rocking on its edges, which
            # real contact friction does. Damp the parcel's roll and pitch while it rests on a conveyor.
            w_world = d.xmat[b].reshape(3, 3) @ d.qvel[s["v"] + 3:s["v"] + 6]
            ixy = s["mass"] * (s["half"][2] ** 2 + max(s["half"][0], s["half"][1]) ** 2) / 3
            d.xfrc_applied[b, 3:5] = -ixy * w_world[:2] / TAU

    def _kinematic(self, touches: dict[int, dict[int, int]], pushed: set, dt: float) -> None:
        """plc_simulator's kinematic traction: a parcel on conveyors takes their surface velocity (each its share),
        eased in over HANDOFF seconds, turns with a curve, and stays upright (no roll or pitch on a conveyor). Gravity,
        falling and the collisions between parcels stay MuJoCo's; a parcel a machine pushes is left to the push."""
        d = self.d
        k = min(1.0, dt / HANDOFF)
        for pi, per_unit in touches.items():
            if pi in pushed:
                continue
            s = self.parcels[pi]
            b, v = s["body"], s["v"]
            x = d.xipos[b]
            total = sum(per_unit.values())
            vs, ws = np.zeros(3), 0.0
            for ui, n in per_unit.items():
                a, w = self.order[ui].surface_velocity(x)
                vs += a * n / total
                ws += w * n / total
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
            elif u.kind in ("ir_sensor", "laser_banner"):
                self._sense(u)
        for u in self.order:  # the automatic modes, after the sensors
            if u.kind == "diverter" and u.p["trigger"]:
                self._divert_auto(u, t)
            elif u.kind == "elevator" and u.p["auto"] == "cycle":
                self._elevator_auto(u, t)
        for s in self.parcels:  # fell off the world
            if s["active"] and d.qpos[s["q"] + 2] < -2.0:
                self._park(s)

    def _divert_auto(self, u: Unit, t: float) -> None:
        sensor = self.units.get(u.p["trigger"])
        if sensor is not None and sensor.edges > u.seen_edges:
            u.triggers += sensor.edges - u.seen_edges
            u.seen_edges = sensor.edges
            if u.triggers % max(1, int(u.p["every"])) == 0:
                u.push_at = t + u.p["delay"]
        if u.push_at is not None and t >= u.push_at:
            u.motors["stroke"].set, u.push_at, u.retract_at = 1.0, None, t + u.p["hold"]
        if u.retract_at is not None and t >= u.retract_at:
            u.motors["stroke"].set, u.retract_at = 0.0, None

    def _set_run(self, u: Unit | None, run: bool) -> None:
        if u is not None and "belt" in u.motors:
            u.motors["belt"].set = getattr(u, "speed_cmd", u.p["speed"]) if run and u.run else 0.0

    def _elevator_auto(self, u: Unit, t: float) -> None:
        """load (level 0, deck running) -> a parcel past the middle: lift (deck and infeed stopped) -> unload at the
        top (deck running) -> the deck empty for 0.8 s: lower -> load."""
        lift, top = u.motors["lift"], max(2, int(u.p["levels"])) - 1
        infeed = self.units.get(u.p["infeed"])
        loaded = [k for k in u.touch if u.local(self.d.xipos[self.parcels[k]["body"]])[0] > 0.55 * u.p["length"]]
        if u.phase == "load":
            lift.set = 0.0
            self._set_run(u, abs(lift.actual) < 0.005)
            self._set_run(infeed, True)
            if loaded and abs(lift.actual) < 0.005:
                u.phase = "lift"
        if u.phase == "lift":
            self._set_run(u, False)
            self._set_run(infeed, False)
            lift.set = float(top)
            if abs(lift.actual - top) < 0.005:
                u.phase, u.empty_since = "unload", None
        if u.phase == "unload":
            self._set_run(u, True)
            if u.touch:
                u.empty_since = None
            elif u.empty_since is None:
                u.empty_since = t
            elif t - u.empty_since > 0.8:
                u.phase = "lower"
        if u.phase == "lower":
            self._set_run(u, False)
            lift.set = 0.0
            if abs(lift.actual) < 0.005:
                u.phase = "load"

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
        L, W, h, wall = p["length"], p["width"], p["height"], p["wall"]
        for k, s in enumerate(self.parcels):
            if not s["active"]:
                u.inside.discard(k)
                continue
            inside = self._in_box(u, self.d.xipos[s["body"]], 0, L, -W / 2, W / 2, h - 0.02, h + wall + 0.02)
            if inside and p["mode"] == "delete":
                u.count += 1
                self._park(s)
            elif inside and k not in u.inside:
                u.inside.add(k)
                u.count += 1
            elif not inside:
                u.inside.discard(k)
        u.full = p["mode"] == "keep" and len(u.inside) >= int(p["capacity"])

    def _sense(self, u: Unit) -> None:
        gid = np.array([-1], np.int32)
        was = any(u.beam_state)
        state = []
        for p0, v in u.beams:
            length = float(np.linalg.norm(v))
            dist = mujoco.mj_ray(self.m, self.d, p0, v / length, self.geomgroup, 0, -1, gid)
            state.append(bool(0 <= dist <= length))
        u.beam_state = state
        if any(state) and not was:
            u.edges += 1

    # ---- commands and state ------------------------------------------------------------------------------------------
    def command(self, msg: dict) -> None:
        """{"element": id, ...}: speed, run, stroke / push, level, steer (+ row), wheel_speed (+ row), on, interval,
        empty, reset_count; with no element: {"clear": true} parks every parcel."""
        eid = msg.get("element")
        if not eid:
            if msg.get("clear"):
                for s in self.parcels:
                    self._park(s)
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

    def scene_info(self) -> dict:
        """What the app draws once: each sensor's beams in the world."""
        return {"sensors": {u.id: [[p0.tolist(), (p0 + v).tolist()] for p0, v in u.beams]
                            for u in self.order if u.kind in ("ir_sensor", "laser_banner")},
                "units": {u.id: u.kind for u in self.order}}

    def state(self) -> dict:
        return {"time": float(self.d.time), "parcels": sum(s["active"] for s in self.parcels),
                "units": {u.id: u.state() for u in self.order}}
