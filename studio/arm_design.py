"""Arm design: what the joint axes' geometry does for the inverse kinematics.

For a serial chain (root -> frame) at the zero pose, from the Pinocchio model (studio/kinematics.py):
- every joint axis as a line in the root frame; each neighbouring pair: parallel, intersecting (and the angle), or
  skew with its offset (the common normal);
- DH parameters (modified/Craig convention) recovered from those lines: a (offset), alpha (twist), d, theta offset;
- the wrist: whether the last three axes meet in one point (a spherical wrist; residual in mm), and the shoulder;
- the kinematic family and whether a closed-form solution is known (EAIK, subproblem decomposition: Elias & Wen,
  IK-Geo). Industrial 6-axis arms (FANUC, ABB, KUKA) put a spherical wrist after two parallel axes (2 and 3): the
  wrist centre's position depends on axes 1-3 only, the orientation on 4-6 only (Pieper's condition), so the IK
  splits into two small problems with up to 8 exact solutions. UR arms use three parallel inner axes (2, 3, 4),
  also closed form, without a spherical wrist. A 7-axis arm (FR3) has a family of solutions: closed form only
  with one joint held.

    design = ArmDesign(kin, "tool0")
    design.report()                         # axes, pairs, DH, wrist, family, closed form?
    design.solve_all(target_world, root)    # every analytical solution, checked against Pinocchio
    design.benchmark(n)                     # analytical against numerical IK on random reachable targets
"""

from __future__ import annotations

import time

import numpy as np

PAR = 1e-6  # rad: axes this close in direction are parallel
MEET = 1e-4  # m: lines this close meet


def _line_relation(p1, h1, p2, h2) -> dict:
    """Relation of two lines (point, unit direction)."""
    c = np.cross(h1, h2)
    s = np.linalg.norm(c)
    angle = float(np.degrees(np.arctan2(s, float(np.dot(h1, h2)))))
    if s < PAR:  # parallel: the distance between them
        d = p2 - p1
        dist = float(np.linalg.norm(d - np.dot(d, h1) * h1))
        return {"kind": "coincident" if dist < MEET else "parallel", "angle": angle, "distance": dist}
    dist = float(abs(np.dot(p2 - p1, c / s)))
    kind = "intersecting" if dist < MEET else "skew"
    perpendicular = abs(abs(angle) - 90.0) < 1e-3
    return {"kind": kind, "angle": angle, "distance": dist, "perpendicular": perpendicular}


def _closest_point(points, dirs) -> tuple[np.ndarray, float]:
    """The point nearest to several lines (least squares) and its largest distance to them."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for p, h in zip(points, dirs):
        m = np.eye(3) - np.outer(h, h)
        A += m
        b += m @ p
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    res = max(float(np.linalg.norm((np.eye(3) - np.outer(h, h)) @ (x - p))) for p, h in zip(points, dirs))
    return x, res


class ArmDesign:
    def __init__(self, kin, frame: str):
        self.kin, self.frame = kin, frame
        model, pin = kin.model, kin.pin
        self.joints = [n for n in kin.chain(frame) if n in kin.by_name]
        q0 = pin.neutral(model)
        data = model.createData()
        pin.forwardKinematics(model, data, q0)
        pin.updateFramePlacements(model, data)
        self.H, self.P = [], []  # unit axes and points, root frame, zero pose
        for n in self.joints:
            jid = model.getJointId(n)
            oMi = data.oMi[jid]
            jm = model.joints[jid]
            short = jm.shortname()
            local = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}
            if "Unaligned" in short:
                axis = np.asarray(jm.extract().axis, float)
            else:
                axis = np.asarray(local.get(short[-1], [0, 0, 1]), float)
            self.H.append(oMi.rotation @ axis)
            self.P.append(oMi.translation.copy())
        self.kinds = [kin.by_name[n]["kind"] for n in self.joints]
        self.T0 = data.oMf[kin.frame_id(frame)].homogeneous.copy()  # the frame at the zero pose
        self._eaik = None

    # ---- geometry -------------------------------------------------------------------------------------------------
    def pairs(self) -> list[dict]:
        out = []
        for i in range(len(self.joints) - 1):
            r = _line_relation(self.P[i], self.H[i], self.P[i + 1], self.H[i + 1])
            out.append({"a": self.joints[i], "b": self.joints[i + 1], **r})
        return out

    def dh(self) -> list[dict]:
        """Modified DH (Craig) from the axis lines: a_{i-1}, alpha_{i-1} between axis i-1 and i, d_i, theta offset.
        The base 'axis 0' is the first axis itself, so the first row is (0, 0, d, 0)."""
        rows, n = [], len(self.joints)
        if not n:
            return rows
        x_prev = None
        o_prev = self.P[0]
        for i in range(n):
            if i == 0:
                rows.append({"joint": self.joints[0], "a": 0.0, "alpha": 0.0, "d": 0.0, "theta": 0.0})
                continue
            h0, h1, p0, p1 = self.H[i - 1], self.H[i], self.P[i - 1], self.P[i]
            c = np.cross(h0, h1)
            if np.linalg.norm(c) < PAR:  # parallel: the common normal through the previous origin
                d = p1 - o_prev
                x = d - np.dot(d, h0) * h0
                a = float(np.linalg.norm(x))
                x = x / a if a > MEET else (x_prev if x_prev is not None else _perp(h0))
                alpha = 0.0
                foot1 = o_prev + a * x
                o = foot1
            else:
                x = c / np.linalg.norm(c)
                w = p1 - p0
                # feet of the common normal on both lines
                A = np.array([[np.dot(h0, h0), -np.dot(h0, h1)], [np.dot(h0, h1), -np.dot(h1, h1)]])
                t0, t1 = np.linalg.solve(A, [np.dot(w, h0), np.dot(w, h1)])
                f0, f1 = p0 + t0 * h0, p1 + t1 * h1
                a = float(np.linalg.norm(f1 - f0))
                if a > MEET:
                    x = (f1 - f0) / a
                alpha = float(np.arctan2(np.dot(np.cross(h0, h1), x), np.dot(h0, h1)))
                o = f1
            d_prev = float(np.dot(o - o_prev, self.H[i - 1])) if i > 1 else float(np.dot(o_prev - self.P[0], self.H[0]))
            theta = 0.0
            if x_prev is not None:
                theta = float(np.arctan2(np.dot(np.cross(x_prev, x), self.H[i - 1]), np.dot(x_prev, x)))
            rows[-1]["d"] = d_prev if i > 1 else rows[-1]["d"]
            rows[-1]["theta"] = theta
            rows.append({"joint": self.joints[i], "a": a, "alpha": float(np.degrees(alpha)), "d": 0.0, "theta": 0.0})
            x_prev, o_prev = x, o
        rows[-1]["d"] = float(np.dot(self.T0[:3, 3] - o_prev, self.H[-1]))
        for r in rows:
            r["theta"] = float(np.degrees(r["theta"]))
        return rows

    def wrist(self) -> dict | None:
        if len(self.joints) < 6:
            return None
        pts, dirs = self.P[-3:], self.H[-3:]
        centre, res = _closest_point(pts, dirs)
        return {"spherical": res < MEET, "residual": res, "centre": centre.tolist(),
                "offset_to_frame": float(np.linalg.norm(self.T0[:3, 3] - centre))}

    def features(self) -> list[str]:
        """Plain-language design features that matter for the IK."""
        p = self.pairs()
        out = []
        par = [i for i, r in enumerate(p) if r["kind"] in ("parallel", "coincident")]
        runs, k = [], 0
        while k < len(p):  # runs of consecutive parallel pairs = parallel axes in a row
            if k in par:
                j = k
                while j + 1 < len(p) and j + 1 in par:
                    j += 1
                runs.append((k, j + 1))
                k = j + 1
            else:
                k += 1
        for a, b in runs:
            names = ", ".join(str(i + 1) for i in range(a, b + 1))
            out.append(f"axes {names} parallel" + (": a planar arm inside the robot" if b - a >= 2 else ""))
        w = self.wrist()
        if w and w["spherical"]:
            out.append("spherical wrist: the last three axes meet in one point (Pieper): position and orientation decouple")
        elif w:
            out.append(f"no spherical wrist: the last three axes miss a common point by {1000 * w['residual']:.1f} mm")
        if p and p[0]["kind"] == "intersecting":
            out.append(f"axes 1 and 2 intersect ({p[0]['angle']:.0f}°): no shoulder offset")
        elif p and p[0]["kind"] == "skew":
            out.append(f"shoulder offset {1000 * p[0]['distance']:.0f} mm between axes 1 and 2")
        if len(self.joints) > 6:
            out.append(f"{len(self.joints)} axes for 6 directions: {len(self.joints) - 6} redundant (a family of solutions)")
        return out

    # ---- analytical IK (EAIK) ------------------------------------------------------------------------------------------
    SWEEP = 24  # a 7-axis arm: values tried for the held (redundant) joint

    def _hp(self, held: tuple[int, float] | None = None):
        from eaik.IK_HP import HPRobot

        H = np.asarray(self.H)  # n x 3 axes; P: (n + 1) x 3 offsets base -> joint 1 -> ... -> joint n -> frame
        P = np.zeros((len(self.joints) + 1, 3))
        P[0] = self.P[0]
        for i in range(1, len(self.joints)):
            P[i] = self.P[i] - self.P[i - 1]
        P[-1] = self.T0[:3, 3] - self.P[-1]
        return HPRobot(H, P, [held]) if held else HPRobot(H, P)

    def eaik(self):
        """{"held": joint index or None, "robots": [(held value, EAIK robot)]} for this chain, or None. A 7-axis arm:
        the last joint whose holding leaves a known 6R decomposition (FR3: joint 7, like Franka's analytical IK),
        swept over its range."""
        if self._eaik is None:
            self._eaik = False
            try:
                import eaik  # noqa: F401
            except ImportError:
                return None
            if any(k not in ("hinge", "continuous") for k in self.kinds) or not 1 <= len(self.joints) <= 7:
                return None
            try:
                if len(self.joints) < 7:
                    self._eaik = {"held": None, "robots": [(None, self._hp())]}
                else:
                    for k in range(6, -1, -1):
                        j = self.kin.by_name[self.joints[k]]
                        lo, hi = (j["lower"], j["upper"]) if np.isfinite(j["lower"]) and j["upper"] > j["lower"] else (-np.pi, np.pi)
                        if self._hp((k, (lo + hi) / 2)).hasKnownDecomposition():
                            vals = np.linspace(lo, hi, self.SWEEP)
                            self._eaik = {"held": k, "robots": [(float(v), self._hp((k, float(v)))) for v in vals]}
                            break
            except Exception:
                self._eaik = False
        return self._eaik or None

    def offset_wrist(self):
        """The 1-D search (studio/ik_solvers/offset_wrist.py, the solver file) when the arm has the FANUC CRX layout,
        else None."""
        if not hasattr(self, "_offset"):
            try:
                from studio.ik_plugins import BUILTIN_DIR, load

                OffsetWrist = load(BUILTIN_DIR / "offset_wrist.py").OffsetWrist
                self._offset = OffsetWrist(self) if len(self.joints) == 6 else None
            except (ValueError, ImportError, np.linalg.LinAlgError):
                self._offset = None
        return self._offset

    def family(self) -> dict:
        e = self.eaik()
        sw = bool((self.wrist() or {}).get("spherical"))
        if e is None or not e["robots"][0][1].hasKnownDecomposition():
            if self.offset_wrist() is not None:  # not closed form, but every solution by a 1-D search
                return {"family": "6R-OFFSET_WRIST_1D", "closed_form": False, "solver": "1D search",
                        "spherical_wrist": sw, "held": None, "held_values": None}
            return {"family": str(e["robots"][0][1].getKinematicFamily()) if e else "unknown", "closed_form": False,
                    "solver": None, "spherical_wrist": sw, "held": None, "held_values": None}
        r = e["robots"][0][1]
        return {"family": str(r.getKinematicFamily()), "closed_form": bool(r.hasKnownDecomposition()),
                "solver": "closed form",
                "spherical_wrist": bool((self.wrist() or {}).get("spherical")),  # the arm's own, not the held one's
                "held": self.joints[e["held"]] if e["held"] is not None else None,
                "held_values": len(e["robots"]) if e["held"] is not None else None}

    def raw_ik(self, target_root: np.ndarray) -> tuple[list, float]:
        """EAIK alone: [(joint values over self.joints, least squares?)] and the seconds it took."""
        e = self.eaik()
        if e is None or not e["robots"][0][1].hasKnownDecomposition():
            ow = self.offset_wrist()
            if ow is None:
                return [], 0.0
            t = time.perf_counter()
            sols = ow.solve(target_root)
            return [(q, False) for q in sols], time.perf_counter() - t
        # EAIK's end frame at the zero pose has the root's orientation; ours has T0's rotation
        T = np.asarray(target_root, float).copy()
        T[:3, :3] = T[:3, :3] @ self.T0[:3, :3].T
        out = []
        t = time.perf_counter()
        for held, r in e["robots"]:
            sol = r.IK(T)
            for q, ls in zip(np.asarray(sol.Q), list(sol.is_LS)):
                q = list(map(float, q))
                if e["held"] is not None:
                    q.insert(e["held"], held)
                out.append((q, bool(ls)))
        return out, time.perf_counter() - t

    def solve_all(self, target_root: np.ndarray, current: dict | None = None) -> list[dict]:
        """Every analytical solution for a pose in the root frame, checked with Pinocchio's forward kinematics.
        Joint values are wrapped into the limits where a turn of 2 pi allows it."""
        raw, _ = self.raw_ik(target_root)
        out = []
        for q, ls in raw:
            if ls and (self.eaik() or {}).get("held") is not None:
                continue  # a swept arm: only the exact solutions of each held value
            values = dict(current or {})
            within = True
            for n, v in zip(self.joints, q):
                j = self.kin.by_name[n]
                if j["nq"] == 1 and np.isfinite(j["lower"]) and j["upper"] > j["lower"]:
                    for shift in (0.0, 2 * np.pi, -2 * np.pi):
                        if j["lower"] - 1e-9 <= v + shift <= j["upper"] + 1e-9:
                            v += shift
                            break
                    else:
                        within = False
                values[n] = v
            T_got = self.kin.placement(self.frame, values)
            pos_err = float(np.linalg.norm(T_got[:3, 3] - target_root[:3, 3]))
            rot_err = float(np.linalg.norm(self.kin.pin.log3(target_root[:3, :3] @ T_got[:3, :3].T)))
            out.append({"values": {n: values[n] for n in self.joints}, "exact": not ls and pos_err < 1e-6,
                        "within_limits": within, "position_error": pos_err, "rotation_error": rot_err,
                        "label": self._label(values)})
        out.sort(key=lambda s: (not s["exact"], not s["within_limits"],
                                sum((s["values"][n] - float((current or {}).get(n, 0.0))) ** 2 for n in self.joints)))
        return out

    def _label(self, values: dict) -> str:
        """Configuration of a 6-axis arm in the usual industrial words (as a FANUC configuration string reads):
        the sign of joints 3 and 5, and whether the wrist centre is in front of axis 1."""
        if len(self.joints) != 6:
            return ""
        q = [values[n] for n in self.joints]
        wc = np.asarray((self.wrist() or {}).get("centre", self.P[4]))
        # wrist centre at these values: forward kinematics of the 5th joint's origin
        model, pin = self.kin.model, self.kin.pin
        data = model.createData()
        pin.forwardKinematics(model, data, self.kin.q_of(values))
        c = data.oMi[model.getJointId(self.joints[4])].translation
        front = float(np.dot(np.cross(self.H[0], np.cross(c - self.P[0], self.H[0])), [np.cos(q[0]), np.sin(q[0]), 0])) >= 0
        del wc
        return f"{'front' if front else 'back'} · elbow {'+' if q[2] >= 0 else '−'} · wrist {'flip' if q[4] < 0 else 'no flip'}"

    # ---- comparison ------------------------------------------------------------------------------------------------
    def reach(self, samples: int = 2000, seed: int = 0) -> dict:
        """Distance of the frame from axis 1, over random joint values within the limits."""
        rng = np.random.default_rng(seed)
        h, p = self.H[0], self.P[0]
        best, pts = 0.0, []
        for _ in range(samples):
            v = self._random(rng)
            t = self.kin.placement(self.frame, v)[:3, 3] - p
            r = float(np.linalg.norm(t - np.dot(t, h) * h))
            best = max(best, r)
            pts.append(t)
        pts = np.asarray(pts)
        return {"reach": best, "height": [float(np.min(pts @ h)), float(np.max(pts @ h))]}

    def _random(self, rng) -> dict:
        v = {}
        for n in self.joints:
            j = self.kin.by_name[n]
            lo, hi = (j["lower"], j["upper"]) if np.isfinite(j["lower"]) and j["upper"] > j["lower"] else (-np.pi, np.pi)
            v[n] = float(rng.uniform(lo, hi))
        return v

    def workspace_samples(self, n: int = 8000, grid: int = 61, seed: int = 0) -> tuple[list[str], np.ndarray]:
        """Configurations for the operating space: every joint of the chain over its limits. n quasi-random
        (scrambled Sobol) samples fill the space evenly; a J2 x J3 grid (joint 1 and the rest random) adds the
        boundary of the arm's plane, where the reach is (a 61 x 61 grid by default: the reach figures are within a millimetre)."""
        from scipy.stats import qmc

        names = list(self.joints)
        lo, hi = [], []
        for nm in names:
            j = self.kin.by_name[nm]
            a, b = (j["lower"], j["upper"]) if np.isfinite(j["lower"]) and j["upper"] > j["lower"] else (-np.pi, np.pi)
            lo.append(a)
            hi.append(b)
        lo, hi = np.array(lo), np.array(hi)
        m = 2 ** int(np.ceil(np.log2(max(n, 2))))
        sob = qmc.Sobol(len(names), scramble=True, seed=seed).random(m)[:n]
        values = lo + sob * (hi - lo)
        if len(names) >= 3 and grid:
            rng = np.random.default_rng(seed)
            g2, g3 = np.meshgrid(np.linspace(lo[1], hi[1], grid), np.linspace(lo[2], hi[2], grid), indexing="ij")
            plane = lo + rng.random((grid * grid, len(names))) * (hi - lo)
            plane[:, 1], plane[:, 2] = g2.ravel(), g3.ravel()
            values = np.vstack([values, plane])
        return names, values

    def workspace(self, values: np.ndarray, free: list[bool] | None = None, point: str = "j5") -> dict:
        """The operating space of a point over these configurations (workspace_samples): the J5 axis centre
        (`j5`, the makers' convention: the wrist centre of a spherical wrist) or the analysed link's origin
        (`frame`, the tool). `free`: per configuration, whether it is collision-free (the others are dropped).
        Root frame. Side view: each point in its own arm plane (r: forward from axis 1 along the arm, negative
        behind it; z: height), top view (x, y); dimensions; volume (the side region swept about axis 1)."""
        k, pin = self.kin, self.kin.pin
        model, data = k.model, k.model.createData()
        j5 = model.getJointId(self.joints[4] if len(self.joints) >= 5 else self.joints[-1])
        fid = k.frame_id(self.frame)
        h1, p1 = self.H[0], self.P[0]
        pin.forwardKinematics(model, data, k.q_of({}))
        c0 = data.oMi[j5].translation - p1  # the arm's forward direction at joint 1 = 0
        fwd0 = c0 - (c0 @ h1) * h1
        fwd0 = fwd0 / np.linalg.norm(fwd0) if np.linalg.norm(fwd0) > 1e-9 else np.cross(h1, [0, 1.0, 0])
        side0 = np.cross(h1, fwd0)
        keep = np.ones(len(values), bool) if free is None else np.asarray(free, bool)
        vals = np.asarray(values, float)[keep]
        pts = np.zeros((len(vals), 3))
        for i, q in enumerate(vals):
            qd = dict(zip(self.joints, q))
            if point == "frame":
                pts[i] = k.placement(self.frame, qd)[:3, 3]
            else:
                pin.forwardKinematics(model, data, k.q_of(qd))
                pts[i] = data.oMi[j5].translation
        rel = pts - p1
        z = pts @ h1
        # the arm plane of each sample: forward turned by its joint 1
        c, s_ = np.cos(vals[:, 0]), np.sin(vals[:, 0])
        fwd = np.outer(c, fwd0) + np.outer(s_, side0)
        r = np.einsum("ij,ij->i", rel, fwd)
        radial = np.linalg.norm(rel - np.outer(rel @ h1, h1), axis=1)
        x, y = rel @ fwd0, rel @ side0
        j1 = self.kin.by_name[self.joints[0]]
        lo1, hi1 = (j1["lower"], j1["upper"]) if np.isfinite(j1["lower"]) and j1["upper"] > j1["lower"] else (-np.pi, np.pi)
        # volume: the side region swept about axis 1 (Pappus): each occupied 20 mm cell of the (r, z) plane times its
        # distance from the axis times the angle joint 1 covers; a cell reached in front and behind covers twice
        # that angle, at most a full turn. Approximate (sampled cells; exact for a point on the arm's plane).
        cell, span = 0.02, min(hi1 - lo1, 2 * np.pi)
        cells: dict = {}
        keys = np.stack([np.floor(np.abs(r) / cell).astype(int), np.floor(z / cell).astype(int), (r >= 0).astype(int)], 1)
        for a_, b_, f_ in np.unique(keys, axis=0) if len(keys) else []:
            cells.setdefault((a_, b_), set()).add(f_)
        volume = float(sum(min(len(sides) * span, 2 * np.pi) * (a_ + 0.5) * cell * cell * cell
                           for (a_, b_), sides in cells.items()))
        front, back = r[r > 0], -r[r < 0]
        return {"point": f"{self.joints[4] if len(self.joints) >= 5 else self.joints[-1]} axis centre"
                if point != "frame" else f"{self.frame} origin",
                "joints": list(self.joints), "count": int(len(values)), "kept": int(len(vals)),
                "r": r.round(4).tolist(), "z": z.round(4).tolist(), "x": x.round(4).tolist(), "y": y.round(4).tolist(),
                "points": pts.round(4).tolist(), "volume": float(volume),
                "dims": {"max_front": float(front.max()) if len(front) else None,
                         "max_back": float(back.max()) if len(back) else None,
                         "max_radius": float(radial.max()) if len(radial) else None,
                         "min_radius": float(radial.min()) if len(radial) else None,
                         "top": float(z.max()) if len(z) else None,
                         "bottom": float(z.min()) if len(z) else None,
                         "j1_range_deg": [float(np.degrees(lo1)), float(np.degrees(hi1))],
                         "axis2_height": float(self.P[1] @ h1)}}

    def benchmark(self, n: int = 50, seed: int = 0) -> dict:
        """Random reachable targets (forward kinematics of random values within the limits), solved from the zero
        pose: numerical (damped least squares + restarts) against analytical (all solutions)."""
        rng = np.random.default_rng(seed)
        targets = [self.kin.placement(self.frame, self._random(rng)) for _ in range(n)]
        num_ok, num_t, num_err = 0, [], []
        from studio.ik_plugins import solve as ik_solve

        for T in targets:  # the built-in numerical solver (studio/ik_solvers/numerical.py), from the zero pose
            out = ik_solve(self.kin, self.frame, T, {}, "num", orientation=len(self.joints) >= 6, joints=self.joints)
            num_t.append(out["ms"] / 1000)
            best = out["solutions"][0] if out["solutions"] else None
            num_ok += bool(best and best["exact"] and best["within_limits"])
            num_err.append(best["position_error"] if best else float("nan"))
        out = {"targets": n, "numerical": {"success": num_ok / n, "ms": 1000 * float(np.median(num_t)),
                                           "ms_max": 1000 * float(np.max(num_t)),
                                           "error_mm": 1000 * float(np.median(num_err))}}
        fam = self.family()
        if fam["solver"]:
            ok, ts, errs, counts, inlim = 0, [], [], [], []
            for T in targets:
                ts.append(self.raw_ik(T)[1])  # the solver alone (checking each solution is extra)
                sols = self.solve_all(T)
                exact = [s for s in sols if s["exact"]]
                good = [s for s in exact if s["within_limits"]]
                counts.append(len(exact))
                inlim.append(len(good))
                if good:
                    ok += 1
                    errs.append(max(s["position_error"] for s in good))
            out["analytical"] = {"success": ok / n, "ms": 1000 * float(np.median(ts)), "held": fam["held"],
                                 "solver": fam["solver"],
                                 "solutions": float(np.mean(counts)), "within_limits": float(np.mean(inlim)),
                                 "error_mm": 1000 * float(np.max(errs)) if errs else None}
        return out

    def report(self) -> dict:
        return {"frame": self.frame, "joints": self.joints, "axes": [h.round(6).tolist() for h in self.H],
                "points": [p.round(6).tolist() for p in self.P], "pairs": self.pairs(), "dh": self.dh(),
                "wrist": self.wrist(), "features": self.features(), **self.family()}


def _perp(h) -> np.ndarray:
    a = np.array([1.0, 0, 0]) if abs(h[0]) < 0.9 else np.array([0, 1.0, 0])
    v = np.cross(h, a)
    return v / np.linalg.norm(v)
