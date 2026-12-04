"""Kinematic analysis with Pinocchio: degrees of freedom, frame Jacobians, singularities, inverse kinematics.

Runs in the studio (not in a worker) on the robot's prepared URDF (or MJCF), so it works with every backend. The
robot's root link is fixed: Pinocchio's universe is the root link's frame, placed in the world where the scene has
it. Joint values are the studio's ({joint name: rad or m}); mimic joints follow their leaders (Pinocchio's mimic
model) and are not variables.

    kin = Kinematics.load(urdf)
    kin.dof()                                  # joints, nq, nv, types, mimic
    kin.analyze("tool0", q, root_world)        # Jacobian (world axes, at the frame's origin), singular values ...
    kin.ik("tool0", target_world, q, root_world, orientation=True)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROWS = ["vx", "vy", "vz", "ωx", "ωy", "ωz"]
SINGULAR = 1e-3  # a singular value below this (m/rad, rad/rad) is a lost direction


def _rpy_matrix(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _matrix_rpy(r: np.ndarray) -> list[float]:
    pitch = np.arcsin(np.clip(-r[2, 0], -1.0, 1.0))
    return [float(np.arctan2(r[2, 1], r[2, 2])), float(pitch), float(np.arctan2(r[1, 0], r[0, 0]))]


class Kinematics:
    def __init__(self, model, path: Path):
        import pinocchio as pin

        self.pin, self.model, self.path = pin, model, Path(path)
        self.data = model.createData()
        self.joints = []  # the variables: one per non-mimic joint with nv = 1
        for i in range(1, model.njoints):
            jm = model.joints[i]
            short = jm.shortname()
            if jm.nv == 0 or "Mimic" in short:
                continue
            kind = "continuous" if jm.nq == 2 and jm.nv == 1 else "slide" if "Prismatic" in short or short.startswith("JointModelP") \
                else "hinge" if jm.nv == 1 else short
            self.joints.append({"name": model.names[i], "id": i, "idx_q": jm.idx_q, "idx_v": jm.idx_v, "nq": jm.nq,
                                "nv": jm.nv, "kind": kind, "lower": float(model.lowerPositionLimit[jm.idx_q]),
                                "upper": float(model.upperPositionLimit[jm.idx_q]),
                                "effort": float(model.effortLimit[jm.idx_v]) if jm.nv == 1 else None})
        self.by_name = {j["name"]: j for j in self.joints}
        self.mimic = [model.names[i] for i in range(1, model.njoints) if "Mimic" in model.joints[i].shortname()]
        self.links = [f.name for f in model.frames if f.type == pin.FrameType.BODY]

    @classmethod
    def load(cls, path: Path | str) -> "Kinematics":
        import pinocchio as pin

        path = Path(path)
        if path.suffix.lower() == ".xml":
            model = pin.buildModelFromMJCF(str(path))
        else:
            model = pin.buildModelFromUrdf(str(path), True)  # mimic joints as mimic
        return cls(model, path)

    # ---- joint values ------------------------------------------------------------------------------------------
    def q_of(self, values: dict[str, float]) -> np.ndarray:
        q = self.pin.neutral(self.model)
        for j in self.joints:
            v = float(values.get(j["name"], 0.0))
            if j["nq"] == 2:  # continuous: cos, sin
                q[j["idx_q"]:j["idx_q"] + 2] = [np.cos(v), np.sin(v)]
            elif j["nq"] == 1:
                q[j["idx_q"]] = v
        return q

    def values_of(self, q: np.ndarray) -> dict[str, float]:
        out = {}
        for j in self.joints:
            if j["nq"] == 2:
                out[j["name"]] = float(np.arctan2(q[j["idx_q"] + 1], q[j["idx_q"]]))
            elif j["nq"] == 1:
                out[j["name"]] = float(q[j["idx_q"]])
        return out

    def frame_id(self, frame: str) -> int:
        if not self.model.existFrame(frame):
            raise KeyError(f"no frame '{frame}' in {self.path.name}")
        return self.model.getFrameId(frame)

    # ---- analysis ----------------------------------------------------------------------------------------------
    def dof(self) -> dict:
        kinds: dict[str, int] = {}
        for j in self.joints:
            kinds[j["kind"]] = kinds.get(j["kind"], 0) + 1
        return {"nq": int(self.model.nq), "nv": int(self.model.nv), "joints": len(self.joints), "kinds": kinds,
                "mimic": self.mimic, "links": len(self.links)}

    def chain(self, frame: str) -> list[str]:
        """The joints between the root and the frame, root first."""
        out, i = [], self.model.frames[self.frame_id(frame)].parentJoint
        while i > 0:
            if self.model.names[i] in self.by_name or self.model.names[i] in self.mimic:
                out.append(self.model.names[i])
            i = self.model.parents[i]
        return out[::-1]

    def _jacobian(self, fid: int, q: np.ndarray) -> np.ndarray:
        """6 x nv at the frame's origin, world axes (LOCAL_WORLD_ALIGNED), in the root frame."""
        pin = self.pin
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        J = pin.getFrameJacobian(self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        return np.asarray(J).reshape(6, -1)  # eigenpy returns a 6 x 1 matrix as a vector

    def placement(self, frame: str, values: dict) -> np.ndarray:
        pin = self.pin
        pin.framesForwardKinematics(self.model, self.data, self.q_of(values))
        return self.data.oMf[self.frame_id(frame)].homogeneous.copy()

    def analyze(self, frame: str, values: dict, root_world: np.ndarray | None = None) -> dict:
        """The frame's Jacobian at these joint values, in world axes, and what it says about the frame's mobility."""
        fid = self.frame_id(frame)
        q = self.q_of(values)
        R = np.eye(3) if root_world is None else np.asarray(root_world)[:3, :3]
        J = self._jacobian(fid, q)
        J = np.vstack([R @ J[:3], R @ J[3:]])  # root axes -> world axes
        cols = [j for j in self.joints if j["nv"] == 1]
        J = J[:, [j["idx_v"] for j in cols]]
        chain = set(self.chain(frame))
        active = [k for k, j in enumerate(cols) if np.linalg.norm(J[:, k]) > 1e-12]
        Ja = J[:, active] if active else np.zeros((6, 0))

        def svd(a):
            if a.size == 0:
                return np.zeros(0), np.zeros((a.shape[0], 0))
            u, s, _ = np.linalg.svd(a, full_matrices=True)
            return s, u

        s, u = svd(Ja)
        st, ut = svd(Ja[:3])
        sr, ur = svd(Ja[3:])
        rank_t = int(np.sum(st > SINGULAR))
        rank_r = int(np.sum(sr > SINGULAR))

        n = Ja.shape[1]
        pos = self.data.oMf[fid].homogeneous
        world = (root_world if root_world is not None else np.eye(4)) @ pos
        return {
            "frame": frame, "rows": ROWS, "joints": [cols[k]["name"] for k in range(len(cols))],
            "jacobian": J.tolist(), "active": [cols[k]["name"] for k in active],
            "chain": [j for j in self.chain(frame)],
            "unused_in_chain": sorted(c for c in chain if c in self.by_name and c not in {cols[k]["name"] for k in active}),
            "singular_values": s.tolist(), "rank": int(np.sum(s > SINGULAR)),
            "rank_translation": rank_t, "rank_rotation": rank_r, "frame_dof": n,
            "redundancy": max(0, n - int(np.sum(s > SINGULAR))),
            # Yoshikawa's measure, generalised: the product of the first min(m, n) singular values (= sqrt(det JJ^T)
            # when n >= m): the volume of the velocity ellipsoid, 0 at a singularity
            "manipulability": float(np.prod(s[:min(6, n)])) if n else None,
            "manipulability_translation": float(np.prod(st[:min(3, n)])) if n else None,
            "condition": float(s[0] / s[min(len(s), 6) - 1]) if len(s) and s[min(len(s), 6) - 1] > 1e-12 else None,
            "condition_translation": float(st[0] / st[-1]) if len(st) == 3 and st[-1] > 1e-12 else None,
            # a singularity: fewer independent directions than these joints normally give (min(6, n)); the lost
            # directions are the left singular vectors of the vanishing singular values (6D: linear, angular)
            "capacity": min(6, n), "singular": bool(n and int(np.sum(s > SINGULAR)) < min(6, n)),
            "lost": [{"direction": u[:3, k].round(4).tolist(), "rotation": u[3:, k].round(4).tolist(),
                      "sigma": float(s[k]) if k < len(s) else 0.0}
                     for k in range(int(np.sum(s > SINGULAR)), min(6, n))] if n else [],
            "world": world.tolist(), "position": world[:3, 3].tolist(), "rpy": _matrix_rpy(world[:3, :3]),
        }

    def gravity(self, values: dict, g: float = 9.81) -> dict[str, float]:
        """Joint torques that hold these values against gravity (root fixed): Pinocchio's RNEA."""
        pin = self.pin
        self.model.gravity.linear = np.array([0.0, 0.0, -float(g)])
        tau = pin.computeGeneralizedGravity(self.model, self.data, self.q_of(values))
        return {j["name"]: float(tau[j["idx_v"]]) for j in self.joints if j["nv"] == 1}

    # ---- inverse kinematics -------------------------------------------------------------------------------------
    def ik(self, frame: str, target_world: np.ndarray, values: dict, root_world: np.ndarray | None = None,
           orientation: bool = True, iterations: int = 300, tol_pos: float = 1e-4, tol_rot: float = 1e-3,
           damping: float = 1e-3, joints: list[str] | None = None, restarts: int = 12) -> dict:
        """Damped least squares from the current values to the target pose (world), within the joint limits.
        orientation False: position only. joints: the joints that may move (default: the frame's chain). When the
        current values do not lead there (a local minimum, a joint limit), up to `restarts` more starts from
        random values within the limits (seeded: the same call gives the same answer); the closest result wins,
        and among converged ones the one nearest the current values."""
        first = self._ik(frame, target_world, values, root_world, orientation, iterations, tol_pos, tol_rot, damping, joints)
        if first["converged"] or restarts <= 0:
            return first
        rng = np.random.default_rng(0)
        results = [first]
        for _ in range(restarts):
            seed = dict(values)
            for n in first["joints"]:
                j = self.by_name[n]
                lo, hi = (j["lower"], j["upper"]) if np.isfinite(j["lower"]) and j["upper"] > j["lower"] else (-np.pi, np.pi)
                seed[n] = float(rng.uniform(lo, hi))
            r = self._ik(frame, target_world, seed, root_world, orientation, iterations, tol_pos, tol_rot, damping, joints)
            results.append(r)
            if r["converged"]:
                break
        done = [r for r in results if r["converged"]]
        if done:
            best = min(done, key=lambda r: sum((r["values"][n] - float(values.get(n, 0.0))) ** 2 for n in r["joints"]))
        else:
            best = min(results, key=lambda r: r["position_error"] + 0.1 * r["rotation_error"])
        best["starts"] = len(results)
        return best

    def _ik(self, frame, target_world, values, root_world, orientation, iterations, tol_pos, tol_rot, damping, joints):
        pin = self.pin
        fid = self.frame_id(frame)
        root = np.eye(4) if root_world is None else np.asarray(root_world, float)
        target = np.linalg.inv(root) @ np.asarray(target_world, float)  # in the root frame
        names = [j for j in (joints or self.chain(frame)) if j in self.by_name]
        if not names:
            raise ValueError(f"no joint moves '{frame}'")
        cols = [self.by_name[n]["idx_v"] for n in names]
        q = self.q_of(values)
        lo, hi = self.model.lowerPositionLimit, self.model.upperPositionLimit
        best = None
        for it in range(iterations + 1):
            pin.framesForwardKinematics(self.model, self.data, q)
            cur = self.data.oMf[fid]
            e_pos = target[:3, 3] - cur.translation
            e_rot = pin.log3(target[:3, :3] @ cur.rotation.T) if orientation else np.zeros(3)  # world-aligned
            err = np.hstack([e_pos, e_rot])
            norm = (float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot)))
            if best is None or norm[0] + 0.1 * norm[1] < best[0][0] + 0.1 * best[0][1]:
                best = (norm, q.copy(), it)
            if norm[0] < tol_pos and norm[1] < tol_rot:
                break
            if it == iterations:
                break
            J = np.asarray(pin.computeFrameJacobian(self.model, self.data, q, fid,
                                                    pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)).reshape(6, -1)[:, cols]
            if not orientation:
                J, err = J[:3], err[:3]
            lam = damping + 0.01 * float(err @ err)  # more damping far away (Levenberg-Marquardt style)
            dq_s = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(J.shape[0]), err)
            dq = np.zeros(self.model.nv)
            dq[cols] = dq_s
            step = min(1.0, 0.5 / (np.abs(dq).max() + 1e-12))  # at most 0.5 rad or m per iteration
            q = pin.integrate(self.model, q, dq * step)
            for n in names:  # stay within the limits (continuous joints have none)
                j = self.by_name[n]
                if j["nq"] == 1 and np.isfinite(lo[j["idx_q"]]) and np.isfinite(hi[j["idx_q"]]) and hi[j["idx_q"]] > lo[j["idx_q"]]:
                    q[j["idx_q"]] = np.clip(q[j["idx_q"]], lo[j["idx_q"]], hi[j["idx_q"]])
        (pos_err, rot_err), qb, its = best
        ok = pos_err < max(tol_pos * 10, 1e-3) and (not orientation or rot_err < max(tol_rot * 10, 1e-2))
        out = self.values_of(qb)
        return {"values": {n: out[n] for n in names}, "converged": bool(ok), "position_error": pos_err,
                "rotation_error": rot_err, "iterations": its, "joints": names, "orientation": orientation,
                "starts": 1, "at_limit": [n for n in names if self.by_name[n]["nq"] == 1 and
                             (abs(out[n] - self.by_name[n]["lower"]) < 1e-6 or abs(out[n] - self.by_name[n]["upper"]) < 1e-6)]}


def target_matrix(pos, rpy_deg=None, base: np.ndarray | None = None) -> np.ndarray:
    """A 4x4 from a position and roll-pitch-yaw in degrees; without rpy, the orientation of `base`."""
    t = np.eye(4) if base is None else np.asarray(base, float).copy()
    t[:3, 3] = np.asarray(pos, float)
    if rpy_deg is not None:
        t[:3, :3] = _rpy_matrix(np.radians(rpy_deg))
    return t
