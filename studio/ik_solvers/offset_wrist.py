"""IK solver: all solutions of 6-axis arms with an offset wrist (FANUC CRX layout) by a 1-D search, after Abbes & Poisson,
"Geometric Approach for Inverse Kinematics of the FANUC CRX Collaborative Robot", Robotics 13(6) 91, 2024 (the same
idea as github.com/danielcranston/crx_kinematics). Not closed form: one scalar equation is solved numerically.

The layout it needs, checked on the model's axes at the zero pose: axis 1 meets axis 2 (shoulder point S); 2 || 3;
axis 4 meets axis 3 (elbow E); axis 5 meets axis 4 at right angles (point O4) and axis 6 at right angles (point W);
O4 lies in the arm's plane (no sideways offset). The wrist is not spherical: O4 and W are |c| apart along axis 5.

For a target pose: W and axis 6 follow from the target. Axis 5 is perpendicular to axis 6, so its direction is
a5(q) = cos q u + sin q v and O4(q) = W + c a5(q): a circle. Joints 1-3 must place O4: the arm plane contains axis 1
and O4, the elbow E closes the triangle S-E-O4 (|SE| = upper arm, |EO4| = forearm) in two ways (up, down). The
forearm (axis 4) must be perpendicular to axis 5: f(q) = (O4 - E) . a5(q) = 0. Roots by sampling and Brent's method;
each root and elbow branch gives joints 1-6 by rotating one axis at a time (Paden-Kahan subproblem 1), with joint 1
facing or turned away (front/back): up to 16 solutions.
"""

from __future__ import annotations

import numpy as np

NAME = "Offset wrist (FANUC CRX): 1-D search"
ID = "crx"
KIND = "builtin"
DESCRIPTION = "every solution of an arm with an offset wrist (FANUC CRX layout): one angle searched, the rest closed form"

SAMPLES = 720


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-15 else v


def _angle(v1, v2, k) -> float:
    """Rotation about unit axis k taking v1 to v2 (their parts normal to k): Paden-Kahan subproblem 1."""
    a = v1 - np.dot(v1, k) * k
    b = v2 - np.dot(v2, k) * k
    return float(np.arctan2(np.dot(k, np.cross(a, b)), np.dot(a, b)))


def _meet(p1, h1, p2, h2):
    """The point where two (intersecting) lines meet: midpoint of their common normal."""
    w = p2 - p1
    a = np.array([[h1 @ h1, -(h1 @ h2)], [h1 @ h2, -(h2 @ h2)]])
    t1, t2 = np.linalg.solve(a, [w @ h1, w @ h2])
    return (p1 + t1 * h1 + p2 + t2 * h2) / 2


class OffsetWrist:
    TOL = 1e-6  # m, rad: the layout conditions

    def __init__(self, design):
        """design: studio.arm_design.ArmDesign of a 6-axis chain."""
        self.d, self.kin = design, design.kin
        H, P = [np.asarray(h, float) for h in design.H], [np.asarray(p, float) for p in design.P]
        if len(H) != 6:
            raise ValueError("needs 6 axes")
        rel = design.pairs()
        ok = (rel[0]["kind"] == "intersecting" and rel[1]["kind"] == "parallel" and rel[2]["kind"] == "intersecting"
              and rel[3]["kind"] == "intersecting" and rel[4]["kind"] == "intersecting"
              and rel[3].get("perpendicular") and rel[4].get("perpendicular"))
        if not ok:
            raise ValueError("not the offset-wrist layout (1 meets 2, 2 || 3, 3 meets 4, 4 ⟂ 5 meet, 5 ⟂ 6 meet)")
        self.h1 = H[0]
        self.S = _meet(P[0], H[0], P[1], H[1])
        E0 = _meet(P[2], H[2], P[3], H[3])
        O4 = _meet(P[3], H[3], P[4], H[4])
        W = _meet(P[4], H[4], P[5], H[5])
        self.c = float(np.dot(O4 - W, H[4]))  # O4 = W + c a5
        if abs(self.c) < 1e-6:
            raise ValueError("the wrist is spherical: use the closed form")
        n0 = _unit(np.cross(self.h1, O4 - self.S))  # the arm plane's normal at the zero pose
        if abs(np.dot(E0 - self.S, n0)) > 1e-5 or abs(np.dot(H[1], n0)) < 1 - 1e-6:
            raise ValueError("the elbow is not in the arm plane (sideways offset)")
        self.L1 = float(np.linalg.norm(E0 - self.S))
        self.L2 = float(np.linalg.norm(O4 - E0))
        T0 = design.T0
        R0 = T0[:3, :3]
        self.w_tool = R0.T @ (W - T0[:3, 3])  # W in the tool frame
        self.a6_tool = R0.T @ H[5]  # axis 6 in the tool frame
        self.joints = list(design.joints)

    # ---- the scalar function ------------------------------------------------------------------------------------
    def _circle(self, T):
        R, p = T[:3, :3], T[:3, 3]
        W = R @ self.w_tool + p
        a6 = _unit(R @ self.a6_tool)
        u = _unit(np.cross(a6, [1.0, 0, 0] if abs(a6[0]) < 0.9 else [0, 1.0, 0]))
        v = np.cross(a6, u)
        return W, a6, u, v

    def _elbows(self, O4):
        """The two elbow points E (up, down) in the plane of axis 1 and O4, or None if O4 is out of reach."""
        d = O4 - self.S
        D = np.linalg.norm(d)
        if D < 1e-12 or D > self.L1 + self.L2 or D < abs(self.L1 - self.L2):
            return None
        e = d / D
        n = np.cross(self.h1, d)
        if np.linalg.norm(n) < 1e-12:  # O4 on axis 1: the shoulder singularity (any plane): skip
            return None
        side = _unit(np.cross(n, e))  # in the plane, normal to S->O4
        x = (self.L1 ** 2 - self.L2 ** 2 + D ** 2) / (2 * D)
        y = np.sqrt(max(self.L1 ** 2 - x ** 2, 0.0))
        return self.S + x * e + y * side, self.S + x * e - y * side

    def f(self, q, T, branch):
        W, a6, u, v = self._circle(T)
        a5 = np.cos(q) * u + np.sin(q) * v
        O4 = W + self.c * a5
        E = self._elbows(O4)
        if E is None:
            return np.nan
        return float(np.dot(_unit(O4 - E[branch]), a5))

    # ---- solutions ------------------------------------------------------------------------------------------------
    def f_all(self, qs, T):
        """f for many q at once: (2, n) for the up and down elbows; NaN where O4 is out of reach."""
        W, a6, u, v = self._circle(T)
        a5 = np.cos(qs)[:, None] * u + np.sin(qs)[:, None] * v
        O4 = W + self.c * a5
        d = O4 - self.S
        D = np.linalg.norm(d, axis=1)
        e = d / D[:, None]
        n = np.cross(self.h1, d)
        side = np.cross(n, e)
        side /= np.linalg.norm(side, axis=1)[:, None]
        x = (self.L1 ** 2 - self.L2 ** 2 + D ** 2) / (2 * D)
        y2 = self.L1 ** 2 - x ** 2
        reach = (D <= self.L1 + self.L2) & (D >= abs(self.L1 - self.L2)) & (y2 >= -1e-15)
        y = np.sqrt(np.clip(y2, 0, None))
        out = np.full((2, len(qs)), np.nan)
        for b, sgn in ((0, 1.0), (1, -1.0)):
            E = self.S + x[:, None] * e + sgn * y[:, None] * side
            f = np.einsum("ij,ij->i", (O4 - E) / np.linalg.norm(O4 - E, axis=1)[:, None], a5)
            out[b] = np.where(reach, f, np.nan)
        return out

    def roots(self, T) -> list[tuple[float, int]]:
        from scipy.optimize import brentq

        qs = np.linspace(0, 2 * np.pi, SAMPLES + 1)
        vals = self.f_all(qs, T)
        out = []
        for branch in (0, 1):
            fv = vals[branch]
            for k in range(SAMPLES):
                a, b, qa, qb = fv[k], fv[k + 1], qs[k], qs[k + 1]
                if np.isnan(a) and np.isnan(b):
                    continue
                if np.isnan(a) or np.isnan(b):
                    # the reach boundary is inside: bisect to it (the two elbows meet there, the arm stretched)
                    good, bad = (qa, qb) if not np.isnan(a) else (qb, qa)
                    for _ in range(60):
                        mid = (good + bad) / 2
                        if np.isnan(self.f(mid, T, branch)):
                            bad = mid
                        else:
                            good = mid
                    fg, fe = self.f(qa if not np.isnan(a) else qb, T, branch), self.f(good, T, branch)
                    if abs(fe) < 1e-9:
                        out.append((good, branch))
                    elif fg * fe < 0:
                        lo, hi = sorted((qa if not np.isnan(a) else qb, good))
                        out.append((brentq(self.f, lo, hi, args=(T, branch), xtol=1e-14), branch))
                    continue
                if a == 0.0:
                    out.append((qa, branch))
                elif a * b < 0:
                    out.append((brentq(self.f, qa, qb, args=(T, branch), xtol=1e-14), branch))
        return out

    def _axes(self, values):
        """Axis points and directions of the chain at these values (root frame)."""
        k, pin = self.kin, self.kin.pin
        data = k.model.createData()
        pin.forwardKinematics(k.model, data, k.q_of(values))
        pts, dirs = [], []
        for n, h0, p0 in zip(self.joints, self.d.H, self.d.P):
            oMi = data.oMi[k.model.getJointId(n)]
            # the axis is fixed in the joint's own frame: carry its zero-pose direction and point
            pts.append(oMi.translation)
            dirs.append(oMi.rotation @ self._local_axis(n))
        pin.updateFramePlacements(k.model, data)
        return pts, dirs, data.oMf[k.frame_id(self.d.frame)].homogeneous

    def _local_axis(self, n):
        jm = self.kin.model.joints[self.kin.model.getJointId(n)]
        short = jm.shortname()
        if "Unaligned" in short:
            return np.asarray(jm.extract().axis, float)
        return np.asarray({"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}.get(short[-1], [0, 0, 1]), float)

    def solve(self, T) -> list[dict]:
        T = np.asarray(T, float)
        W, a6, u, v = self._circle(T)
        sols = []
        for q, branch in self.roots(T):
            a5 = np.cos(q) * u + np.sin(q) * v
            O4 = W + self.c * a5
            E = self._elbows(O4)[branch]
            for flip in (0.0, np.pi):  # joint 1 facing O4, or turned away (the arm reaches over)
                vals = {n: 0.0 for n in self.joints}
                j1, j2, j3, j4, j5, j6 = self.joints
                pts, dirs, _ = self._axes(vals)
                # joint 1: the arm plane through O4 (the plane's normal is axis 2)
                vals[j1] = _angle(np.cross(dirs[1], self.h1), np.cross(dirs[1], self.h1), self.h1)  # 0
                target_n = _unit(np.cross(self.h1, O4 - self.S))
                vals[j1] = _angle(dirs[1], target_n, self.h1) + flip
                pts, dirs, _ = self._axes(vals)
                vals[j2] = _angle(pts[2] - self.S, E - self.S, dirs[1])  # the elbow to E
                pts, dirs, _ = self._axes(vals)
                O4_now = _meet(pts[3], dirs[3], pts[4], dirs[4])
                vals[j3] = _angle(O4_now - pts[2], O4 - pts[2], dirs[2])  # the forearm to O4
                pts, dirs, _ = self._axes(vals)
                vals[j4] = _angle(dirs[4], a5, dirs[3])  # axis 5 to a5
                pts, dirs, _ = self._axes(vals)
                vals[j5] = _angle(dirs[5], a6, dirs[4])  # axis 6 to a6
                pts, dirs, Tf = self._axes(vals)
                vals[j6] = _angle(Tf[:3, 0], T[:3, 0], dirs[5])  # the tool's x about axis 6
                if abs(np.dot(Tf[:3, 0], dirs[5])) > 0.9:  # tool x along axis 6: use y instead
                    vals[j6] = _angle(Tf[:3, 1], T[:3, 1], dirs[5])
                sols.append([vals[n] for n in self.joints])
        return sols


# ---- the solver contract (studio/ik_plugins.py) --------------------------------------------------------------------
_cache: dict = {}


def solve(problem):
    """Every solution, as the analytical solver gives it for a CRX-type arm (this file is what it calls)."""
    from studio.arm_design import ArmDesign

    key = (id(problem.kin), problem.frame)
    hit = _cache.get(key)
    if hit is None or hit[0] is not problem.kin:
        try:
            hit = _cache[key] = (problem.kin, OffsetWrist(ArmDesign(problem.kin, problem.frame)))
        except ValueError as e:  # not this layout
            print(f"not an offset-wrist arm: {e}")
            hit = _cache[key] = (problem.kin, None)
    ow = hit[1]
    if ow is None:
        return None
    sols = ow.solve(problem.target)
    problem.info.update(method="1-D search", roots=len(sols) // 2)
    print(f"{len(sols) // 2} roots of f(q) -> {len(sols)} candidate solutions")
    return [np.asarray(q, float) for q in sols]
