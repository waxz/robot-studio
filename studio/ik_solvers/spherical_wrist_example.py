"""Example IK solver: the closed form of an industrial 6-axis arm (FANUC LR Mate, ABB IRB, KUKA KR ...), written
from the joint axes with geometric subproblems. A worked companion to docs/ik_solver_guide.md, section 4.

The layout it needs (checked on the axes at the zero pose; studio's Arm design card shows it):
    axis 1 vertical-ish, axis 2 normal to it (a shoulder offset a1 along the arm is fine, a sideways one is not),
    axis 2 || axis 3 (a planar two-link arm), axes 4, 5, 6 meet in one point W (a spherical wrist).

Then the pose splits (Pieper, 1968):
    1. W = target position minus the fixed tool offset          W depends on joints 1-3 only
    2. joint 1: turn the arm's plane through W                   2 ways: facing W, or turned away
    3. joint 3: the elbow angle that makes |S W| right            2 ways: elbow up / down    (subproblem 3)
    4. joint 2: swing the arm about axis 2 onto W                                           (subproblem 1)
    5. joints 4, 5: turn axis 6 onto the target's axis 6          2 ways: wrist flip         (subproblem 2)
    6. joint 6: turn the tool about axis 6                                                    (subproblem 1)
    -> up to 2 x 2 x 2 = 8 exact solutions, no iteration.

Subproblems (Paden-Kahan) rotate vectors about known axes; they need no DH table, only the axis lines, so the same
code fits every arm of this layout. The studio verifies what it returns against Pinocchio.
"""

import numpy as np

NAME = "Example: spherical wrist closed form (Pieper, subproblems)"
DESCRIPTION = "industrial 6-axis arms: wrist centre, then 2 x 2 x 2 branches, exact, no iteration"


# ---- subproblems ----------------------------------------------------------------------------------------------------
def sp1(k, u, v):
    """The angle about unit axis k that turns vector u onto v (their parts normal to k)."""
    a, b = u - (u @ k) * k, v - (v @ k) * k
    return float(np.arctan2(k @ np.cross(a, b), a @ b))


def sp2(k1, k2, u, v):
    """Angles (t1, t2) with R(k1, t1) R(k2, t2) u = v, axes through one point: 0, 1 or 2 pairs."""
    c = k1 @ k2
    denom = c * c - 1.0
    if abs(denom) < 1e-12:
        return []
    alpha = (c * (k2 @ u) - k1 @ v) / denom
    beta = (c * (k1 @ v) - k2 @ u) / denom
    n = np.cross(k1, k2)
    g2 = (u @ u - alpha ** 2 - beta ** 2 - 2 * alpha * beta * c) / (n @ n)
    if g2 < -1e-9:
        return []
    out = []
    for g in ({0.0} if g2 < 1e-12 else {np.sqrt(g2), -np.sqrt(g2)}):
        z = alpha * k1 + beta * k2 + g * n
        out.append((-sp1(k1, v, z), sp1(k2, u, z)))  # R(k1, t1) z = v ; R(k2, t2) u = z
    return out


def sp3(k, c, p, q, d):
    """Angles about the axis (unit k through c) that put point p at distance d from point q: 0, 1 or 2."""
    u, v = p - c, q - c
    up, vp = u - (u @ k) * k, v - (v @ k) * k
    dp2 = d * d - (k @ (u - v)) ** 2
    nu, nv = np.linalg.norm(up), np.linalg.norm(vp)
    if dp2 < 0 or nu < 1e-12 or nv < 1e-12:
        return []
    cosphi = (nu * nu + nv * nv - dp2) / (2 * nu * nv)
    if abs(cosphi) > 1 + 1e-9:
        return []
    phi = float(np.arccos(np.clip(cosphi, -1, 1)))
    t0 = sp1(k, up, vp)
    return [t0] if phi < 1e-12 else [t0 + phi, t0 - phi]


def meet(p1, h1, p2, h2):
    """Where two lines meet (the midpoint of their common normal)."""
    w = p2 - p1
    a = np.array([[h1 @ h1, -(h1 @ h2)], [h1 @ h2, -(h2 @ h2)]])
    t1, t2 = np.linalg.solve(a, [w @ h1, w @ h2])
    return (p1 + t1 * h1 + p2 + t2 * h2) / 2


# ---- the solver -----------------------------------------------------------------------------------------------------
def solve(problem):
    if len(problem.joints) != 6:
        print("needs 6 joints")
        return None
    zero = np.zeros(6)
    P, H = problem.axes(zero)  # each axis: a point and a unit direction, root frame, zero pose
    W0 = meet(P[3], H[3], P[4], H[4])
    if np.linalg.norm(np.cross(H[1], H[2])) > 1e-6:
        print("axes 2 and 3 are not parallel: not this layout")
        return None
    miss = max(np.linalg.norm((W0 - P[k]) - ((W0 - P[k]) @ H[k]) * H[k]) for k in (3, 4, 5))
    if miss > 1e-6:
        print(f"no spherical wrist (axes 4-6 miss W by {miss * 1000:.1f} mm): not this layout")
        return None
    T0 = problem.fk(zero)
    w_tool = T0[:3, :3].T @ (W0 - T0[:3, 3])  # W in the tool frame: fixed
    a6_tool = T0[:3, :3].T @ H[5]             # axis 6 in the tool frame: fixed
    x_tool = np.array([1.0, 0, 0]) if abs(a6_tool[0]) < 0.9 else np.array([0, 1.0, 0])  # a reference not along it

    T = problem.target
    W = T[:3, :3] @ w_tool + T[:3, 3]         # 1. the wrist centre
    a6 = T[:3, :3] @ a6_tool
    h1, p1 = H[0], P[0]

    def horizontal(v):
        return v - (v @ h1) * h1

    solutions = []
    t1 = sp1(h1, horizontal(W0 - p1), horizontal(W - p1))  # 2. joint 1, and the arm turned away
    for q1 in (t1, t1 + np.pi):
        q = zero.copy()
        q[0] = q1
        P1, H1 = problem.axes(q)
        S = P1[1]                                           # a point on axis 2
        # where W sits with joints 2, 3 at zero (joint 1 applied)
        Wq = problem.fk(q)[:3, :3] @ w_tool + problem.fk(q)[:3, 3]
        # 3. elbow: turning about axis 2 keeps the distance to S (on axis 2), so joint 3 alone must make it right
        for q3 in sp3(H1[2], P1[2], Wq, S, np.linalg.norm(W - S)):
            q13 = q.copy()
            q13[2] = q3
            T13 = problem.fk(q13)
            W13 = T13[:3, :3] @ w_tool + T13[:3, 3]
            q2 = sp1(H1[1], W13 - S, W - S)                  # 4. swing onto W
            q123 = q13.copy()
            q123[1] = q2
            P3, H3 = problem.axes(q123)
            T3 = problem.fk(q123)
            a6_now = T3[:3, :3] @ a6_tool                    # axis 6 with joints 4, 5 at zero
            for q4, q5 in sp2(H3[3], H3[4], a6_now, a6):     # 5. wrist: two ways (flip)
                q5f = q123.copy()
                q5f[3], q5f[4] = q4, q5
                T5 = problem.fk(q5f)
                q5f[5] = sp1(a6, T5[:3, :3] @ x_tool, T[:3, :3] @ x_tool)  # 6. the tool about axis 6
                solutions.append(wrap(q5f, problem))
    problem.info["branches"] = len(solutions)
    print(f"{len(solutions)} branches (shoulder x elbow x wrist)")
    return solutions


def wrap(q, problem):
    """Each angle into its limits where a whole turn allows (J6 of +-360 degrees has two)."""
    q = (np.array(q, float) + np.pi) % (2 * np.pi) - np.pi  # one representative of each angle first
    for i in range(len(q)):
        for shift in (0.0, 2 * np.pi, -2 * np.pi):
            if problem.lower[i] - 1e-9 <= q[i] + shift <= problem.upper[i] + 1e-9:
                q[i] += shift
                break
    return q
