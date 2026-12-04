"""Example IK solver: damped least squares (Levenberg-Marquardt) with random restarts.

Copy this file into your workspace's ik_solvers/ folder ("New solver..." in the Kinematics tab does it), rename,
edit, save: the studio reloads it and the solver menu lists it. The contract is in studio/ik_plugins.py:

    solve(problem) -> joint vector | list of joint vectors | None

Everything is in the robot's root frame; joint vectors are numpy arrays in chain order (problem.joints).
"""

import numpy as np

NAME = "Example: damped least squares"
DESCRIPTION = "Newton steps on the pose error, damped near singularities; restarts from random poses"

ITERATIONS = 150
RESTARTS = 8
DAMPING = 1e-4   # lambda^2: larger = steadier near singularities, slower convergence
MAX_STEP = 0.3   # rad (or m) per iteration


def descend(problem, q):
    """One run from q: q <- q + J^T (J J^T + lambda^2 I)^-1 e, clipped into the limits."""
    rows = slice(0, 6) if problem.orientation else slice(0, 3)   # position only: the first 3 rows
    for it in range(ITERATIONS):
        e = problem.error(q)[rows]
        if np.linalg.norm(e[:3]) < problem.tol_pos and np.linalg.norm(e[3:]) < problem.tol_rot:
            return q, it
        J = problem.jacobian(q)[rows]
        dq = J.T @ np.linalg.solve(J @ J.T + DAMPING * np.eye(J.shape[0]), e)
        dq *= min(1.0, MAX_STEP / (np.abs(dq).max() + 1e-12))       # no huge jumps
        q = problem.clip(q + dq)
    return q, ITERATIONS


def solve(problem):
    rng = np.random.default_rng(0)          # seeded: the same target gives the same answer
    q, iterations = descend(problem, problem.seed.copy())
    starts = 1
    while np.linalg.norm(problem.error(q)) > problem.tol_pos and starts <= RESTARTS:
        q, iterations = descend(problem, problem.random(rng))
        starts += 1
    print(f"{starts} start(s), {iterations} iterations in the last, |error| = {np.linalg.norm(problem.error(q)):.2e}")
    return q
