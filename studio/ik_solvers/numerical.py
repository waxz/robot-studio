"""Built-in IK solver: damped least squares with seeded restarts (the studio's "numerical" solver).

The reference for your own solvers: the same contract as the examples and as yours (studio/ik_plugins.py),
`solve(problem) -> joint vector | list | None`, using only the problem's helpers. One solution: from the seed (the
current joint values); if that does not reach the target (a local minimum, a joint limit), more starts from random
values within the limits, seeded, so the same call gives the same answer. Among the reached results, the one nearest
the seed wins.

Options (problem.options): "restarts" (default 12; dragging the 3D target asks for 0, so the arm follows smoothly),
"iterations" (300). It reports problem.info["iterations"] and ["starts"].
"""

import numpy as np

NAME = "Numerical: damped least squares"
ID = "num"            # the built-in solvers have short ids the panel and API use
KIND = "builtin"
DESCRIPTION = "one solution, from the current pose; restarts from random poses when it gets stuck"

DAMPING = 1e-3        # lambda^2; grows with the error (Levenberg-Marquardt style)
MAX_STEP = 0.5        # rad or m per iteration


def descend(problem, q, iterations):
    """One run: q <- q + J^T (J J^T + lambda^2 I)^-1 e, clipped into the limits. Returns the best point seen."""
    rows = slice(0, 6) if problem.orientation else slice(0, 3)
    best = None
    for it in range(iterations + 1):
        e = problem.error(q)
        pos, rot = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
        if best is None or pos + 0.1 * rot < best[1] + 0.1 * best[2]:
            best = (q.copy(), pos, rot, it)
        if (pos < problem.tol_pos and rot < problem.tol_rot) or it == iterations:
            break
        J, e = problem.jacobian(q)[rows], e[rows]
        lam = DAMPING + 0.01 * float(e @ e)
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(J.shape[0]), e)
        dq *= min(1.0, MAX_STEP / (np.abs(dq).max() + 1e-12))
        q = problem.clip(q + dq)
    return best


def reached(r, problem):
    return r[1] < problem.tol_pos and (not problem.orientation or r[2] < problem.tol_rot)


def solve(problem):
    restarts = int(problem.options.get("restarts", 12))
    iterations = int(problem.options.get("iterations", 300))
    rng = np.random.default_rng(0)
    results = [descend(problem, problem.seed.copy(), iterations)]
    while not reached(results[-1], problem) and len(results) <= restarts:
        results.append(descend(problem, problem.random(rng), iterations))
    done = [r for r in results if reached(r, problem)]
    best = min(done, key=lambda r: float(np.sum((r[0] - problem.seed) ** 2))) if done else \
        min(results, key=lambda r: r[1] + 0.1 * r[2])
    problem.info.update(iterations=best[3], starts=len(results))
    print(f"{len(results)} start(s), {best[3]} iterations, position error {best[1] * 1000:.4f} mm")
    return best[0]
