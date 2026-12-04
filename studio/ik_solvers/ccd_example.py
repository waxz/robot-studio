"""Example IK solver: cyclic coordinate descent (CCD), position only.

A geometric solver: no Jacobian, no matrix inverse. Sweep the joints from the tip to the base; turn each one so the
tool point comes as close to the target point as that single joint allows (the angle between the two points seen
around the joint axis). Repeat. Simple and robust, popular in animation; slow to converge on long chains, and it
ignores orientation (it reaches positions, not poses).

The contract is in studio/ik_plugins.py: solve(problem) -> joint vector | list | None.
"""

import numpy as np

NAME = "Example: cyclic coordinate descent (position)"
DESCRIPTION = "Turn each joint in turn toward the target; geometric, position only"

SWEEPS = 200


def solve(problem):
    q = problem.seed.copy()
    goal = problem.target[:3, 3]
    for sweep in range(SWEEPS):
        tip = problem.fk(q)[:3, 3]
        if np.linalg.norm(goal - tip) < problem.tol_pos:
            break
        for i in reversed(range(len(q))):
            points, dirs = problem.axes(q)
            p, k = points[i], dirs[i] / np.linalg.norm(dirs[i])
            tip = problem.fk(q)[:3, 3]
            a, b = tip - p, goal - p
            a, b = a - (a @ k) * k, b - (b @ k) * k      # seen along the axis
            if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
                continue
            q[i] += np.arctan2(k @ np.cross(a, b), a @ b)  # the turn that lines them up
            q = problem.clip(q)
    print(f"{sweep + 1} sweeps, distance {np.linalg.norm(goal - problem.fk(q)[:3, 3]) * 1000:.3f} mm")
    return q
