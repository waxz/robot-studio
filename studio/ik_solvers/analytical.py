"""Built-in IK solver: every exact solution (the studio's "all analytical solutions").

The same contract as every solver (studio/ik_plugins.py). It uses the arm's geometry (studio/arm_design.py): a
closed form by subproblem decomposition (EAIK: industrial arms with a spherical wrist, UR's three parallel axes;
7-axis arms with one joint held and swept), or the 1-D search for an offset wrist (FANUC CRX). Joints with more than
a turn of range are wrapped into their limits. An arm without either has no analytical solution: use the numerical
solver. It reports problem.info["family"] and ["method"].
"""

NAME = "All analytical solutions"
ID = "all"
KIND = "builtin"
DESCRIPTION = "every exact configuration: closed form (EAIK) or the CRX 1-D search"

_designs: dict = {}  # (kinematics, frame) -> ArmDesign: the geometry is analysed once


def design(problem):
    from studio.arm_design import ArmDesign

    key = (id(problem.kin), problem.frame)
    hit = _designs.get(key)
    if hit is None or hit[0] is not problem.kin:
        hit = _designs[key] = (problem.kin, ArmDesign(problem.kin, problem.frame))
    return hit[1]


def solve(problem):
    d = design(problem)
    fam = d.family()
    problem.info.update(family=fam["family"], method=fam["solver"])
    if not fam["solver"]:
        print(f"no analytical solution for this arm ({fam['family']}): use the numerical solver")
        return None
    sols = d.solve_all(problem.target, problem.values(problem.seed))
    exact = [s for s in sols if s["exact"]]
    print(f"{fam['solver']} ({fam['family']}): {len(exact)} exact solutions, "
          f"{sum(s['within_limits'] for s in exact)} within the limits")
    return [s["values"] for s in exact]
