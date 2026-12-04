# Designing and implementing an IK solver

How to go from a robot model to an inverse-kinematics solver: what to read in the mechanical design and the URDF,
how to choose between a numerical and an analytical solver, how to write each, the special cases of industrial
arms (FANUC LR Mate and its kin) and of the FANUC CRX, and how to check the result. Every solver mentioned here is a
file in `studio/ik_solvers/`, written to the same contract as your own (section 8), so the code is the reference.

| File | What it is |
|---|---|
| `studio/ik_solvers/numerical.py` (`num`) | the studio's damped least squares with restarts: any arm, one solution |
| `studio/ik_solvers/analytical.py` (`all`) | every exact solution: closed form (EAIK) or the 1-D search, chosen from the geometry |
| `studio/ik_solvers/offset_wrist.py` (`crx`) | the 1-D search for an offset wrist (FANUC CRX), all solutions |
| `studio/ik_solvers/spherical_wrist_example.py` | a readable closed form for industrial arms (section 4), from the axes |
| `studio/ik_solvers/dls_example.py`, `ccd_example.py` | small numerical examples to copy |

## 1. The problem

Given a target pose `T` (position and orientation of a chosen link, the tool or flange, in the robot's base frame),
find joint values `q` with `FK(q) = T`, inside the joint limits. Things that make it hard:

- **Several solutions.** A 6-axis arm has up to 8 (industrial layout), 16 (a general 6R arm), or a continuous family
  (7 axes). Which one you want depends on the task: the one nearest the current pose, a given configuration
  (elbow up, wrist not flipped), one that avoids collisions.
- **None.** The target is out of reach, or only reachable outside the joint limits.
- **Singularities.** Where the arm loses a direction of motion (arm stretched, two wrist axes aligned), a numerical
  solver crawls and a closed form has a free angle.
- **Units and frames.** The pose of which link, in which frame, with which tool offset; angles in which convention.

Error measures (used everywhere in the studio): position error `|p_target - p|` in m, rotation error the angle of
`R_target R^T` (`log3`) in rad. "Reached" in the studio: 0.1 mm and 1e-3 rad.

## 2. Read the mechanical design (before writing anything)

The geometry of the joint axes decides which solver is possible. Get it from the model, not from memory; the
studio's Kinematics tab, "Arm design" card, does each step below (code: `studio/arm_design.py`).

1. **The chain.** The joints between the base and the tool link: how many move (6 or 7?), their types (hinge,
   slide, continuous), mimic joints (fingers), fixed joints in between (they only add offsets).
2. **The axis lines at the zero pose.** For every joint, a point and a unit direction in the base frame
   (Pinocchio: `data.oMi[j]` and the joint's local axis). Everything else follows from these lines.
3. **Relations between neighbouring axes.** Parallel (and how far apart), intersecting (and at what angle), or
   skew (the length of the common normal, an offset). The table in the Arm design card.
4. **The wrist.** Do axes 4, 5, 6 meet in one point? Measure the smallest distance from one point to all three
   lines: 0 means a spherical wrist; the FANUC CRX's three wrist axes miss a common point by 75 mm (their pairwise
   intersections are 150 mm apart along axis 5).
5. **DH parameters from the lines** (modified/Craig: `a`, `alpha`, `d`, `theta offset`). Compare them with the
   maker's catalogue: it catches a wrong URDF before you debug a solver. Recovered by the studio from the URDFs:

   | Arm | a1 | a2 | a3 | d4 | d5 | d6 | wrist |
   |---|---:|---:|---:|---:|---:|---:|---|
   | FANUC LR Mate 200iD | 50 | 330 | 35 | 335 | 0 | 80 | spherical |
   | ABB IRB 1200-5/0.9 | 0 | 448 | 42 | 451 | 0 | 82 | spherical |
   | KUKA KR 6 R900 | 25 | 455 | 35 | 420 | 0 | 80 | spherical |
   | UR5e | 0 | 425 | 392.2 | 133.3 | 99.7 | 99.6 | offset (axes 2, 3, 4 parallel) |
   | FANUC CRX-10iA | 0 | 540 | 0 | 540 | 150 | 160 | offset (axes 2, 3 parallel) |

   (mm; the industrial values equal the published ones.)
6. **Joint limits.** Ranges over 360 degrees (FANUC J6: +-360) mean one pose has two joint values; a closed form
   returns one and must wrap into the limits (section 4.4).
7. **Conventions** to check against the controller or catalogue you compare with:
   - **The zero pose.** The URDF's zero may differ from the controller's (an offset per joint).
   - **FANUC's J2/J3 coupling.** The controller measures J3 from the horizontal, not from the upper arm: J3 = 0
     means a horizontal forearm whatever J2 is. The URDFs (ROS-Industrial and FANUC's own) use the relative angle,
     so controller J3 = URDF J3 + J2 (with the URDF's signs). The LR Mate's catalogue J3 range (420 degrees) is in
     the controller's convention; the URDF allows -70 to 205.
   - **The tool frame.** FANUC's controller: z forward, x up; ROS-Industrial's `tool0` and FANUC's URDF `ee_link`
     follow their own; give your solver the frame you will command and measure.
   - **Directions of rotation.** An axis listed as `-y` in the URDF turns the other way from the catalogue's
     arrow.
8. **The catalogue's numbers.** Reach, motion ranges, speeds: the operating-space card and the Checks tab's joint
   limits compare them (LR Mate: reach 717 mm, 617 behind, 997 mm up, 277 below the base; J1 340 degrees, J2 245...).

## 3. Choose the method from the geometry

| Geometry | Method | Solutions | Examples |
|---|---|---|---|
| spherical wrist, axes 2 and 3 parallel (Pieper) | closed form | up to 8 | FANUC LR Mate / M-10, ABB IRB, KUKA KR |
| no spherical wrist, axes 2, 3, 4 parallel | closed form | up to 8 | UR3e-UR30, Doosan, ... |
| offset wrist (4 meets 5, 5 meets 6, apart), 2 and 3 parallel | 1-D search + closed form | up to 16 | FANUC CRX |
| 7 axes | hold one joint, sweep it, closed form for the other 6 | a family | Franka FR3, KUKA iiwa |
| general 6R (no such structure) | numerical, or a 16th-degree polynomial / homotopy | up to 16 | custom arms |
| fewer than 6 axes for the frame (a 3-joint leg) | position only (numerical or closed form) | finite | quadruped feet |

`analytical.py` makes this choice with EAIK (subproblem decomposition: it recognises the families above) and falls
back to `offset_wrist.py` for the CRX layout. A numerical solver works for all of them, one solution at a time.

## 4. Analytical: the industrial arm (spherical wrist, Pieper)

Reference code: `studio/ik_solvers/spherical_wrist_example.py`. It uses only the axis lines and geometric
subproblems (Paden-Kahan), so the same code fits every arm of the layout; it gives the same solutions as EAIK on
the LR Mate, ABB IRB 1200 and KUKA KR 6 (30 of 30 random targets each).

### 4.1 Why it decouples

When axes 4, 5, 6 meet in one point W (the wrist centre), turning joints 4-6 does not move W. So W's position
depends on joints 1-3 only, and the tool's orientation is joints 1-3 followed by a three-axis rotation (an Euler-angle
set) about W. Six unknowns become two problems of three.

### 4.2 The steps (LR Mate 200iD numbers)

1. **The wrist centre.** W = p_target - R_target w, with w the fixed vector from the tool to W in the tool frame
   (LR Mate: 80 mm along the tool axis, d6).
2. **Joint 1.** The arm (axes 2, 3 and W) lies in a vertical plane through axis 1, so q1 turns that plane through W:
   q1 = atan2 of W's horizontal direction, or q1 + 180 degrees (the arm reaching over its own back). A sideways
   offset between axis 1 and the arm plane would make this a circle tangent problem; these arms have none (the
   shoulder offset a1 = 50 mm is along the arm, in the plane).
3. **Joint 3 (elbow).** Turning about axis 2 keeps the distance from axis 2's point S to W, so the elbow alone must
   make |S W| right: a triangle with sides a2 = 330 mm (upper arm) and the forearm from the elbow axis to W,
   sqrt(a3^2 + d4^2) = sqrt(35^2 + 335^2) = 336.8 mm, at a fixed angle atan(a3 / d4) from the forearm's direction.
   Cosine law, two answers: elbow up and elbow down (subproblem 3). No answer: W is out of reach.
4. **Joint 2.** Swing the arm about axis 2 so the elbow's W lands on the target W (subproblem 1).
5. **Joints 4 and 5.** With joints 1-3 known, axis 4 is fixed; turn axis 6 onto the target's axis 6 by a rotation
   about axis 4 then axis 5 (subproblem 2): two answers, the wrist flip (q5 and -q5).
6. **Joint 6.** Turn the tool about axis 6 onto the target's x axis (subproblem 1).

2 (shoulder) x 2 (elbow) x 2 (wrist) = **8 solutions**, the configurations a FANUC controller names with its
configuration string: Front/Back (joint 1), Up/Down (elbow), Flip/No flip (wrist), plus turn numbers for joints whose
range exceeds a turn.

### 4.3 The subproblems

All rotate vectors about known unit axes (`k`); they are the whole toolbox of the closed forms:

- **Subproblem 1**: the angle about `k` turning `u` onto `v`: `atan2(k . (u' x v'), u' . v')` with `u'`, `v'` the parts
  normal to `k`.
- **Subproblem 2**: angles `t1, t2` with `R(k1, t1) R(k2, t2) u = v` (two axes through one point): the intermediate
  vector `z = alpha k1 + beta k2 +- gamma (k1 x k2)`, then subproblem 1 twice. Zero, one or two answers.
- **Subproblem 3**: the angle about `k` putting a point at distance `d` from another: the cosine law in the plane
  normal to `k`, `theta0 +- acos(...)`. Zero, one or two answers.

### 4.4 Details that bite

- **Singular cases.** q5 = 0 (axes 4 and 6 aligned): only q4 + q6 is determined; subproblem 2 returns one answer.
  W on axis 1: q1 is free. Arm stretched: the two elbow answers coincide.
- **Wrapping.** Normalise each angle to (-pi, pi], then shift by +-2 pi into the limits where possible; otherwise two
  correct answers (J1 = 3.27 and -3.01 rad) look different and outside-limits checks go wrong. Joints with more than
  a turn of range have a second valid value (FANUC J6 +-360 degrees).
- **Check everything with forward kinematics.** A branch can be geometrically valid but miss by a sign in one step.

## 5. Analytical: the FANUC CRX (offset wrist)

Reference code: `studio/ik_solvers/offset_wrist.py` (id `crx`), after Abbes and Poisson, "Geometric Approach for
Inverse Kinematics of the FANUC CRX Collaborative Robot", Robotics 13(6) 91, 2024; the same idea as
github.com/danielcranston/crx_kinematics.

### 5.1 The geometry (CRX-10iA, from FANUC's URDF)

Axis 1 meets axis 2; **axes 2 and 3 are parallel**, 540 mm apart (upper arm); axis 4 meets axis 3 (the elbow) and
runs 540 mm along the forearm; **axis 4 meets axis 5 at right angles at O4, axis 5 meets axis 6 at right angles at W,
and O4 and W are 150 mm apart along axis 5** (d5); the tool is 160 mm further along axis 6. The wrist centre the
industrial method needs does not exist: W depends on joint 4 as well, and the problem does not split.

### 5.2 Reduce to one angle

- W and axis 6 follow from the target (as in 4.2.1).
- Axis 5 is perpendicular to axis 6, so its direction is a5(q) = cos q u + sin q v for unit vectors u, v normal to
  axis 6: **one unknown angle q**. Then O4(q) = W + c a5(q), c = -150 mm: a circle around W.
- For each q, joints 1-3 must place O4: the arm plane through axis 1 and O4, the elbow E closing the triangle
  shoulder - E - O4 (540 and 540 mm) in two ways (up, down).
- But axis 4 (the forearm, E -> O4) must be perpendicular to axis 5. So a solution is a root of
  **f(q) = (O4 - E) / |O4 - E| . a5(q) = 0**, for the up and the down elbow.

### 5.3 Solve it

1. Sample f over q in [0, 2 pi) (720 samples per branch, vectorised), find the sign changes, refine each with Brent's
   method. Where O4 leaves the reach (the arm would have to stretch further), f is undefined: bisect to the reach
   boundary and check for a root just inside it. (Without this, configurations with the elbow nearly straight were
   missed: 1 target in 30 before the fix, 0 of 200 after.)
2. Each root and elbow branch gives joints 1-6 by turning one axis at a time (subproblem 1): joint 1 the arm plane
   (and joint 1 + 180 degrees), joint 2 the elbow onto E, joint 3 the forearm onto O4, joint 4 axis 5 onto a5(q),
   joint 5 axis 6 onto the target's, joint 6 the tool about it.
3. Up to 8 roots x 2 = **16 solutions**; observed 4, 8 or 12 (on 12, 178 and 10 of 200 random targets), as Abbes
   and Poisson report (0, 4, 8, 12, 16). FANUC's Roboguide offers 8 of the 16; the controller distinguishes the rest
   with extra ("dual") configuration flags (third-party documentation; not verified).
4. Speed: about 14 ms in Python here (Pinocchio calls while recovering the angles dominate), about 50 us in C++
   (crx_kinematics). Not closed form, but deterministic and complete: every solution, every time.

### 5.4 What is not the cause

A common write-up says the CRX has perpendicular axes 2 and 3; it does not (they are parallel, like the LR Mate's).
What differs from UR is axis 4: perpendicular to axis 3 on the CRX, parallel on UR (UR's three parallel axes keep a
closed form). A non-zero d6 does not break a spherical wrist either (the LR Mate has 80 mm); d5 does.

## 6. Numerical solvers

Reference code: `studio/ik_solvers/numerical.py` (the studio's built-in), `dls_example.py`, `ccd_example.py`.

### 6.1 Damped least squares (Levenberg-Marquardt)

    e = [p_target - p ; log3(R_target R^T)]          the 6-d error (world-aligned)
    J = d(position, orientation) / dq                 6 x n, the same frame as e (Pinocchio LOCAL_WORLD_ALIGNED)
    dq = J^T (J J^T + lambda^2 I)^-1 e                the damped step
    q  <- clip(q + step * dq)

- **The Jacobian must match the error**: both at the frame's origin, both in world axes. A mismatch converges
  slowly or not at all.
- **Damping.** lambda^2 keeps the step bounded near singularities; the studio's solver grows it with the error
  (`1e-3 + 0.01 |e|^2`), large far away (gradient-like), small near the target (Newton-like).
- **Step limit.** At most 0.5 rad (or m) per iteration: no jumps across the workspace.
- **Joint limits.** Clipping after each step is simple and works; a joint stuck at its limit can trap the solver
  (restarts help), or use a null-space or bounded least-squares step.
- **Position only.** Use the first three rows of `J` and `e` (feet of a 3-joint leg, a tool whose orientation is free).
- **Convergence test.** Both errors under their tolerance; keep the best iterate seen (the last one may be worse).

### 6.2 Restarts and choosing a solution

A local method finds the solution its start leads to, or a local minimum. The studio's solver starts at the current
pose (continuity: the nearest solution), then from up to 12 seeded random poses within the limits, and among the
solutions reached returns the one nearest the start. On random reachable targets: 97-100 % success, median 1-3 ms,
the slowest a few hundred ms (the restarts). While the 3D target is dragged it runs without restarts, so the arm
moves smoothly and never jumps to another configuration.

### 6.3 Other numerical methods

- **Jacobian transpose** (`dq = alpha J^T e`): no inverse, slow, robust.
- **Cyclic coordinate descent** (`ccd_example.py`): turn each joint in turn toward the target, tip to base;
  geometric, no Jacobian; position only, slow on long chains.
- **Optimisation** (SQP, as TRAC-IK combines with Newton): constraints (limits, collisions) and secondary goals.
- **Learned seeds** (IKFlow and others): a network proposes starts, a numerical step refines; on their own,
  learned solvers are mm-level, not exact.

## 7. Redundant arms (7 axes)

The solutions form a family. Hold one joint (for the Franka FR3, joint 7, as in Franka's own analytical IK), and the
other six have a closed form (EAIK: a spherical shoulder); sweep the held joint over its range (24 values in the
studio) to see the family (about 76 solutions per target on random targets, about 20 within the limits). A numerical
solver picks one member, the one its start leads to; choose the held value, or add a secondary goal (elbow position,
distance from limits, obstacles) to choose on purpose.

## 8. Write your solver in the studio

    NAME = "My solver"
    DESCRIPTION = "one line"

    def solve(problem):
        q = problem.seed.copy()        # current joint values, chain order
        ...
        return q                       # one solution, a list of them, a {joint: value} dict, or None

`problem` (root frame, chain order): `joints`, `lower`, `upper`, `limited`, `seed`, `target`, `orientation`,
`tol_pos`, `tol_rot`, `fk(q)`, `jacobian(q)`, `error(q)`, `axes(q)` (axis lines, for geometric solvers),
`clip(q)`, `random(rng)`, `options` (e.g. `{"restarts": 0}` while dragging), `info` (fill it: iterations, method),
`kin` and `frame` (the Pinocchio model, for anything else). The full description is at the top of
`studio/ik_plugins.py`.

Workflow: Kinematics tab, solver menu, "New solver..." (copies `dls_example.py` into the workspace's `ik_solvers/`),
edit, save (reloaded), "Solve and move" (one target: every returned solution verified, the time, fk and jacobian call
counts, what you printed, any traceback), "Benchmark" (30 random reachable targets from the zero pose: success,
median and slowest time, error), and the 3D target (drag it: your solver runs at each step).

## 9. Verify

- **Forward kinematics** of every returned solution against the target (the studio does it for every solver).
- **Joint limits**, after wrapping (4.4).
- **Random reachable targets** (forward kinematics of random joint values within the limits): the generating
  configuration must be among an analytical solver's solutions (tested for the spherical-wrist example and the CRX
  search, modulo whole turns), and a numerical solver must reach nearly all.
- **Against another solver**: the same solution set as EAIK (the spherical-wrist example: 30 of 30 on three arms);
  numerical against analytical on the same targets ("Compare arms").
- **Special poses**: singular configurations, the reach boundary (arm stretched), joint limits, multi-turn joints.
- **Against the real robot**: the model, not the solver, sets the accuracy there. Industrial repeatability is
  0.01-0.04 mm; absolute accuracy, uncalibrated, about 0.5-1 mm (calibration brings it to about 0.1-0.5 mm). A
  calibrated model's wrist axes no longer meet exactly, so controllers refine the nominal closed form numerically.

## References

- D. L. Pieper, The kinematics of manipulators under computer control, Stanford, 1968 (the spherical-wrist split).
- B. Paden, Kinematics and control of robot manipulators, Berkeley, 1985 (subproblems); A. J. Elias, J. T. Wen,
  IK-Geo, 2022; D. Ostermeier et al., EAIK, 2024 (subproblem decomposition, the families above).
- M. Abbes, G. Poisson, Geometric Approach for Inverse Kinematics of the FANUC CRX Collaborative Robot, Robotics
  13(6) 91, 2024; github.com/danielcranston/crx_kinematics.
- P. Beeson, B. Ames, TRAC-IK, Humanoids 2015 (numerical success rates, KDL against SQP).
- docs/design.md 3.12-3.14 (the studio's kinematics, arm design, CRX), FANUC LR Mate iD(J)-07c catalogue.
