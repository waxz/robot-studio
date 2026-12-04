# Robot Studio

A local web application for robot models and simulation scenes. Without any simulator it loads URDF and xacro robots
(ROS packages resolved without ROS), moves their joints with a collision check, and checks their physical properties;
MuJoCo or Isaac Sim, when installed, add physics. `studio check` validates models from the command line, and
`studio doctor` checks the machine and the installed software.

Status: M0–M2 and the simulator-free core. Design: [docs/design.md](docs/design.md).

## Check a robot model (no simulator)

```bash
studio check path/to/robot.urdf
studio check ur_description/urdf/ur.urdf.xacro --arg ur_type:=ur5e --arg name:=ur   # xacro arguments
studio check robot.urdf --mirror-frame base --html report.html --json                 # symmetry, reports
studio serve --robot ur_description/urdf/ur.urdf.xacro --arg ur_type:=ur5e --arg name:=ur
```

ROS packages (`package://`, `$(find ...)`) are found in the model's own repository or workspace, then in
`ROS_PACKAGE_PATH` / `AMENT_PREFIX_PATH`, then in `--package-path DIR` or `[ros] package_paths` in studio.toml. Exit
code 1 when a model has errors. `tools/validate_models.py` clones 14 open-source models from GitHub and checks them
(results in docs/design.md, 3.11).

## Install (M0)

```bash
uv venv --python 3.12 ~/.venv-studio          # keep venvs on ext4, not on the NTFS disk
uv pip install --python ~/.venv-studio/bin/python -e ".[dev]"
~/.venv-studio/bin/studio config init          # writes ~/.config/robot_studio/studio.toml
# optional, for physics: set python = ".../bin/python" for each simulator venv (MuJoCo, Isaac)
~/.venv-studio/bin/studio doctor               # add --json, -v, --only mujoco, --no-import
~/.venv-studio/bin/studio doctor --smoke       # also run a small simulation in each simulator
~/.venv-studio/bin/studio doctor --gif         # ... and render it to ~/.cache/robot_studio/doctor/*.gif
~/.venv-studio/bin/python -m pytest -q         # smoke tests
```

`studio doctor` exits with 1 if any check fails. The version and install rules are in
`studio/doctor/rules/default.yaml`; use `--rules` to try another file.

## Run the studio on a workspace

```bash
~/.venv-studio/bin/studio serve examples                      # a workspace: switch between its projects in the UI
~/.venv-studio/bin/studio serve examples --project industrial_arms
~/.venv-studio/bin/studio serve examples/anymal_d             # a project; its parent folder is the workspace
~/.venv-studio/bin/studio serve                               # the workspaces in studio.toml ([server] workspaces)
~/.venv-studio/bin/studio projects examples                   # list the projects
~/.venv-studio/bin/studio serve --robot path/to/robot.urdf    # one robot on a ground plane, no project
```

Robot models live in the workspace's robot library, `robots/` (one folder per model, optional `robot.yaml`), and
projects share them as `asset: lib://NAME`: `studio robots examples` lists them, the Project tab's "Robot…" button
adds one. Put a model into a library with `tools/vendor_model.py SOURCE WORKSPACE/robots/NAME`.

Click the project name in the top bar to switch project or create a new one in the workspace. The studio reopens the
project you used last in that workspace.

Open http://127.0.0.1:8090: the 3D view on the left, the studio panel (explorer, details, checks, scene, physics) on
the right. One port: the 3D view is served under /viser/ (from another machine: `ssh -L 8090:127.0.0.1:8090 w1`).
The project's `simulator` picks the backend: `builtin` (default; plain Python in the studio's own venv: kinematics,
collision check, checks, no physics), `mujoco` or `isaac` (started with the interpreter set in `studio.toml`; physics).
The panel shows the compiled mass of each robot against its file, warnings, joints and the body tree. "Reload"
re-reads the file after you edit it. Worker logs: `~/.cache/robot_studio/workers/<backend>.log`.

## Kinematics (Pinocchio)

The Kinematics tab: degrees of freedom, the Jacobian of a chosen link (heatmap, singular values, rank,
manipulability, condition number, singularities and the directions they lose), inverse kinematics to a typed target
or to a handle dragged in the 3D view (position only or with orientation, within the joint limits, optionally with the
collision check), and Pinocchio's gravity torques. Needs `pin` (installed with the studio).

## Your own IK solver

In the Kinematics tab, "New solver…" writes `WORKSPACE/ik_solvers/<name>.py` from the example (damped least
squares); edit `solve(problem)`, save, then "Solve and move" or "Benchmark" (30 random reachable targets). The studio
checks every returned solution with Pinocchio and shows the error, the time, and what your solver printed. The
contract and the helpers (`fk`, `jacobian`, `error`, `axes`, ...) are in `studio/ik_plugins.py`; the examples in
`studio/ik_solvers/`.

How to design one, numerical or analytical, from the robot's geometry (including the FANUC LR Mate's spherical
wrist and the CRX's offset wrist): [docs/ik_solver_guide.md](docs/ik_solver_guide.md).

## Industrial arms (arm design)

```bash
~/.venv-studio/bin/studio serve examples/industrial_arms     # FANUC, ABB, KUKA, UR5e, Franka FR3 in one world
```

Kinematics tab: "Arm design" shows an arm's joint axes (parallel, intersecting, offsets), DH parameters, wrist, and
whether its IK has a closed form; "all analytical solutions" lists every configuration for a target; "Compare arms"
runs the same IK benchmark on every arm. Bring other models in with `tools/vendor_model.py`.

## Edit a project (M2)

The Project tab edits the project file: add boxes, spheres, cylinders, capsules, stairs, ramps, walls, robots and a
ground; change an element's pose, size, mass, colour and friction, or a generator's numbers; set the physics for the
active simulator; switch simulator. Drag the handle on a selected element in the 3D view to move it. Undo and redo
(Ctrl+Z, Ctrl+Shift+Z), Save (Ctrl+S), Save as, Open. Every edit rebuilds the scene; the file changes only on save.

Screenshot without a display (needs the `visual` extra and `python -m playwright install chromium`):
`~/.venv-studio/bin/python tools/screenshot.py examples/anymal_d /tmp/anymal.png`
