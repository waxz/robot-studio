# Robot Studio

A local web application for building robot simulation scenes (robots, props, terrain, constraints) and running them
in one simulator at a time: MuJoCo or Isaac Sim. It also includes a `studio doctor` command that checks the machine and
the installed software.

Status: M1 (MuJoCo scene viewer) and `studio doctor`. Design: [docs/design.md](docs/design.md).

## Install (M0)

```bash
uv venv --python 3.12 ~/.venv-studio          # keep venvs on ext4, not on the NTFS disk
uv pip install --python ~/.venv-studio/bin/python -e ".[dev]"
~/.venv-studio/bin/studio config init          # writes ~/.config/robot_studio/studio.toml
# edit it: set python = ".../bin/python" for each simulator venv
~/.venv-studio/bin/studio doctor               # add --json, -v, --only mujoco, --no-import
~/.venv-studio/bin/studio doctor --smoke       # also run a small simulation in each simulator
~/.venv-studio/bin/studio doctor --gif         # ... and render it to ~/.cache/robot_studio/doctor/*.gif
~/.venv-studio/bin/python -m pytest -q         # smoke tests
```

`studio doctor` exits with 1 if any check fails. The version and install rules are in
`studio/doctor/rules/default.yaml`; use `--rules` to try another file.

## View a robot (M1)

```bash
~/.venv-studio/bin/studio serve examples/anymal_d            # ANYmal D + Boxi, URDF and meshes included
~/.venv-studio/bin/studio serve --robot path/to/robot.urdf   # one robot on a ground plane, no project
```

Open http://127.0.0.1:8090: the 3D view on the left, the studio panel (explorer, details, checks, scene, physics) on
the right. One port: the 3D view is served under /viser/ (from another machine: `ssh -L 8090:127.0.0.1:8090 w1`). The studio starts the simulator
worker with the interpreter set in `studio.toml`. The panel shows the compiled mass of each robot against its file,
warnings, joint sliders (kinematics only) and the body tree. "Reload project" re-reads the file after you edit it.
Worker log: `~/.cache/robot_studio/workers/mujoco.log`.

## Edit a project (M2)

The Project tab edits the project file: add boxes, spheres, cylinders, capsules, stairs, ramps, walls, robots and a
ground; change an element's pose, size, mass, colour and friction, or a generator's numbers; set the physics for the
active simulator; switch simulator. Drag the handle on a selected element in the 3D view to move it. Undo and redo
(Ctrl+Z, Ctrl+Shift+Z), Save (Ctrl+S), Save as, Open. Every edit rebuilds the scene; the file changes only on save.

Screenshot without a display (needs the `visual` extra and `python -m playwright install chromium`):
`~/.venv-studio/bin/python tools/screenshot.py examples/anymal_d /tmp/anymal.png`
