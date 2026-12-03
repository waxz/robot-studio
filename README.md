# Robot Studio

A local web application for building robot simulation scenes (robots, props, terrain, constraints) and running them
in one simulator at a time: MuJoCo or Isaac Sim. It also includes a `studio doctor` command that checks the machine and
the installed software.

Status: M0 (`studio doctor`). Design: [docs/design.md](docs/design.md).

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
