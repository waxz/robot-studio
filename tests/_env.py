"""The MuJoCo worker's interpreter for the tests: STUDIO_TEST_MUJOCO_PYTHON, else the one studio.toml names
([simulators.mujoco] python, as the app uses), else ~/.venv-robot."""

import os
from pathlib import Path


def mujoco_python() -> Path:
    env = os.environ.get("STUDIO_TEST_MUJOCO_PYTHON")
    if env:
        return Path(env).expanduser()
    try:
        from studio.config import load_config

        p = load_config()[0].simulator("mujoco").python_path()
        if p is not None and Path(p).exists():
            return Path(p)
    except Exception:  # no config: the default below
        pass
    return Path("~/.venv-robot/bin/python").expanduser()


MUJOCO_PY = mujoco_python()
