"""App config: ~/.config/robot_studio/studio.toml (see docs/design.md, section 4)."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SimulatorName = Literal["builtin", "mujoco", "isaac"]
SIMULATORS: tuple[SimulatorName, ...] = ("mujoco", "isaac")  # external simulators, each in its own venv
BACKENDS: tuple[SimulatorName, ...] = ("builtin", *SIMULATORS)  # builtin: plain Python, in the studio's own venv

DEFAULT_PATH = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser() / "robot_studio" / "studio.toml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServerConfig(_Strict):
    host: str = "127.0.0.1"
    port: int = Field(8090, ge=1, le=65535)
    workspaces: list[str] = Field(default_factory=lambda: ["~/robot_projects"])
    # host names the page may also be reached by (a reverse proxy, a Cloudflare tunnel): requests naming one of them
    # must sign in with access_key (a cookie after /login); without one a random key is made at each start and printed
    allowed_hosts: list[str] = Field(default_factory=list)
    access_key: str | None = None  # or STUDIO_ACCESS_KEY


class SimulatorConfig(_Strict):
    python: str | None = None  # interpreter of the simulator's venv; None = not configured
    accept_eula: bool = False  # Isaac only: NVIDIA Omniverse EULA
    physx: bool = True  # Isaac only: start Isaac Sim in the worker for PhysX (needs accept_eula; about 10 s)

    def python_path(self) -> Path | None:
        return Path(self.python).expanduser() if self.python else None


class RosConfig(_Strict):
    package_paths: list[str] = Field(default_factory=list)  # folders with ROS packages (searched below), for every model


class LibraryConfig(_Strict):
    paths: list[str] = Field(default_factory=list)  # robot libraries (lib://NAME) besides each workspace's robots/


class AppConfig(_Strict):
    schema_version: int = 1
    server: ServerConfig = Field(default_factory=ServerConfig)
    simulators: dict[SimulatorName, SimulatorConfig] = Field(
        default_factory=lambda: {"mujoco": SimulatorConfig(), "isaac": SimulatorConfig()}
    )
    ros: RosConfig = Field(default_factory=RosConfig)
    library: LibraryConfig = Field(default_factory=LibraryConfig)

    def simulator(self, name: SimulatorName) -> SimulatorConfig:
        return self.simulators.get(name) or SimulatorConfig()


def load_config(path: Path | str | None = None) -> tuple[AppConfig, Path | None]:
    """Load the app config. Returns the config and the file it came from (None = built-in defaults)."""
    p = Path(path).expanduser() if path else DEFAULT_PATH
    if not p.exists():
        if path:  # an explicitly named file must exist
            raise FileNotFoundError(p)
        return AppConfig(), None
    with p.open("rb") as f:
        return AppConfig.model_validate(tomllib.load(f)), p


TEMPLATE = """\
# Robot Studio app config. Documented in docs/design.md, section 4.
schema_version = 1

[server]
host = "127.0.0.1"          # local only; use an SSH tunnel from other machines
port = 8090
workspaces = ["~/robot_projects"]

# Python interpreter of each simulator's venv. The doctor and the workers run with it.
[ros]
# package_paths = ["~/ros2_ws/src"]   # folders searched for ROS packages (package://, $(find ...)), besides
                                      # ROS_PACKAGE_PATH, AMENT_PREFIX_PATH and the model's own repository

[library]
# paths = ["~/robot_library"]        # robot libraries shared by projects (asset: lib://NAME), besides the robots/
                                     # folder of each workspace

[simulators.mujoco]
# python = "~/.venv-robot/bin/python"

[simulators.isaac]
# python = "~/.venv-isaac/bin/python"
accept_eula = false         # NVIDIA Omniverse EULA (or set OMNI_KIT_ACCEPT_EULA=YES)
"""


def write_template(path: Path | str | None = None, force: bool = False) -> Path:
    p = Path(path).expanduser() if path else DEFAULT_PATH
    if p.exists() and not force:
        raise FileExistsError(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(TEMPLATE)
    return p
