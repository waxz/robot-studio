"""Project file (`project.yaml`, docs/design.md section 5). M1 subset: robots and a ground plane.

Props, generators, constraints and the per-simulator physics panels arrive in M2/M3; the fields are already here so
files written now stay valid.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from studio.config import SimulatorName

SCHEMA_VERSION = 1
Vec3 = tuple[float, float, float]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Pose(_Strict):
    pos: Vec3 = (0.0, 0.0, 0.0)
    rpy_deg: Vec3 = (0.0, 0.0, 0.0)  # roll, pitch, yaw in degrees (fixed X, then Y, then Z)


class RobotElement(_Strict):
    id: str
    type: Literal["robot"] = "robot"
    asset: str  # URDF or MJCF (MuJoCo), USD (Isaac); relative to the project folder
    pose: Pose = Field(default_factory=Pose)
    base: Literal["floating", "fixed"] = "floating"
    initial_joints: dict[str, float] = Field(default_factory=dict)  # joint name -> rad or m


class GroundElement(_Strict):
    id: str
    type: Literal["ground"] = "ground"
    shape: Literal["plane"] = "plane"


Element = Annotated[Union[RobotElement, GroundElement], Field(discriminator="type")]


class Light(_Strict):
    type: Literal["directional", "ambient"] = "directional"
    dir: Vec3 = (-1.0, -1.0, -2.0)
    intensity: float = 1.0
    color: Vec3 = (1.0, 1.0, 1.0)


class Visual(_Strict):
    lights: list[Light] = Field(default_factory=lambda: [Light(), Light(type="ambient", intensity=0.4)])


class Project(_Strict):
    schema_version: int = SCHEMA_VERSION
    name: str
    simulator: SimulatorName = "mujoco"
    visual: Visual = Field(default_factory=Visual)
    physics: dict[SimulatorName, dict[str, Any]] = Field(default_factory=dict)  # per simulator, native terms (M2)
    elements: list[Element] = Field(default_factory=list)
    constraints: list[dict[str, Any]] = Field(default_factory=list)  # M3

    @field_validator("elements")
    @classmethod
    def _unique_ids(cls, elements):
        ids = [e.id for e in elements]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"duplicate element ids: {dup}")
        bad = [i for i in ids if not i or "/" in i or i == "world"]
        if bad:
            raise ValueError(f"element ids must be non-empty, without '/', and not 'world': {bad}")
        return elements


def load_project(path: Path | str) -> Project:
    data = yaml.safe_load(Path(path).expanduser().read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not a project file")
    if data.get("schema_version", SCHEMA_VERSION) > SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {data['schema_version']} is newer than this studio understands")
    return Project.model_validate(data)


def save_project(project: Project, path: Path | str) -> None:
    Path(path).expanduser().write_text(yaml.safe_dump(project.model_dump(mode="json"), sort_keys=False))


def quick_project(asset: Path | str, name: str | None = None, simulator: SimulatorName = "mujoco") -> Project:
    """A one-robot project for `studio serve --robot FILE`, robot placed above a ground plane."""
    asset = Path(asset).expanduser().resolve()
    return Project(
        name=name or asset.stem,
        simulator=simulator,
        elements=[GroundElement(id="ground"), RobotElement(id="robot", asset=str(asset))],
    )


def worker_payload(project: Project, project_dir: Path | str | None) -> dict:
    """What a worker receives: plain data, asset paths made absolute."""
    base = Path(project_dir).expanduser().resolve() if project_dir else Path.cwd()
    data = project.model_dump(mode="json")
    for el in data["elements"]:
        if el["type"] == "robot":
            el["asset"] = str((base / Path(el["asset"]).expanduser()).resolve())
    return data
