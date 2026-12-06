"""Project file (`project.yaml`, docs/design.md section 5): robots, a ground plane, props (primitive shapes, static
or dynamic), generated shapes (stairs, ramp, wall), and physics settings per simulator. Constraints arrive with M3;
the field is already here so files written now stay valid.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from studio.config import SimulatorName
from studio.cad.dxf import DEFAULT_SKIP, UNITS  # numpy only at import (ezdxf when a drawing is read)
from studio.workers.shapes import GENERATOR_DEFAULTS  # numpy only: shared with the workers

SCHEMA_VERSION = 1
Vec3 = tuple[float, float, float]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Pose(_Strict):
    pos: Vec3 = (0.0, 0.0, 0.0)
    rpy_deg: Vec3 = (0.0, 0.0, 0.0)  # roll, pitch, yaw in degrees (fixed X, then Y, then Z)


class RobotElement(_Strict):
    id: str
    note: str = ""  # free text: what it is, why it is here (kept when the project is saved)
    type: Literal["robot"] = "robot"
    asset: str  # lib://NAME (the robot library), or a URDF / xacro / MJCF / USD path relative to the project folder
    pose: Pose = Field(default_factory=Pose)
    base: Literal["floating", "fixed"] = "floating"
    initial_joints: dict[str, float] = Field(default_factory=dict)  # joint name -> rad or m
    xacro_args: dict[str, str] = Field(default_factory=dict)  # for a .xacro asset, e.g. {ur_type: ur5e}
    packages: list[str] = Field(default_factory=list)  # folders with the ROS packages it uses (relative to the project)
    # simulator: its joints are the simulator's (the joint hold, the sliders); external: a robot program, a separate
    # process, moves it through studio/robot_link.py (joint commands in, state out; MuJoCo)
    control: Literal["simulator", "external"] = "simulator"
    tool: str = ""  # its tool (gripper) body; empty: tool0, tcp, ee_link or flange, whichever it has
    sync: Literal["free", "lockstep"] = "free"  # external: lockstep waits each frame for the program's answer


class GroundElement(_Strict):
    id: str
    note: str = ""  # free text: what it is, why it is here (kept when the project is saved)
    type: Literal["ground"] = "ground"
    shape: Literal["plane"] = "plane"


class PropElement(_Strict):
    """A primitive shape. size: box = full extents (x, y, z); sphere = (radius, -, -); cylinder and capsule =
    (radius, length, -), along z. Static props are fixed in place; dynamic ones fall and collide."""
    id: str
    note: str = ""  # free text: what it is, why it is here (kept when the project is saved)
    type: Literal["prop"] = "prop"
    shape: Literal["box", "sphere", "cylinder", "capsule"] = "box"
    size: Vec3 = (0.3, 0.3, 0.3)
    pose: Pose = Field(default_factory=Pose)
    dynamic: bool = False
    mass: float = Field(1.0, gt=0)
    color: Vec3 = (0.62, 0.64, 0.68)
    friction: float = Field(0.8, ge=0)


class GeneratorElement(_Strict):
    """A shape made from a few numbers (GENERATOR_DEFAULTS); always static. Terrain: stairs, ramp, wall. Equipment, as
    plc_simulator builds it: belt and roller conveyors, a pusher diverter, a wheel sorter, an elevator (lift). The
    origin is at the start of the shape, on the ground: everything runs or climbs along +x."""
    id: str
    note: str = ""  # free text: what it is, why it is here (kept when the project is saved)
    type: Literal["generator"] = "generator"
    kind: Literal["stairs", "ramp", "wall", "curved_wall", "belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter",
                  "elevator", "source", "pallet", "chute", "ir_sensor", "laser_banner", "control_panel"] = "stairs"
    params: dict[str, float | str] = Field(default_factory=dict)  # numbers; a few are words (GENERATOR_CHOICES)
    pose: Pose = Field(default_factory=Pose)
    color: Vec3 = (0.72, 0.70, 0.66)
    friction: float = Field(0.8, ge=0)

    def resolved(self) -> dict[str, float]:
        return {**GENERATOR_DEFAULTS[self.kind], **self.params}


class LayoutElement(_Strict):
    """A 2D CAD drawing on the floor (DXF; DWG with the ODA File Converter): lines to place robots and equipment by,
    and static walls for the layers given a height (`walls`: layer -> height m). `origin` "lower_left" puts the
    drawing's lower-left corner at the pose; "drawing" its own 0,0. `color` None: the drawing's layer colours."""
    id: str
    note: str = ""  # free text: what it is, why it is here (kept when the project is saved)
    type: Literal["layout"] = "layout"
    file: str | None = None  # relative to the project folder; none: a sketch drawn in the studio (`lines`)
    lines: list[tuple[float, float, float, float]] = Field(default_factory=list)  # sketch: x0, y0, x1, y1 (m)
    arcs: list[tuple[float, float, float, float, float]] = Field(default_factory=list)  # sketch: cx, cy, r, a0, a1 (deg, CCW)
    units: Literal["auto", *UNITS] = "auto"
    origin: Literal["lower_left", "drawing"] = "lower_left"
    # a part of the drawing only: [x0, y0, x1, y1] m in the drawing as read (after units and origin); with the
    # lower_left origin the crop's lower-left corner is what the pose places. None: all of it
    crop: tuple[float, float, float, float] | None = None
    pose: Pose = Field(default_factory=Pose)
    hidden_layers: list[str] = Field(default_factory=list)
    skip: list[str] = Field(default_factory=lambda: list(DEFAULT_SKIP))  # DXF entity types left out
    walls: dict[str, float] = Field(default_factory=dict)
    wall_thickness: float = Field(0.1, gt=0)
    color: Vec3 | None = None
    wall_color: Vec3 = (0.80, 0.80, 0.82)
    friction: float = Field(0.8, ge=0)


Element = Annotated[Union[RobotElement, GroundElement, PropElement, GeneratorElement, LayoutElement],
                    Field(discriminator="type")]


class MujocoPhysics(_Strict):
    timestep: float = Field(0.002, gt=0, le=0.05)
    integrator: Literal["Euler", "RK4", "implicit", "implicitfast"] = "implicitfast"
    # the contact/constraint solver and its iteration cap (MuJoCo's own defaults): Newton converges in a few iterations
    # and is the most exact; CG costs less per iteration and is softer (deeper contacts); PGS is slowest on busy lines
    solver: Literal["Newton", "CG", "PGS"] = "Newton"
    iterations: int = Field(100, ge=1, le=1000)
    traction: Literal["kinematic", "friction"] = "kinematic"  # how conveyors carry parcels (studio/workers/flow.py)
    # the contacts between parcels and conveying surfaces: the surfaces win (priority) with almost no friction, so the
    # traction is the only drive; raise the friction to let MuJoCo's own contact friction add to it
    surface_priority: int = Field(1, ge=0, le=9)
    surface_friction: float = Field(0.001, ge=0)
    parcel_friction: float = Field(0.5, ge=0)  # parcels against everything else (walls, chutes, each other)
    gravity: Vec3 = (0.0, 0.0, -9.81)
    # s of simulated time between the line's scans: sources, sensors, the controllers (the IO bridge to a PLC) and the
    # robot programs' states run this often (whole timesteps), as a PLC's cycle
    scan: float = Field(0.004, gt=0, le=0.1)


class IsaacPhysics(_Strict):
    dt: float = Field(0.005, gt=0, le=0.05)
    gravity: Vec3 = (0.0, 0.0, -9.81)


class Physics(_Strict):
    """Physics settings per simulator, in its own terms; only the active simulator's are used (design D5)."""
    mujoco: MujocoPhysics = Field(default_factory=MujocoPhysics)
    isaac: IsaacPhysics = Field(default_factory=IsaacPhysics)


class Light(_Strict):
    type: Literal["directional", "ambient"] = "directional"
    dir: Vec3 = (-1.0, -1.0, -2.0)
    intensity: float = 1.0
    color: Vec3 = (1.0, 1.0, 1.0)


class Visual(_Strict):
    lights: list[Light] = Field(default_factory=lambda: [Light(), Light(type="ambient", intensity=0.4)])


# Built-in controllers (by name in `use`); anything else in `use` is a Python file with step(io) next to the project.
BUILTIN_CONTROLLERS = {
    "joint_hold": {"name": "Joint hold (PD)", "params": {"kp": 300.0, "kd": 8.0},
                   "description": "every robot joint held at its target by a PD (kp N·m/rad, kd N·m·s/rad) while the "
                                  "physics runs; off: the joints are limp. The joint sliders set the targets."},
}


CONTROLLER_EXAMPLES = Path(__file__).with_name("controllers")  # generic ones that ship: `use: studio:NAME.py`


def resolve_controller(use: str, base: Path | str | None) -> Path:
    """A controller file's path: `studio:NAME.py` (studio/controllers/), else relative to the project folder."""
    if use.startswith("studio:"):
        return CONTROLLER_EXAMPLES / use.split(":", 1)[1]
    return (Path(base or Path.cwd()) / Path(use).expanduser()).resolve()


class ControllerRef(_Strict):
    """One of the project's controllers. `enabled` switches one off without removing it.

    inner     runs in the simulator's loop, once per scan (MuJoCo, physics.mujoco.scan): a built-in one (BUILTIN_CONTROLLERS) or a Python
              file with step(io) (studio/workers/controls.py), relative to the project. Signals and fast logic: a
              line's interlocks, the IO bridge that forwards the signals to an external PLC (studio:io_bridge.py).
              Several run in order; `params` reach the file as io.params.
    external  a standalone process the studio starts and stops beside the simulation (studio/external.py): the
              robot program (`studio:robot_program`, args "--robot ID"), a PLC program (a step(io) file run by
              studio/external_controller.py, talking to the simulation through the IO bridge), or any command.
              `args` are its command-line arguments; the project file's path is passed to the studio's own."""
    use: str
    type: Literal["inner", "external"] = "inner"
    enabled: bool = True
    params: dict[str, float] = Field(default_factory=dict)
    args: str = ""

    @property
    def builtin(self) -> bool:
        return self.use in BUILTIN_CONTROLLERS


class Project(_Strict):
    schema_version: int = SCHEMA_VERSION
    name: str
    description: str = ""  # free text about the project (YAML comments are lost when the studio saves: use this)
    simulator: SimulatorName = "builtin"
    visual: Visual = Field(default_factory=Visual)
    physics: Physics = Field(default_factory=Physics)
    elements: list[Element] = Field(default_factory=list)
    constraints: list[dict[str, Any]] = Field(default_factory=list)  # M3
    controllers: list[ControllerRef] = Field(default_factory=list)  # none by default: the joints are limp

    @model_validator(mode="before")
    @classmethod
    def _one_controller(cls, data):
        """Files written before the list had `controller: FILE`: that file."""
        if isinstance(data, dict) and "controller" in data:
            data = dict(data)
            old = data.pop("controller")
            if old:
                ctrls = list(data.get("controllers") or [])
                uses = [c["use"] if isinstance(c, dict) else c.use for c in ctrls]
                if old not in uses:
                    ctrls.append({"use": old})
                data["controllers"] = ctrls
        return data

    def controller_files(self) -> list[str]:
        """The enabled inner controller files, in order (relative to the project)."""
        return [c.use for c in self.controllers if c.enabled and not c.builtin and c.type == "inner"]

    def external_controllers(self) -> list[ControllerRef]:
        """The enabled external controllers (processes)."""
        return [c for c in self.controllers if c.enabled and c.type == "external"]

    def hold(self) -> dict | None:
        """The joint hold's gains when it is on, else None (the joints limp)."""
        c = next((c for c in self.controllers if c.use == "joint_hold" and c.enabled), None)
        return None if c is None else {**BUILTIN_CONTROLLERS["joint_hold"]["params"], **c.params}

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
    text = Path(path).expanduser().read_text()
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not a project file")
    _comments_to_fields(text, data)
    if data.get("schema_version", SCHEMA_VERSION) > SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {data['schema_version']} is newer than this studio understands")
    return Project.model_validate(data)


_ELEMENT_LINE = re.compile(r"^\s*-\s*(?:\{\s*)?id:\s*['\"]?([^,'\"}\s]+)")
_TOP_KEY = re.compile(r"^([A-Za-z_][\w]*)\s*:")


def _trailing_comment(line: str) -> str:
    """A comment at the end of a YAML line (outside quotes), or ""."""
    quote = None
    for k, ch in enumerate(line):
        if ch in "'\"" and (quote is None or quote == ch):
            quote = None if quote else ch
        elif ch == "#" and quote is None and (k == 0 or line[k - 1] in " \t"):
            return line[k + 1:].strip()
    return ""


def _comments_to_fields(text: str, data: dict) -> None:
    """A hand-written project keeps its YAML comments when the studio saves it: they become fields the first time it is
    read. The comment block at the top of the file -> the project's `description`; comments just above an element, or
    at the end of its lines -> that element's `note`; other comments (in physics, say) -> the description, with their
    section. Fields already set are left as they are."""
    if "#" not in text:
        return
    lines = text.splitlines()
    header: list[str] = []
    k = 0
    while k < len(lines) and (not lines[k].strip() or lines[k].lstrip().startswith("#")):
        st = lines[k].strip()
        if st.startswith("#"):
            header.append(st[1:][1:] if st[1:2] == " " else st[1:])
        elif header:
            header.append("")
        k += 1
    notes: dict[str, list[str]] = {}
    other: list[str] = []
    block: list[str] = []
    section, current = None, None
    for line in lines[k:]:
        st = line.strip()
        if st.startswith("#"):
            block.append(st.lstrip("#").strip())
            continue
        if not st:
            continue
        top = _TOP_KEY.match(line)
        m = _ELEMENT_LINE.match(line) if section == "elements" else None
        if top:
            section, current = top.group(1), None
            if block:
                other += [f"({section}) {b}" for b in block]
        elif m:
            current = m.group(1)
            notes.setdefault(current, []).extend(block)
        elif block:  # comments inside an element or a section, before more of it
            (notes.setdefault(current, []) if current else other).extend(block if current else [f"({section}) {b}" for b in block])
        block = []
        tail = _trailing_comment(line)
        if tail:
            if current and section == "elements":
                notes.setdefault(current, []).append(tail)
            else:
                other.append(f"({section}) {tail}" if section else tail)
    desc = "\n".join(header).strip()
    if other:
        desc = (desc + "\n\n" if desc else "") + "\n".join(other)
    if desc and not data.get("description"):
        data["description"] = desc
    for el in data.get("elements") or []:
        if isinstance(el, dict) and notes.get(str(el.get("id"))) and not el.get("note"):
            el["note"] = "\n".join(notes[str(el.get("id"))]).strip()


class _Dumper(yaml.SafeDumper):
    pass


def _str(dumper, value: str):  # several lines (a description, a note): a readable block, not a quoted string
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="|" if "\n" in value else None)


_Dumper.add_representer(str, _str)


def save_project(project: Project, path: Path | str) -> None:
    data = project.model_dump(mode="json")
    if not data.get("description"):  # empty text fields are left out of the file
        data.pop("description", None)
    for el in data.get("elements") or []:
        if not el.get("note"):
            el.pop("note", None)
    Path(path).expanduser().write_text(yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=True))


def quick_project(asset: Path | str, name: str | None = None, simulator: SimulatorName = "builtin",
                  xacro_args: dict | None = None, packages: list | None = None) -> Project:
    """A one-robot project for `studio serve --robot FILE`, robot placed above a ground plane."""
    asset = Path(asset).expanduser().resolve()
    return Project(
        name=name or asset.stem,
        simulator=simulator,
        elements=[GroundElement(id="ground"), RobotElement(id="robot", asset=str(asset), xacro_args=xacro_args or {},
                                                           packages=[str(Path(p).expanduser().resolve()) for p in packages or []])],
    )


def _frame_cuts(elements: list[dict]) -> None:
    """Where conveyors meet, a side frame must not stand over the other conveyor's surface (CAD-like automatic joins):
    each conveyor gets the nearby surfaces of the others as `cuts`; studio.workers.shapes.expand trims its frames."""
    import numpy as np

    from studio.workers.shapes import footprint

    prints = {e["id"]: footprint(e) for e in elements}
    boxes = {k: (np.min(np.vstack(v), 0), np.max(np.vstack(v), 0)) for k, v in prints.items() if v}
    for e in elements:
        if e["id"] not in boxes:
            continue
        lo, hi = boxes[e["id"]]
        cuts = []
        for k, v in prints.items():
            if k == e["id"] or k not in boxes:
                continue
            olo, ohi = boxes[k]
            if np.all(olo <= hi + 0.2) and np.all(ohi >= lo - 0.2):
                cuts += [poly.tolist() for poly in v]
        if cuts:
            e["cuts"] = cuts


def worker_payload(project: Project, project_dir: Path | str | None, package_paths: list[str] | None = None,
                   warnings: list | None = None, library: list | None = None) -> dict:
    """What a worker receives: plain data, asset paths made absolute. A URDF or xacro robot is prepared here
    (studio.urdf.prepare: xacro expanded, ROS packages resolved, every file path absolute), so every backend reads a
    plain URDF; `source_asset` keeps the file the project names. Files that are missing go into `warnings`."""
    from studio import library as lib

    base = Path(project_dir).expanduser().resolve() if project_dir else Path.cwd()
    if library is None:
        library = lib.library_dirs(project_dir=base if project_dir else None)
    data = project.model_dump(mode="json")
    _frame_cuts(data["elements"])
    data["controller_files"] = [str(resolve_controller(f, base)) for f in project.controller_files()]
    data["controller_params"] = {str(resolve_controller(c.use, base)): dict(c.params) for c in project.controllers
                                 if c.enabled and not c.builtin and c.type == "inner"}
    for el in data["elements"]:
        if el["type"] == "layout":  # read here (ezdxf is the studio's): the workers get plain boxes
            if el.get("file"):
                el["file"] = str((base / Path(el["file"]).expanduser()).resolve())
            el["boxes"] = []
            try:
                from studio.cad import dxf

                d = (dxf.read(el["file"], el["units"], el["skip"], el["origin"]) if el.get("file")
                     else dxf.from_lines(el.get("lines") or [], el.get("arcs") or []))
                if el.get("file") and el.get("crop"):
                    d = dxf.crop(d, el["crop"], el["origin"] == "lower_left")
                el["boxes"], msgs = dxf.walls(d, el["walls"], el["wall_thickness"], el["hidden_layers"])
            except Exception as e:  # a missing or unreadable drawing must not stop the rest of the project
                msgs = [str(e)]
            if warnings is not None:
                warnings += [{"element": el["id"], "message": m} for m in msgs]
            continue
        if el["type"] != "robot":
            continue
        el["packages"] = [str((base / Path(p).expanduser()).resolve()) for p in el.get("packages") or []]
        if lib.is_ref(el["asset"]):  # the robot library: its model file, default xacro arguments, its packages
            entry = lib.resolve(el["asset"], library)
            el["source_asset"] = el["asset"]
            src = Path(entry["file"])
            el["xacro_args"] = {**entry.get("xacro_args", {}), **(el.get("xacro_args") or {})}
            el["packages"] += [entry["folder"]]
        else:
            src = (base / Path(el["asset"]).expanduser()).resolve()
            el["source_asset"] = str(src)
        el["asset"] = str(src)
        el["packages"] += [str(Path(p).expanduser()) for p in package_paths or []]
        el["packages"] += [str(d) for d in library]  # library folders hold ROS packages too
        name = src.name.lower()
        if name.endswith((".urdf", ".xacro")) and src.exists():
            from studio.urdf.prepare import prepare

            prep = prepare(src, el.get("xacro_args") or None, el["packages"])
            el["asset"] = str(prep.urdf)
            el["xacro_args"] = {}  # expanded
            if warnings is not None:
                warnings += [{"element": el["id"], "message": f"missing file {u}: {why}"} for u, why in prep.missing]
    return data
