"""A URDF robot in plain Python (numpy, trimesh, yourdfpy): links, joints, forward kinematics, mass properties,
visual and collision geometry with their looks. No simulator.

    model = RobotModel.load(prepared.urdf)          # a URDF with absolute paths (studio.urdf.prepare)
    T = model.fk(q)                                 # {link index: 4x4 in the robot frame}; q: {joint: value}
    model.geometry("visual" | "collision")          # [(link index, trimesh in the link frame, Look)]

Links are in topological order (a parent before its children). Joint types: revolute and continuous are hinges,
prismatic is a slide; fixed welds; floating and planar are not moved here (reported, treated as fixed). Mimic joints
follow their leader: value = multiplier * leader + offset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

MOVABLE = {"revolute": "hinge", "continuous": "hinge", "prismatic": "slide"}
WEB_TEXTURE_MAX = 1024  # px: textures are downscaled for the browser


@dataclass
class Look:
    rgba: tuple | None = None
    texture: Path | None = None
    own: bool = False  # the mesh file's own materials (kept as they are)

    @property
    def kind(self) -> str:
        return "textured" if self.texture or (self.own and self.rgba is None) else "colored" if self.rgba else "default"


@dataclass
class Joint:
    name: str
    type: str  # URDF type
    parent: int
    child: int
    origin: np.ndarray
    axis: np.ndarray
    limits: tuple[float, float] | None
    mimic: tuple[str, float, float] | None = None  # leader, multiplier, offset
    effort: float | None = None
    velocity: float | None = None

    @property
    def kind(self) -> str | None:
        return MOVABLE.get(self.type)


@dataclass
class Link:
    name: str
    parent: int  # -1: root
    joint: Joint | None
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    inertia: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))  # about the CoM, link axes
    has_inertial: bool = False


def _rot(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) or 1.0)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def motion(j: Joint, q: float) -> np.ndarray:
    t = np.eye(4)
    if j.kind == "hinge":
        t[:3, :3] = _rot(j.axis, q)
    elif j.kind == "slide":
        t[:3, 3] = np.asarray(j.axis, float) / (np.linalg.norm(j.axis) or 1.0) * q
    return t


@lru_cache(maxsize=512)
def _load_mesh_file(path: str) -> tuple:
    """The meshes of a file, each with its own transform applied, in the file's frame (unscaled)."""
    import trimesh

    from studio.urdf.looks import collada_unit

    scene = trimesh.load(path, force="scene", process=False)
    unit = collada_unit(Path(path))
    out = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        m = scene.geometry[name]
        if not hasattr(m, "faces") or len(m.faces) == 0:
            continue
        m = m.copy()
        m.apply_transform(transform)
        if unit != 1.0:
            m.apply_scale(unit)
        out.append(m)
    return tuple(out)


def _primitive(geom) -> "object | None":
    import trimesh

    if geom.box is not None:
        return trimesh.creation.box(extents=np.asarray(geom.box.size, float))
    if geom.cylinder is not None:
        return trimesh.creation.cylinder(radius=geom.cylinder.radius, height=geom.cylinder.length, sections=32)
    if geom.sphere is not None:
        return trimesh.creation.icosphere(subdivisions=2, radius=geom.sphere.radius)
    return None


def _kind_size(geom) -> tuple[str, tuple]:
    if geom.box is not None:
        return "box", tuple(float(v) for v in geom.box.size)
    if geom.cylinder is not None:
        return "cylinder", (float(geom.cylinder.radius), float(geom.cylinder.length))
    return "sphere", (float(geom.sphere.radius),)


class RobotModel:
    def __init__(self, urdf, path: Path):
        self.urdf, self.path = urdf, Path(path)
        robot = urdf.robot
        self.name = robot.name
        self.warnings: list[str] = []
        self.materials = {m.name: m for m in robot.materials if m.name}
        children = {j.child for j in robot.joints}
        names = [lk.name for lk in robot.links]
        roots = [n for n in names if n not in children]
        if not roots:
            raise ValueError("no root link: the joints form a loop")
        if len(roots) > 1:
            self.warnings.append(f"{len(roots)} root links ({', '.join(roots[:4])}): a URDF is one tree; the first "
                                 f"is the robot's root, the others float at the origin")
        by_parent: dict[str, list] = {}
        for j in robot.joints:
            by_parent.setdefault(j.parent, []).append(j)
        link_el = {lk.name: lk for lk in robot.links}
        self.links: list[Link] = []
        self.joints: list[Joint] = []
        self.index: dict[str, int] = {}
        queue = [(r, -1, None) for r in roots]
        while queue:  # breadth first: parents before children
            name, parent, uj = queue.pop(0)
            if name in self.index:
                self.warnings.append(f"link '{name}' is reached twice: loops are not allowed in a URDF")
                continue
            if name not in link_el:
                self.warnings.append(f"joint '{uj.name}' names a link '{name}' that does not exist")
                continue
            k = len(self.links)
            self.index[name] = k
            joint = None
            if uj is not None:
                lim = uj.limit
                limits = (float(lim.lower), float(lim.upper)) if (lim is not None and uj.type in ("revolute", "prismatic")
                                                                   and lim.lower is not None and lim.upper is not None) else None
                mimic = (uj.mimic.joint, float(uj.mimic.multiplier if uj.mimic.multiplier is not None else 1.0),
                         float(uj.mimic.offset or 0.0)) if uj.mimic is not None else None
                joint = Joint(uj.name, uj.type, parent, k, np.asarray(uj.origin if uj.origin is not None else np.eye(4), float),
                              np.asarray(uj.axis if uj.axis is not None else [1, 0, 0], float), limits, mimic,
                              float(lim.effort) if lim is not None and lim.effort is not None else None,
                              float(lim.velocity) if lim is not None and lim.velocity is not None else None)
                if uj.type in ("floating", "planar"):
                    self.warnings.append(f"joint '{uj.name}' is {uj.type}: not moved here (held at its origin)")
                self.joints.append(joint)
            link = Link(name, parent, joint)
            inertial = link_el[name].inertial
            if inertial is not None:
                origin = np.asarray(inertial.origin if inertial.origin is not None else np.eye(4), float)
                r = origin[:3, :3]
                link.mass = float(inertial.mass or 0.0)
                link.com = origin[:3, 3].copy()
                link.inertia = r @ np.asarray(inertial.inertia if inertial.inertia is not None else np.zeros((3, 3)), float) @ r.T
                link.has_inertial = True
            self.links.append(link)
            for j in by_parent.get(name, []):
                queue.append((j.child, k, j))
        unreached = [n for n in names if n not in self.index]
        if unreached:
            self.warnings.append(f"links not connected to the root: {', '.join(unreached[:6])}")
        self.joint_by_name = {j.name: j for j in self.joints}
        for j in self.joints:
            if j.mimic and j.mimic[0] not in self.joint_by_name:
                self.warnings.append(f"joint '{j.name}' mimics '{j.mimic[0]}', which does not exist: not mimicked")
                j.mimic = None

    @classmethod
    def load(cls, path: Path | str) -> "RobotModel":
        import yourdfpy

        path = Path(path)
        urdf = yourdfpy.URDF.load(str(path), load_meshes=False, build_scene_graph=False,
                                  filename_handler=lambda f: f)
        return cls(urdf, path)

    # ---- joints and kinematics ----------------------------------------------------------------------------------
    @property
    def movable(self) -> list[Joint]:
        """Joints the user moves: hinge and slide joints that do not mimic another."""
        return [j for j in self.joints if j.kind and not j.mimic]

    def full(self, q: dict[str, float]) -> dict[str, float]:
        """Values of every hinge and slide joint, mimic joints from their leaders."""
        out = {j.name: float(q.get(j.name, 0.0)) for j in self.joints if j.kind and not j.mimic}
        for j in self.joints:
            if j.kind and j.mimic:
                lead, mult, off = j.mimic
                out[j.name] = mult * out.get(lead, float(q.get(lead, 0.0))) + off
        return out

    def fk(self, q: dict[str, float]) -> list[np.ndarray]:
        """4x4 of every link in the robot frame (the root link's frame)."""
        values = self.full(q)
        out: list[np.ndarray] = []
        for link in self.links:
            if link.joint is None:
                out.append(np.eye(4))
                continue
            j = link.joint
            out.append(out[j.parent] @ j.origin @ motion(j, values.get(j.name, 0.0)))
        return out

    def rigid_group(self, k: int) -> int:
        """The first link of the rigid part a link belongs to (links joined by fixed joints)."""
        while self.links[k].joint is not None and not self.links[k].joint.kind:
            k = self.links[k].parent
        return k

    # ---- geometry ----------------------------------------------------------------------------------------------
    def _look(self, material) -> Look:
        if material is None:
            return Look()
        if material.name and material.color is None and material.texture is None:
            material = self.materials.get(material.name, material)
        rgba = tuple(float(c) for c in material.color.rgba) if material.color is not None else None
        tex = Path(material.texture.filename) if material.texture is not None and material.texture.filename else None
        return Look(rgba=rgba, texture=tex)

    def geometry(self, kind: str) -> list[tuple[int, object, Look]]:
        """[(link index, mesh in the link frame, Look)] of the visual or collision geometry. A mesh file with its own
        materials keeps them (Look.own); otherwise the URDF material colours it."""
        from studio.urdf.looks import declares_materials

        robot = self.urdf.robot
        out = []
        for lk in robot.links:
            k = self.index.get(lk.name)
            if k is None:
                continue
            for el in (lk.visuals if kind == "visual" else lk.collisions):
                g = el.geometry
                origin = np.asarray(el.origin if el.origin is not None else np.eye(4), float)
                look = self._look(getattr(el, "material", None)) if kind == "visual" else Look()
                prim = _primitive(g) if g is not None else None
                if prim is not None:
                    prim.apply_transform(origin)
                    prim.metadata["primitive"] = (_kind_size(g), origin)  # exact shape for the collision check
                    out.append((k, prim, look))
                    continue
                if g is None or g.mesh is None:
                    continue
                path = Path(g.mesh.filename)
                if not path.exists():
                    self.warnings.append(f"{lk.name}: {kind} mesh not found: {path}")
                    continue
                scale = np.ones(3) * (np.asarray(g.mesh.scale, float) if g.mesh.scale is not None else 1.0)
                try:
                    parts = _load_mesh_file(str(path))
                except Exception as e:
                    self.warnings.append(f"{lk.name}: cannot read {path.name}: {e}")
                    continue
                own = kind == "visual" and declares_materials(path)
                for m in parts:
                    m = m.copy()
                    m.apply_scale(scale) if np.allclose(scale, scale[0]) else m.apply_transform(np.diag([*scale, 1.0]))
                    m.apply_transform(origin)
                    out.append((k, m, Look(own=True) if own and _has_look(m) else look))
        return out

    def total_mass(self) -> float:
        return float(sum(lk.mass for lk in self.links))


def _has_look(mesh) -> bool:
    from studio.urdf.looks import material_look

    rgba, image = material_look(mesh.visual)
    if image is not None and min(image.size) <= 2:
        image = None
    return rgba is not None or image is not None


def glb(meshes: list[tuple[object, Look]]) -> bytes:
    """One GLB of several meshes, each with its look: its own materials, the URDF colour or texture, or grey."""
    import trimesh
    from PIL import Image

    scene = trimesh.Scene()
    for k, (mesh, look) in enumerate(meshes):
        m = mesh.copy()
        if look.own:
            mat = getattr(m.visual, "material", None)
            for attr in ("image", "baseColorTexture"):  # SimpleMaterial, PBRMaterial (DAE, glTF)
                img = getattr(mat, attr, None)
                if img is not None and max(img.size) > WEB_TEXTURE_MAX:
                    img = img.copy()
                    img.thumbnail((WEB_TEXTURE_MAX, WEB_TEXTURE_MAX))
                    setattr(mat, attr, img)
        elif look.texture is not None and look.texture.exists() and getattr(m.visual, "uv", None) is not None:
            img = Image.open(look.texture).convert("RGB")
            img.thumbnail((WEB_TEXTURE_MAX, WEB_TEXTURE_MAX))
            m.visual = trimesh.visual.TextureVisuals(uv=m.visual.uv, material=trimesh.visual.material.SimpleMaterial(image=img))
        else:
            rgba = look.rgba if look.rgba is not None else (0.62, 0.64, 0.68, 1.0)
            m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.round(np.asarray(rgba) * 255).astype(np.uint8))
        scene.add_geometry(m, geom_name=f"g{k}")
    return scene.export(file_type="glb")
