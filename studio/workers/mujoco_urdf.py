"""URDF -> MjSpec with the robot's looks: materials, textures and meshes MuJoCo cannot read by itself.

Runs inside the MuJoCo venv (mujoco, numpy, trimesh, Pillow; pycollada for .dae). MuJoCo's own URDF import keeps the
physics but drops all looks: it ignores URDF <material> (colour and texture), ignores materials inside mesh files
(OBJ+MTL, DAE, GLB), and loads only STL/OBJ/MSH meshes. Here:

1. the URDF is rewritten for MuJoCo's parser: `package://` and relative paths resolved, <visual> elements removed,
   collision meshes in other formats converted to OBJ. MuJoCo then builds joints, inertials and collisions as usual;
2. every <visual> is added back as visual-only geoms (no contacts, no mass), one per material:
   - mesh files are loaded with trimesh and split per material (MuJoCo allows one material per geom); each part is
     written as an OBJ with its UVs, its texture as PNG;
   - which look wins: the mesh file's own material (MTL, DAE, GLB), else the URDF <material> (inline, or a named
     robot-level one; colour and/or texture), else MuJoCo's default grey. A URDF texture needs UVs in the mesh;
   - box, cylinder and sphere visuals become MuJoCo primitives with the URDF colour;
3. converted files are cached in ~/.cache/robot_studio/mujoco/<hash of the URDF and its mesh files>/.

Physics is untouched: the visual geoms have no mass, so the robot's mass is still the URDF's.
"""

from __future__ import annotations

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

CACHE = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "robot_studio" / "mujoco"
MUJOCO_MESH = {".stl", ".obj", ".msh"}
CONVERTER_VERSION = 4  # bump to invalidate caches when the conversion changes


# ---- URDF reading -----------------------------------------------------------------------------------------------
@dataclass
class Look:
    rgba: tuple[float, float, float, float] | None = None
    texture: Path | None = None


@dataclass
class Visual:
    link: str
    xyz: np.ndarray
    rpy: np.ndarray
    kind: str  # mesh | box | cylinder | sphere
    mesh: Path | None = None
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    size: np.ndarray | None = None  # box: full extents; cylinder: radius, length; sphere: radius
    look: Look = field(default_factory=Look)


def _floats(text: str | None, n: int, default: float = 0.0) -> np.ndarray:
    vals = [float(v) for v in (text or "").split()]
    return np.array(vals if len(vals) == n else [default] * n, float)


def resolve_uri(uri: str, urdf_dir: Path, packages: dict[str, Path] | None = None) -> Path:
    """package://NAME/rest, file://path, absolute or relative (to the URDF's folder)."""
    if uri.startswith("file://"):
        return Path(uri[7:])
    if uri.startswith("package://"):
        name, _, rest = uri[10:].partition("/")
        root = (packages or {}).get(name) or _find_package(name, urdf_dir)
        if root is None:
            raise FileNotFoundError(f"ROS package '{name}' not found for {uri} (searched the URDF's parent folders "
                                    f"and ROS_PACKAGE_PATH)")
        return root / rest
    p = Path(uri)
    return p if p.is_absolute() else urdf_dir / p


def _find_package(name: str, start: Path) -> Path | None:
    candidates = [*start.resolve().parents, start.resolve()]
    candidates += [Path(p) for p in os.environ.get("ROS_PACKAGE_PATH", "").split(":") if p]
    for c in candidates:
        if c.name == name and c.is_dir():
            return c
        if (c / name).is_dir():
            return c / name
        xml = c / "package.xml"
        if xml.exists() and f"<name>{name}</name>" in xml.read_text(errors="replace"):
            return c
    return None


def _look(mat: ET.Element | None, named: dict[str, Look], urdf_dir: Path, packages) -> Look:
    if mat is None:
        return Look()
    color, tex = mat.find("color"), mat.find("texture")
    if color is None and tex is None:
        return named.get(mat.get("name", ""), Look())
    return Look(rgba=tuple(_floats(color.get("rgba"), 4, 1.0)) if color is not None else None,
                texture=resolve_uri(tex.get("filename"), urdf_dir, packages) if tex is not None else None)


def read_visuals(root: ET.Element, urdf_dir: Path, packages=None) -> list[Visual]:
    named = {m.get("name"): _look(m, {}, urdf_dir, packages) for m in root.findall("material")}
    out = []
    for link in root.findall("link"):
        for v in link.findall("visual"):
            org, geo = v.find("origin"), v.find("geometry")
            if geo is None or not len(geo):
                continue
            g = geo[0]
            vis = Visual(link=link.get("name"), xyz=_floats(org.get("xyz") if org is not None else None, 3),
                         rpy=_floats(org.get("rpy") if org is not None else None, 3), kind=g.tag,
                         look=_look(v.find("material"), named, urdf_dir, packages))
            if g.tag == "mesh":
                vis.mesh = resolve_uri(g.get("filename"), urdf_dir, packages)
                vis.scale = _floats(g.get("scale"), 3, 1.0)
            elif g.tag == "box":
                vis.size = _floats(g.get("size"), 3)
            elif g.tag == "cylinder":
                vis.size = np.array([float(g.get("radius", 0)), float(g.get("length", 0))])
            elif g.tag == "sphere":
                vis.size = np.array([float(g.get("radius", 0))])
            else:
                continue
            out.append(vis)
    return out


# ---- mesh conversion --------------------------------------------------------------------------------------------
@dataclass
class Part:
    obj: Path
    rgba: tuple | None  # the mesh file's own colour
    texture: Path | None  # the mesh file's own texture, as PNG
    has_uv: bool = False


def _rpy_quat(rpy) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.asarray(rpy, float), "XYZ")  # URDF rpy: fixed axes X, Y, Z
    return q.tolist()


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray | None) -> None:
    lines = [f"v {x:.7g} {y:.7g} {z:.7g}" for x, y, z in vertices]
    if uv is not None:
        lines += [f"vt {u:.7g} {v:.7g}" for u, v in uv]
        lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in faces]
    else:
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")


def _material_look(visual) -> tuple[tuple | None, object | None]:
    """(rgba 0-1, PIL image) of a trimesh visual; (None, None) when the mesh carries no look of its own."""
    import trimesh

    if isinstance(visual, trimesh.visual.TextureVisuals) and visual.material is not None:
        mat = visual.material
        image = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)
        color = getattr(mat, "baseColorFactor", None)
        if color is None:
            color = getattr(mat, "diffuse", None)
        rgba = tuple(np.asarray(color, float) / 255.0) if color is not None else None
        if rgba is not None and len(rgba) == 3:
            rgba = (*rgba, 1.0)
        return rgba, image
    if isinstance(visual, trimesh.visual.ColorVisuals) and visual.kind is not None:
        return tuple(np.asarray(visual.main_color, float) / 255.0), None
    return None, None


def mesh_parts(src: Path, scale: np.ndarray, out_dir: Path, stem: str) -> list[Part]:
    """Split a mesh file into one OBJ per material, in the file's own frame (scale applied), with each part's own
    look (colour, texture as PNG) when the file has one."""
    import trimesh

    scene = trimesh.load(str(src), force="scene", process=False)
    own = declares_materials(src)
    parts = []
    for i, node in enumerate(scene.graph.nodes_geometry):
        transform, geom_name = scene.graph[node]
        mesh = scene.geometry[geom_name]
        if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
            continue
        v = trimesh.transformations.transform_points(mesh.vertices, transform) * scale
        rgba, image = _material_look(mesh.visual) if own else (None, None)
        if image is not None and min(image.size) <= 2:  # trimesh's placeholder, not a real texture
            image = None
        uv = getattr(mesh.visual, "uv", None)
        uv = np.asarray(uv) if uv is not None and len(uv) == len(mesh.vertices) else None
        obj = out_dir / f"{stem}_{i}.obj"
        _write_obj(obj, v, np.asarray(mesh.faces), uv)
        tex = None
        if image is not None and uv is not None:
            tex = out_dir / f"{stem}_{i}.png"
            image.convert("RGBA").save(tex)
        parts.append(Part(obj=obj, rgba=rgba, texture=tex, has_uv=uv is not None))
    return parts


def declares_materials(src: Path) -> bool:
    """Whether the mesh file itself defines its look. trimesh gives files without one a placeholder material (grey,
    a 2x2 image), which must not hide the URDF's material."""
    suffix = src.suffix.lower()
    if suffix in (".stl", ".ply", ".msh"):
        return False
    if suffix == ".obj":
        with src.open(errors="replace") as f:
            for line in f:
                if line.startswith("mtllib"):
                    return (src.parent / line.split(None, 1)[1].strip()).exists()
        return False
    return True  # .dae, .glb, .gltf: materials are part of the format


def cached_mesh_parts(src: Path, scale: np.ndarray, out_dir: Path, stem: str) -> list[Part]:
    manifest = out_dir / f"{stem}.json"
    if manifest.exists():
        return [Part(obj=Path(p["obj"]), rgba=tuple(p["rgba"]) if p["rgba"] else None,
                     texture=Path(p["texture"]) if p["texture"] else None, has_uv=p["has_uv"])
                for p in json.loads(manifest.read_text())]
    parts = mesh_parts(src, scale, out_dir, stem)
    manifest.write_text(json.dumps([{"obj": str(p.obj), "rgba": list(p.rgba) if p.rgba else None,
                                     "texture": str(p.texture) if p.texture else None, "has_uv": p.has_uv}
                                    for p in parts]))
    return parts


def convert_collision_mesh(src: Path, scale: np.ndarray, out_dir: Path, stem: str) -> Path:
    import trimesh

    mesh = trimesh.load(str(src), force="mesh", process=False)
    obj = out_dir / f"{stem}.obj"
    _write_obj(obj, np.asarray(mesh.vertices) * scale, np.asarray(mesh.faces), None)
    return obj


# ---- the conversion ---------------------------------------------------------------------------------------------
def _cache_dir(urdf: Path, files: list[Path]) -> Path:
    h = hashlib.sha1(f"v{CONVERTER_VERSION}:{mujoco.__version__}".encode())
    for f in [urdf, *sorted(set(files))]:
        st = f.stat() if f.exists() else None
        h.update(f"{f}:{st.st_size if st else -1}:{st.st_mtime_ns if st else -1}".encode())
    d = CACHE / h.hexdigest()[:16]
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_urdf(path: Path, packages: dict[str, Path] | None = None) -> tuple[mujoco.MjSpec, list[str]]:
    """MjSpec of a URDF with its visuals and their looks. Returns (spec, warnings)."""
    warnings: list[str] = []
    tree = ET.parse(path)
    root = tree.getroot()
    urdf_dir = path.parent
    visuals = read_visuals(root, urdf_dir, packages)

    # mesh files used by collisions, resolved
    collisions = []
    for link in root.findall("link"):
        for c in link.findall("collision"):
            m = c.find("geometry/mesh")
            if m is not None:
                collisions.append((m, resolve_uri(m.get("filename"), urdf_dir, packages)))
    files = [v.mesh for v in visuals if v.mesh] + [v.look.texture for v in visuals if v.look.texture]
    files += [p for _, p in collisions]
    cache = _cache_dir(path, files)

    # 1. a URDF MuJoCo's parser can read: no visuals, resolved paths, collision meshes in MuJoCo formats
    for link in root.findall("link"):
        for v in link.findall("visual"):
            link.remove(v)
    stems: dict[str, Path] = {}  # MuJoCo names a URDF mesh after its file stem: stems must be unique
    for k, (elem, src) in enumerate(collisions):
        if not src.exists():
            raise FileNotFoundError(f"collision mesh not found: {src}")
        clash = stems.get(src.stem, src) != src
        if src.suffix.lower() in MUJOCO_MESH and not clash:
            elem.set("filename", str(src.resolve()))
            stems[src.stem] = src
            continue
        obj = cache / f"collision_{k}.obj"
        if not obj.exists():
            convert_collision_mesh(src, _floats(elem.get("scale"), 3, 1.0), cache, f"collision_{k}")
        elem.set("filename", str(obj))
        elem.attrib.pop("scale", None)
    for mj in root.findall("mujoco"):
        for comp in mj.findall("compiler"):
            comp.attrib.pop("meshdir", None)  # paths are absolute now
    stripped = cache / "robot.urdf"
    tree.write(stripped)
    spec = mujoco.MjSpec.from_file(str(stripped))
    # URDF default discardvisual=true drops every geom without contacts at compile time: our visual geoms. (Hidden in
    # the studio, where attach uses the scene's compiler; visible when this spec is compiled on its own.)
    spec.compiler.discardvisual = False
    compiler = root.find("mujoco/compiler")
    if compiler is None or "inertiafromgeom" not in compiler.attrib:
        # URDF semantics: a link without <inertial> has no mass. MuJoCo's default ("auto") would give it the mass of
        # its collision geoms at 1000 kg/m^3: ANYmal D's original URDF came out at 116.2 kg instead of 64.5 kg.
        spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE

    # 2. visuals back, one geom per material
    n_textured = n_colored = 0
    materials: dict[Path, str] = {}
    for k, vis in enumerate(visuals):
        body = spec.body(vis.link)
        if body is None:
            warnings.append(f"visual of link '{vis.link}' skipped: no such body")
            continue
        common = dict(pos=vis.xyz, quat=_rpy_quat(vis.rpy), contype=0, conaffinity=0, group=1, mass=0)
        if vis.kind != "mesh":
            rgba = vis.look.rgba or (0.5, 0.5, 0.5, 1.0)
            n_colored += vis.look.rgba is not None
            if vis.kind == "box":
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=vis.size / 2, rgba=rgba, **common)
            elif vis.kind == "cylinder":
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[vis.size[0], vis.size[1] / 2, 0],
                              rgba=rgba, **common)
            else:
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[vis.size[0], 0, 0], rgba=rgba, **common)
            continue
        if not vis.mesh.exists():
            warnings.append(f"visual mesh not found: {vis.mesh}")
            continue
        # one conversion per mesh file and scale, shared by every visual that uses it (ANYmal's four legs share
        # drive.dae: converting per visual gave four copies of each 2048 px texture)
        stem = "mesh_" + hashlib.sha1(f"{vis.mesh.resolve()}:{vis.scale.tolist()}".encode()).hexdigest()[:12]
        parts = cached_mesh_parts(vis.mesh, vis.scale, cache, stem)
        looks = _part_looks(vis, cache, stem, parts, warnings)
        for j, (obj, rgba, tex) in enumerate(looks):
            mesh_name = f"{stem}_{j}"
            if spec.mesh(mesh_name) is None:  # one mesh asset per part file, shared by every geom using it
                mesh = spec.add_mesh(name=mesh_name, file=str(obj))
                mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL  # visual shells need not be closed
            geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, **common)
            if tex is not None:
                name = materials.get(tex)
                if name is None:  # one texture and material per image file, shared by every geom using it
                    name = materials[tex] = f"tex{len(materials)}_{tex.stem}"
                    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(tex))
                    mat = spec.add_material(name=name)
                    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
                geom.material = name
                n_textured += 1
            elif rgba is not None:
                geom.rgba = rgba
                n_colored += 1
    return spec, warnings


def _part_looks(vis: Visual, cache: Path, stem: str, parts: list[Part], warnings: list[str]):
    """(obj, rgba, texture png) per part: the mesh file's own look, else the URDF material."""
    out = []
    for part in parts:
        if part.texture is not None or part.rgba is not None:
            out.append((part.obj, part.rgba, part.texture))
            continue
        tex = None
        if vis.look.texture is not None:
            if not vis.look.texture.exists():
                warnings.append(f"texture not found: {vis.look.texture}")
            elif not part.has_uv:
                warnings.append(f"texture {vis.look.texture.name} ignored: {vis.mesh.name} has no UV coordinates")
            else:
                tex = cache / f"urdf_texture_{hashlib.sha1(str(vis.look.texture).encode()).hexdigest()[:10]}.png"
                if not tex.exists():
                    from PIL import Image

                    Image.open(vis.look.texture).convert("RGBA").save(tex)
        out.append((part.obj, vis.look.rgba, tex))
    return out
