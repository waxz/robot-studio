"""Isaac Sim worker, first stage: the robot as Isaac loads it, without starting Isaac Sim.

Runs with the Isaac venv's interpreter (app config: simulators.isaac.python):

    python -I studio/workers/isaac_worker.py --address 127.0.0.1:PORT      (key in STUDIO_WORKER_AUTHKEY)

What it does:
- a URDF is converted to USD with NVIDIA's urdf-usd-converter, the engine of Isaac Sim 6's URDF importer (plain
  Python, about 1 s; cached in ~/.cache/robot_studio/isaac/). A USD asset is used as it is;
- bodies (prims with RigidBodyAPI), masses (MassAPI), joints (UsdPhysics joints) and geometry with its materials and
  textures (UsdPreviewSurface) are read from that USD with `pxr`;
- joints are posed with the USD joint frames (localPos0/Rot0, localPos1/Rot1, axis), the frames PhysX uses:
  child = parent * frame0 * motion(q) * frame1^-1.

What it does not do yet: run PhysX. So there is no collision check and no physics; the scene says so in its
`capabilities`. That needs Isaac Sim itself (SimulationApp, about 10 s to start) and comes with M4.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import xml.etree.ElementTree as ET
from importlib.metadata import version as pkg_version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the studio package, without installing it here

import numpy as np  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from studio.workers.base import SimWorker, serve  # noqa: E402
from studio.workers.urdf_packages import referenced_packages, resolve_uri  # noqa: E402

CACHE = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "robot_studio" / "isaac"
CONVERTER_VERSION = 1
WEB_TEXTURE_MAX = 1024
USD_SUFFIXES = {".usd", ".usda", ".usdc", ".usdz"}
AXES = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}


# ---- small math (column vectors, 4x4) ---------------------------------------------------------------------------
def _gf(m: Gf.Matrix4d) -> np.ndarray:
    return np.array(m, float).T  # Gf is row-vector: p' = p M


def _tf(pos, quat_wxyz) -> np.ndarray:
    w, x, y, z = quat_wxyz
    t = np.eye(4)
    t[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    t[:3, 3] = pos
    return t


def _quat(q: Gf.Quatf | Gf.Quatd) -> tuple:
    i = q.GetImaginary()
    return (q.GetReal(), i[0], i[1], i[2])


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    s = np.sin(angle / 2)
    return _tf((0, 0, 0), (np.cos(angle / 2), *(axis * s)))


def _mat_quat(r: np.ndarray) -> list[float]:
    """3x3 rotation -> (w, x, y, z)."""
    t = np.trace(r)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + r[i, i] - r[j, j] - r[k, k])
        q = [0.0] * 4
        q[0] = (r[k, j] - r[j, k]) / s
        q[i + 1], q[j + 1], q[k + 1] = s / 4, (r[j, i] + r[i, j]) / s, (r[k, i] + r[i, k]) / s
    q = np.array(q)
    return (q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)).tolist()


def _rpy_tf(pos, rpy_deg) -> np.ndarray:
    """Placement of an element: roll, pitch, yaw in degrees about fixed X, Y, Z."""
    r, p, y = np.radians(rpy_deg)
    return _tf(pos, (1, 0, 0, 0)) @ _rot(AXES["Z"], y) @ _rot(AXES["Y"], p) @ _rot(AXES["X"], r)


def _srgb(linear) -> tuple:
    c = np.clip(np.asarray(linear, float), 0, 1)
    return tuple(np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055))


# ---- URDF -> USD ------------------------------------------------------------------------------------------------
def urdf_mass(path: Path) -> float:
    return sum(float(m.get("value", 0)) for m in ET.parse(path).getroot().iterfind("./link/inertial/mass"))


def convert_urdf(path: Path) -> Path:
    """USD entry file of a URDF, converted once per URDF and mesh files."""
    from urdf_usd_converter import Converter, __version__ as conv_version

    packages = referenced_packages(path)
    files = [path]
    for m in ET.parse(path).getroot().iter("mesh"):
        try:
            files.append(resolve_uri(m.get("filename", ""), path.parent, packages))
        except FileNotFoundError:
            pass
    h = hashlib.sha1(f"v{CONVERTER_VERSION}:{conv_version}".encode())
    for f in sorted(set(files)):
        st = f.stat() if f.exists() else None
        h.update(f"{f}:{st.st_size if st else -1}:{st.st_mtime_ns if st else -1}".encode())
    out = CACHE / h.hexdigest()[:16]
    entries = sorted(out.glob("*.usda")) if out.exists() else []
    if entries:
        return entries[0]
    out.mkdir(parents=True, exist_ok=True)
    import usdex.core

    usdex.core.activateDiagnosticsDelegate()  # warnings only, as the converter's own command line does
    usdex.core.setDiagnosticsLevel(usdex.core.DiagnosticsLevel.eWarning)
    result = Converter(layer_structure=True, scene=False,
                       ros_packages=[{"name": n, "path": str(p)} for n, p in packages.items()]).convert(str(path),
                                                                                                         str(out))
    if not result:
        raise RuntimeError(f"urdf-usd-converter failed on {path}")
    return Path(result.path)


# ---- reading the USD --------------------------------------------------------------------------------------------
class Look:
    def __init__(self, rgba=None, texture: Path | None = None):
        self.rgba, self.texture = rgba, texture

    @property
    def kind(self) -> str:
        return "textured" if self.texture else "colored" if self.rgba is not None else "default"


def _value(inp):
    """Value of a shader input, following connections to material interface inputs."""
    if not inp:
        return None
    attrs = inp.GetValueProducingAttributes()
    return attrs[0].Get() if attrs else inp.Get()


def _material_look(prim: Usd.Prim) -> Look | None:
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not mat:
        return None
    shader = mat.ComputeSurfaceSource()[0]
    if not shader:
        return None
    opacity = _value(shader.GetInput("opacity"))
    alpha = float(opacity) if opacity is not None else 1.0
    diffuse = shader.GetInput("diffuseColor")
    if diffuse:
        for attr in diffuse.GetValueProducingAttributes():
            owner = UsdShade.Shader(attr.GetPrim())
            if owner and owner.GetShaderId() == "UsdUVTexture":  # a texture drives the colour
                asset = _value(owner.GetInput("file"))
                if asset is not None and asset.resolvedPath:
                    return Look(rgba=(1.0, 1.0, 1.0, alpha), texture=Path(asset.resolvedPath))
    value = _value(diffuse)
    if value is not None and not isinstance(value, Sdf.AssetPath):
        return Look(rgba=(*_srgb(value), alpha))
    return Look(rgba=(1.0, 1.0, 1.0, alpha))


def _display_color(prim: Usd.Prim) -> tuple | None:
    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor")
    if pv and pv.HasAuthoredValue():
        v = pv.ComputeFlattened()
        if v is not None and len(v):
            return (*_srgb(v[0]), 1.0)
    return None


def _gprim_parts(prim: Usd.Prim):
    """[(trimesh, Look)] of one gprim in its own frame."""
    import trimesh

    t = prim.GetTypeName()
    base_look = _material_look(prim) or Look(rgba=_display_color(prim))
    if t == "Mesh":
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], float)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], int)
        if not len(pts) or not len(counts):
            return []
        # triangulate (fan), remembering the corner index of every triangle corner
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        tri_corner, tri_face = [], []
        for f, (s, n) in enumerate(zip(starts, counts)):
            for k in range(1, n - 1):
                tri_corner.append((s, s + k, s + k + 1))
                tri_face.append(f)
        tri_corner, tri_face = np.asarray(tri_corner), np.asarray(tri_face)
        uv = None
        for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
            if pv.GetTypeName().role == "TextureCoordinate" or pv.GetPrimvarName() == "st":
                vals = np.asarray(pv.ComputeFlattened(), float)
                interp = pv.GetInterpolation()
                if interp == "faceVarying" and len(vals) == len(idx):
                    uv = vals
                elif interp in ("vertex", "varying") and len(vals) == len(pts):
                    uv = vals[idx]
                break
        subsets = UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "materialBind")
        groups = []
        used = np.zeros(len(counts), bool)
        for sub in subsets:
            faces = np.asarray(sub.GetIndicesAttr().Get() or [], int)
            used[faces] = True
            groups.append((faces, _material_look(sub.GetPrim()) or base_look))
        if not used.all():
            groups.append((np.nonzero(~used)[0], base_look))
        parts = []
        for faces, look in groups:
            sel = np.isin(tri_face, faces)
            corners = tri_corner[sel]
            if not len(corners):
                continue
            if uv is not None and look.texture is not None:  # unweld: one vertex per corner, with its UV
                verts = pts[idx[corners.ravel()]]
                m = trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1, 3), process=False)
                m.visual = trimesh.visual.TextureVisuals(uv=uv[corners.ravel()])
            else:
                m = trimesh.Trimesh(pts, idx[corners], process=False)
            parts.append((m, look))
        return parts
    if t == "Cube":
        s = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
        return [(trimesh.creation.box(extents=(s, s, s)), base_look)]
    if t == "Sphere":
        return [(trimesh.creation.icosphere(subdivisions=2, radius=float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())),
                 base_look)]
    if t in ("Cylinder", "Capsule"):
        g = UsdGeom.Cylinder(prim) if t == "Cylinder" else UsdGeom.Capsule(prim)
        r, h = float(g.GetRadiusAttr().Get()), float(g.GetHeightAttr().Get())
        m = trimesh.creation.cylinder(radius=r, height=h) if t == "Cylinder" else trimesh.creation.capsule(h, r)
        axis = g.GetAxisAttr().Get()
        if axis == "X":
            m.apply_transform(_rot(AXES["Y"], np.pi / 2))
        elif axis == "Y":
            m.apply_transform(_rot(AXES["X"], -np.pi / 2))
        return [(m, base_look)]
    return []


def _glb(mesh, look: Look) -> bytes:
    import trimesh
    from PIL import Image

    mesh = mesh.copy()
    if look.texture is not None and isinstance(mesh.visual, trimesh.visual.TextureVisuals):
        img = Image.open(look.texture).convert("RGB")
        if max(img.size) > WEB_TEXTURE_MAX:
            img.thumbnail((WEB_TEXTURE_MAX, WEB_TEXTURE_MAX))
        mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv,
                                                    material=trimesh.visual.material.SimpleMaterial(image=img))
    else:
        rgba = look.rgba if look.rgba is not None else (0.5, 0.5, 0.5, 1.0)
        # uint8: trimesh reads float colours as 0..1 and clips, so floats in 0..255 all came out white
        mesh.visual = trimesh.visual.ColorVisuals(mesh, face_colors=np.round(np.asarray(rgba) * 255).astype(np.uint8))
    buf = io.BytesIO()
    mesh.export(buf, file_type="glb")
    return buf.getvalue()


class Robot:
    """One robot element: its USD bodies, joints and geometry; forward kinematics from the joint frames."""

    def __init__(self, eid: str, entry: Path, pose: dict, warnings: list):
        self.eid = eid
        self.stage = Usd.Stage.Open(str(entry))
        stage = self.stage
        self.up_ok = UsdGeom.GetStageUpAxis(stage) == "Z"
        if not self.up_ok:
            warnings.append({"element": eid, "message": f"stage up axis {UsdGeom.GetStageUpAxis(stage)}; "
                                                        f"Z expected"})
        cache = UsdGeom.XformCache()
        self.prims = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if not self.prims:
            raise ValueError(f"{entry}: no rigid bodies (UsdPhysics.RigidBodyAPI)")
        index = {p.GetPath(): i for i, p in enumerate(self.prims)}
        self.rest = [_gf(cache.GetLocalToWorldTransform(p)) for p in self.prims]
        self.parent = [-1] * len(self.prims)
        self.joint = [None] * len(self.prims)  # per child body: dict
        self.joints = []
        for jp in stage.Traverse():
            if not jp.IsA(UsdPhysics.Joint):
                continue
            j = UsdPhysics.Joint(jp)
            b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            child, off1 = self._body_of(b1[0], index, cache) if b1 else (-1, np.eye(4))
            if child < 0:
                continue
            parent, off0 = self._body_of(b0[0], index, cache) if b0 else (-1, np.eye(4))
            kind = {"PhysicsRevoluteJoint": "hinge", "PhysicsPrismaticJoint": "slide",
                    "PhysicsFixedJoint": "fixed"}.get(jp.GetTypeName())
            if kind is None:
                warnings.append({"element": eid, "message": f"joint {jp.GetName()} ({jp.GetTypeName()}) posed as fixed"})
                kind = "fixed"
            info = {"name": jp.GetName(), "type": kind, "child": child, "parent": parent,
                    "f0": off0 @ _tf(j.GetLocalPos0Attr().Get() or (0, 0, 0),
                                     _quat(j.GetLocalRot0Attr().Get() or Gf.Quatf(1))),
                    "f1": off1 @ _tf(j.GetLocalPos1Attr().Get() or (0, 0, 0),
                                     _quat(j.GetLocalRot1Attr().Get() or Gf.Quatf(1))),
                    "axis": AXES.get(jp.GetAttribute("physics:axis").Get() or "X", AXES["X"]), "range": None,
                    "value": 0.0}
            if kind in ("hinge", "slide"):
                lo, hi = jp.GetAttribute("physics:lowerLimit").Get(), jp.GetAttribute("physics:upperLimit").Get()
                if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
                    scale = np.pi / 180 if kind == "hinge" else 1.0  # USD revolute limits are in degrees
                    info["range"] = [lo * scale, hi * scale]
                self.joints.append(info)
            self.parent[child], self.joint[child] = parent, info
        self.place = _rpy_tf(pose.get("pos", [0, 0, 0]), pose.get("rpy_deg", [0, 0, 0]))
        self.order = self._topological()
        # check: the joint frames must reproduce the authored rest pose at q = 0
        err = max(np.abs(a - b).max() for a, b in zip(self.fk(), [self.place @ r for r in self.rest]))
        if err > 1e-4:
            warnings.append({"element": eid, "message": f"joint frames differ from the authored pose by {err:.2g}"})

    def _body_of(self, path, index: dict, cache) -> tuple[int, np.ndarray]:
        """The rigid body a joint target belongs to, and the target's frame in that body. A target can be a plain
        Xform inside a body (ANYmal D's box_base, a massless URDF link the converter did not make a body)."""
        prim = self.stage.GetPrimAtPath(path)
        p = prim
        while p and p.GetPath() not in index:
            p = p.GetParent()
        if not p:
            return -1, np.eye(4)
        body = index[p.GetPath()]
        return body, np.linalg.inv(self.rest[body]) @ _gf(cache.GetLocalToWorldTransform(prim))

    def rigid_group(self, i: int) -> list[int]:
        """Bodies joined to body i by fixed joints (directly or through others)."""
        adj: dict[int, list[int]] = {}
        for c, j in enumerate(self.joint):
            if j is not None and j["type"] == "fixed" and self.parent[c] >= 0:
                adj.setdefault(c, []).append(self.parent[c])
                adj.setdefault(self.parent[c], []).append(c)
        seen, stack = {i}, [i]
        while stack:
            for nb in adj.get(stack.pop(), []):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return sorted(seen)

    def _topological(self) -> list[int]:
        children: dict[int, list[int]] = {}
        for c, p in enumerate(self.parent):
            children.setdefault(p, []).append(c)
        order, stack = [], list(children.get(-1, []))
        while stack:
            b = stack.pop()
            order.append(b)
            stack.extend(children.get(b, []))
        return order

    def fk(self) -> list[np.ndarray]:
        """World transform of every body. A root keeps its authored pose (placed by the element's pose), unless a
        joint attaches it to the world, whose frames then place it."""
        world = [None] * len(self.prims)
        for b in self.order:
            j, p = self.joint[b], self.parent[b]
            if j is None:
                world[b] = self.place @ self.rest[b]
            else:
                anchor = self.place if p < 0 else world[p]
                world[b] = anchor @ j["f0"] @ self._motion(j) @ np.linalg.inv(j["f1"])
        return world

    @staticmethod
    def _motion(j: dict) -> np.ndarray:
        if j["type"] == "hinge":
            return _rot(j["axis"], j["value"])
        if j["type"] == "slide":
            return _tf(j["axis"] * j["value"], (1, 0, 0, 0))
        return np.eye(4)

    def masses(self) -> list[tuple[float, list, list]]:
        out = []
        for p in self.prims:
            m = UsdPhysics.MassAPI(p)
            mass = m.GetMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
            com = m.GetCenterOfMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
            inertia = m.GetDiagonalInertiaAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
            out.append((float(mass or 0.0), list(com) if com is not None else [0, 0, 0],
                        list(inertia) if inertia is not None else [0, 0, 0]))
        return out

    def geometry(self):
        """[(body index, kind, trimesh in body frame, Look)]"""
        cache = UsdGeom.XformCache()
        bodies = {p.GetPath() for p in self.prims}
        out = []
        for i, body in enumerate(self.prims):
            inv = np.linalg.inv(_gf(cache.GetLocalToWorldTransform(body)))
            it = iter(Usd.PrimRange(body))
            for prim in it:
                if prim != body and prim.GetPath() in bodies:
                    it.PruneChildren()
                    continue
                if not prim.IsA(UsdGeom.Gprim):
                    continue
                collision = prim.HasAPI(UsdPhysics.CollisionAPI)
                if not collision and UsdGeom.Imageable(prim).ComputePurpose() in ("guide", "proxy"):
                    continue
                rel = inv @ _gf(cache.GetLocalToWorldTransform(prim))
                for mesh, look in _gprim_parts(prim):
                    mesh.apply_transform(rel)
                    out.append((i, "collision" if collision else "visual", mesh, look))
        return out


class IsaacWorker(SimWorker):
    simulator = "isaac"
    formats = {"urdf", "usd"}

    def __init__(self):
        self.robots: dict[str, Robot] = {}
        self.scene_bodies: list[tuple[str | None, int]] = []  # scene body index -> (element, robot body index)
        self.highlight: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def version(self) -> str:
        try:
            return f"{pkg_version('isaacsim')} (USD reader; urdf-usd-converter {pkg_version('urdf-usd-converter')})"
        except Exception:
            return "USD reader"

    def build(self, project: dict) -> dict:
        warnings: list[dict] = []
        self.robots.clear()
        self.highlight.clear()
        bodies = [{"name": "world", "element": None, "parent": 0, "mass": 0.0, "subtree_mass": 0.0, "joints": [],
                   "com": [0, 0, 0], "inertia": [0, 0, 0]}]
        self.scene_bodies = [(None, -1)]
        meshes, planes, elements = [], [], {}
        for el in project["elements"]:
            eid = el["id"]
            if el["type"] == "ground":
                planes.append({"element": eid, "pos": [0, 0, 0], "quat": [1, 0, 0, 0]})
                elements[eid] = {"type": "ground"}
                continue
            if el["type"] != "robot":
                warnings.append({"element": eid, "message": f"type '{el['type']}' is not supported yet"})
                continue
            path = Path(el["asset"])
            suffix = path.suffix.lower()
            if suffix == ".urdf":
                entry, source_mass = convert_urdf(path), urdf_mass(path)
            elif suffix in USD_SUFFIXES:
                entry, source_mass = path, None
            else:
                raise ValueError(f"Isaac loads URDF or USD, not '{suffix}' ({path}); convert it or switch the "
                                 f"simulator")
            robot = Robot(eid, entry, el.get("pose") or {}, warnings)
            for name, value in (el.get("initial_joints") or {}).items():
                j = next((j for j in robot.joints if j["name"] == name), None)
                if j is None:
                    warnings.append({"element": eid, "message": f"initial_joints: no hinge/slide joint '{name}'"})
                else:
                    j["value"] = float(value)
            robot.q0 = {j["name"]: j["value"] for j in robot.joints}
            self.robots[eid] = robot
            offset = len(bodies)
            masses = robot.masses()
            for i, p in enumerate(robot.prims):
                parent = robot.parent[i]
                bodies.append({"name": f"{eid}/{p.GetName()}", "element": eid,
                               "parent": offset + parent if parent >= 0 else 0, "mass": masses[i][0],
                               "subtree_mass": 0.0, "com": masses[i][1], "inertia": masses[i][2],
                               "joints": [f"{eid}/{robot.joint[i]['name']}"] if robot.joint[i] is not None
                               and robot.joint[i]["type"] != "fixed" else []})
                self.scene_bodies.append((eid, i))
            looks = {"visual": 0, "textured": 0, "colored": 0, "default": 0}
            for b, kind, mesh, look in robot.geometry():
                meshes.append({"body": offset + b, "kind": kind, "glb": _glb(mesh, look)})
                if kind == "visual":
                    looks["visual"] += 1
                    looks[look.kind] += 1
                    v, f = self.highlight.get(offset + b, (np.zeros((0, 3)), np.zeros((0, 3), int)))
                    self.highlight[offset + b] = (np.vstack([v, mesh.vertices]), np.vstack([f, mesh.faces + len(v)]))
            mass = sum(m[0] for m in masses)
            if source_mass is not None and abs(mass - source_mass) > 1e-4 * max(1.0, source_mass):
                warnings.append({"element": eid, "message": f"mass in the USD {mass:.4f} kg differs from the URDF's "
                                                            f"{source_mass:.4f} kg"})
            if looks["visual"] and looks["default"] == looks["visual"]:
                warnings.append({"element": eid, "message": "no colours or textures: drawn in default grey"})
            joints = [{"name": j["name"], "type": j["type"], "range": j["range"], "value": j["value"],
                       "body": offset + j["child"], "axis": j["axis"].tolist()} for j in robot.joints]
            roots = [i for i, p in enumerate(robot.parent) if p < 0]
            elements[eid] = {"type": "robot", "asset": el["asset"], "usd": str(entry), "mass": mass,
                             "source_mass": source_mass if source_mass is not None else mass,
                             "root_body": offset + roots[0], "joints": joints, "nu": 0,
                             "nq": len(joints) + (7 if el.get("base", "floating") == "floating" else 0),
                             "nv": len(joints) + (6 if el.get("base", "floating") == "floating" else 0),
                             "nbody": len(robot.prims), "looks": looks}
        # subtree masses
        for i in range(len(bodies) - 1, 0, -1):
            bodies[i]["subtree_mass"] += bodies[i]["mass"]
            bodies[bodies[i]["parent"]]["subtree_mass"] += bodies[i]["subtree_mass"]
        return {"simulator": self.simulator, "version": self.version(), "bodies": bodies, "meshes": meshes,
                "planes": planes, "poses": self._poses(), "elements": elements,
                "total_mass": bodies[0]["subtree_mass"], "warnings": warnings,
                "capabilities": {"collision": False, "physics": False,
                                 "note": "USD reader: joints posed from the USD joint frames; PhysX (collision, "
                                         "physics) arrives with M4"}}

    def _poses(self) -> dict:
        world = {eid: r.fk() for eid, r in self.robots.items()}
        pos = np.zeros((len(self.scene_bodies), 3), np.float32)
        quat = np.zeros((len(self.scene_bodies), 4), np.float32)
        quat[:, 0] = 1
        for k, (eid, i) in enumerate(self.scene_bodies):
            if eid is None:
                continue
            t = world[eid][i]
            pos[k] = t[:3, 3]
            quat[k] = _mat_quat(t[:3, :3] / np.cbrt(np.linalg.det(t[:3, :3])))
        return {"pos": pos, "quat": quat}

    def set_joints(self, element: str, joints: dict[str, float], check: bool = False) -> dict:
        robot = self.robots[element]
        by_name = {j["name"]: j for j in robot.joints}
        for name, value in joints.items():
            by_name[name]["value"] = float(value)
        return {"poses": self._poses(), "values": {n: by_name[n]["value"] for n in joints}, "limited": {},
                "collision_checked": False}

    def reset(self) -> dict:
        for r in self.robots.values():
            for j in r.joints:
                j["value"] = r.q0[j["name"]]
        return self._poses()

    def free_range(self, element: str, joint: str, steps: int = 180) -> dict:
        j = next(j for j in self.robots[element].joints if j["name"] == joint)
        lo, hi = j["range"] or ([-np.pi, np.pi] if j["type"] == "hinge" else [-1.0, 1.0])
        return {"lo": lo, "hi": hi, "limits": [lo, hi], "blocked_lo": [], "blocked_hi": [], "collision_checked": False}

    def body_mesh(self, body: int) -> dict:
        """The rigid part the body belongs to (bodies joined by fixed joints), in the body's frame."""
        eid, i = self.scene_bodies[body]
        if eid is None:
            return {"vertices": np.zeros((0, 3), np.float32), "faces": np.zeros((0, 3), np.int32)}
        robot = self.robots[eid]
        offset = body - i
        world = robot.fk()
        inv = np.linalg.inv(world[i])
        verts, faces, n = [], [], 0
        for k in robot.rigid_group(i):
            v, f = self.highlight.get(offset + k, (None, None))
            if v is None or not len(f):
                continue
            rel = inv @ world[k]
            verts.append(v @ rel[:3, :3].T + rel[:3, 3])
            faces.append(f + n)
            n += len(v)
        if not verts:
            return {"vertices": np.zeros((0, 3), np.float32), "faces": np.zeros((0, 3), np.int32)}
        return {"vertices": np.vstack(verts).astype(np.float32), "faces": np.vstack(faces).astype(np.int32)}


if __name__ == "__main__":
    serve(IsaacWorker())
