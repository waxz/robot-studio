"""Isaac Sim worker: the robot as Isaac loads it, and PhysX for the collision check.

Runs with the Isaac venv's interpreter (app config: simulators.isaac.python):

    python -I studio/workers/isaac_worker.py --address 127.0.0.1:PORT      (key in STUDIO_WORKER_AUTHKEY)

Scene (always):
- a URDF is converted to USD with NVIDIA's urdf-usd-converter, the engine of Isaac Sim 6's URDF importer (run as a
  subprocess, about 1 s; cached in ~/.cache/robot_studio/isaac/). A USD asset is used as it is;
- bodies (prims with RigidBodyAPI), masses (MassAPI), joints (UsdPhysics joints) and geometry with its materials and
  textures (UsdPreviewSurface) are read from that USD;
- joints are posed with the USD joint frames (localPos0/Rot0, localPos1/Rot1, axis), the frames PhysX uses:
  child = parent * frame0 * motion(q) * frame1^-1.

Collision check (when STUDIO_ISAAC_PHYSX=1, set by the studio when the config accepts the EULA): Isaac Sim is started
headless when the worker starts (about 9 s), before `pxr` is imported, so everything uses Isaac's own USD. PhysX then
runs a copy of the scene in which every robot link is a kinematic body (joints switched off), moved by kinematic
targets to the poses above; its contact reports give the penetration depth of each pair of collision shapes. The rules
for limiting moves are the studio's (ContactLimits), the same as for MuJoCo. Physics stepping comes with M4.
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

PHYSX = os.environ.get("STUDIO_ISAAC_PHYSX") == "1"
APP = None
if PHYSX:  # Isaac Sim before pxr: the worker must use Kit's USD build, not the converter's
    from isaacsim import SimulationApp

    APP = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from studio.workers.base import ContactLimits, SimWorker, serve  # noqa: E402
from studio.workers.shapes import expand  # noqa: E402
from studio.workers.urdf_packages import referenced_packages, resolve_uri  # noqa: E402

CACHE = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "robot_studio" / "isaac"
CONVERTER_VERSION = 1
PHYSX_DT = 1 / 60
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
    """USD entry file of a URDF, converted once per URDF and mesh files. The converter runs as a subprocess: its
    USD library (usd-exchange) must not meet Isaac Sim's in this process."""
    import subprocess
    from importlib.metadata import version as v

    packages = referenced_packages(path)
    files = [path]
    for m in ET.parse(path).getroot().iter("mesh"):
        try:
            files.append(resolve_uri(m.get("filename", ""), path.parent, packages))
        except FileNotFoundError:
            pass
    h = hashlib.sha1(f"v{CONVERTER_VERSION}:{v('urdf-usd-converter')}".encode())
    for f in sorted(set(files)):
        st = f.stat() if f.exists() else None
        h.update(f"{f}:{st.st_size if st else -1}:{st.st_mtime_ns if st else -1}".encode())
    out = CACHE / h.hexdigest()[:16]
    entries = sorted(out.glob("*.usda")) if out.exists() else []
    if entries:
        return entries[0]
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "urdf_usd_converter", str(path), str(out)]
    for n, p in packages.items():
        cmd += ["--package", f"{n}={p}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    entries = sorted(out.glob("*.usda"))
    if r.returncode != 0 or not entries:
        raise RuntimeError(f"urdf-usd-converter failed on {path}: {(r.stderr or r.stdout).strip()[-800:]}")
    return entries[0]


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
                # a subset's faces use a few of the mesh's points: keeping all of them made every part of a
                # multi-material mesh carry the whole point set (hull volumes 9x too large, GLBs too big)
                m.remove_unreferenced_vertices()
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


def shape_mesh(shape: dict):
    """A primitive as a trimesh mesh in its own frame (sizes as in studio.workers.shapes)."""
    import trimesh

    kind, size = shape["type"], shape["size"]
    if kind == "box":
        return trimesh.creation.box(extents=size)
    if kind == "sphere":
        return trimesh.creation.icosphere(subdivisions=3, radius=size[0])
    if kind == "cylinder":
        return trimesh.creation.cylinder(radius=size[0], height=size[1], sections=48)
    if kind == "capsule":
        return trimesh.creation.capsule(height=size[1], radius=size[0], count=[48, 24])
    if kind == "prism":
        from studio.workers.shapes import prism_mesh

        return trimesh.Trimesh(*prism_mesh(shape["verts"], size[0]), process=False)
    raise ValueError(f"unknown shape type '{kind}'")


class Robot:
    """One robot element: its USD bodies, joints and geometry; forward kinematics from the joint frames."""

    def __init__(self, eid: str, entry: Path, pose: dict, warnings: list):
        self.eid = eid
        self.entry = entry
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
            axes = m.GetPrincipalAxesAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
            out.append((float(mass or 0.0), list(com) if com is not None else [0, 0, 0],
                        list(inertia) if inertia is not None else [0, 0, 0],
                        _quat(axes) if axes is not None else (1.0, 0.0, 0.0, 0.0)))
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


def add_shape_prim(stage, path: str, shape: dict, t: np.ndarray, body: str | None) -> Usd.Prim:
    """A prop or generated shape as a USD gprim with a collider and a friction material. body: None (a static
    collider), "kinematic" or "dynamic" (a rigid body with the shape's mass)."""
    from pxr import PhysxSchema

    size = shape["size"]
    kind = shape["type"]
    if kind == "box":
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(1.0)
    elif kind == "sphere":
        g = UsdGeom.Sphere.Define(stage, path)
        g.CreateRadiusAttr(float(size[0]))
    elif kind == "prism":  # a polygon slab: a mesh, collided as its convex hull (the pieces are convex)
        from studio.workers.shapes import prism_mesh

        pts, faces = prism_mesh(shape["verts"], size[0])
        g = UsdGeom.Mesh.Define(stage, path)
        g.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in pts])
        g.CreateFaceVertexCountsAttr([3] * len(faces))
        g.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
        UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr("convexHull")
    else:
        g = UsdGeom.Cylinder.Define(stage, path) if kind == "cylinder" else UsdGeom.Capsule.Define(stage, path)
        g.CreateRadiusAttr(float(size[0]))
        g.CreateHeightAttr(float(size[1]))
        g.CreateAxisAttr("Z")
    g.AddTransformOp().Set(Gf.Matrix4d(t.T.tolist()))
    if kind == "box":
        g.AddScaleOp().Set(Gf.Vec3f(*[float(x) for x in size]))
    prim = g.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    mat = UsdShade.Material.Define(stage, path + "_material")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(float(shape["friction"]))
    pm.CreateDynamicFrictionAttr(float(shape["friction"]))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    if body is not None:
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(body == "kinematic")
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(shape["mass"]))
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.0)
    return prim


class PhysxContacts:
    """A PhysX copy of the scene for contact queries: every robot link is a kinematic body (joints off), moved by
    kinematic targets; the floor is a static plane. Contact reports come per pair of collision shapes and only as
    changes (found, persists, lost), so the current set is kept here and reduced to the deepest contact per body pair.
    Learned on ANYmal D: teleporting kinematic bodies (set_transforms) stops producing contact events after the first
    move, kinematic targets do not; a target is reached during the step, so each query runs two steps."""

    def __init__(self, robots: dict, scene_index: dict, ground: bool, shapes: list | None = None):
        import omni.physics.tensors as tensors
        import omni.physx
        import omni.usd
        from pxr import PhysicsSchemaTools, PhysxSchema

        self._decode = PhysicsSchemaTools.intToSdfPath
        self.sim = omni.physx.get_physx_simulation_interface()
        self.physx = omni.physx.get_physx_interface()
        ctx = omni.usd.get_context()
        if PhysxContacts.attached:
            self.sim.detach_stage()
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        scene.CreateGravityMagnitudeAttr(0.0)
        px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        px.CreateReportKinematicKinematicPairsAttr(True)
        px.CreateReportKinematicStaticPairsAttr(True)
        px.CreateEnableGPUDynamicsAttr(False)
        px.CreateBroadphaseTypeAttr("MBP")
        self.path_index: dict[str, int] = {}  # Kit prim path -> scene body index
        patterns, self.robot_paths = [], {}
        for k, (eid, robot) in enumerate(robots.items()):
            root = f"/World/r{k}"
            prim = stage.DefinePrim(root, "Xform")
            prim.GetReferences().AddReference(str(robot.entry))
            default = str(robot.stage.GetDefaultPrim().GetPath())
            for i, body in enumerate(robot.prims):
                self.path_index[root + str(body.GetPath())[len(default):]] = scene_index[(eid, i)]
            for p in Usd.PrimRange(prim):
                if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                    p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                    p.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
                    PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
                    PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateSleepThresholdAttr(0.0)
                if p.IsA(UsdPhysics.Joint):
                    p.SetActive(False)
            patterns.append(f"{root}/**")
        for sh in shapes or []:  # props and generated shapes: static colliders; dynamic props move kinematically here
            path = f"/World/shapes/s{sh['index']}"
            add_shape_prim(stage, path, sh["shape"], sh["T"], "kinematic" if sh["shape"]["dynamic"] else None)
            self.path_index[path] = sh["index"]
            if sh["shape"]["dynamic"]:
                patterns.append(path)
        if ground:
            plane = UsdGeom.Plane.Define(stage, "/World/ground")
            plane.CreateAxisAttr("Z")
            UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
            self.path_index["/World/ground"] = 0
        self.sim.attach_stage(ctx.get_stage_id())
        PhysxContacts.attached = True
        self.physx.start_simulation()
        self.t = 0.0
        self.physx.update_simulation(PHYSX_DT, self.t)
        self.view = tensors.create_simulation_view("numpy", ctx.get_stage_id())
        # nothing that moves (no robot, no dynamic prop: a conveyor line): no view (an empty pattern list gives one
        # without a backend), and no contacts to find: static colliders do not touch each other
        self.rb = self.view.create_rigid_body_view(patterns) if patterns else None
        self.rb_index = [self.path_index.get(p, -1) for p in self.rb.prim_paths] if self.rb is not None else []
        self.indices = np.arange(len(self.rb_index), dtype=np.uint32)
        self.state: dict[tuple[int, int], tuple[tuple[int, int], float]] = {}  # collider pair -> (body pair, depth)

    attached = False

    def query(self, world: dict[int, np.ndarray]) -> dict[tuple[int, int], float]:
        """world: scene body index -> 4x4 pose. Returns {body pair: deepest penetration (m)}."""
        if self.rb is None:
            return {}
        data = np.zeros((self.rb.count, 7), np.float32)
        for k, b in enumerate(self.rb_index):
            t = world.get(b)
            if t is None:
                continue
            r = t[:3, :3] / np.cbrt(np.linalg.det(t[:3, :3]))
            q = _mat_quat(r)
            data[k, :3] = t[:3, 3]
            data[k, 3:] = (q[1], q[2], q[3], q[0])
        self.rb.set_kinematic_targets(data, self.indices)
        for _ in range(2):
            self.t += PHYSX_DT
            self.physx.update_simulation(PHYSX_DT, self.t)
            headers, cdata = self.sim.get_contact_report()
            for h in headers:
                key = (int(h.collider0), int(h.collider1))
                if str(h.type).endswith("LOST"):
                    self.state.pop(key, None)
                    continue
                if not h.num_contact_data:
                    continue
                a = self.path_index.get(str(self._decode(h.actor0)), -1)
                b = self.path_index.get(str(self._decode(h.actor1)), -1)
                sep = min(cdata[h.contact_data_offset + k].separation for k in range(h.num_contact_data))
                if a >= 0 and b >= 0 and a != b:
                    self.state[key] = ((min(a, b), max(a, b)), float(-sep))
        out: dict[tuple[int, int], float] = {}
        for pair, depth in self.state.values():
            out[pair] = max(out.get(pair, 0.0), depth)
        return out


class PhysxDynamics:
    """The scene simulated by PhysX: each robot keeps its articulation (a floating base has its world anchor joint
    switched off; the URDF converter anchors the root), every hinge and slide joint gets a PhysX drive (the hold: its
    stiffness and damping are kp and kd, 0 for limp), the floor is a static plane, gravity is on the scene. After each
    step the link poses are not read one by one: the joint values and the root pose are, and the studio's forward
    kinematics (the same USD joint frames) gives the rest."""

    def __init__(self, robots: dict, ground: bool, gravity: float, dt: float, shapes: list | None = None):
        import omni.physics.tensors as tensors
        import omni.physx
        import omni.usd
        from pxr import PhysicsSchemaTools, PhysxSchema

        self._decode = PhysicsSchemaTools.intToSdfPath
        self.sim = omni.physx.get_physx_simulation_interface()
        self.physx = omni.physx.get_physx_interface()
        self.dt = dt
        ctx = omni.usd.get_context()
        if PhysxContacts.attached:
            self.sim.detach_stage()
        ctx.new_stage()
        stage = self.stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        scene = self.scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(float(gravity))
        px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        px.CreateTimeStepsPerSecondAttr(int(round(1 / dt)))
        px.CreateEnableGPUDynamicsAttr(False)
        px.CreateBroadphaseTypeAttr("MBP")
        self.items = []  # (element, robot, articulation root path)
        for k, (eid, robot) in enumerate(robots.items()):
            root = f"/World/r{k}"
            prim = stage.DefinePrim(root, "Xform")
            prim.GetReferences().AddReference(str(robot.entry))
            UsdGeom.Xformable(prim).AddTransformOp().Set(Gf.Matrix4d(robot.place.T.tolist()))
            articulation = None
            for p in Usd.PrimRange(prim):
                if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                    articulation = str(p.GetPath())
                    # links of one robot do not collide with each other in the dynamics (as usual for legged robots
                    # in Isaac; MuJoCo similarly filters a body against its parent's weld group): their shapes
                    # overlap where links are welded or jointed, and the contacts would jam the joints
                    PhysxSchema.PhysxArticulationAPI.Apply(p).CreateEnabledSelfCollisionsAttr(False)
                if p.IsA(UsdPhysics.Joint):
                    j = UsdPhysics.Joint(p)
                    b0 = j.GetBody0Rel().GetTargets()
                    anchored = not b0 or not stage.GetPrimAtPath(b0[0]).HasAPI(UsdPhysics.RigidBodyAPI)
                    if anchored and robot.base == "floating":
                        # the converter's root_joint: base fixed to the robot's top Xform (not a body), i.e. the world
                        p.SetActive(False)
                        continue
                    kind = {"PhysicsRevoluteJoint": "angular", "PhysicsPrismaticJoint": "linear"}.get(p.GetTypeName())
                    if kind:
                        drive = UsdPhysics.DriveAPI.Apply(p, kind)
                        drive.CreateStiffnessAttr(0.0)
                        drive.CreateDampingAttr(0.0)
                        drive.CreateMaxForceAttr(1e6)
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
            if articulation is None:
                raise RuntimeError(f"{eid}: no articulation root in {robot.entry}")
            self.items.append((eid, robot, articulation))
        self.shapes = [sh for sh in shapes or []]
        for sh in self.shapes:
            add_shape_prim(stage, f"/World/shapes/s{sh['index']}", sh["shape"], sh["T"],
                           "dynamic" if sh["shape"]["dynamic"] else None)
        if ground:
            plane = UsdGeom.Plane.Define(stage, "/World/ground")
            plane.CreateAxisAttr("Z")
            UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
        self.sim.attach_stage(ctx.get_stage_id())
        PhysxContacts.attached = True
        self.physx.start_simulation()
        self.physx.update_simulation(dt, 0.0)  # PhysX parses the stage on the first update; views need it
        self.t = 0.0
        self.view = tensors.create_simulation_view("numpy", ctx.get_stage_id())
        self.moving = [sh for sh in self.shapes if sh["shape"]["dynamic"]]
        self.shape_view = (self.view.create_rigid_body_view([f"/World/shapes/s{sh['index']}" for sh in self.moving])
                           if self.moving else None)
        if self.shape_view is not None:  # the view's order, by path
            order = {p: k for k, p in enumerate(self.shape_view.prim_paths)}
            self.moving.sort(key=lambda sh: order[f"/World/shapes/s{sh['index']}"])
        self.arts = []
        for eid, robot, path in self.items:
            av = self.view.create_articulation_view(path)
            meta = av.shared_metatype
            by_name = {j["name"]: j for j in robot.joints}
            dofs = [by_name.get(n) for n in meta.dof_names]
            q = np.array([[d["value"] if d else 0.0 for d in dofs]], np.float32)
            idx = np.arange(1, dtype=np.uint32)
            av.set_dof_positions(q, idx)
            av.set_dof_velocities(np.zeros_like(q), idx)
            av.set_dof_position_targets(q, idx)
            root_i = next(i for i, prim in enumerate(robot.prims) if str(prim.GetPath()).endswith(path.split("/")[-1])
                          and robot.parent[i] < 0)
            self.arts.append({"element": eid, "robot": robot, "view": av, "dofs": dofs, "targets": q.copy(),
                              "gains": None, "root": root_i})
        self.contacts: list = []
        self._contact_state: dict = {}

    def set_gravity(self, g: float) -> None:
        self.scene.GetGravityMagnitudeAttr().Set(float(g))

    def set_targets(self, targets: dict) -> None:
        for a in self.arts:
            for name, v in (targets or {}).get(a["element"], {}).items():
                for k, d in enumerate(a["dofs"]):
                    if d is not None and d["name"] == name:
                        a["targets"][0, k] = float(v)

    def step(self, n: int, hold: dict | None) -> bool:
        """n physics steps; False if the state is no longer finite."""
        idx = np.arange(1, dtype=np.uint32)
        for a in self.arts:
            gains = (float(hold["kp"]), float(hold["kd"])) if hold else (0.0, 0.0)
            if gains != a["gains"]:
                shape = a["targets"].shape
                a["view"].set_dof_stiffnesses(np.full(shape, gains[0], np.float32), idx)
                a["view"].set_dof_dampings(np.full(shape, gains[1], np.float32), idx)
                a["gains"] = gains
            a["view"].set_dof_position_targets(a["targets"], idx)
        for _ in range(max(1, n)):
            self.t += self.dt
            self.physx.update_simulation(self.dt, self.t)
            headers, cdata = self.sim.get_contact_report()
            for h in headers:  # reports come as changes: keep the current set per pair of shapes
                key = (int(h.collider0), int(h.collider1))
                if str(h.type).endswith("LOST"):
                    self._contact_state.pop(key, None)
                elif h.num_contact_data:
                    self._contact_state[key] = [list(cdata[h.contact_data_offset + k].position)
                                                for k in range(h.num_contact_data)]
        self.contacts = [p for pts in self._contact_state.values() for p in pts][:200]
        ok = True
        if self.shape_view is not None:  # dynamic props: their poses
            tf = np.asarray(self.shape_view.get_transforms())
            if not np.all(np.isfinite(tf)):
                ok = False
            else:
                for sh, row in zip(self.moving, tf):
                    sh["T"] = _tf(row[:3], (row[6], row[3], row[4], row[5]))
        for a in self.arts:  # back into the robot: joint values and root pose; forward kinematics does the rest
            q = np.asarray(a["view"].get_dof_positions())[0]
            lt = np.asarray(a["view"].get_link_transforms())[0]
            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(lt))):
                ok = False
                continue
            for d, v in zip(a["dofs"], q):
                if d is not None:
                    d["value"] = float(v)
            robot = a["robot"]
            root_t = np.asarray(a["view"].get_root_transforms())[0]
            t = _tf(root_t[:3], (root_t[6], root_t[3], root_t[4], root_t[5]))
            robot.place = t @ np.linalg.inv(robot.rest[a["root"]])
        return ok


class IsaacWorker(SimWorker, ContactLimits):
    simulator = "isaac"
    formats = {"urdf", "usd"}

    DT = 0.005  # s: PhysX step of the dynamic scene

    def __init__(self):
        self.physx: PhysxContacts | None = None
        self.dyn: PhysxDynamics | None = None
        self.gravity = 9.81
        self._ground = False
        self.body_names: list[str] = []
        self.robots: dict[str, Robot] = {}
        self.scene_bodies: list[tuple[str | None, int]] = []  # scene body index -> (element, robot body index)
        self.highlight: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.shapes: list[dict] = []  # props and generated shapes: {"index": scene body, "shape", "T", "T0"}

    def version(self) -> str:
        try:
            mode = "PhysX" if APP is not None else "USD reader, no PhysX"
            return f"{pkg_version('isaacsim')} ({mode}; urdf-usd-converter {pkg_version('urdf-usd-converter')})"
        except Exception:
            return "USD reader"

    def build(self, project: dict) -> dict:
        warnings: list[dict] = []
        ph = (project.get("physics") or {}).get("isaac") or {}
        self.DT = float(ph.get("dt", IsaacWorker.DT))
        self.gravity = -float((ph.get("gravity") or [0.0, 0.0, -9.81])[2])  # PhysX scene: magnitude along -z
        self.robots.clear()
        self.highlight.clear()
        bodies = [{"name": "world", "element": None, "parent": 0, "mass": 0.0, "subtree_mass": 0.0, "joints": [],
                   "com": [0, 0, 0], "inertia": [0, 0, 0]}]
        self.scene_bodies = [(None, -1)]
        self.shapes = []
        meshes, planes, elements = [], [], {}
        from studio.workers.shapes import FLOW_KINDS

        flow = [el["id"] for el in project["elements"] if el["type"] == "generator" and el.get("kind") in FLOW_KINDS]
        ctrls = [Path(f).name for f in project.get("controller_files") or []]
        if flow or ctrls:  # D11: the material flow is MuJoCo's (studio/workers/flow.py); here they are shapes only
            what = (f"{len(flow)} pieces of equipment ({', '.join(flow[:4])}{', ...' if len(flow) > 4 else ''}) stand still "
                    "and make no parcels" if flow else "")
            if ctrls:
                what += ("; " if what else "") + f"the controllers ({', '.join(ctrls)}) do not run"
            warnings.append({"element": None, "message": "Isaac has no material flow yet (conveyors, sources, sensors, "
                             f"controllers: MuJoCo only): {what}. Switch the simulator to MuJoCo to run the line."})
        for el in project["elements"]:
            eid = el["id"]
            if el["type"] == "ground":
                planes.append({"element": eid, "pos": [0, 0, 0], "quat": [1, 0, 0, 0]})
                elements[eid] = {"type": "ground"}
                continue
            if el["type"] in ("prop", "generator", "layout"):
                mine = []
                for shape in expand(el):  # each primitive is a scene body of its own, parented to the world
                    k = len(bodies)
                    mesh = shape_mesh(shape)
                    dyn = shape["dynamic"]
                    inertia = [0.0, 0.0, 0.0]
                    if dyn:
                        solid = mesh.copy()
                        solid.density = shape["mass"] / solid.volume
                        inertia = np.linalg.eigvalsh(solid.moment_inertia).tolist()
                    bodies.append({"name": shape["name"], "element": eid, "parent": 0,
                                   "mass": shape["mass"] if dyn else 0.0, "subtree_mass": 0.0, "com": [0, 0, 0],
                                   "inertia": inertia, "group": k, "joints": []})
                    self.scene_bodies.append((eid, -1))
                    t = _tf(shape["pos"], shape["quat"])
                    self.shapes.append({"index": k, "shape": shape, "T": t, "T0": t.copy()})
                    look = Look(rgba=shape["rgba"])
                    if shape.get("draw", True):  # a contact surface only (a roller conveyor's) is not drawn
                        meshes.append({"body": k, "kind": "collision", "glb": _glb(mesh, look)})
                        meshes.append({"body": k, "kind": "visual", "glb": _glb(mesh, look)})
                    self.highlight[k] = (np.asarray(mesh.vertices), np.asarray(mesh.faces))
                    mine.append(k)
                elements[eid] = {"type": el["type"], "bodies": mine, "root_body": mine[0] if mine else 0,
                                 "mass": float(sum(bodies[k]["mass"] for k in mine)),
                                 "dynamic": bool(el.get("dynamic")), "joints": []}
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
            robot.base = el.get("base", "floating")
            robot.place0 = robot.place.copy()
            self.robots[eid] = robot
            offset = len(bodies)
            masses = robot.masses()
            for i, p in enumerate(robot.prims):
                parent = robot.parent[i]
                bodies.append({"name": f"{eid}/{p.GetName()}", "element": eid,
                               "parent": offset + parent if parent >= 0 else 0, "mass": masses[i][0],
                               "subtree_mass": 0.0, "com": masses[i][1], "inertia": masses[i][2],
                               "group": offset + min(robot.rigid_group(i)),  # bodies joined by fixed joints
                               "joints": [f"{eid}/{robot.joint[i]['name']}"] if robot.joint[i] is not None
                               and robot.joint[i]["type"] != "fixed" else []})
                self.scene_bodies.append((eid, i))
            looks = {"visual": 0, "textured": 0, "colored": 0, "default": 0}
            robot.shapes = robot.geometry()  # kept for the checks (inspect)
            robot.mass_props = masses
            robot.offset = offset
            for b, kind, mesh, look in robot.shapes:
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
                       "body": offset + j["child"], "axis": (j["f1"][:3, :3] @ j["axis"]).tolist(),  # child frame
                       "pos": j["f1"][:3, 3].tolist()}
                      for j in robot.joints]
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
        self.body_names = [b["name"] for b in bodies]
        self.physx, self.dyn, self.allowed = None, None, {}
        self._ground = bool(planes)
        self._index = {sb: k for k, sb in enumerate(self.scene_bodies) if sb[0] in self.robots}
        if APP is not None:
            self.physx = PhysxContacts(self.robots, self._index, ground=self._ground, shapes=self.shapes)
            self.allowed = self._initial_overlaps()
            note = "PhysX: contacts (a kinematic copy of the scene) and physics (the articulations)"
        else:
            note = ("USD reader without PhysX: set accept_eula = true under [simulators.isaac] in studio.toml to "
                    "start Isaac Sim for the collision check")
        return {"simulator": self.simulator, "version": self.version(), "bodies": bodies, "meshes": meshes,
                "planes": planes, "poses": self._poses(), "elements": elements,
                "total_mass": bodies[0]["subtree_mass"], "warnings": warnings,
                "capabilities": {"collision": self.physx is not None, "physics": APP is not None, "note": note},
                "physics": {"timestep": self.DT, "gravity": [0.0, 0.0, -self.gravity]}}

    # ---- contacts (rules in ContactLimits) ---------------------------------------------------------------------
    def _kinematic_scene(self) -> None:
        """The contact checks need the kinematic copy: rebuild it if the dynamic scene replaced it."""
        if self.dyn is not None:
            self.dyn = None
            self.physx = PhysxContacts(self.robots, self._index, ground=self._ground, shapes=self.shapes)

    def _contacts(self) -> dict[tuple[int, int], float]:
        self._kinematic_scene()
        return self.physx.query(self._world())

    def _world(self) -> dict[int, np.ndarray]:
        """Scene body index -> 4x4 world pose, for robots and shapes."""
        world = {eid: r.fk() for eid, r in self.robots.items()}
        poses = {k: world[eid][i] for k, (eid, i) in enumerate(self.scene_bodies) if eid in world}
        poses.update({sh["index"]: sh["T"] for sh in self.shapes})
        return poses

    def _joint(self, element: str, name: str) -> dict:
        return next(j for j in self.robots[element].joints if j["name"] == name)

    def _joint_get(self, element: str, name: str) -> float:
        return float(self._joint(element, name)["value"])

    def _joint_set(self, element: str, name: str, value: float) -> None:
        self._joint(element, name)["value"] = float(value)

    def _joint_limits(self, element: str, name: str) -> tuple[float, float]:
        j = self._joint(element, name)
        return tuple(j["range"]) if j["range"] else ((-np.pi, np.pi) if j["type"] == "hinge" else (-1.0, 1.0))

    def _body_name(self, b: int) -> str:
        return self.body_names[b]

    def _element_of_body(self, b: int) -> str | None:
        return self.scene_bodies[b][0]

    def _poses(self) -> dict:
        world = self._world()
        pos = np.zeros((len(self.scene_bodies), 3), np.float32)
        quat = np.zeros((len(self.scene_bodies), 4), np.float32)
        quat[:, 0] = 1
        for k, t in world.items():
            pos[k] = t[:3, 3]
            quat[k] = _mat_quat(t[:3, :3] / np.cbrt(np.linalg.det(t[:3, :3])))
        return {"pos": pos, "quat": quat}

    def set_joints(self, element: str, joints: dict[str, float], check: bool = False) -> dict:
        check = check and self.physx is not None
        if self.dyn is not None and not check:  # a kinematic move ends the dynamic scene (velocities are dropped)
            self._kinematic_scene()
        if check:
            values, limited = self.checked_move(element, joints)
        else:
            for n, v in joints.items():
                self._joint_set(element, n, v)
            values, limited = {n: float(v) for n, v in joints.items()}, {}
        return {"poses": self._poses(), "values": values, "limited": limited, "collision_checked": check}

    def reset(self) -> dict:
        for r in self.robots.values():
            for j in r.joints:
                j["value"] = r.q0[j["name"]]
            r.place = r.place0.copy()
        for sh in self.shapes:
            sh["T"] = sh["T0"].copy()
        if self.dyn is not None:
            self._kinematic_scene()
        return self._poses()

    # ---- physics -----------------------------------------------------------------------------------------------------
    def physics(self, settings: dict) -> dict:
        if APP is None:
            raise NotImplementedError("physics needs Isaac Sim: set accept_eula = true under [simulators.isaac]")
        if "gravity" in settings:
            self.gravity = float(-np.asarray(settings["gravity"], float)[2])
            if self.dyn is not None:
                self.dyn.set_gravity(self.gravity)
        return {"timestep": self.DT, "gravity": [0.0, 0.0, -self.gravity]}

    def step(self, n: int, hold: dict | None = None, targets: dict | None = None) -> dict:
        if APP is None:
            raise NotImplementedError("physics needs Isaac Sim: set accept_eula = true under [simulators.isaac]")
        if self.dyn is None:  # from the current pose, at rest
            self.dyn = PhysxDynamics(self.robots, self._ground, self.gravity, self.DT, shapes=self.shapes)
        self.dyn.set_targets(targets)
        ok = self.dyn.step(n, hold)
        if not ok:
            self.reset()
        joints = {eid: {j["name"]: j["value"] for j in r.joints} for eid, r in self.robots.items()}
        return {"poses": self._poses(), "time": self.dyn.t if self.dyn else 0.0, "joints": joints,
                "contacts": self.dyn.contacts if self.dyn else [], "unstable": not ok}

    def free_range(self, element: str, joint: str, steps: int = 180) -> dict:
        if self.physx is not None:
            return self.sweep_range(element, joint, steps)
        lo, hi = self._joint_limits(element, joint)
        return {"lo": lo, "hi": hi, "limits": [lo, hi], "blocked_lo": [], "blocked_hi": [], "collision_checked": False}

    def inspect_data(self):
        """Bodies (USD MassAPI), collision shapes (visual where a body has none) and robot roots, in world
        coordinates at the current pose."""
        bodies, shapes, roots = [], [], {}
        for eid, robot in self.robots.items():
            world = robot.fk()
            for i, prim in enumerate(robot.prims):
                mass, com, diag, axes = robot.mass_props[i]
                t = world[i]
                r = t[:3, :3] / np.cbrt(np.linalg.det(t[:3, :3]))
                pa = _tf((0, 0, 0), axes)[:3, :3]
                k = robot.offset + i
                bodies.append({"index": k, "name": f"{eid}/{prim.GetName()}", "element": eid,
                               "group": robot.offset + min(robot.rigid_group(i)), "mass": mass,
                               "parent": robot.offset + robot.parent[i] if robot.parent[i] >= 0 else 0,
                               "com": (t[:3, :3] @ np.asarray(com, float) + t[:3, 3]).tolist(),
                               "inertia": r @ pa @ np.diag(diag) @ pa.T @ r.T})
                mine = [(kind, mesh) for b, kind, mesh, _ in robot.shapes if b == i]
                solid = [mesh for kind, mesh in mine if kind == "collision"] or [mesh for _, mesh in mine]
                for mesh in solid:
                    w = mesh.copy()
                    w.apply_transform(t)
                    shapes.append({"body": k, "mesh": w})
                roots[k] = t  # every body can be the mirror frame
        return bodies, shapes, roots

    def inspect_joints(self) -> list[dict]:
        out = []
        for eid, robot in self.robots.items():
            world = robot.fk()
            for j in robot.joints:
                if j["type"] not in ("hinge", "slide"):
                    continue
                t = world[j["child"]] @ j["f1"]  # the joint frame on the child body
                r = t[:3, :3] / np.cbrt(np.linalg.det(t[:3, :3]))
                axis = r @ (np.asarray(j["axis"], float) / (np.linalg.norm(j["axis"]) or 1.0))
                out.append({"element": eid, "name": j["name"], "type": j["type"], "body": robot.offset + j["child"],
                            "anchor": t[:3, 3].tolist(), "axis": axis.tolist(), "effort": None, "mimic": False})
        return out

    def body_mesh(self, body: int) -> dict:
        """The rigid part the body belongs to (bodies joined by fixed joints), in the body's frame."""
        eid, i = self.scene_bodies[body]
        if eid is not None and eid not in self.robots:  # a shape: its own mesh
            v, f = self.highlight.get(body, (np.zeros((0, 3)), np.zeros((0, 3), int)))
            return {"vertices": np.asarray(v, np.float32), "faces": np.asarray(f, np.int32)}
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
