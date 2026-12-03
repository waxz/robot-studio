"""MuJoCo worker. Runs with the MuJoCo venv's interpreter (app config: simulators.mujoco.python):

    python -I studio/workers/mujoco_worker.py --address 127.0.0.1:PORT      (key in STUDIO_WORKER_AUTHKEY)

Needs mujoco, numpy and mjviser (geometry conversion) in that venv. The studio package itself is put on sys.path
from this file's location, so it does not have to be installed there.

Scene building:
- each robot has a reference mass the compiled scene must reproduce (check the mass of the *compiled* model):
  for a URDF the sum of its <mass> values, for MJCF the file compiled on its own; a difference is a warning;
- fixed links are never fused (`fusestatic` off for the scene; `attach` ignores a robot file's own setting): every
  link of the file stays a body, so the body tree matches the file and no mass is merged away. With fusion on,
  MuJoCo fuses a fixed-base robot's jointless root into the world body with its mass (robot_world saw 0.01 kg
  instead of 64.49 kg for ANYmal D). Rigidly attached bodies simulate like one body;
- mesh and texture paths are made absolute before `MjSpec.attach`, so the robot's files resolve from any project;
- every robot is attached under the prefix "<element id>/", so several robots never clash.
"""

from __future__ import annotations

import hashlib
import io
import sys
import warnings as pywarnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the studio package, without installing it here

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from studio.workers.base import SimWorker, serve  # noqa: E402

JOINT_TYPES = {int(mujoco.mjtJoint.mjJNT_FREE): "free", int(mujoco.mjtJoint.mjJNT_BALL): "ball",
               int(mujoco.mjtJoint.mjJNT_SLIDE): "slide", int(mujoco.mjtJoint.mjJNT_HINGE): "hinge"}
MASS_TOL = 1e-4  # kg, relative to max(1, mass)


def rpy_deg_to_quat(rpy_deg) -> list[float]:
    """Roll, pitch, yaw (degrees, fixed axes X then Y then Z) -> quaternion (w, x, y, z)."""
    r, p, y = np.radians(rpy_deg) / 2
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def _absolute_files(spec: mujoco.MjSpec, model_dir: Path) -> None:
    for kind, attr in ((spec.meshes, "meshdir"), (spec.textures, "texturedir"), (spec.hfields, "meshdir")):
        d = Path(getattr(spec, attr) or "")
        d = d if d.is_absolute() else model_dir / d
        for asset in kind:
            if asset.file and not Path(asset.file).is_absolute():
                asset.file = str((d / asset.file).resolve())


def urdf_mass(path: Path) -> float:
    """Sum of the <inertial><mass> values in a URDF: the data the compiled model must reproduce."""
    import xml.etree.ElementTree as ET

    return sum(float(m.get("value", 0)) for m in ET.parse(path).getroot().iterfind("./link/inertial/mass"))


def load_robot(path: Path, base: str) -> tuple[mujoco.MjSpec, float, list[str]]:
    """The robot's spec ready to attach, its reference mass, warnings.

    Reference mass: for a URDF the sum of its <mass> values, for MJCF the file compiled on its own.
    Fusing of fixed links is decided for the whole scene in `build` (off), not here: `attach` ignores the child's
    compiler settings.
    """
    suffix = path.suffix.lower()
    if suffix not in (".urdf", ".xml", ".mjcf"):
        raise ValueError(f"MuJoCo loads URDF or MJCF, not '{suffix}' ({path}); convert it or switch the simulator")
    if not path.exists():
        raise FileNotFoundError(path)
    warnings = []
    if suffix == ".urdf":
        from studio.workers.mujoco_urdf import load_urdf

        spec, warnings = load_urdf(path)  # MuJoCo's URDF import plus the visuals' materials and textures
        source_mass = urdf_mass(path)
        _absolute_files(spec, path.parent)
    else:
        spec = mujoco.MjSpec.from_file(str(path))
        source_mass = float(mujoco.MjModel.from_xml_path(str(path)).body_subtreemass[0])
        _absolute_files(spec, path.parent)

    roots = list(spec.worldbody.bodies)
    if not roots:
        raise ValueError(f"{path}: no bodies")
    if len(roots) > 1:
        warnings.append(f"{len(roots)} root bodies; the base setting applies to '{roots[0].name}' only")
    free = [j for j in roots[0].joints if j.type == mujoco.mjtJoint.mjJNT_FREE]
    other = [j for j in roots[0].joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
    if base == "floating" and not free:
        if other:
            raise ValueError(f"{path}: root body '{roots[0].name}' has joints; cannot add a floating base to it")
        roots[0].add_freejoint(name="floating_base")
    elif base == "fixed" and free:
        spec.delete(free[0])
    return spec, source_mass, warnings


WEB_TEXTURE_MAX = 1024  # px: textures sent to the browser are scaled down to this (the model keeps its own)
_GLB_CACHE: dict[bytes, bytes] = {}  # geometry key -> GLB, kept across rebuilds in this worker


def _glb_key(m: mujoco.MjModel, geom_ids: list[int]) -> bytes:
    """What the GLB depends on: geom type, size, placement, colour, material, and the mesh's vertices."""
    h = hashlib.sha1()
    for g in geom_ids:
        h.update(np.array([m.geom_type[g]], np.int32).tobytes())
        for arr in (m.geom_size[g], m.geom_pos[g], m.geom_quat[g], m.geom_rgba[g]):
            h.update(np.asarray(arr, np.float64).tobytes())
        mat = int(m.geom_matid[g])
        h.update((m.material(mat).name if mat >= 0 else "").encode())
        mesh = int(m.geom_dataid[g])
        if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH) and mesh >= 0:
            adr, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            h.update(m.mesh_vert[adr:adr + n].tobytes())
    return h.digest()


def _mesh_glb(m: mujoco.MjModel, geom_ids: list[int]) -> bytes:
    """GLB of geoms merged in their body frame (all share one texture, see group_geoms_by_visual_compat)."""
    key = _glb_key(m, geom_ids)
    if key in _GLB_CACHE:
        return _GLB_CACHE[key]
    from mjviser.conversions import merge_geoms

    mesh = merge_geoms(m, geom_ids)
    mat = getattr(mesh.visual, "material", None)
    for attr in ("image", "baseColorTexture"):  # SimpleMaterial / PBRMaterial (mjviser builds PBR)
        image = getattr(mat, attr, None)
        if image is not None and max(image.size) > WEB_TEXTURE_MAX:  # encoding 2048 px PNGs dominated the build
            setattr(mat, attr, image.resize((WEB_TEXTURE_MAX * image.size[0] // max(image.size),
                                             WEB_TEXTURE_MAX * image.size[1] // max(image.size))))
    buf = io.BytesIO()
    mesh.export(buf, file_type="glb")
    _GLB_CACHE[key] = buf.getvalue()
    return _GLB_CACHE[key]


class MujocoWorker(SimWorker):
    simulator = "mujoco"
    formats = {"urdf", "mjcf"}

    def __init__(self):
        self.m: mujoco.MjModel | None = None
        self.d: mujoco.MjData | None = None
        self.qpos0: np.ndarray | None = None

    def version(self) -> str:
        return mujoco.__version__

    def build(self, project: dict) -> dict:
        world = mujoco.MjSpec()
        world.modelname = project.get("name", "studio")
        world.compiler.fusestatic = False  # see the module docstring
        opts = (project.get("physics") or {}).get("mujoco") or {}
        if "timestep" in opts:
            world.option.timestep = float(opts["timestep"])
        if "gravity" in opts:
            world.option.gravity = opts["gravity"]

        warnings: list[dict] = []
        sources: dict[str, float] = {}  # element id -> reference mass
        robots = [e for e in project["elements"] if e["type"] == "robot"]
        for el in project["elements"]:
            if el["type"] == "ground":
                world.worldbody.add_geom(name=el["id"], type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
            elif el["type"] == "robot":
                spec, source_mass, w = load_robot(Path(el["asset"]), el.get("base", "floating"))
                sources[el["id"]] = source_mass
                warnings += [{"element": el["id"], "message": x} for x in w]
                pose = el.get("pose") or {}
                frame = world.worldbody.add_frame(pos=pose.get("pos", [0, 0, 0]),
                                                  quat=rpy_deg_to_quat(pose.get("rpy_deg", [0, 0, 0])))
                world.attach(spec, prefix=f"{el['id']}/", frame=frame)
            else:
                warnings.append({"element": el["id"], "message": f"type '{el['type']}' is not supported yet"})

        with pywarnings.catch_warnings(record=True) as caught:  # e.g. a robot file's own timestep, not kept
            pywarnings.simplefilter("always")
            m = world.compile()
        for c in caught:
            text = " ".join(str(c.message).split())
            warnings.append({"element": None, "message": f"MuJoCo: {text}"})
        d = mujoco.MjData(m)
        for el in robots:
            for name, value in (el.get("initial_joints") or {}).items():
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{el['id']}/{name}")
                if jid < 0 or JOINT_TYPES[int(m.jnt_type[jid])] not in ("hinge", "slide"):
                    warnings.append({"element": el["id"], "message": f"initial_joints: no hinge/slide joint '{name}'"})
                    continue
                d.qpos[m.jnt_qposadr[jid]] = value
        mujoco.mj_forward(m, d)
        self.m, self.d, self.qpos0 = m, d, d.qpos.copy()
        return self._scene(project, sources, warnings)

    # ---- scene description -------------------------------------------------------------------------------------
    def _element_of(self, name: str) -> str | None:
        return name.split("/", 1)[0] if "/" in name else None

    def _scene(self, project: dict, sources: dict, warnings: list[dict]) -> dict:
        m, d = self.m, self.d
        bodies = []
        for b in range(m.nbody):
            name = m.body(b).name or ("world" if b == 0 else f"body{b}")
            joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_bodyid[j] == b]
            bodies.append({"name": name, "element": self._element_of(name), "parent": int(m.body_parentid[b]),
                           "mass": float(m.body_mass[b]), "subtree_mass": float(m.body_subtreemass[b]),
                           "joints": joints})

        groups: dict[tuple[int, str], list[int]] = {}
        planes = []
        for g in range(m.ngeom):
            if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                planes.append({"element": m.geom(g).name or None, "pos": d.geom_xpos[g].tolist(),
                               "quat": _mat_to_quat(d.geom_xmat[g])})
                continue
            kind = "collision" if (m.geom_contype[g] or m.geom_conaffinity[g]) else "visual"
            groups.setdefault((int(m.geom_bodyid[g]), kind), []).append(g)
        from mjviser.conversions import group_geoms_by_visual_compat

        # one mesh per texture: merging differently textured geoms into one mesh drops every texture
        meshes = [{"body": b, "kind": kind, "glb": _mesh_glb(m, part)}
                  for (b, kind), ids in sorted(groups.items()) for part in group_geoms_by_visual_compat(m, ids)]

        elements = {}
        for el in project["elements"]:
            if el["type"] == "ground":
                elements[el["id"]] = {"type": "ground"}
                continue
            if el["type"] != "robot":
                continue
            eid, source_mass = el["id"], sources[el["id"]]
            root = next(b for b in range(1, m.nbody) if bodies[b]["element"] == eid and m.body_parentid[b] == 0)
            mass = float(m.body_subtreemass[root])
            if abs(mass - source_mass) > MASS_TOL * max(1.0, source_mass):
                warnings.append({"element": eid, "message": f"mass in the scene {mass:.4f} kg differs from the "
                                                            f"asset's own {source_mass:.4f} kg"})
            joints = []
            for j in range(m.njnt):
                if bodies[m.jnt_bodyid[j]]["element"] != eid:  # by body: joints may have no name
                    continue
                jtype = JOINT_TYPES[int(m.jnt_type[j])]
                scalar = jtype in ("hinge", "slide")
                jname = m.joint(j).name.split("/", 1)[-1] or f"joint{j}"
                joints.append({"name": jname, "type": jtype,
                               "range": m.jnt_range[j].tolist() if scalar and m.jnt_limited[j] else None,
                               "value": float(d.qpos[m.jnt_qposadr[j]]) if scalar else None})
            looks = self._looks(eid, bodies)
            if looks["visual"] and looks["default"] == looks["visual"]:
                warnings.append({"element": eid, "message": "no colours or textures: drawn in default grey"})
            nu = sum(1 for a in range(m.nu) if self._actuator_body(a) is not None
                     and bodies[self._actuator_body(a)]["element"] == eid)
            elements[eid] = {"type": "robot", "asset": el["asset"], "mass": mass, "source_mass": source_mass,
                             "looks": looks,
                             "root_body": root, "joints": joints, "nu": nu,
                             "nq": sum({"free": 7, "ball": 4}.get(j["type"], 1) for j in joints),
                             "nv": sum({"free": 6, "ball": 3}.get(j["type"], 1) for j in joints),
                             "nbody": sum(1 for b in bodies if b["element"] == eid)}

        return {"simulator": self.simulator, "version": self.version(), "bodies": bodies, "meshes": meshes,
                "planes": planes, "poses": self._poses(), "elements": elements,
                "total_mass": float(m.body_subtreemass[0]), "warnings": warnings}

    def _looks(self, eid: str, bodies: list[dict]) -> dict:
        """How the element's visual geoms get their look: texture, colour (rgba or material), or MuJoCo's default."""
        m = self.m
        rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        default = np.array([0.5, 0.5, 0.5, 1.0], np.float32)
        out = {"visual": 0, "textured": 0, "colored": 0, "default": 0}
        for g in range(m.ngeom):
            if bodies[m.geom_bodyid[g]]["element"] != eid or m.geom_contype[g] or m.geom_conaffinity[g]:
                continue
            out["visual"] += 1
            mat = int(m.geom_matid[g])
            if mat >= 0 and m.mat_texid[mat, rgb] >= 0:
                out["textured"] += 1
            elif mat >= 0 or not np.allclose(m.geom_rgba[g], default):
                out["colored"] += 1
            else:
                out["default"] += 1
        return out

    def _actuator_body(self, a: int) -> int | None:
        m = self.m
        target = int(m.actuator_trnid[a, 0])
        ttype = int(m.actuator_trntype[a])
        if ttype in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
            return int(m.jnt_bodyid[target])
        if ttype == int(mujoco.mjtTrn.mjTRN_SITE):
            return int(m.site_bodyid[target])
        if ttype == int(mujoco.mjtTrn.mjTRN_BODY):
            return target
        return None  # tendon actuators: not tied to one body

    def _poses(self) -> dict:
        return {"pos": self.d.xpos.astype(np.float32), "quat": self.d.xquat.astype(np.float32)}

    # ---- interaction --------------------------------------------------------------------------------------------
    def set_joints(self, element: str, joints: dict[str, float]) -> dict:
        m, d = self._require()
        for name, value in joints.items():
            j = m.joint(f"{element}/{name}").id
            d.qpos[m.jnt_qposadr[j]] = value
        mujoco.mj_kinematics(m, d)
        return self._poses()

    def reset(self) -> dict:
        m, d = self._require()
        d.qpos[:] = self.qpos0
        mujoco.mj_kinematics(m, d)
        return self._poses()

    def _require(self):
        if self.m is None:
            raise RuntimeError("no scene: send 'build' first")
        return self.m, self.d


def _mat_to_quat(mat) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat, dtype=np.float64))
    return q.tolist()


if __name__ == "__main__":
    serve(MujocoWorker())
