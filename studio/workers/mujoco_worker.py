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

from studio.workers.base import ContactLimits, SimWorker, serve  # noqa: E402
from studio.workers.shapes import expand  # noqa: E402

JOINT_TYPES = {int(mujoco.mjtJoint.mjJNT_FREE): "free", int(mujoco.mjtJoint.mjJNT_BALL): "ball",
               int(mujoco.mjtJoint.mjJNT_SLIDE): "slide", int(mujoco.mjtJoint.mjJNT_HINGE): "hinge"}
MASS_TOL = 1e-4  # kg, relative to max(1, mass)
HIDDEN_GROUP = 4  # geoms that collide but are not drawn (a roller conveyor's flat contact surface)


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


GEOM_TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
              "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}


def _mj_size(shape: dict) -> list[float]:
    """Project sizes (box full extents; radius, length) to MuJoCo's (half extents; radius, half length)."""
    s = shape["size"]
    if shape["type"] == "box":
        return [s[0] / 2, s[1] / 2, s[2] / 2]
    if shape["type"] == "sphere":
        return [s[0], 0, 0]
    return [s[0], s[1] / 2, 0]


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


def _flow_kinds() -> set:
    from studio.workers.flow import FLOW_KINDS

    return FLOW_KINDS


class MujocoWorker(SimWorker, ContactLimits):
    simulator = "mujoco"
    formats = {"urdf", "mjcf"}
    PACES = True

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
        # the line's scan period (sources, sensors, controllers, the IO bridge to a PLC, robot states): whole steps
        self.scan_steps = max(1, round(float(opts.get("scan", 0.004)) / float(world.option.timestep)))
        self._since_scan = 0
        if "integrator" in opts:
            world.option.integrator = {"Euler": mujoco.mjtIntegrator.mjINT_EULER, "RK4": mujoco.mjtIntegrator.mjINT_RK4,
                                       "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
                                       "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}[opts["integrator"]]
        if "solver" in opts:
            world.option.solver = {"Newton": mujoco.mjtSolver.mjSOL_NEWTON, "CG": mujoco.mjtSolver.mjSOL_CG,
                                   "PGS": mujoco.mjtSolver.mjSOL_PGS}[opts["solver"]]
        if "iterations" in opts:
            world.option.iterations = int(opts["iterations"])

        if getattr(self, "flow", None) is not None:  # the last scene's robot topics: let go (their programs re-attach)
            self.flow.close()
            self.flow = None
        warnings: list[dict] = []
        sources: dict[str, float] = {}  # element id -> reference mass
        flow_parts: dict[str, list] = {}    # element id -> [(body name, shape)]: the material flow's equipment
        flow_parcels: dict[str, list] = {}  # source id -> its parcel pool
        robots = [e for e in project["elements"] if e["type"] == "robot"]
        self.robot_ids = {e["id"] for e in robots}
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
            elif el["type"] in ("prop", "generator", "layout"):
                from studio.workers import flow as fl

                for shape in expand(el):  # static: a body without joints (selectable); dynamic: a free body
                    moving = bool(shape.get("group"))  # equipment that moves (flow.py places it every step)
                    body = world.worldbody.add_body(name=shape["name"], pos=shape["pos"], quat=shape["quat"], mocap=moving)
                    if shape["dynamic"]:
                        body.add_freejoint()
                    mass = {"mass": shape["mass"]} if shape["dynamic"] else {"density": 0.0}  # static: no mass
                    extra = {}
                    if not shape.get("collide", True):
                        extra = {"contype": 0, "conaffinity": 0}
                    elif shape.get("role") == "surface":  # a conveying surface: slippery, the flow's traction drives
                        mu = float(opts.get("surface_friction", fl.SURFACE_FRICTION[0]))
                        extra = {"priority": int(opts.get("surface_priority", 1)), "friction": [mu, *fl.SURFACE_FRICTION[1:]]}
                        if mu <= 0.01:  # frictionless: a normal force only (condim 1; the surface's priority makes it the
                            extra["condim"] = 1  # contact's). A third of the constraint rows: MuJoCo's step ~40% faster
                                                 # on a long line (tools/bench_flow.py)
                    if not shape.get("draw", True):  # a contact surface only (a roller conveyor's): not drawn
                        extra["group"] = HIDDEN_GROUP
                    if shape["type"] == "prism":  # a polygon slab: a mesh (convex: MuJoCo collides its hull)
                        from studio.workers.shapes import prism_mesh

                        pts, faces = prism_mesh(shape["verts"], shape["size"][0])
                        mesh = world.add_mesh(name=f"{shape['name']}_mesh")
                        mesh.uservert = pts.ravel().tolist()
                        mesh.userface = faces.ravel().tolist()
                        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, rgba=shape["rgba"],
                                      **{"friction": [shape["friction"], 0.005, 0.0001], **mass, **extra})
                    else:
                        body.add_geom(type=GEOM_TYPES[shape["type"]], size=_mj_size(shape), rgba=shape["rgba"],
                                      **{"friction": [shape["friction"], 0.005, 0.0001], **mass, **extra})
                    flow_parts.setdefault(el["id"], []).append((shape["name"], shape))
                if el["type"] == "generator" and el.get("kind") in fl.POOLED:  # its parcels, parked until spawned
                    slots = []
                    for k, spec_ in enumerate(fl.pool_specs(el)):
                        name = f"{el['id']}/parcel{k}"
                        body = world.worldbody.add_body(name=name, pos=[0.4 * k, 0, fl.PARK_Z], gravcomp=1.0)
                        body.add_freejoint()
                        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[v / 2 for v in spec_["size"]],
                                      mass=spec_["mass"], rgba=spec_["rgba"],
                                      friction=[float(opts.get("parcel_friction", 0.5)), 0.005, 0.0001],
                                      group=fl.PARCEL_GROUP, contype=0, conaffinity=0)
                        slots.append({"name": name, **spec_})
                    flow_parcels[el["id"]] = slots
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
        self.flow = None
        if any((e["type"] == "generator" and e.get("kind") in _flow_kinds()) or
               (e["type"] == "robot" and e.get("control") == "external") for e in project["elements"]):
            from studio.workers.flow import Flow

            bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
            self.flow = Flow(m, d, project["elements"],
                             {e: [(bid(n), sh) for n, sh in parts] for e, parts in flow_parts.items()},
                             {e: [{"body": bid(x["name"]), **x} for x in slots] for e, slots in flow_parcels.items()},
                             traction=opts.get("traction", "kinematic"), controllers=project.get("controller_files") or [],
                             controller_params=project.get("controller_params") or {})
            warnings += [{"element": None, "message": x} for x in self.flow.warnings]
            for c in self.flow.ctrls:
                if c["error"]:
                    warnings.append({"element": None, "message": f"controller {Path(c['file']).name}: {c['error']}"})
        mujoco.mj_forward(m, d)
        self.m, self.d, self.qpos0 = m, d, d.qpos.copy()
        # contacts between a robot's own bodies in the initial pose are allowed (URDF collision shapes often overlap
        # at the joints); any other contact limits joint moves when the collision check is on
        self.allowed = self._initial_overlaps()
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
                           "com": m.body_ipos[b].tolist(), "inertia": m.body_inertia[b].tolist(),
                           "group": int(m.body_weldid[b]),  # bodies welded together share it
                           "joints": joints})

        groups: dict[tuple[int, str], list[int]] = {}
        planes = []
        for g in range(m.ngeom):
            if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                planes.append({"element": m.geom(g).name or None, "pos": d.geom_xpos[g].tolist(),
                               "quat": _mat_to_quat(d.geom_xmat[g])})
                continue
            if int(m.geom_group[g]) == HIDDEN_GROUP:  # collides, not drawn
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
            if el["type"] in ("prop", "generator", "layout"):
                mine = [b for b in range(1, m.nbody) if bodies[b]["element"] == el["id"]]
                # static shapes are fixed: their mass means nothing; a source's parcels are not its own mass
                moving = [b for b in mine if m.body_jntnum[b] and "/parcel" not in bodies[b]["name"]]
                elements[el["id"]] = {"type": el["type"], "mass": float(sum(m.body_mass[b] for b in moving)),
                                      "bodies": mine, "root_body": mine[0] if mine else 0,
                                      "dynamic": bool(el.get("dynamic")), "joints": []}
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
                               "value": float(d.qpos[m.jnt_qposadr[j]]) if scalar else None,
                               "body": int(m.jnt_bodyid[j]), "axis": m.jnt_axis[j].tolist(),
                               "pos": m.jnt_pos[j].tolist()})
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

        # the parcels: the app draws them all as one instanced node (one update a frame, not one per parcel)
        parcels = ([{"body": int(sl["body"]), "size": (2 * np.asarray(sl["half"])).tolist(),
                     "rgba": m.geom_rgba[sl["geom"]].tolist()} for sl in self.flow.parcels] if self.flow else [])
        return {"simulator": self.simulator, "version": self.version(), "bodies": bodies, "meshes": meshes,
                "planes": planes, "poses": self._poses(), "elements": elements, "parcels": parcels,
                "total_mass": float(m.body_subtreemass[0]), "warnings": warnings,
                "capabilities": {"collision": True, "physics": True, "flow": self.flow is not None,
                                 "note": "MuJoCo: contacts (mj_collision) and physics (mj_step)"},
                "flow": self.flow.scene_info() if self.flow else None,
                "physics": {"timestep": float(m.opt.timestep), "gravity": m.opt.gravity.tolist(),
                            "scan": float(m.opt.timestep) * int(getattr(self, "scan_steps", 1))}}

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
    # ---- contacts (rules in ContactLimits) ---------------------------------------------------------------------
    def _contacts(self) -> dict[tuple[int, int], float]:
        """{body pair: deepest penetration (m)} at the current qpos.

        Unlike MuJoCo's physics, parent-child pairs are included: MuJoCo filters a body against its parent's whole
        weld group, so a knee could fold the shank through the thigh. Bodies welded together never collide."""
        m, d = self.m, self.d
        flag = int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
        saved = m.opt.disableflags
        m.opt.disableflags = saved | flag
        try:
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
        finally:
            m.opt.disableflags = saved
        pairs: dict[tuple[int, int], float] = {}
        for c in d.contact[: d.ncon]:
            if c.dist < -self.PENETRATION:
                a, b = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                key = (min(a, b), max(a, b))
                pairs[key] = max(pairs.get(key, 0.0), float(-c.dist))
        return pairs

    def _qadr(self, element: str, name: str) -> int:
        return int(self.m.jnt_qposadr[self.m.joint(f"{element}/{name}").id])

    def _joint_get(self, element: str, name: str) -> float:
        return float(self.d.qpos[self._qadr(element, name)])

    def _joint_set(self, element: str, name: str, value: float) -> None:
        self.d.qpos[self._qadr(element, name)] = value

    def _joint_limits(self, element: str, name: str) -> tuple[float, float]:
        j = self.m.joint(f"{element}/{name}").id
        if self.m.jnt_limited[j]:
            return tuple(self.m.jnt_range[j])
        return (-np.pi, np.pi) if JOINT_TYPES[int(self.m.jnt_type[j])] == "hinge" else (-1.0, 1.0)

    def _body_name(self, b: int) -> str:
        return self.m.body(b).name or "world"

    def _element_of_body(self, b: int) -> str | None:
        return self._element_of(self.m.body(b).name)

    def set_joints(self, element: str, joints: dict[str, float], check: bool = False) -> dict:
        self._require()
        if check:
            values, limited = self.checked_move(element, joints)
        else:
            for n, v in joints.items():
                self._joint_set(element, n, v)
            values, limited = {n: float(v) for n, v in joints.items()}, {}
        mujoco.mj_kinematics(self.m, self.d)
        return {"poses": self._poses(), "values": values, "limited": limited, "collision_checked": check}

    def free_range(self, element: str, joint: str, steps: int = 180) -> dict:
        self._require()
        out = self.sweep_range(element, joint, steps)
        mujoco.mj_kinematics(self.m, self.d)
        return out

    def inspect_data(self):
        """Bodies, collision shapes (visual where a body has none) and robot roots, in world coordinates."""
        from mjviser.conversions import merge_geoms

        m, d = self._require()
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        bodies, shapes, roots = [], [], {}
        for b in range(1, m.nbody):
            element = self._element_of(m.body(b).name)
            if element is None or element not in self.robot_ids:  # robots only: props are not checked
                continue
            r = d.ximat[b].reshape(3, 3)
            bodies.append({"index": b, "name": m.body(b).name, "element": element, "group": int(m.body_weldid[b]),
                           "parent": int(m.body_parentid[b]),
                           "mass": float(m.body_mass[b]), "com": d.xipos[b].tolist(),
                           "inertia": r @ np.diag(m.body_inertia[b]) @ r.T})
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b
                     and int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)]
            solid = [g for g in geoms if m.geom_contype[g] or m.geom_conaffinity[g]] or geoms
            t = _body_tf(d, b)
            for g in solid:
                mesh = merge_geoms(m, [g])
                mesh.apply_transform(t)
                shapes.append({"body": b, "mesh": mesh})
            roots[b] = t  # every body can be the mirror frame
        return bodies, shapes, roots

    def inspect_joints(self) -> list[dict]:
        m, d = self._require()
        mujoco.mj_kinematics(m, d)
        out = []
        for j in range(m.njnt):
            kind = JOINT_TYPES[int(m.jnt_type[j])]
            b = int(m.jnt_bodyid[j])
            element = self._element_of(m.body(b).name)
            if kind not in ("hinge", "slide") or element not in self.robot_ids:
                continue
            effort = float(m.jnt_actfrcrange[j][1]) if m.jnt_actfrclimited[j] else None
            out.append({"element": element, "name": m.joint(j).name.split("/", 1)[-1], "type": kind, "body": b,
                        "anchor": d.xanchor[j].tolist(), "axis": d.xaxis[j].tolist(), "effort": effort,
                        "mimic": False})
        return out

    def body_mesh(self, body: int) -> dict:
        """The rigid part the body belongs to (every body welded to it), in the body's frame: what moves with it.
        Visual geometry when the part has some, else collision geometry."""
        from mjviser.conversions import merge_geoms

        m, d = self._require()
        weld = int(m.body_weldid[body])
        element = self._element_of(m.body(body).name)
        group = [b for b in range(1, m.nbody) if int(m.body_weldid[b]) == weld
                 and self._element_of(m.body(b).name) == element] if weld else [body]
        geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in group
                 and int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)]
        visual = [g for g in geoms if not (m.geom_contype[g] or m.geom_conaffinity[g])]
        geoms = visual or geoms
        verts, faces, n = [], [], 0
        inv = np.linalg.inv(_body_tf(d, body))
        for g in geoms:
            mesh = merge_geoms(m, [g])  # in its own body's frame
            rel = inv @ _body_tf(d, int(m.geom_bodyid[g]))
            v = np.asarray(mesh.vertices) @ rel[:3, :3].T + rel[:3, 3]
            verts.append(v)
            faces.append(np.asarray(mesh.faces) + n)
            n += len(v)
        if not verts:
            return {"vertices": np.zeros((0, 3), np.float32), "faces": np.zeros((0, 3), np.int32)}
        return {"vertices": np.vstack(verts).astype(np.float32), "faces": np.vstack(faces).astype(np.int32)}

    def reset(self) -> dict:
        """Back to the built state: initial joints, no velocity, time 0, targets = initial joints."""
        m, d = self._require()
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.qpos0
        self.targets = {}
        self._since_scan = 0
        if getattr(self, "flow", None):
            self.flow.reset()
        mujoco.mj_forward(m, d)
        return self._poses()

    def command(self, msg: dict) -> dict:
        """A command to the material flow (studio/workers/flow.py): motors, sources, chutes."""
        self._require()
        if not getattr(self, "flow", None):
            raise ValueError("no conveyors, sources, chutes or sensors in this scene")
        self.flow.command(msg)
        mujoco.mj_forward(self.m, self.d)
        return {"flow": self.flow.state(), "poses": self._poses()}

    # ---- physics -----------------------------------------------------------------------------------------------------
    def _scalar_joints(self) -> list[tuple[str, str, int, int]]:
        """(element, name, qpos address, dof address) of every hinge and slide joint of the robots; once per model."""
        cache = getattr(self, "_joints_cache", None)
        if cache is not None and cache[0] is self.m:
            return cache[1]
        out = self._find_scalar_joints()
        self._joints_cache = (self.m, out)
        return out

    def _find_scalar_joints(self) -> list[tuple[str, str, int, int]]:
        m = self.m
        out = []
        for j in range(m.njnt):
            if JOINT_TYPES[int(m.jnt_type[j])] not in ("hinge", "slide"):
                continue
            element = self._element_of(m.body(int(m.jnt_bodyid[j])).name)
            if element is None:
                continue
            out.append((element, m.joint(j).name.split("/", 1)[-1], int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])))
        return out

    def physics(self, settings: dict) -> dict:
        m, _ = self._require()
        if "gravity" in settings:
            m.opt.gravity[:] = settings["gravity"]
        return {"timestep": float(m.opt.timestep), "gravity": m.opt.gravity.tolist()}

    def step(self, n: int, hold: dict | None = None, targets: dict | None = None, pace: dict | None = None) -> dict:
        """n physics steps; the line's scan (sources, sensors, controllers, the IO bridge, robot states) every
        `scan_steps` of them, counted across calls. pace {"wall": monotonic s, "speed": x}: the simulated time now is
        due at that wall time; each scan waits until its own simulated time is due, so a PLC beside the simulator
        sees its inputs at real-time intervals (a call runs as long as its steps take in real time), not a frame's
        scans back to back. Without pace (as fast as it goes, a single step) nothing waits."""
        m, d = self._require()
        joints = self._scalar_joints()
        if not hasattr(self, "targets"):
            self.targets = {}
        for element, values in (targets or {}).items():
            for name, v in values.items():
                self.targets[(element, name)] = float(v)
        kp = float((hold or {}).get("kp", 0.0))
        kd = float((hold or {}).get("kd", 0.0))
        # MuJoCo resets the state itself when the accelerations blow up (and warns): count those, or a scene that
        # keeps blowing up looks like a clock stuck near zero instead of an unstable simulation
        bad = mujoco.mjtWarning.mjWARN_BADQACC
        resets0 = int(d.warning[bad].number)
        flow = getattr(self, "flow", None)
        import time

        clock = time.perf_counter
        t_flow = t_phys = 0.0
        if hold and joints:  # the targets are fixed for this call's steps: as arrays, the PD is one numpy line a step
            qa_ = np.array([j[2] for j in joints])
            da_ = np.array([j[3] for j in joints])
            tgt = np.array([self.targets.setdefault((e, nm), float(d.qpos[qa])) for e, nm, qa, _ in joints])
        dt = float(m.opt.timestep)
        t_start = float(d.time)
        t_after = t_wait = 0.0
        scans = 0
        k = max(1, int(getattr(self, "scan_steps", 1)))
        for _ in range(max(1, n)):
            t0 = clock()
            if flow:
                flow.before_step(dt)
            t1 = clock()
            d.qfrc_applied[:] = 0
            if hold and joints:  # PD on every joint towards its target (the value when it was first held, or as set)
                d.qfrc_applied[da_] = kp * (tgt - d.qpos[qa_]) - kd * d.qvel[da_]
            mujoco.mj_step(m, d)
            t2 = clock()
            t_flow += t1 - t0
            t_phys += t2 - t1
            self._since_scan = getattr(self, "_since_scan", 0) + 1
            if self._since_scan >= k:
                self._since_scan = 0
                if pace:  # this scan's simulated time is due at this wall time
                    wait = float(pace["wall"]) + (float(d.time) - t_start) / float(pace["speed"]) - time.monotonic()
                    if wait > 1e-4:
                        time.sleep(wait)
                        t_wait += wait
                t3 = clock()
                if flow:
                    flow.after_steps()
                    mujoco.mj_kinematics(m, d)  # spawned or parked parcels where they are now
                scans += 1
                t_after += clock() - t3
        if flow and self._since_scan:  # ended between scans: the robots on their references all the same
            flow.settle()
        values: dict[str, dict[str, float]] = {}
        for element, name, qa, _ in joints:
            values.setdefault(element, {})[name] = float(d.qpos[qa])
        po = flow.parcel_of if flow else None  # parcels resting on the equipment are not news: leave them out
        contacts = []
        if d.ncon:  # the touching contacts (not a parcel's), at most 200: arrays, not a Python object per contact
            c = d.contact
            hit = c.dist < 0
            if po is not None:
                hit &= (po[c.geom[:, 0]] < 0) & (po[c.geom[:, 1]] < 0)
            contacts = c.pos[hit][:200].tolist()
        unstable = bool(not np.all(np.isfinite(d.qpos))) or int(d.warning[bad].number) > resets0
        if unstable:  # the simulation blew up: back to the start rather than send NaN poses
            self.reset()
        t4 = clock()
        out = {"poses": self._poses(), "time": float(d.time), "joints": values, "contacts": contacts,
               "unstable": unstable, "flow": flow.state() if flow else None}
        # where the time went (ms): the traction and motors, MuJoCo's steps, the scans (sources, chutes, sensors,
        # controllers), the waits for the wall clock (pace), the poses and state sent back (tools/bench_flow.py)
        out["timing"] = {"flow_ms": 1e3 * t_flow, "physics_ms": 1e3 * t_phys, "after_ms": 1e3 * t_after,
                         "state_ms": 1e3 * (clock() - t4), "wait_ms": 1e3 * t_wait, "steps": max(1, n),
                         "scans": scans, "ncon": int(d.ncon)}
        return out

    def _require(self):
        if self.m is None:
            raise RuntimeError("no scene: send 'build' first")
        return self.m, self.d


def _body_tf(d: mujoco.MjData, body: int) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = d.xmat[body].reshape(3, 3)
    t[:3, 3] = d.xpos[body]
    return t


def _mat_to_quat(mat) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat, dtype=np.float64))
    return q.tolist()


if __name__ == "__main__":
    serve(MujocoWorker())
