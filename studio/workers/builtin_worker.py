"""Built-in worker: the studio without a simulator. Runs with the studio's own interpreter:

    python -I studio/workers/builtin_worker.py --address 127.0.0.1:PORT      (key in STUDIO_WORKER_AUTHKEY)

Plain Python (numpy, trimesh, yourdfpy, python-fcl, xacro): URDF and xacro robots (ROS packages resolved without
ROS), forward kinematics, the collision check (FCL: URDF primitives exactly, meshes as convex hulls), the
physical-property checks, props and generated shapes. No physics: Play needs MuJoCo or Isaac.

Bodies are URDF links, one scene body each, in topological order per robot; joint frames follow URDF (a joint's
axis is in its child link's frame, at that frame's origin).
"""

from __future__ import annotations

import sys
from importlib.metadata import version as pkg_version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the studio package, when run as a script

import numpy as np  # noqa: E402

from studio.urdf.collision import CollisionScene  # noqa: E402
from studio.urdf.model import RobotModel, glb  # noqa: E402
from studio.urdf.prepare import prepare  # noqa: E402
from studio.workers.base import ContactLimits, SimWorker, serve  # noqa: E402
from studio.workers.shapes import expand, rpy_quat  # noqa: E402

MASS_TOL = 1e-4


def _tf(pos, quat_wxyz) -> np.ndarray:
    w, x, y, z = quat_wxyz
    t = np.eye(4)
    t[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    t[:3, 3] = pos
    return t


def _quat(r: np.ndarray) -> list[float]:
    m = r
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, float)
    return (q / np.linalg.norm(q)).tolist()


def shape_mesh(shape: dict):
    import trimesh

    kind, size = shape["type"], shape["size"]
    if kind == "box":
        m = trimesh.creation.box(extents=size)
    elif kind == "sphere":
        m = trimesh.creation.icosphere(subdivisions=3, radius=size[0])
    elif kind == "cylinder":
        m = trimesh.creation.cylinder(radius=size[0], height=size[1], sections=48)
    elif kind == "prism":  # a polygon slab (a polygon belt)
        from studio.workers.shapes import prism_mesh

        m = trimesh.Trimesh(*prism_mesh(shape["verts"], size[0]), process=False)
    else:
        m = trimesh.creation.capsule(height=size[1], radius=size[0], count=[48, 24])
    return m


class Robot:
    """One robot element: its model, joint values and placement."""

    def __init__(self, eid: str, model: RobotModel, pose: dict):
        self.eid, self.model = eid, model
        self.place = _tf(pose.get("pos", [0, 0, 0]), rpy_quat(pose.get("rpy_deg", [0, 0, 0])))
        self.q = {j.name: 0.0 for j in model.movable}
        self.q0: dict[str, float] = {}
        self.offset = 0

    def world(self) -> list[np.ndarray]:
        return [self.place @ t for t in self.model.fk(self.q)]


class BuiltinWorker(SimWorker, ContactLimits):
    simulator = "builtin"
    formats = {"urdf", "xacro"}

    def __init__(self):
        self.robots: dict[str, Robot] = {}
        self.scene_bodies: list[tuple[str | None, int]] = []
        self.body_names: list[str] = []
        self.shapes: list[dict] = []
        self.collision = CollisionScene()
        self.visual: dict[int, list] = {}  # body -> [trimesh in the body frame] (highlight)
        self.solid: dict[int, list] = {}  # body -> collision meshes in the body frame (checks)
        self.allowed = {}

    def version(self) -> str:
        try:
            return f"Python (yourdfpy {pkg_version('yourdfpy')}, python-fcl {pkg_version('python-fcl')})"
        except Exception:
            return "Python"

    # ---- build -------------------------------------------------------------------------------------------------
    def build(self, project: dict) -> dict:
        warnings: list[dict] = []
        self.robots.clear()
        self.shapes = []
        self.visual, self.solid = {}, {}
        bodies = [{"name": "world", "element": None, "parent": 0, "mass": 0.0, "subtree_mass": 0.0, "joints": [],
                   "com": [0, 0, 0], "inertia": [0, 0, 0], "group": 0}]
        self.scene_bodies = [(None, -1)]
        meshes, planes, elements = [], [], {}
        coll = CollisionScene()
        groups: dict[int, int] = {}
        static: set[int] = set()
        for el in project["elements"]:
            eid = el["id"]
            if el["type"] == "ground":
                planes.append({"element": eid, "pos": [0, 0, 0], "quat": [1, 0, 0, 0]})
                elements[eid] = {"type": "ground"}
                coll.add_ground()
                continue
            if el["type"] in ("prop", "generator", "layout"):
                mine = []
                for shape in expand(el):
                    k = len(bodies)
                    mesh = shape_mesh(shape)
                    dyn = shape["dynamic"]
                    bodies.append({"name": shape["name"], "element": eid, "parent": 0,
                                   "mass": shape["mass"] if dyn else 0.0, "subtree_mass": 0.0, "com": [0, 0, 0],
                                   "inertia": [0.0, 0.0, 0.0], "group": k, "joints": []})
                    self.scene_bodies.append((eid, -1))
                    t = _tf(shape["pos"], shape["quat"])
                    self.shapes.append({"index": k, "shape": shape, "T": t})
                    rgba = shape["rgba"]
                    from studio.urdf.model import Look

                    data = glb([(mesh, Look(rgba=tuple(rgba)))])
                    if shape.get("draw", True):  # a contact surface only (a roller conveyor's) is not drawn
                        meshes += [{"body": k, "kind": "collision", "glb": data}, {"body": k, "kind": "visual", "glb": data}]
                    self.visual[k] = [mesh]
                    if shape.get("collide", True) and shape["type"] == "prism":
                        coll.add_mesh(k, mesh)
                    elif shape.get("collide", True):
                        coll.add_primitive(k, shape["type"], _fcl_size(shape))
                    if not dyn:
                        static.add(k)  # no physics here: a dynamic prop is just another body that does not move
                    mine.append(k)
                elements[eid] = {"type": el["type"], "bodies": mine, "root_body": mine[0] if mine else 0,
                                 "mass": float(sum(bodies[k]["mass"] for k in mine)),
                                 "dynamic": bool(el.get("dynamic")), "joints": []}
                continue
            if el["type"] != "robot":
                warnings.append({"element": eid, "message": f"type '{el['type']}' is not supported yet"})
                continue
            src = Path(el["asset"])
            if src.suffix.lower() not in (".urdf", ".xacro") and not src.name.lower().endswith(".urdf.xacro"):
                raise ValueError(f"the built-in backend loads URDF and xacro, not '{src.suffix}' ({src.name}): "
                                 f"switch the simulator to MuJoCo (MJCF) or Isaac (USD)")
            prep = prepare(src, el.get("xacro_args") or None, el.get("packages") or None)
            for uri, why in prep.missing:
                warnings.append({"element": eid, "message": f"missing file {uri}: {why}"})
            warnings += [{"element": eid, "message": w} for w in prep.warnings]
            model = RobotModel.load(prep.urdf)
            robot = Robot(eid, model, el.get("pose") or {})
            for name, value in (el.get("initial_joints") or {}).items():
                if name in robot.q:
                    robot.q[name] = float(value)
                else:
                    warnings.append({"element": eid, "message": f"initial_joints: no hinge/slide joint '{name}'"})
            robot.q0 = dict(robot.q)
            robot.offset = offset = len(bodies)
            self.robots[eid] = robot
            for k, link in enumerate(model.links):
                j = link.joint
                principal = np.sort(np.linalg.eigvalsh(0.5 * (link.inertia + link.inertia.T))) if link.has_inertial \
                    else np.zeros(3)
                bodies.append({"name": f"{eid}/{link.name}", "element": eid,
                               "parent": offset + link.parent if link.parent >= 0 else 0, "mass": link.mass,
                               "subtree_mass": 0.0, "com": link.com.tolist(), "inertia": principal.tolist(),
                               "group": offset + model.rigid_group(k),
                               "joints": [f"{eid}/{j.name}"] if j is not None and j.kind and not j.mimic else []})
                self.scene_bodies.append((eid, k))
                groups[offset + k] = offset + model.rigid_group(k)
            vis = model.geometry("visual")
            col = model.geometry("collision")
            looks = {"visual": 0, "textured": 0, "colored": 0, "default": 0}
            per_body: dict[tuple[int, str], list] = {}
            for k, mesh, look in vis:
                per_body.setdefault((k, "visual"), []).append((mesh, look))
                self.visual.setdefault(offset + k, []).append(mesh)
                looks["visual"] += 1
                looks[look.kind] += 1
            from studio.urdf.model import Look

            for k, mesh, _ in col:
                per_body.setdefault((k, "collision"), []).append((mesh, Look(rgba=(0.35, 0.55, 0.85, 1.0))))
                self.solid.setdefault(offset + k, []).append(mesh)
                coll.add_mesh(offset + k, mesh)
            cache = prep.urdf.parent / f"glb_{prep.stamp}"  # the prepared URDF's folder is keyed by its content
            cache.mkdir(exist_ok=True)
            for (k, kind), items in sorted(per_body.items(), key=lambda x: (x[0][0], x[0][1])):
                f = cache / f"{k}_{kind}.glb"
                if not f.exists():
                    f.write_bytes(glb(items))
                meshes.append({"body": offset + k, "kind": kind, "glb": f.read_bytes()})
            warnings += [{"element": eid, "message": w} for w in model.warnings]
            if looks["visual"] and looks["default"] == looks["visual"]:
                warnings.append({"element": eid, "message": "no colours or textures: drawn in default grey"})
            mass = model.total_mass()
            joints = [{"name": j.name, "type": j.kind, "range": list(j.limits) if j.limits else None,
                       "value": robot.q[j.name], "body": offset + j.child, "axis": (j.axis / (np.linalg.norm(j.axis) or 1)).tolist(),
                       "pos": [0.0, 0.0, 0.0]} for j in model.movable]
            elements[eid] = {"type": "robot", "asset": el.get("source_asset", el["asset"]), "urdf": str(prep.urdf),
                             "mass": mass, "source_mass": mass, "root_body": offset, "joints": joints, "nu": 0,
                             "nq": len(joints) + (7 if el.get("base", "floating") == "floating" else 0),
                             "nv": len(joints) + (6 if el.get("base", "floating") == "floating" else 0),
                             "nbody": len(model.links), "looks": looks,
                             "packages": {k: str(v) for k, v in prep.packages.items()}, "xacro": prep.xacro}
        for i in range(len(bodies) - 1, 0, -1):
            bodies[i]["subtree_mass"] += bodies[i]["mass"]
            bodies[bodies[i]["parent"]]["subtree_mass"] += bodies[i]["subtree_mass"]
        self.body_names = [b["name"] for b in bodies]
        coll.finish(groups, static)
        self.collision = coll
        self.allowed = {}
        self.allowed = self._initial_overlaps()
        return {"simulator": self.simulator, "version": self.version(), "bodies": bodies, "meshes": meshes,
                "planes": planes, "poses": self._poses(), "elements": elements,
                "total_mass": bodies[0]["subtree_mass"], "warnings": warnings,
                "capabilities": {"collision": True, "physics": False,
                                 "note": "Built-in (Python): kinematics and the collision check (FCL, meshes as convex "
                                         "hulls); no physics: switch to MuJoCo or Isaac to play"},
                "physics": None}

    # ---- poses and contacts ------------------------------------------------------------------------------------
    def _world(self) -> dict[int, np.ndarray]:
        out = {}
        for eid, r in self.robots.items():
            for k, t in enumerate(r.world()):
                out[r.offset + k] = t
        for sh in self.shapes:
            out[sh["index"]] = sh["T"]
        return out

    def _poses(self) -> dict:
        n = len(self.scene_bodies)
        pos = np.zeros((n, 3), np.float32)
        quat = np.zeros((n, 4), np.float32)
        quat[:, 0] = 1
        for k, t in self._world().items():
            pos[k] = t[:3, 3]
            quat[k] = _quat(t[:3, :3])
        return {"pos": pos, "quat": quat}

    def _contacts(self) -> dict[tuple[int, int], float]:
        return self.collision.query(self._world())

    def _contacts_of(self, element: str, world: bool = False) -> dict[tuple[int, int], float]:
        """Contacts among one robot's bodies (and the world's, if asked) only: a scene of just those, built once."""
        cache = self.__dict__.setdefault("_subsets", {})
        key = (element, world, id(self.collision))
        if key not in cache:
            r = self.robots[element]
            bodies = {r.offset + k for k in range(len(r.model.links))} | ({0} if world else set())
            if any(k[2] != id(self.collision) for k in cache):  # a rebuild: the old subsets are stale
                cache.clear()
            cache[key] = self.collision.subset(bodies)
        r = self.robots[element]
        w = {r.offset + k: t for k, t in enumerate(r.world())}
        return cache[key].query(w)

    def _joint_get(self, element: str, name: str) -> float:
        return float(self.robots[element].q[name])

    def _joint_set(self, element: str, name: str, value: float) -> None:
        self.robots[element].q[name] = float(value)

    def _joint_limits(self, element: str, name: str) -> tuple[float, float]:
        j = self.robots[element].model.joint_by_name[name]
        return j.limits if j.limits else ((-np.pi, np.pi) if j.kind == "hinge" else (-1.0, 1.0))

    def _body_name(self, b: int) -> str:
        return self.body_names[b]

    def _element_of_body(self, b: int) -> str | None:
        return self.scene_bodies[b][0]

    # ---- ops ---------------------------------------------------------------------------------------------------
    def set_joints(self, element: str, joints: dict[str, float], check: bool = False) -> dict:
        robot = self.robots[element]
        unknown = [n for n in joints if n not in robot.q]
        if unknown:
            raise KeyError(f"{element}: no hinge/slide joint {unknown}")
        if check:
            values, limited = self.checked_move(element, joints)
        else:
            for n, v in joints.items():
                robot.q[n] = float(v)
            values, limited = {n: float(v) for n, v in joints.items()}, {}
        return {"poses": self._poses(), "values": values, "limited": limited, "collision_checked": check}

    def free_range(self, element: str, joint: str, steps: int = 180) -> dict:
        return self.sweep_range(element, joint, steps)

    def reset(self) -> dict:
        for r in self.robots.values():
            r.q = dict(r.q0)
        return self._poses()

    def inspect_joints(self) -> list[dict]:
        out = []
        for eid, r in self.robots.items():
            world = r.world()
            for j in r.model.joints:
                if not j.kind:
                    continue
                t = world[j.child]  # a URDF joint sits at its child link's origin, axis in that frame
                axis = t[:3, :3] @ (j.axis / (np.linalg.norm(j.axis) or 1.0))
                out.append({"element": eid, "name": j.name, "type": j.kind, "body": r.offset + j.child,
                            "anchor": t[:3, 3].tolist(), "axis": axis.tolist(), "effort": j.effort,
                            "mimic": j.mimic is not None})
        return out

    def body_mesh(self, body: int) -> dict:
        """The rigid part the body belongs to (links joined by fixed joints), in the body's frame."""
        eid, k = self.scene_bodies[body]
        empty = {"vertices": np.zeros((0, 3), np.float32), "faces": np.zeros((0, 3), np.int32)}
        if eid is None:
            return empty
        world = self._world()
        if eid not in self.robots:
            members = [body]
        else:
            r = self.robots[eid]
            g = r.model.rigid_group(k)
            members = [r.offset + i for i in range(len(r.model.links)) if r.model.rigid_group(i) == g]
        inv = np.linalg.inv(world[body])
        verts, faces, n = [], [], 0
        for b in members:
            rel = inv @ world[b]
            for m in self.visual.get(b, []) or self.solid.get(b, []):
                verts.append(np.asarray(m.vertices) @ rel[:3, :3].T + rel[:3, 3])
                faces.append(np.asarray(m.faces) + n)
                n += len(m.vertices)
        if not verts:
            return empty
        return {"vertices": np.vstack(verts).astype(np.float32), "faces": np.vstack(faces).astype(np.int32)}

    def inspect_data(self):
        """Bodies (URDF inertials), collision shapes (visual where a link has none), frames: world, current pose."""
        bodies, shapes, frames = [], [], {}
        world = self._world()
        for eid, r in self.robots.items():
            for k, link in enumerate(r.model.links):
                b = r.offset + k
                t = world[b]
                rot = t[:3, :3]
                bodies.append({"index": b, "name": self.body_names[b], "element": eid,
                               "group": r.offset + r.model.rigid_group(k), "mass": link.mass,
                               "parent": r.offset + link.parent if link.parent >= 0 else 0,
                               "com": (rot @ link.com + t[:3, 3]).tolist(), "inertia": rot @ link.inertia @ rot.T})
                for m in self.solid.get(b) or self.visual.get(b, []):
                    w = m.copy()
                    w.apply_transform(t)
                    shapes.append({"body": b, "mesh": w})
                frames[b] = t
        return bodies, shapes, frames


def _fcl_size(shape: dict) -> tuple:
    s = shape["size"]
    if shape["type"] == "box":
        return tuple(s)
    if shape["type"] == "sphere":
        return (s[0],)
    return (s[0], s[1])


if __name__ == "__main__":
    serve(BuiltinWorker())
