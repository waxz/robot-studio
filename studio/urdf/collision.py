"""Contacts between bodies with FCL (python-fcl): penetration depth per pair of bodies, no simulator.

Shapes as the simulators see them: URDF boxes, cylinders and spheres exactly, meshes as their convex hulls (MuJoCo
and PhysX do the same), the ground as a large box whose top is z = 0. Each shape is attached to a body with a fixed
offset; the caller moves the bodies.

    scene = CollisionScene()
    scene.add_mesh(body, mesh)                       # mesh in the body's frame
    scene.add_primitive(body, "box", (x, y, z), offset)
    scene.add_ground()
    scene.finish(groups={body: rigid part id}, static={bodies that never move})
    scene.query({body: 4x4 world}) -> {(a, b): deepest penetration in m}   a < b, bodies of one rigid part skipped
"""

from __future__ import annotations

import numpy as np

GROUND = 0  # body index of the world / ground


def _convex(mesh):
    import fcl

    hull = mesh.convex_hull
    faces = np.hstack([np.full((len(hull.faces), 1), 3), hull.faces]).ravel()
    return fcl.Convex(np.asarray(hull.vertices, float), len(hull.faces), faces)


class CollisionScene:
    def __init__(self):
        self.shapes: list[tuple[int, object, np.ndarray]] = []  # (body, fcl geometry, offset in the body frame)
        self.objects: list = []
        self.body_of: dict[int, int] = {}
        self.groups: dict[int, int] = {}
        self.static: set[int] = set()
        self.manager = None

    def add_mesh(self, body: int, mesh, offset: np.ndarray | None = None) -> None:
        if mesh is None or len(mesh.faces) == 0:
            return
        prim = mesh.metadata.get("primitive") if hasattr(mesh, "metadata") else None
        if prim is not None:
            (kind, size), origin = prim
            return self.add_primitive(body, kind, size, origin if offset is None else offset @ origin)
        try:
            geom = _convex(mesh)
        except Exception:  # flat or degenerate meshes have no hull
            return
        self.shapes.append((body, geom, np.eye(4) if offset is None else offset))

    def add_primitive(self, body: int, kind: str, size, offset: np.ndarray | None = None) -> None:
        import fcl

        if kind == "box":
            geom = fcl.Box(*size)
        elif kind == "sphere":
            geom = fcl.Sphere(size[0])
        elif kind == "cylinder":
            geom = fcl.Cylinder(size[0], size[1])
        elif kind == "capsule":
            geom = fcl.Capsule(size[0], size[1])
        else:
            raise ValueError(f"unknown primitive '{kind}'")
        self.shapes.append((body, geom, np.eye(4) if offset is None else np.asarray(offset, float)))

    def add_ground(self, size: float = 200.0) -> None:
        t = np.eye(4)
        t[2, 3] = -0.5
        self.add_primitive(GROUND, "box", (size, size, 1.0), t)
        self.static.add(GROUND)

    def finish(self, groups: dict[int, int] | None = None, static: set[int] | None = None) -> None:
        import fcl

        self.groups = dict(groups or {})
        self.static |= set(static or ())
        self.objects = []
        self.body_of = {}
        for body, geom, _ in self.shapes:
            obj = fcl.CollisionObject(geom, fcl.Transform())
            self.objects.append(obj)
            self.body_of[id(geom)] = body
        self.manager = fcl.DynamicAABBTreeCollisionManager()
        if self.objects:
            self.manager.registerObjects(self.objects)
        self.manager.setup()

    def _place(self, world: dict[int, np.ndarray]) -> None:
        import fcl

        for obj, (body, _, offset) in zip(self.objects, self.shapes):
            t = world.get(body)
            if t is None:
                t = np.eye(4)
            m = t @ offset
            obj.setTransform(fcl.Transform(m[:3, :3], m[:3, 3]))
        self.manager.update()

    def query(self, world: dict[int, np.ndarray]) -> dict[tuple[int, int], float]:
        import fcl

        if not self.objects:
            return {}
        self._place(world)
        data = fcl.CollisionData(request=fcl.CollisionRequest(num_max_contacts=100000, enable_contact=True))
        self.manager.collide(data, fcl.defaultCollisionCallback)
        out: dict[tuple[int, int], float] = {}
        for c in data.result.contacts:
            a, b = self.body_of.get(id(c.o1)), self.body_of.get(id(c.o2))
            if a is None or b is None or a == b:
                continue
            if a in self.static and b in self.static:
                continue
            if self.groups.get(a, a) == self.groups.get(b, b) and a in self.groups:
                continue
            pair = (a, b) if a < b else (b, a)
            out[pair] = max(out.get(pair, 0.0), float(c.penetration_depth))
        return out
