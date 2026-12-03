"""Build a visually complete MJCF of ANYmal D + Boxi (GrandTour) from the URDF robot_world uses.

    ~/.venv-robot/bin/python examples/anymal_d/build_model.py [URDF] [--out FILE]

Why: the URDF (PolicyIK's converter, from anymal_d_simple_description) is complete for physics but not for looks:
- it has no materials. Its meshes come with textures (`meshes/<name>.png`, UVs in the OBJ), but nothing references
  them, and MuJoCo ignores URDF <material> anyway. So every part is MuJoCo's default grey;
- Boxi's visual is its bounding box (0.467 x 0.241 x 0.368 m). The CAD parts (leggedrobotics/grand_tour_box, MIT,
  one OBJ per colour) are downloaded by PolicyIK into `<cache>/boxi` with an index `parts.json` (file, rgba, frame).
robot_world's replay viewer adds both in its own drawing code (real2sim/replay/visual.py); here they go into the
model, so every viewer and simulator sees them.

The output references the meshes and textures by absolute path (nothing is copied). Added geoms are visual only
(no contacts, no mass); the script checks that every body's mass is unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

URDF = Path("~/.cache/anymal_d_mujoco/b45a7c27/anymal_d.urdf").expanduser()
OUT = Path("~/.cache/robot_studio/assets/anymal_d_grandtour/anymal_d.xml").expanduser()


def build(urdf: Path) -> tuple[mujoco.MjSpec, bool]:
    """The visual spec, and the file's own fusestatic (the spec itself is left unfused, see to_xml)."""
    spec = mujoco.MjSpec.from_file(str(urdf))
    root = urdf.parent
    fusestatic = bool(spec.compiler.fusestatic)
    spec.compiler.fusestatic = False  # see to_xml
    for asset in spec.meshes:  # absolute paths: the MJCF lives elsewhere
        if asset.file and not Path(asset.file).is_absolute():
            asset.file = str((root / (spec.meshdir or "") / asset.file).resolve())
    spec.meshdir = ""

    # 1. textures: one material per mesh that has <mesh>.png next to it
    textured = set()
    for asset in list(spec.meshes):
        png = Path(asset.file).with_suffix(".png")
        if png.exists():
            spec.add_texture(name=asset.name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(png))
            mat = spec.add_material(name=asset.name)
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = asset.name
            textured.add(asset.name)
    n_tex = 0
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname in textured and g.contype == 0 and g.conaffinity == 0:
            g.material = g.meshname
            n_tex += 1

    # 2. Boxi: the CAD parts replace the bounding-box visual
    parts_file = root.parent / "boxi" / "parts.json"
    if not parts_file.exists():
        sys.exit(f"{parts_file} not found: build the URDF with PolicyIK's mujoco_model (it downloads Boxi's meshes)")
    payload = spec.body("boxi_payload")
    for g in list(payload.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_BOX and g.contype == 0 and g.conaffinity == 0:
            spec.delete(g)
    parts = json.loads(parts_file.read_text())
    for i, p in enumerate(parts):
        mesh = spec.add_mesh(name=f"boxi_{i}", file=p["file"])
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL  # CAD shells need not be closed volumes
        spec.body(p["frame"]).add_geom(name=f"boxi_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name,
                                       rgba=p["rgba"], contype=0, conaffinity=0, group=1, mass=0)
    print(f"textured {n_tex} visual geoms ({len(textured)} textures); Boxi: {len(parts)} CAD parts")
    return spec, fusestatic


def to_xml(spec: mujoco.MjSpec, fusestatic: bool) -> str:
    """spec.to_xml() made safe for this model (two writer problems in MuJoCo 3.11, both found by the mass check):

    - with fusestatic on, the writer writes the fused body tree but not the fused bodies' <inertial>: ANYmal D's base
      came out at 0.0001 kg instead of 39.3 kg. So the spec is written unfused (build() turns fusestatic off), and
      the file's own fusestatic is put back into <compiler>: MuJoCo fuses correctly when it loads the file;
    - the writer omits inertiafromgeom="false" (and balanceinertia); MJCF's default "auto" then gives every link
      without <inertial> (Boxi's box_base, the camera frames) a mass from its collision geoms: +14.48 kg on the base.
    """
    c = spec.compiler
    flags = {"inertiafromgeom": {int(mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE): "false",
                                 int(mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_TRUE): "true",
                                 int(mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_AUTO): "auto"}[int(c.inertiafromgeom)],
             "fusestatic": str(fusestatic).lower(),
             "balanceinertia": str(bool(c.balanceinertia)).lower()}
    xml = spec.to_xml()
    start = xml.index("<compiler")
    end = xml.index(">", start)
    tag = xml[start:end]
    closing = "/" if tag.endswith("/") else ""
    tag = tag.rstrip("/")
    for k, v in flags.items():
        if f" {k}=" not in tag:
            tag += f' {k}="{v}"'
    return xml[:start] + tag + closing + xml[end:]


def masses(m: mujoco.MjModel) -> dict[str, float]:
    return {m.body(b).name: float(m.body_mass[b]) for b in range(1, m.nbody)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("urdf", nargs="?", default=str(URDF))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    urdf, out = Path(args.urdf).expanduser(), Path(args.out).expanduser()

    ref = mujoco.MjModel.from_xml_path(str(urdf))
    spec, fusestatic = build(urdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_xml(spec, fusestatic))
    new = mujoco.MjModel.from_xml_path(str(out))

    a, b = masses(ref), masses(new)
    bad = {k: (a[k], b.get(k)) for k in a if b.get(k) is None or abs(a[k] - b[k]) > 1e-9}
    total_ref, total_new = float(ref.body_subtreemass[0]), float(new.body_subtreemass[0])
    print(f"mass: URDF {total_ref:.5f} kg, MJCF {total_new:.5f} kg, bodies {ref.nbody} -> {new.nbody}")
    if bad or abs(total_ref - total_new) > 1e-9:
        print(f"MASS CHANGED: {bad}", file=sys.stderr)
        return 1
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
