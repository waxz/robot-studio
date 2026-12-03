"""Write a URDF of ANYmal D + Boxi (GrandTour) that describes its looks in standard URDF terms.

    python3 examples/anymal_d/make_urdf.py [URDF] [--out FILE]        (standard library only)

The URDF robot_world uses (PolicyIK's converter, from anymal_d_simple_description) is complete for physics but not
for looks, so every simulator shows a grey robot with a box on its back:
- its OBJ meshes have textures (`meshes/<name>.png`, UVs in the OBJ), but nothing references them: no URDF
  <material>, no `mtllib` in the OBJ. Only robot_world's own viewer code knows the naming convention;
- Boxi's visual is its bounding box. Its CAD parts (leggedrobotics/grand_tour_box, MIT; one OBJ per colour, downloaded
  by PolicyIK into `<cache>/boxi`, index `parts.json`: file, rgba, frame) are not in the URDF.

This script adds both in standard form: <material><texture filename=.../></material> on each textured visual, and
one <visual> per Boxi part with <material><color rgba=.../></material>. Physics (links, joints, inertials,
collisions) is copied unchanged. Mesh paths become absolute, so the file can live anywhere.

Then any URDF consumer that reads URDF materials shows the real robot: the studio's MuJoCo worker
(studio/workers/mujoco_urdf.py) and NVIDIA's urdf-usd-converter, which Isaac Sim 6 uses to import URDF.
The proper home of this step is the converter that writes the URDF (PolicyIK's mujoco_model.build).
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

URDF = Path("~/.cache/anymal_d_mujoco/b45a7c27/anymal_d.urdf").expanduser()
OUT = Path("~/.cache/robot_studio/assets/anymal_d_grandtour/anymal_d.urdf").expanduser()


def make(urdf: Path) -> tuple[ET.ElementTree, dict]:
    tree = ET.parse(urdf, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    root = tree.getroot()
    stats = {"textured": 0, "boxi_parts": 0}

    for mesh in root.iter("mesh"):  # absolute paths
        f = mesh.get("filename")
        if f and not f.startswith(("package://", "file://", "/")):
            mesh.set("filename", str((urdf.parent / f).resolve()))

    # 1. textures: a <material> with the sidecar PNG on every visual whose mesh has one
    for link in root.iter("link"):
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            png = Path(mesh.get("filename")).with_suffix(".png")
            if not png.exists():
                continue
            for old in vis.findall("material"):
                vis.remove(old)
            mat = ET.SubElement(vis, "material", name=f"tex_{png.stem}")
            # an explicit opaque white: urdf-usd-converter 0.3.2 (Isaac Sim 6.2's URDF importer) gives an inline
            # material without <color> the colour (0, 0, 0, 0), i.e. opacity 0: the robot renders as clear glass
            ET.SubElement(mat, "color", rgba="1 1 1 1")
            ET.SubElement(mat, "texture", filename=str(png))
            stats["textured"] += 1

    # 2. Boxi: the CAD parts instead of the bounding box
    parts_file = urdf.parent.parent / "boxi" / "parts.json"
    if not parts_file.exists():
        sys.exit(f"{parts_file} not found: build the URDF with PolicyIK's mujoco_model (it downloads Boxi's meshes)")
    links = {link.get("name"): link for link in root.iter("link")}
    payload = links["boxi_payload"]
    for vis in payload.findall("visual"):
        if vis.find("geometry/box") is not None:
            payload.remove(vis)
    for i, p in enumerate(json.loads(parts_file.read_text())):
        vis = ET.SubElement(links[p["frame"]], "visual", name=f"boxi_{i}")
        ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", filename=p["file"])
        mat = ET.SubElement(vis, "material", name=f"boxi_{i}")
        ET.SubElement(mat, "color", rgba=" ".join(f"{c:.4g}" for c in p["rgba"]))
        stats["boxi_parts"] += 1
    return tree, stats


def masses(root: ET.Element) -> dict[str, float]:
    return {link.get("name"): float(m.get("value")) for link in root.iter("link")
            for m in link.findall("inertial/mass")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("urdf", nargs="?", default=str(URDF))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    urdf, out = Path(args.urdf).expanduser(), Path(args.out).expanduser()
    tree, stats = make(urdf)
    if masses(tree.getroot()) != masses(ET.parse(urdf).getroot()):
        print("inertials changed: refusing to write", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    tree.write(out, encoding="unicode", xml_declaration=True)
    print(f"textured visuals: {stats['textured']}, Boxi parts: {stats['boxi_parts']}; inertials unchanged")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
