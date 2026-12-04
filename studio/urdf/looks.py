"""Looks of mesh files: whether a file defines its own colours and textures, and what they are (numpy, trimesh).

Shared by the built-in backend and the MuJoCo worker (studio/workers/mujoco_urdf.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def material_look(visual) -> tuple[tuple | None, object | None]:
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


def collada_unit(src: Path) -> float:
    """Metres per unit of a COLLADA file (<asset><unit meter=...>); 1 for other formats. trimesh ignores it, ROS
    tools (assimp) apply it: KUKA's KR 210 visuals are in inches (0.0254)."""
    if Path(src).suffix.lower() != ".dae":
        return 1.0
    import re

    with open(src, "rb") as f:
        head = f.read(8192).decode("utf-8", errors="replace")
    asset = head.split("</asset>", 1)[0]
    m = re.search(r"<unit\b[^>]*\bmeter\s*=\s*[\"']([0-9.eE+-]+)[\"']", asset)
    try:
        return float(m.group(1)) if m else 1.0
    except ValueError:
        return 1.0
