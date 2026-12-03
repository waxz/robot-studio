"""Find the files a URDF refers to: `package://NAME/...`, `file://...`, absolute or relative paths.

Standard library only: shared by the MuJoCo and Isaac workers.
"""

from __future__ import annotations

import os
from pathlib import Path


def find_package(name: str, start: Path) -> Path | None:
    """A ROS package: a folder of that name, or one whose package.xml has that name, in the URDF's folder or any
    parent (or a child of those), then in ROS_PACKAGE_PATH."""
    start = start.resolve()
    candidates = [start, *start.parents]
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


def resolve_uri(uri: str, urdf_dir: Path, packages: dict[str, Path] | None = None) -> Path:
    if uri.startswith("file://"):
        return Path(uri[7:])
    if uri.startswith("package://"):
        name, _, rest = uri[10:].partition("/")
        root = (packages or {}).get(name) or find_package(name, urdf_dir)
        if root is None:
            raise FileNotFoundError(f"ROS package '{name}' not found for {uri} (searched the URDF's folder, its "
                                    f"parents and ROS_PACKAGE_PATH)")
        return root / rest
    p = Path(uri)
    return p if p.is_absolute() else urdf_dir / p


def referenced_packages(urdf: Path) -> dict[str, Path]:
    """name -> folder of every package:// the URDF uses."""
    import xml.etree.ElementTree as ET

    uris = [e.get("filename", "") for e in ET.parse(urdf).getroot().iter() if e.tag in ("mesh", "texture")]
    names = sorted({u[10:].split("/", 1)[0] for u in uris if u.startswith("package://")})
    out = {}
    for n in names:
        p = find_package(n, urdf.parent)
        if p is None:
            raise FileNotFoundError(f"ROS package '{n}' used by {urdf} not found")
        out[n] = p
    return out
