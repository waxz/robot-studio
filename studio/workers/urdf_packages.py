"""Find the files a URDF refers to (`package://`, `model://`, `file://`, absolute or relative): the workers' entry to
studio.urdf.packages (the same rules everywhere). The studio normally hands workers a prepared URDF whose paths are
already absolute (studio.urdf.prepare); these functions cover a URDF loaded directly.

Standard library only: shared by the MuJoCo and Isaac workers.
"""

from __future__ import annotations

from pathlib import Path

from studio.urdf.packages import PackageIndex


def find_package(name: str, start: Path) -> Path | None:
    return PackageIndex(Path(start) / "model.urdf").find(name)


def resolve_uri(uri: str, urdf_dir: Path, packages: dict[str, Path] | None = None) -> Path:
    if packages and uri.startswith("package://"):
        name, _, rest = uri[10:].partition("/")
        if name in packages:
            return Path(packages[name]) / rest
    return PackageIndex(Path(urdf_dir) / "model.urdf").resolve(uri, Path(urdf_dir))


def referenced_packages(urdf: Path) -> dict[str, Path]:
    """name -> folder of every package:// the URDF uses."""
    import xml.etree.ElementTree as ET

    uris = [e.get("filename", "") for e in ET.parse(urdf).getroot().iter() if e.tag in ("mesh", "texture")]
    names = sorted({u[10:].split("/", 1)[0] for u in uris if u.startswith("package://")})
    index = PackageIndex(urdf)
    return {n: index.require(n) for n in names}
