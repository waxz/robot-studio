"""ROS packages without ROS: find the folder of `package://NAME/...` and `$(find NAME)`.

Standard library only (the MuJoCo and Isaac workers import it in their own venvs).

A package is a folder with a `package.xml` whose `<name>` is NAME (the folder name may differ: a git repository
`Universal_Robots_ROS2_Description` holds the package `ur_description`). Where to look, in order:

1. folders given explicitly (the project's or the robot's `packages`, the app config's `[ros] package_paths`):
   each is a package, or is searched below for packages;
2. `ROS_PACKAGE_PATH` (ROS 1), and `share/` of every prefix in `AMENT_PREFIX_PATH` and `COLCON_PREFIX_PATH`
   (ROS 2, an installed or sourced workspace);
3. the model's own neighbourhood: its repository or workspace (the nearest parent with `.git`, or a colcon/catkin
   workspace `src/`), searched below for packages; this is what makes a cloned description repository work as is;
4. last, a folder named NAME among the model's parents (old layouts without package.xml).

Searches below a folder go 6 levels deep, skip hidden folders and build outputs, and are cached.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

MAX_DEPTH = 6
SKIP = {"build", "log", "node_modules", "__pycache__", ".git", "devel"}
_NAME = re.compile(r"<name>\s*([^<\s]+)\s*</name>")


def package_name(folder: Path) -> str | None:
    xml = folder / "package.xml"
    if not xml.is_file():
        return None
    m = _NAME.search(xml.read_text(errors="replace"))
    return m.group(1) if m else None


@lru_cache(maxsize=256)
def _scan(root: str) -> dict[str, str]:
    """name -> folder of every package at or below root (the first found wins)."""
    out: dict[str, str] = {}
    base = Path(root)
    if not base.is_dir():
        return out
    for dirpath, dirnames, _ in os.walk(base):
        depth = len(Path(dirpath).relative_to(base).parts)
        name = package_name(Path(dirpath))
        if name and name not in out:
            out[name] = dirpath
        if depth >= MAX_DEPTH or Path(dirpath, "COLCON_IGNORE").exists() or Path(dirpath, "CATKIN_IGNORE").exists():
            dirnames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in SKIP)
    return out


def _env_roots() -> list[Path]:
    roots = [Path(p) for p in os.environ.get("ROS_PACKAGE_PATH", "").split(os.pathsep) if p]
    for var in ("AMENT_PREFIX_PATH", "COLCON_PREFIX_PATH"):
        roots += [Path(p) / "share" for p in os.environ.get(var, "").split(os.pathsep) if p]
    return roots


def neighbourhood(model: Path) -> Path | None:
    """The repository or workspace a model file lives in: the nearest parent with .git, a workspace's src/, or the
    folder above the model's own package."""
    start = model.resolve().parent
    pkg = None
    for c in [start, *start.parents]:
        if (c / ".git").exists():
            return c
        if c.name == "src" and ((c.parent / "install").is_dir() or (c.parent / "build").is_dir()
                                or (c.parent / ".catkin_workspace").exists()):
            return c
        if pkg is None and (c / "package.xml").is_file():
            pkg = c
        if c == Path.home() or c.parent == c:
            break
    return pkg.parent if pkg is not None else None


class PackageIndex:
    """Finds packages for one model. `extra`: folders given explicitly (searched first)."""

    def __init__(self, model: Path | None = None, extra: list[str | Path] | None = None):
        self.model = Path(model).resolve() if model else None
        self.roots: list[Path] = [Path(p).expanduser().resolve() for p in extra or []]
        self.roots += _env_roots()
        near = neighbourhood(self.model) if self.model else None
        if near is not None:
            self.roots.append(near)
        self.used: dict[str, Path] = {}

    def find(self, name: str) -> Path | None:
        for root in self.roots:
            if package_name(root) == name:
                hit = root
                break
            found = _scan(str(root)).get(name)
            if found:
                hit = Path(found)
                break
        else:
            hit = None
            if self.model is not None:  # old layouts: a folder with the package's name
                for c in self.model.parents:
                    if c.name == name:
                        hit = c
                        break
                    if (c / name).is_dir():
                        hit = c / name
                        break
        if hit is not None:
            self.used[name] = hit
        return hit

    def require(self, name: str) -> Path:
        hit = self.find(name)
        if hit is None:
            where = ", ".join(str(r) for r in self.roots) or "nowhere: no ROS environment, no repository around the model"
            raise FileNotFoundError(f"ROS package '{name}' not found (searched: {where}). Add its folder to the "
                                    f"robot's `packages` in the project, or to [ros] package_paths in studio.toml")
        return hit

    def resolve(self, uri: str, base: Path) -> Path:
        """A file reference in a URDF: package://, model:// (Gazebo, same rule), file://, absolute or relative to
        the URDF's folder."""
        for scheme in ("package://", "model://"):
            if uri.startswith(scheme):
                name, _, rest = uri[len(scheme):].partition("/")
                return self.require(name) / rest
        if uri.startswith("file://"):
            return Path(uri[7:])
        p = Path(uri).expanduser()
        return p if p.is_absolute() else base / p
