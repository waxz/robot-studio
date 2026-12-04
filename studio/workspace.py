"""Workspaces: folders that hold projects (each a folder with a project.yaml). The studio is started on a workspace
and switches between its projects in the web UI; opening and creating projects stays inside the workspaces.

    projects = scan([Path("~/robot_projects")])      # [{"name", "path", "workspace", "rel", "simulator", ...}]
    target = resolve("examples/anymal_d")             # Target(workspaces, project)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_FILE = "project.yaml"
MAX_DEPTH = 3
SKIP = {"robots", "meshes", "urdf", "build", "install", "log", "node_modules", "__pycache__"}  # robots: the library
LAST = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "robot_studio" / "last_projects.json"


def _summary(path: Path, workspace: Path) -> dict:
    """What the project switcher shows: read the YAML only (no validation, no model loading)."""
    out = {"path": str(path), "workspace": str(workspace), "rel": str(path.parent.relative_to(workspace)),
           "name": path.parent.name, "simulator": None, "robots": 0, "elements": 0, "error": None,
           "modified": path.stat().st_mtime}
    try:
        data = yaml.safe_load(path.read_text()) or {}
        els = data.get("elements") or []
        out.update(name=str(data.get("name") or path.parent.name), simulator=data.get("simulator", "builtin"),
                   elements=len(els), robots=sum(1 for e in els if isinstance(e, dict) and e.get("type") == "robot"))
    except Exception as e:  # listed anyway: opening it shows the error
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def scan(workspaces: list[Path]) -> list[dict]:
    """Every project.yaml in the workspaces (the workspace itself counts), a few levels deep."""
    found, seen = [], set()
    for ws in workspaces:
        ws = Path(ws).expanduser().resolve()
        if not ws.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(ws):
            depth = len(Path(dirpath).relative_to(ws).parts)
            if PROJECT_FILE in filenames:
                p = (Path(dirpath) / PROJECT_FILE).resolve()
                if p not in seen:
                    seen.add(p)
                    found.append(_summary(p, ws))
            if depth >= MAX_DEPTH:
                dirnames[:] = []
            dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in SKIP)
    return sorted(found, key=lambda p: (p["workspace"], p["rel"]))


def inside(path: Path, workspaces: list[Path]) -> bool:
    p = Path(path).expanduser().resolve()
    return any(p == w or w in p.parents for w in (Path(x).expanduser().resolve() for x in workspaces))


@dataclass
class Target:
    workspaces: list[Path] = field(default_factory=list)
    project: Path | None = None  # the project.yaml to open first


def resolve(target: str | Path | None, default_workspaces: list[str] | None = None) -> Target:
    """What `studio serve TARGET` means: a project file, a project folder (its parent becomes the workspace, so its
    neighbours can be opened too), or a workspace folder. No target: the configured workspaces."""
    if target is None:
        ws = [Path(w).expanduser().resolve() for w in default_workspaces or []]
        return Target([w for w in ws if w.is_dir()])
    p = Path(target).expanduser().resolve()
    if p.is_file():
        return Target([p.parent.parent], p)
    if (p / PROJECT_FILE).is_file():
        return Target([p.parent], p / PROJECT_FILE)
    if p.is_dir():
        return Target([p])
    raise FileNotFoundError(f"no project or workspace at {p}")


def remembered(workspaces: list[Path]) -> Path | None:
    """The project last opened in these workspaces, if it still exists."""
    try:
        data = json.loads(LAST.read_text())
    except (OSError, ValueError):
        return None
    for w in workspaces:
        p = data.get(str(Path(w).resolve()))
        if p and Path(p).is_file():
            return Path(p)
    return None


def remember(project: Path, workspaces: list[Path]) -> None:
    try:
        data = json.loads(LAST.read_text()) if LAST.exists() else {}
    except (OSError, ValueError):
        data = {}
    for w in workspaces:
        if inside(project, [w]):
            data[str(Path(w).resolve())] = str(Path(project).resolve())
    try:
        LAST.parent.mkdir(parents=True, exist_ok=True)
        LAST.write_text(json.dumps(data, indent=1))
    except OSError:
        pass


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_").lower()
    return s or "project"


def new_project(workspace: Path, name: str, simulator: str = "builtin") -> Path:
    """A new project folder with a ground plane; the folder name comes from the name."""
    from studio.project import GroundElement, Project, save_project

    ws = Path(workspace).expanduser().resolve()
    folder = ws / slug(name)
    k = 1
    while folder.exists():
        folder = ws / f"{slug(name)}_{k}"
        k += 1
    folder.mkdir(parents=True)
    path = folder / PROJECT_FILE
    save_project(Project(name=name.strip() or folder.name, simulator=simulator, elements=[GroundElement(id="ground")]),
                 path)
    return path
