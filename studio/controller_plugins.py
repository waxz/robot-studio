"""Controllers to choose from, found the way the IK solvers are (studio/ik_plugins.py): the built-in joint hold, the
project folder's Python files with a step(io), the workspace's shared `controllers/` folder, and the generic ones that
ship in studio/controllers/ (no element ids in them: they work on any line). A file is read, not imported (its module docstring, NAME, DESCRIPTION, whether it has a
step function), so listing never runs anyone's code; the MuJoCo worker loads the ones the project uses.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

from studio.project import BUILTIN_CONTROLLERS

EXAMPLES_DIR = Path(__file__).with_name("controllers")
FOLDER = "controllers"
KIND_LABEL = {"builtin": "Built in", "project": "This project", "workspace": "Workspace", "example": "Generic (studio)"}


def describe(path: Path) -> dict:
    """What a controller file says about itself, without running it."""
    entry = {"name": path.stem.replace("_", " "), "description": "", "doc": "", "error": None}
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except (OSError, SyntaxError, ValueError) as e:
        entry["error"] = f"{type(e).__name__}: {e}"
        return entry
    doc = ast.get_docstring(tree) or ""
    entry["doc"] = doc
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            if node.targets[0].id == "NAME":
                entry["name"] = node.value.value
            elif node.targets[0].id == "DESCRIPTION":
                entry["description"] = node.value.value
    if not entry["description"] and doc:
        entry["description"] = doc.split("\n\n")[0].replace("\n", " ")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "step" for n in tree.body):
        entry["error"] = "no step(io) function"
    return entry


def discover(project_dir: Path | None, workspaces: list[Path] | None, has_robots: bool) -> list[dict]:
    """Every controller to offer. `use` is what the project stores: a built-in name, or the file relative to the
    project folder (absolute when it is on another drive)."""
    out = []
    for key, b in BUILTIN_CONTROLLERS.items():
        out.append({"use": key, "kind": "builtin", "name": b["name"], "description": b["description"],
                    "doc": b["description"], "params": b["params"], "file": None,
                    "error": None if has_robots else "needs a robot: it drives robot joints"})
    dirs = [("project", project_dir)] if project_dir else []
    dirs += [("workspace", Path(w) / FOLDER) for w in workspaces or []] + [("example", EXAMPLES_DIR)]
    seen = set()
    for kind, d in dirs:
        if not d or not Path(d).is_dir():
            continue
        for f in sorted(Path(d).glob("*.py")):
            f = f.resolve()
            if f.name.startswith("_") or f in seen:
                continue
            seen.add(f)
            info = describe(f)
            if kind == "project" and info["error"] == "no step(io) function":
                continue  # a helper module, not a controller
            use = str(f)
            if kind == "example":
                use = f"studio:{f.name}"
            elif project_dir:
                try:
                    use = os.path.relpath(f, Path(project_dir).resolve())
                except ValueError:  # another drive
                    pass
            out.append({"use": use, "kind": kind, "file": str(f), **info})
    return out
