"""Robot library: robot models shared by projects. A project names one as `asset: lib://NAME` (or
`lib://NAME/path/inside.urdf` for another file of the same entry) instead of a path, so several projects use the same
files and a model is fixed or updated in one place.

A library is a folder of entries, one folder per robot model:

    robots/
      fanuc_crx10ia/
        robot.yaml          optional: name, file, xacro_args, base, tip, description, source, license
        crx10ia.urdf
        meshes/...

Without robot.yaml the entry's model is its only *.urdf or *.urdf.xacro (at the top or in urdf/, robot/, robots/).
Libraries, in order: the `robots/` folder of each workspace, the `robots/` folder next to the project's own folder,
and `[library] paths` in studio.toml. Library folders are also searched for ROS packages, so a description package
copied into a library resolves its `package://` and `$(find)` references.
"""

from __future__ import annotations

from pathlib import Path

import yaml

SCHEME = "lib://"
META = "robot.yaml"
LIBRARY_DIR = "robots"
MODEL_SUFFIXES = (".urdf", ".urdf.xacro", ".xacro", ".xml", ".usd", ".usda", ".usdc")
MODEL_DIRS = ("", "urdf", "robot", "robots", "mjcf", "usd")


def library_dirs(workspaces: list[Path] | None = None, project_dir: Path | None = None,
                 extra: list[str] | None = None) -> list[Path]:
    out = []
    for w in workspaces or []:
        out.append(Path(w).expanduser().resolve() / LIBRARY_DIR)
    if project_dir is not None:
        out.append(Path(project_dir).expanduser().resolve().parent / LIBRARY_DIR)
    out += [Path(p).expanduser().resolve() for p in extra or []]
    seen, uniq = set(), []
    for d in out:
        if d.is_dir() and d not in seen:
            seen.add(d)
            uniq.append(d)
    return uniq


def _is_model(p: Path) -> bool:
    """Not package.xml or other XML: an .xml file must be MJCF."""
    if p.name == "package.xml":
        return False
    if p.suffix.lower() == ".xml":
        return "<mujoco" in p.read_text(errors="replace")[:4000]
    return True


def _model_file(folder: Path) -> Path | None:
    found = []
    for sub in MODEL_DIRS:
        d = folder / sub if sub else folder
        if d.is_dir():
            found += [p for p in sorted(d.iterdir()) if p.is_file() and p.name.lower().endswith(MODEL_SUFFIXES)
                      and not p.name.lower().endswith("_macro.xacro") and _is_model(p)]
        if found:
            break
    return found[0] if len(found) == 1 else None


def entry(folder: Path) -> dict | None:
    """A library entry: its metadata with the model file made absolute; None if the folder holds no model."""
    folder = Path(folder)
    meta = {}
    if (folder / META).is_file():
        try:
            meta = yaml.safe_load((folder / META).read_text()) or {}
        except yaml.YAMLError as e:
            return {"id": folder.name, "folder": str(folder), "error": f"robot.yaml: {e}"}
    file = folder / meta["file"] if meta.get("file") else _model_file(folder)
    if file is None or not Path(file).is_file():
        return None if not meta else {"id": folder.name, "folder": str(folder),
                                      "error": f"no model file ({meta.get('file') or 'set file: in robot.yaml'})"}
    return {"id": folder.name, "folder": str(folder), "file": str(Path(file).resolve()),
            "name": meta.get("name") or folder.name, "description": meta.get("description", ""),
            "xacro_args": {str(k): str(v) for k, v in (meta.get("xacro_args") or {}).items()},
            "base": meta.get("base"), "tip": meta.get("tip"), "source": meta.get("source", ""),
            "license": meta.get("license", ""), "library": str(folder.parent), "error": None}


def scan(dirs: list[Path]) -> list[dict]:
    """Every entry of the libraries (the first library wins when two have the same name)."""
    out, seen = [], set()
    for d in dirs:
        for folder in sorted(p for p in Path(d).iterdir() if p.is_dir() and not p.name.startswith(".")):
            e = entry(folder)
            if e and e["id"] not in seen:
                seen.add(e["id"])
                out.append(e)
    return out


def is_ref(asset: str) -> bool:
    return str(asset).startswith(SCHEME)


def resolve(asset: str, dirs: list[Path]) -> dict:
    """`lib://NAME` or `lib://NAME/file`: the entry, with `file` the model to load."""
    rest = str(asset)[len(SCHEME):].strip("/")
    name, _, inner = rest.partition("/")
    for d in dirs:
        folder = Path(d) / name
        if folder.is_dir():
            e = entry(folder) or {"id": name, "folder": str(folder), "error": "no model file", "xacro_args": {}}
            if inner:
                f = folder / inner
                if not f.is_file():
                    raise FileNotFoundError(f"{asset}: no file {inner} in {folder}")
                e = {**e, "file": str(f.resolve()), "error": None}
            if e.get("error"):
                raise FileNotFoundError(f"{asset}: {e['error']} ({folder})")
            return e
    where = ", ".join(map(str, dirs)) or "no library: add a robots/ folder to the workspace or [library] paths"
    raise FileNotFoundError(f"robot '{name}' not in the library ({where})")
