"""Turn a robot asset into a plain URDF every backend can read: xacro expanded (without ROS), every file reference
(`package://`, `model://`, `file://`, relative) replaced by an absolute path. The result is cached under
~/.cache/robot_studio/urdf/ by content, arguments and resolved packages.

    prepared = prepare(Path("ur.urdf.xacro"), args={"ur_type": "ur5e", "name": "ur"}, packages=[...])
    prepared.urdf      # the plain URDF (absolute paths)
    prepared.packages  # {name: folder} used
    prepared.missing   # [(reference, resolved path or reason)]: files that are not there
    prepared.warnings  # [str]

Needs the `xacro` package (pip, no ROS) only for .xacro files; `$(find pkg)` is answered by studio.urdf.packages.
"""

from __future__ import annotations

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from studio.urdf.packages import PackageIndex

CACHE = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "robot_studio" / "urdf"
FILE_TAGS = ("mesh", "texture")


@dataclass
class Prepared:
    source: Path
    urdf: Path
    packages: dict[str, Path] = field(default_factory=dict)
    missing: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    xacro: bool = False
    stamp: str = ""  # changes when any referenced file changes (size, modification time): keys derived caches


def is_xacro(path: Path) -> bool:
    if path.suffix.lower() == ".xacro" or path.name.lower().endswith(".urdf.xacro"):
        return True
    if path.suffix.lower() == ".urdf":
        head = path.read_text(errors="replace")[:4000]
        return "xmlns:xacro" in head and "<xacro:" in path.read_text(errors="replace")
    return False


def expand_xacro(path: Path, args: dict[str, str] | None, index: PackageIndex) -> str:
    """xacro -> URDF text, with `$(find pkg)` answered by `index` (no ROS needed)."""
    try:
        import xacro
        import xacro.substitution_args as sa
    except ImportError as e:
        raise RuntimeError("this model is a xacro file: install the `xacro` package (pip install xacro)") from e

    def find(pkg: str) -> str:
        return str(index.require(pkg))

    saved = sa._eval_find
    sa._eval_find = find
    cwd = os.getcwd()
    try:
        os.chdir(path.parent)  # relative includes
        doc = xacro.process_file(str(path), mappings={str(k): str(v) for k, v in (args or {}).items()})
    except Exception as e:  # xacro's own exceptions carry the file and macro; keep the message
        raise ValueError(f"xacro could not expand {path.name}: {e}") from e
    finally:
        sa._eval_find = saved
        os.chdir(cwd)
    return doc.toprettyxml(indent="  ")


def prepare(source: Path | str, args: dict | None = None, packages: list | None = None) -> Prepared:
    source = Path(source).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"robot model not found: {source}")
    index = PackageIndex(source, packages)
    xacro = is_xacro(source)
    text = expand_xacro(source, args, index) if xacro else source.read_text(errors="replace")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        raise ValueError(f"{source.name} is not valid XML: {e}") from e
    if root.tag != "robot":
        raise ValueError(f"{source.name}: the root element is <{root.tag}>, a URDF has <robot>")
    out = Prepared(source=source, urdf=source, xacro=xacro)
    if args and not xacro:
        out.warnings.append("xacro arguments given for a plain URDF: ignored")
    for el in root.iter():
        if el.tag not in FILE_TAGS or not el.get("filename"):
            continue
        uri = el.get("filename")
        try:
            path = index.resolve(uri, source.parent).resolve()
        except FileNotFoundError as e:
            out.missing.append((uri, str(e)))
            continue
        if not path.exists():
            out.missing.append((uri, f"no file at {path}"))
        el.set("filename", str(path))
    out.packages = dict(index.used)
    files = sorted({el.get("filename") for el in root.iter() if el.tag in FILE_TAGS and el.get("filename")})
    stats = [(f, *((Path(f).stat().st_size, Path(f).stat().st_mtime_ns) if Path(f).exists() else (0, 0))) for f in files]
    out.stamp = hashlib.sha1(json.dumps(stats).encode()).hexdigest()[:12]
    flat = ET.tostring(root, encoding="unicode")
    key = hashlib.sha1(json.dumps([str(source), flat, sorted((args or {}).items())], default=str).encode()).hexdigest()
    folder = CACHE / key[:16]
    folder.mkdir(parents=True, exist_ok=True)
    stem = source.name.split(".")[0]
    out.urdf = folder / f"{stem}.urdf"
    if not out.urdf.exists() or out.urdf.read_text() != flat:
        out.urdf.write_text('<?xml version="1.0"?>\n' + flat)
    (folder / "source.json").write_text(json.dumps({"source": str(source), "args": args or {},
                                                    "packages": {k: str(v) for k, v in out.packages.items()}}))
    return out
