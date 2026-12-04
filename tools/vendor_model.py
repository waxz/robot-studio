"""Copy a robot model (URDF or xacro, from a ROS package or a cloned repository) into a self-contained folder: the
expanded URDF with relative paths, only the mesh and texture files it uses, its license, where it came from, and a
robot.yaml, so the folder is an entry of a robot library (projects use it as `asset: lib://FOLDER`).

    ~/.venv-studio/bin/python tools/vendor_model.py ~/.cache/robot_studio/models/ur_description/urdf/ur.urdf.xacro \\
        examples/robots/ur5e --name ur5e --title "Universal Robots UR5e" --base fixed --arg ur_type:=ur5e --arg name:=ur

The result loads anywhere, without the original packages or xacro (studio.urdf.prepare does the expansion).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio.urdf.packages import package_name  # noqa: E402
from studio.urdf.prepare import FILE_TAGS, prepare  # noqa: E402


def _git(path: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _license(pkg: Path) -> tuple[str, Path | None]:
    """(license named in package.xml, a LICENSE file in the package or its repository)."""
    xml = pkg / "package.xml"
    name = ""
    if xml.exists():
        m = re.search(r"<license[^>]*>([^<]+)</license>", xml.read_text(errors="replace"))
        name = m.group(1).strip() if m else ""
    for folder in (pkg, *pkg.parents):
        for f in ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING"):
            if (folder / f).is_file():
                return name, folder / f
        if (folder / ".git").exists():
            break
    return name, None


def vendor(source: Path, dest: Path, name: str, args: dict | None = None, title: str | None = None,
           base: str | None = None, tip: str | None = None) -> Path:
    prep = prepare(source, args)
    if prep.missing:
        raise FileNotFoundError(f"missing files: {prep.missing}")
    root = ET.parse(prep.urdf).getroot()
    dest.mkdir(parents=True, exist_ok=True)
    owners = {str(p): n for n, p in prep.packages.items()}
    copied: dict[str, str] = {}
    for el in root.iter():
        if el.tag not in FILE_TAGS or not el.get("filename"):
            continue
        src = Path(el.get("filename"))
        if str(src) not in copied:
            pkg = next((Path(p) for p in owners if src.is_relative_to(p)), None)
            rel = Path("meshes") / (owners[str(pkg)] if pkg else "files") / (src.relative_to(pkg) if pkg else src.name)
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / rel)
            for extra in src.parent.glob(src.stem + ".mtl"):  # OBJ materials and their textures travel along
                shutil.copy2(extra, (dest / rel).parent / extra.name)
            copied[str(src)] = rel.as_posix()
        el.set("filename", copied[str(src)])
    urdf = dest / f"{name}.urdf"
    ET.indent(root)
    urdf.write_text('<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n")
    lines = [f"# {name}", "", f"Vendored by tools/vendor_model.py from `{source.name}`"
             + (f" with xacro arguments `{' '.join(f'{k}:={v}' for k, v in args.items())}`" if args else "") + ".", ""]
    for pname, ppath in sorted(prep.packages.items()):
        lic, lic_file = _license(ppath)
        repo = _git(ppath, "config", "--get", "remote.origin.url")
        commit = _git(ppath, "rev-parse", "--short", "HEAD")
        lines.append(f"- package `{pname}` ({package_name(ppath) or pname}): {repo or ppath}"
                     + (f" @ {commit}" if commit else "") + f"; license: {lic or 'see LICENSE'}")
        if lic_file is not None:
            shutil.copy2(lic_file, dest / f"LICENSE.{pname}")
    lines += ["", f"{len(copied)} mesh/texture files under meshes/. The URDF is the expanded model; edit the original "
              "package and vendor it again rather than editing this copy."]
    (dest / "SOURCE.md").write_text("\n".join(lines) + "\n")
    meta = dest / "robot.yaml"
    if not meta.exists():  # a library entry; kept when vendoring again (it may have been edited)
        import yaml

        first = sorted(prep.packages.items())
        repo = _git(first[0][1], "config", "--get", "remote.origin.url") if first else ""
        lic = _license(first[0][1])[0] if first else ""
        data = {"name": title or name, "file": urdf.name, **({"base": base} if base else {}), **({"tip": tip} if tip else {}),
                "description": "", "source": repo or str(source), "license": lic}
        meta.write_text(f"# Robot library entry: projects use it as  asset: lib://{dest.name}\n"
                        + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return urdf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source")
    ap.add_argument("dest")
    ap.add_argument("--name")
    ap.add_argument("--arg", action="append", default=[], metavar="NAME:=VALUE")
    ap.add_argument("--title", help="display name in the library")
    ap.add_argument("--base", choices=["fixed", "floating"], help="default base when added to a project")
    ap.add_argument("--tip", help="end-effector link (kinematics)")
    a = ap.parse_args()
    args = dict(item.split(":=", 1) for item in a.arg)
    src = Path(a.source).expanduser()
    urdf = vendor(src, Path(a.dest), a.name or src.name.split(".")[0], args or None, a.title, a.base, a.tip)
    print(urdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
