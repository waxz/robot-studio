"""Project edits as pure functions: each takes a Project and returns a new, validated one (the old one is untouched, so
undo is a stack of Projects). The studio rebuilds the scene from the result (design D7: the project is the truth).

    apply_edit(project, {"action": "add", "kind": "box"|"sphere"|"cylinder"|"capsule"|"stairs"|"ramp"|"wall"|"belt"|"roller"|"diverter"|"wheel_sorter"|"elevator"|"robot"
                         |"ground"|"layout", "asset"?: path (robot; layout: the drawing file), "pos"?: [x, y, z]})
    apply_edit(project, {"action": "update", "id": ..., "changes": {...}})   deep merge into the element; "id" renames
    apply_edit(project, {"action": "remove", "id": ...})
    apply_edit(project, {"action": "duplicate", "id": ...})
    apply_edit(project, {"action": "physics", "simulator": "mujoco"|"isaac", "changes": {...}})
    apply_edit(project, {"action": "project", "changes": {"name"?, "simulator"?}})
"""

from __future__ import annotations

import copy
import re

import numpy as np

from studio.project import Project

SHAPES = ("box", "sphere", "cylinder", "capsule")
GENERATORS = ("stairs", "ramp", "wall", "curved_wall", "belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter",
              "elevator", "source", "pallet", "chute", "ir_sensor", "laser_banner", "control_panel")
KINDS = (*SHAPES, *GENERATORS, "robot", "ground", "layout")

_SIZES = {"box": [0.3, 0.3, 0.3], "sphere": [0.15, 0.0, 0.0], "cylinder": [0.1, 0.4, 0.0], "capsule": [0.08, 0.3, 0.0]}


def unique_id(base: str, taken) -> str:
    taken = set(taken)
    if base not in taken:
        return base
    stem = re.sub(r"\d+$", "", base) or "element"
    k = 1
    while f"{stem}{k}" in taken:
        k += 1
    return f"{stem}{k}"


def _half_height(kind: str, size: list[float]) -> float:
    if kind == "box":
        return size[2] / 2
    if kind == "sphere":
        return size[0]
    if kind == "cylinder":
        return size[1] / 2
    return size[1] / 2 + size[0]  # capsule


def new_element(kind: str, taken, asset: str | None = None, pos=None, base: str | None = None,
                name: str | None = None) -> dict:
    """A new element of this kind with sensible defaults, placed where it does not start inside the ground."""
    if kind not in KINDS:
        raise ValueError(f"unknown element kind '{kind}' (one of {', '.join(KINDS)})")
    if kind == "ground":
        return {"id": unique_id("ground", taken), "type": "ground"}
    if kind == "layout":
        if not asset:
            raise ValueError("a layout needs a drawing: a DXF (or DWG) path relative to the project")
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", re.sub(r"\.(dxf|dwg)$", "", asset.split("/")[-1], flags=re.I)) or "layout"
        return {"id": unique_id(name or stem, taken), "type": "layout", "file": asset,
                "pose": {"pos": list(pos or [0.0, 0.0, 0.0]), "rpy_deg": [0.0, 0.0, 0.0]}}
    if kind == "robot":
        if not asset:
            raise ValueError("a robot needs an asset: a URDF, MJCF or USD path")
        fixed = base == "fixed"
        out = {"id": unique_id(re.sub(r"[^A-Za-z0-9_-]+", "_", name or "robot") or "robot", taken), "type": "robot",
               "asset": asset, "pose": {"pos": list(pos or [0.0, 0.0, 0.0 if fixed else 0.7]), "rpy_deg": [0.0, 0.0, 0.0]}}
        if base in ("fixed", "floating"):
            out["base"] = base
        return out
    if kind in SHAPES:
        size = _SIZES[kind]
        p = list(pos) if pos is not None else [1.0, 0.0, _half_height(kind, size)]
        return {"id": unique_id(kind, taken), "type": "prop", "shape": kind, "size": size,
                "pose": {"pos": p, "rpy_deg": [0.0, 0.0, 0.0]}, "dynamic": False}
    return {"id": unique_id(kind, taken), "type": "generator", "kind": kind, "params": {},
            "pose": {"pos": list(pos) if pos is not None else [1.5, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 0.0]}}


def _merge(base: dict, changes: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in changes.items():
        # name -> value maps are replaced whole (a key left out is gone): a generator's params, a layout's walls
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("params", "walls"):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_edit(project: Project, edit: dict) -> Project:
    """The project after one edit; raises ValueError (pydantic's included) if the result is not a valid project."""
    data = project.model_dump(mode="json")
    els = data["elements"]
    ids = [e["id"] for e in els]
    action = edit.get("action")

    def find(eid: str) -> int:
        if eid not in ids:
            raise ValueError(f"no element '{eid}'")
        return ids.index(eid)

    if action == "add":
        if edit.get("kind") == "sketch":  # a drawing made in the studio: a layout with lines and no file
            els.append({"id": unique_id("sketch", ids), "type": "layout", "lines": edit.get("lines") or [],
                        "arcs": edit.get("arcs") or [], "origin": "drawing"})
        else:
            el = new_element(edit.get("kind", "box"), ids, edit.get("asset"), edit.get("pos"), edit.get("base"),
                             edit.get("name"))
            if edit.get("rpy_deg") is not None and "pose" in el:
                el["pose"]["rpy_deg"] = list(edit["rpy_deg"])
            if edit.get("params") and el.get("type") == "generator":
                el["params"] = dict(edit["params"])
            els.append(el)
    elif action == "update":
        k = find(edit["id"])
        changes = dict(edit.get("changes") or {})
        if "type" in changes and changes["type"] != els[k]["type"]:
            raise ValueError("an element's type cannot change: add a new element instead")
        if els[k]["type"] == "generator" and "kind" in changes and changes["kind"] != els[k].get("kind"):
            els[k]["params"] = {}  # another generator's numbers mean nothing here
        els[k] = _merge(els[k], changes)
    elif action == "remove":
        els.pop(find(edit["id"]))
    elif action == "duplicate":
        e = copy.deepcopy(els[find(edit["id"])])
        e["id"] = unique_id(e["id"], ids)
        if "pose" in e:
            e["pose"]["pos"][1] = float(e["pose"]["pos"][1]) + 0.5  # beside the original
        els.insert(find(edit["id"]) + 1, e)
    elif action == "physics":
        sim = edit.get("simulator", data["simulator"])
        if sim not in data["physics"]:
            raise ValueError(f"no physics settings for '{sim}'")
        data["physics"][sim] = _merge(data["physics"][sim], edit.get("changes") or {})
    elif action == "project":
        changes = {k: v for k, v in (edit.get("changes") or {}).items() if k in ("name", "description", "simulator", "controllers")}
        data.update(changes)
    else:
        raise ValueError(f"unknown edit action '{action}'")
    return Project.model_validate(data)


def quat_to_rpy_deg(wxyz) -> list[float]:
    """(w, x, y, z) -> roll, pitch, yaw in degrees, fixed X then Y then Z (as Pose.rpy_deg)."""
    w, x, y, z = (float(v) for v in wxyz)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return [round(float(np.degrees(a)), 4) for a in (roll, pitch, yaw)]
