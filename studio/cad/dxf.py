"""2D CAD drawings (DXF; DWG through the ODA File Converter) as a layout on the floor: line segments in metres to place
robots and equipment by, the block references in it as placement points, and walls (boxes) for the layers given a
height. Read with ezdxf; 2D only: Z and 3D solids are ignored.

    read(path, units="auto", skip=DEFAULT_SKIP, origin="lower_left") -> Drawing        cached per file version
    walls(drawing, heights={"WALL": 3.0}, thickness=0.1, hidden=()) -> [(size, centre, quat)]

Units: "auto" takes $INSUNITS from the drawing header; a unitless drawing is taken as millimetres (the usual unit of
plant layouts) with a warning. Origin: "lower_left" puts the drawing's lower-left corner at the element's pose (plant
drawings often sit far from their own 0,0); "drawing" keeps the drawing's own 0,0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "inch": 0.0254, "ft": 0.3048}
DEFAULT_SKIP = ("DIMENSION", "HATCH", "LEADER", "MLEADER")  # annotation, not geometry
SKIP_ALWAYS = {"TEXT", "MTEXT", "ATTRIB", "ATTDEF", "POINT", "VIEWPORT", "IMAGE", "WIPEOUT", "OLE2FRAME"}
SOLIDS_3D = {"3DSOLID", "BODY", "REGION", "SURFACE", "MESH", "POLYFACE", "3DFACE"}
CHORD_M = 0.005  # curves are flattened to straight pieces this close to the true curve (5 mm)
MAX_WALLS = 3000


@dataclass
class Drawing:
    file: str
    segments: np.ndarray            # (N, 2, 2) metres, after the origin shift
    layer_of: np.ndarray            # (N,) index into layers
    layers: list[str]
    colors: dict[str, tuple]        # layer -> rgb 0..255 (the drawing's layer colour)
    scale: float                    # metres per drawing unit
    units: str                      # how the scale was found, e.g. "mm ($INSUNITS)"
    shift: tuple[float, float]      # metres subtracted from drawing coordinates (the origin)
    size: tuple[float, float]       # metres
    inserts: list[dict] = field(default_factory=list)  # {"block", "layer", "pos": [x, y] m, "rot_deg"}
    counts: dict[str, int] = field(default_factory=dict)  # entity types read, after the blocks are expanded
    warnings: list[str] = field(default_factory=list)

    def layer_counts(self) -> dict[str, int]:
        n = np.bincount(self.layer_of, minlength=len(self.layers)) if len(self.layer_of) else np.zeros(len(self.layers), int)
        return {name: int(c) for name, c in zip(self.layers, n)}

    def visible(self, hidden=()) -> tuple[np.ndarray, np.ndarray]:
        """Segments and their layer indices without the hidden layers."""
        hide = [k for k, name in enumerate(self.layers) if name in set(hidden)]
        keep = ~np.isin(self.layer_of, hide) if hide else np.ones(len(self.layer_of), bool)
        return self.segments[keep], self.layer_of[keep]


_CACHE: dict[tuple, Drawing] = {}


def _open(path: Path):
    import ezdxf

    if path.suffix.lower() == ".dwg":
        from ezdxf.addons import odafc

        if not odafc.is_installed():
            raise ValueError(f"{path.name}: DWG needs the ODA File Converter (free, from opendesign.com), which is not "
                             f"installed; or save the drawing as DXF in the CAD program")
        return odafc.readfile(str(path))
    try:
        return ezdxf.readfile(str(path))
    except ezdxf.DXFStructureError:  # a damaged file: ezdxf's recover module reads what it can
        from ezdxf import recover

        doc, auditor = recover.readfile(str(path))
        return doc


def _scale(doc, units: str, warnings: list[str]) -> tuple[float, str]:
    if units != "auto":
        return UNITS[units], f"{units} (set in the project)"
    from ezdxf import units as u

    code = int(doc.header.get("$INSUNITS", 0) or 0)
    if code == 0:
        warnings.append("the drawing has no unit ($INSUNITS = 0): taken as millimetres; set the units if it is not")
        return 0.001, "mm (assumed: no unit in the drawing)"
    try:
        return float(u.conversion_factor(code, u.M)), f"{u.unit_name(code)} ($INSUNITS)"
    except (KeyError, ValueError, ZeroDivisionError):
        warnings.append(f"unknown $INSUNITS {code}: taken as millimetres")
        return 0.001, "mm (assumed)"


def _aci_rgb(aci: int) -> tuple:
    from ezdxf import colors

    if aci in (7, 255, 0, 256) or aci < 0:  # white/black follows the background: dark on the light floor
        return (60, 64, 72)
    r, g, b = colors.aci2rgb(aci)
    if 0.299 * r + 0.587 * g + 0.114 * b > 200:  # too pale for the floor
        r, g, b = int(r * 0.6), int(g * 0.6), int(b * 0.6)
    return (int(r), int(g), int(b))


def read(path: Path | str, units: str = "auto", skip=DEFAULT_SKIP, origin: str = "lower_left") -> Drawing:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"no drawing {path}")
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size, units, tuple(sorted(skip)), origin)
    if key in _CACHE:
        return _CACHE[key]
    from ezdxf import path as ezpath

    doc = _open(path)
    warnings: list[str] = []
    scale, units_name = _scale(doc, units, warnings)
    tol = CHORD_M / scale  # drawing units
    skip = {s.upper() for s in skip} | SKIP_ALWAYS
    layer_ids: dict[str, int] = {}
    segs: list[np.ndarray] = []
    seg_layer: list[np.ndarray] = []
    inserts: list[dict] = []
    counts: dict[str, int] = {}

    def add(entity, layer: str) -> None:
        t = entity.dxftype()
        if t in skip:
            return
        if t in SOLIDS_3D:
            counts[t] = counts.get(t, 0) + 1
            return
        try:
            p = ezpath.make_path(entity)
        except (TypeError, ValueError):
            return
        counts[t] = counts.get(t, 0) + 1
        k = layer_ids.setdefault(layer, len(layer_ids))
        for sub in p.sub_paths():
            pts = np.array([(v.x, v.y) for v in sub.flattening(tol)], float)
            if len(pts) >= 2:
                segs.append(np.stack([pts[:-1], pts[1:]], axis=1))
                seg_layer.append(np.full(len(pts) - 1, k))

    def walk(entities, parent_layer: str | None, depth: int) -> None:
        for e in entities:
            layer = e.dxf.get("layer", "0")
            if parent_layer is not None and layer == "0":
                layer = parent_layer  # as in AutoCAD: a block's layer-0 entities take the reference's layer
            t = e.dxftype()
            if t == "INSERT":
                if depth == 0:
                    ins = e.dxf.insert
                    inserts.append({"block": e.dxf.name, "layer": layer, "pos": [ins.x, ins.y],
                                    "rot_deg": float(e.dxf.get("rotation", 0.0))})
                if depth < 8:
                    try:
                        walk(e.virtual_entities(), layer, depth + 1)
                    except Exception as ex:  # a broken block definition: skip it, say so
                        warnings.append(f"block {e.dxf.name}: {ex}")
                continue
            if t == "DIMENSION" and "DIMENSION" not in skip:
                walk(e.virtual_entities(), layer, depth + 1)  # the dimension's own block: lines, arrows
                continue
            add(e, layer)

    walk(doc.modelspace(), None, 0)
    segments = np.concatenate(segs) * scale if segs else np.zeros((0, 2, 2))
    layer_of = np.concatenate(seg_layer) if seg_layer else np.zeros(0, int)
    if len(segments):
        lo, hi = segments.reshape(-1, 2).min(0), segments.reshape(-1, 2).max(0)
    else:
        lo = hi = np.zeros(2)
        warnings.append("nothing to draw: no lines, arcs, circles or polylines in modelspace")
    shift = lo if origin == "lower_left" else np.zeros(2)
    segments = segments - shift
    for ins in inserts:
        ins["pos"] = [float(ins["pos"][0] * scale - shift[0]), float(ins["pos"][1] * scale - shift[1])]
    size = (float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    if max(size) > 3000:
        warnings.append(f"the drawing is {max(size) / 1000:.1f} km across: check its units")
    elif len(segments) and max(size) < 0.5:
        warnings.append(f"the drawing is only {max(size) * 100:.0f} cm across: check its units")
    solids = {t: n for t, n in counts.items() if t in SOLIDS_3D}
    if solids:
        warnings.append("3D entities left out (2D layout only): " + ", ".join(f"{n} {t}" for t, n in solids.items()))
    layers = list(layer_ids)
    colors = {}
    for name in layers:
        lay = doc.layers.get(name) if doc.layers.has_entry(name) else None
        colors[name] = _aci_rgb(abs(lay.color) if lay is not None else 7)
    d = Drawing(str(path), segments.astype(np.float32), layer_of.astype(np.int32), layers, colors, scale, units_name,
                (float(shift[0]), float(shift[1])), size, inserts, counts, warnings)
    if len(_CACHE) > 8:
        _CACHE.clear()
    _CACHE[key] = d
    return d


def crop(d: Drawing, box, rebase: bool = True) -> Drawing:
    """The drawing cut to a rectangle [x0, y0, x1, y1] (metres, in the drawing as read): line pieces clipped to it
    (Liang-Barsky), block references outside it left out. `rebase`: the rectangle's lower-left corner becomes 0,0 (the
    layout's "lower_left" origin then puts the crop's corner at the pose)."""
    from dataclasses import replace

    x0, x1 = sorted((float(box[0]), float(box[2])))
    y0, y1 = sorted((float(box[1]), float(box[3])))
    if x1 - x0 < 1e-6 or y1 - y0 < 1e-6:
        raise ValueError("the crop rectangle has no area")
    seg = d.segments.astype(float).reshape(-1, 2, 2)
    p, dvec = seg[:, 0], seg[:, 1] - seg[:, 0]
    t0, t1 = np.zeros(len(seg)), np.ones(len(seg))
    ok = np.ones(len(seg), bool)
    for pk, qk in ((-dvec[:, 0], p[:, 0] - x0), (dvec[:, 0], x1 - p[:, 0]), (-dvec[:, 1], p[:, 1] - y0), (dvec[:, 1], y1 - p[:, 1])):
        par = np.abs(pk) < 1e-12
        ok &= ~(par & (qk < 0))  # parallel to this edge and outside it
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(par, 0.0, qk / np.where(par, 1.0, pk))
        t0 = np.where(~par & (pk < 0), np.maximum(t0, r), t0)
        t1 = np.where(~par & (pk > 0), np.minimum(t1, r), t1)
    ok &= t0 <= t1
    out = np.stack([p + t0[:, None] * dvec, p + t1[:, None] * dvec], axis=1)[ok]
    keep_len = np.linalg.norm(out[:, 1] - out[:, 0], axis=1) > 1e-9
    out, layer_of = out[keep_len], d.layer_of[ok][keep_len]
    inserts = [i for i in d.inserts if x0 <= i["pos"][0] <= x1 and y0 <= i["pos"][1] <= y1]
    shift = d.shift
    if rebase:
        out = out - [x0, y0]
        inserts = [{**i, "pos": [i["pos"][0] - x0, i["pos"][1] - y0]} for i in inserts]
        shift = (d.shift[0] + x0, d.shift[1] + y0)
    return replace(d, segments=out.astype(np.float32), layer_of=layer_of.astype(np.int32), inserts=inserts,
                   size=(x1 - x0, y1 - y0), shift=shift)


def from_lines(lines, arcs=(), layer: str = "SKETCH") -> Drawing:
    """A drawing made in the studio (a sketch): line pieces [x0, y0, x1, y1] and arcs [cx, cy, r, a0, a1] in metres,
    the layout's own frame (arcs drawn as short pieces)."""
    from studio.cad.sketch import flatten

    lines = [*lines, *flatten(arcs)]
    segs = np.asarray(lines, np.float32).reshape(-1, 2, 2) if len(lines) else np.zeros((0, 2, 2), np.float32)
    lo = segs.reshape(-1, 2).min(0) if len(segs) else np.zeros(2)
    hi = segs.reshape(-1, 2).max(0) if len(segs) else np.zeros(2)
    return Drawing("", segs, np.zeros(len(segs), np.int32), [layer], {layer: (37, 99, 235)}, 1.0, "m (sketch)",
                   (0.0, 0.0), (float(hi[0] - lo[0]), float(hi[1] - lo[1])))


def walls(d: Drawing, heights: dict[str, float], thickness: float = 0.1, hidden=()) -> tuple[list, list[str]]:
    """A box per segment on the layers with a height: [(full extents, centre, quat w-x-y-z)] in the layout's frame,
    standing on z = 0, and warnings."""
    out, warnings = [], []
    hidden = set(hidden)
    for name, h in heights.items():
        if h <= 0 or name in hidden or name not in d.layers:
            if name not in d.layers:
                warnings.append(f"walls: no layer '{name}' in the drawing")
            continue
        k = d.layers.index(name)
        for (a, b) in d.segments[d.layer_of == k]:
            v = b - a
            length = float(math.hypot(*v))
            if length < 1e-3:
                continue
            yaw = math.atan2(v[1], v[0])
            mid = (a + b) / 2
            out.append(([length, thickness, float(h)], [float(mid[0]), float(mid[1]), float(h) / 2],
                        [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]))
    if len(out) > MAX_WALLS:
        warnings.append(f"walls: {len(out)} segments, only the first {MAX_WALLS} made into walls (pick fewer layers)")
        out = out[:MAX_WALLS]
    return out, warnings


def summary(d: Drawing, hidden=(), heights: dict[str, float] | None = None) -> dict:
    """What the panel shows: units, size, layers (count, colour, hidden, wall height), blocks and their inserts."""
    counts = d.layer_counts()
    blocks: dict[str, list] = {}
    for i, ins in enumerate(d.inserts):
        blocks.setdefault(ins["block"], []).append({"index": i, **ins})
    return {"file": d.file, "units": d.units, "scale": d.scale, "size": list(d.size), "segments": int(len(d.segments)),
            "shift": list(d.shift),
            "layers": [{"name": n, "count": counts[n], "color": list(d.colors[n]), "hidden": n in set(hidden),
                        "wall": (heights or {}).get(n)} for n in d.layers],
            "blocks": [{"name": k, "inserts": v[:200], "count": len(v)} for k, v in sorted(blocks.items())],
            "entities": d.counts, "warnings": d.warnings}
