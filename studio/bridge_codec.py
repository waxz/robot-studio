"""The IO bridge's binary format: the inputs (simulator -> PLC) as a fixed binary frame per scan, described once by a
layout, instead of a JSON document per scan.

Two kinds of message on the inputs topic (studio/robot_link.py), told apart by their first bytes:

  layout  JSON, sent when the shape of the inputs changes (a note appears, a box leaves a pallet, a robot's status
          changes), when a PLC connects, and once a second; it carries everything that is not a number:
          {"format": "studio-bridge-layout", "version": 1, "id": n,
           "blocks": [{"path": ["units", "eye_lap"], "base": slot, "tree": the unit's state with each number (or array
                       of numbers) replaced by {"$": slot from base, "t": "f" | "i" | "b", "shape": [..] for an array}}],
           "conveyors": [conveyor ids, the order of parcels_on],
           "tags": {"units/eye_lap/edges": [slot, count, type], ...}}  (every number's address, for a PLC in C)
  frame   binary, little-endian, every scan:
          header (32 bytes): b"SBF1", u32 layout id, u32 number of values, u32 number of conveyors,
                             u32 number of parcel rows, u32 0, f64 t (simulated s)
          f64 values[number of values]    every unit's, pallet's and robot's numbers (bools 0/1), at their slots
          i32 counts[number of conveyors] (padded to 8 bytes) parcels on each conveyor, in the layout's order
          f64 rows[number of parcel rows][3]   their positions in each conveyor's frame (x along, y across, z up)

A Python PLC (studio/external_controller.py) reads it with Decoder: np.frombuffer, no parsing, and a unit's state is
put together only when the program asks for it. A PLC in C maps the tags once and reads values[slot] each scan.
The bridge sends JSON instead (a document per scan, as before) with its param json 1.
"""

from __future__ import annotations

import json
import struct
import zlib
from array import array

import numpy as np

MAGIC = b"SBF1"
HEADER = struct.Struct("<4sIIIIId")
LAYOUT = "studio-bridge-layout"
VERSION = 1


def _kind(a: np.ndarray) -> str | None:
    return {"b": "b", "i": "i", "u": "i", "f": "f"}.get(a.dtype.kind)


def flatten(x, vals: list):
    """x's numbers appended to vals; its tree returned: the same structure with each number, or array of numbers
    (nested lists, rectangular), replaced by {"$": its slot in vals, "t": type[, "shape"]}."""
    t = type(x)
    if t is bool or isinstance(x, np.bool_):
        vals.append(1.0 if x else 0.0)
        return {"$": len(vals) - 1, "t": "b"}
    if t is int or (isinstance(x, (int, np.integer)) and not isinstance(x, bool)):
        vals.append(float(x))
        return {"$": len(vals) - 1, "t": "i"}
    if t is float or isinstance(x, (float, np.floating)):
        vals.append(float(x))
        return {"$": len(vals) - 1, "t": "f"}
    if t is dict:
        return {k: flatten(v, vals) for k, v in x.items()}
    if t is list or t is tuple or isinstance(x, np.ndarray):
        try:
            a = np.asarray(x)
        except ValueError:  # ragged
            a = None
        k = _kind(a) if a is not None and a.dtype != object else None
        if k is not None or (a is not None and a.size == 0):
            start = len(vals)
            vals.extend(a.astype(np.float64).ravel().tolist())
            return {"$": start, "t": k or "f", "shape": list(a.shape)}
        return [flatten(v, vals) for v in x]
    return x  # str, None: a constant of the layout


def _tags(prefix: str, tree, base: int, out: dict) -> None:
    if type(tree) is dict:
        if "$" in tree and "t" in tree:
            n = int(np.prod(tree["shape"])) if "shape" in tree else 1
            out[prefix] = [base + tree["$"], n, tree["t"]]
            return
        for k, v in tree.items():
            _tags(f"{prefix}/{k}", v, base, out)
    elif type(tree) is list:
        for i, v in enumerate(tree):
            _tags(f"{prefix}/{i}", v, base, out)


class Encoder:
    """The simulator's side (the IO bridge): blocks (a unit's state, a pallet's boxes, a robot) flattened, each kept
    while its value is the same; a new layout only when a block's tree changed."""

    def __init__(self):
        self._cache: dict = {}  # path -> (value, tree as JSON, values, tree)
        self._sig: tuple | None = None
        self.layout: bytes = b""
        self.layout_id = 0

    def block(self, path: tuple, value, key=None) -> tuple[str, list]:
        """(tree as JSON, values) of one block; `key` (when given) stands for the value in the cache, and the value
        may then be a function that makes it. The value is kept to compare with the next: pass a fresh one, not one
        changed in place."""
        hit = self._cache.get(path)
        k = value if key is None else key
        if hit is not None and hit[0] == k:
            return hit[1], hit[2]
        if callable(value):  # made only when its key changed
            value = value()
        vals: list = []
        tree = flatten(value, vals)
        # new numbers, the same tree (the usual case: a speed, a count changed): its JSON as it was
        txt = hit[1] if hit is not None and hit[3] == tree else json.dumps(tree, separators=(",", ":"))
        self._cache[path] = (k, txt, vals, tree)
        return txt, vals

    def encode(self, t: float, blocks: list[tuple[tuple, str, list]], conveyors: list[str], counts: np.ndarray,
               rows: np.ndarray) -> tuple[bool, bytes]:
        """(the layout changed, the frame). blocks: (path, tree JSON, values)."""
        sig = (tuple(conveyors), tuple((p, tr, len(v)) for p, tr, v in blocks))
        changed = sig != self._sig
        if changed:
            self._sig = sig
            parts, base, tags = [], 0, {}
            for p, tr, v in blocks:
                parts.append('{"path":' + json.dumps(list(p)) + f',"base":{base},"tree":' + tr + "}")
                _tags("/".join(p), json.loads(tr), base, tags)
                base += len(v)
            body = ('"blocks":[' + ",".join(parts) + '],"conveyors":' + json.dumps(list(conveyors)) + ',"tags":'
                    + json.dumps(tags, separators=(",", ":")))
            self.layout_id = zlib.crc32(body.encode()) or 1
            self.layout = (f'{{"format":"{LAYOUT}","version":{VERSION},"id":{self.layout_id},' + body + "}").encode()
        vals = array("d")
        for _, _, v in blocks:
            vals.extend(v)
        counts = np.ascontiguousarray(counts, np.int32)
        rows = np.ascontiguousarray(rows, np.float64).reshape(-1, 3)
        pad = b"\0" * (-4 * len(counts) % 8)
        head = HEADER.pack(MAGIC, self.layout_id, len(vals), len(counts), len(rows), 0, float(t))
        return changed, b"".join((head, vals.tobytes(), counts.tobytes(), pad, rows.tobytes()))


# ---- the PLC's side ----------------------------------------------------------------------------------------------------
def _fill(tree, vals: list, base: int = 0):
    if type(tree) is dict:
        s = tree.get("$")
        if s is not None and "t" in tree:
            s += base
            ty, shape = tree["t"], tree.get("shape")
            if shape is None:
                v = vals[s]
                return v if ty == "f" else (v != 0.0 if ty == "b" else int(v))
            n = 1
            for d in shape:
                n *= d
            flat = vals[s:s + n]
            if ty != "f":
                flat = [x != 0.0 for x in flat] if ty == "b" else [int(x) for x in flat]
            for d in reversed(shape[1:]):
                flat = [flat[i:i + d] for i in range(0, len(flat), d)]
            return flat if shape else flat[0]
        return {k: _fill(v, vals, base) for k, v in tree.items()}
    if type(tree) is list:
        return [_fill(v, vals, base) for v in tree]
    return tree


class Layout:
    def __init__(self, doc: dict):
        self.id = int(doc["id"])
        self.conveyors: list[str] = list(doc.get("conveyors") or [])
        self.conveyor_index = {c: i for i, c in enumerate(self.conveyors)}
        self.tags: dict = doc.get("tags") or {}
        self.blocks: dict[str, dict[str, tuple[int, int, object]]] = {}  # section -> id -> (base, end, tree)
        bl = doc.get("blocks") or []
        ends = [int(b["base"]) for b in bl[1:]] + [None]
        for b, end in zip(bl, ends):
            sec, key = b["path"]
            self.blocks.setdefault(sec, {})[key] = (int(b["base"]), end, b["tree"])
        self.kinds = {k: tr.get("kind") for k, (_, _, tr) in self.blocks.get("units", {}).items() if type(tr) is dict}


class _Section(dict):
    """A section of a frame (units, pallets, robots) as a mapping: each entry put together when first read."""

    def __init__(self, frame: "Frame", sec: str):
        super().__init__()
        self._f, self._sec = frame, sec
        self._ids = frame.layout.blocks.get(sec, {})

    def __missing__(self, key):
        base, end, tree = self._ids[key]
        v = self[key] = _fill(tree, self._f.values[base:end].tolist())  # only this block's numbers
        return v

    def get(self, key, default=None):
        return self[key] if key in self._ids else default

    def __contains__(self, key):
        return key in self._ids

    def __iter__(self):
        return iter(self._ids)

    def __len__(self):
        return len(self._ids)

    def keys(self):
        return self._ids.keys()

    def items(self):
        return [(k, self[k]) for k in self._ids]

    def values(self):
        return [self[k] for k in self._ids]

    def __bool__(self):
        return bool(self._ids)


class Frame:
    """One scan's inputs: t, the values (np.ndarray, by the layout's tags), parcels_on(conveyor) as an array, and
    get("units" | "pallets" | "robots" | "parcels_on" | "t") as the JSON inputs had them."""

    def __init__(self, layout: Layout, raw: bytes):
        _, _, nv, nc, nr, _, self.t = HEADER.unpack_from(raw)
        o = HEADER.size
        self.layout = layout
        self.values = np.frombuffer(raw, np.float64, nv, o)
        o += 8 * nv
        self.counts = np.frombuffer(raw, np.int32, nc, o)
        o += 4 * nc + (-4 * nc % 8)
        self.rows = np.frombuffer(raw, np.float64, 3 * nr, o).reshape(nr, 3)
        self._starts: list | None = None
        self._secs: dict = {}

    def value(self, tag: str):
        """A number by its tag ("units/eye_lap/edges"), or an array of them."""
        slot, n, _ = self.layout.tags[tag]
        return self.values[slot] if n == 1 else self.values[slot:slot + n]

    def parcels_on(self, conveyor: str) -> np.ndarray:
        k = self.layout.conveyor_index.get(conveyor)
        if k is None:
            return np.zeros((0, 3))
        if self._starts is None:
            self._starts = [0, *np.cumsum(self.counts).tolist()]
        return self.rows[self._starts[k]:self._starts[k + 1]]

    def get(self, key: str, default=None):
        if key == "t":
            return self.t
        if key == "parcels_on":
            return {c: self.parcels_on(c).tolist() for c in self.layout.conveyors}
        if key not in ("units", "pallets", "robots"):
            return default
        s = self._secs.get(key)
        if s is None:
            s = self._secs[key] = _Section(self, key)
        return s

    def to_dict(self) -> dict:
        """The inputs as the JSON format has them (numbers not rounded)."""
        return {"t": self.t, **{k: dict(self.get(k).items()) for k in ("units", "pallets", "robots")},
                "parcels_on": self.get("parcels_on")}


class Decoder:
    """Reads the inputs topic's messages in order: layouts kept (the last few), frames returned with theirs; a JSON
    message that is not a layout (the bridge's format: json) is returned as a dict."""

    def __init__(self, keep: int = 8):
        self.layouts: dict[int, Layout] = {}
        self._keep = keep
        self.missing = 0  # frames whose layout had not come (the bridge sends it again within a second)

    def feed(self, raw: bytes):
        if raw[:4] == MAGIC:
            lid = struct.unpack_from("<I", raw, 4)[0]
            lay = self.layouts.get(lid)
            if lay is None:
                self.missing += 1
                return None
            return Frame(lay, raw)
        doc = json.loads(raw)
        if isinstance(doc, dict) and doc.get("format") == LAYOUT:
            lay = Layout(doc)
            self.layouts.pop(lay.id, None)
            self.layouts[lay.id] = lay
            while len(self.layouts) > self._keep:
                self.layouts.pop(next(iter(self.layouts)))
            return None
        return doc
