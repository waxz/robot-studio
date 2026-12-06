"""An I/O image's layout: what each byte of a raw binary buffer is, so a PLC reads a value at a fixed offset with no
parser (plc_simulator's io_layout.py, the same packing).

A channel's image is its devices one after another, each one a block:

    its BITs first, eight to a byte, bit 0 first (the last byte padded with unused bits),
    then its values in order, unaligned, in the channel's byte order ("LE" by default):
        BYTE 1, WORD 2, DWORD 4, LWORD 8 (unsigned), INT 2, DINT 4 (signed), REAL 4, LREAL 8 (IEEE 754)

so each device's block is the PLC STRUCT <Kind>_Feedback / <Kind>_Command with its BOOLs first. A field's path is
"device/field" ("eye_1/blocked", "ws/steer[2]"). The fingerprint is a CRC-32 of every field's offset, bit, type and
path: both ends compute it and compare it when they connect (studio/fieldbus/tcp.py: LAYOUT_CHECK).

    layout.pack({"belt_1": {"run": True, "speed": 0.5}, ...}) -> bytes        (missing values: 0)
    layout.unpack(buf) -> {"belt_1": {"run": True, "speed": 0.5}, ...}        (arrays as lists)
    layout.read(buf, "belt_1/speed")                                           (one value, struct.unpack_from)
    print(layout.table())                                                      (offset, type, path: for the PLC side)
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

# type -> (struct code, bytes, PLC type)
TYPES = {"BIT": ("", 0, "BOOL"), "BYTE": ("B", 1, "BYTE"), "WORD": ("H", 2, "WORD"), "DWORD": ("I", 4, "DWORD"),
         "LWORD": ("Q", 8, "LWORD"), "INT": ("h", 2, "INT"), "DINT": ("i", 4, "DINT"), "REAL": ("f", 4, "REAL"),
         "LREAL": ("d", 8, "LREAL")}
_INTS = {"BYTE", "WORD", "DWORD", "LWORD", "INT", "DINT"}


@dataclass(frozen=True)
class Spec:
    """A device kind's field: its type, name, and for an array its length (name[0] .. name[n-1], even n = 1)."""
    type: str
    name: str
    count: int | None = None


@dataclass(frozen=True)
class Field:
    device: str
    name: str            # "speed", or "steer[2]" in an array
    type: str
    byte: int            # offset in the image
    bit: int | None      # 0..7 for a BIT

    @property
    def path(self) -> str:
        return f"{self.device}/{self.name}"


def _clip(t: str, v) -> int:
    code = TYPES[t][0]
    lo, hi = {"B": (0, 255), "H": (0, 65535), "I": (0, 2**32 - 1), "Q": (0, 2**64 - 1), "h": (-2**15, 2**15 - 1),
              "i": (-2**31, 2**31 - 1)}[code]
    return min(hi, max(lo, int(round(v))))


class Layout:
    """A channel's image in one direction: devices [(id, kind, [Spec])], in order."""

    def __init__(self, devices: list[tuple[str, str, list[Spec]]], endian: str = "LE"):
        self.endian = "LE" if str(endian).upper() == "LE" else "BE"
        self.devices = [(d, k, list(specs)) for d, k, specs in devices]
        for _, _, specs in self.devices:
            for s in specs:
                if s.type not in TYPES:
                    raise ValueError(f"unknown type {s.type!r} ({', '.join(TYPES)})")
        fields: list[Field] = []
        fmt = ["<" if self.endian == "LE" else ">"]
        plan = []  # per device: (id, [(bit name, is array, index)] per bit byte, [(value name, type, is array, index)])
        off = 0
        for dev, _kind, specs in self.devices:
            bits = [(s.name, s.count is not None, i) for s in specs if s.type == "BIT" for i in range(s.count or 1)]
            vals = [(s.name, s.type, s.count is not None, i) for s in specs if s.type != "BIT" for i in range(s.count or 1)]
            for j, (n, arr, i) in enumerate(bits):
                fields.append(Field(dev, f"{n}[{i}]" if arr else n, "BIT", off + j // 8, j % 8))
            nbytes = (len(bits) + 7) // 8
            fmt.append("B" * nbytes)
            off += nbytes
            for n, t, arr, i in vals:
                fields.append(Field(dev, f"{n}[{i}]" if arr else n, t, off, None))
                fmt.append(TYPES[t][0])
                off += TYPES[t][1]
            plan.append((dev, bits, vals))
        self.fields = fields
        self.size = off
        self._struct = struct.Struct("".join(fmt))
        assert self._struct.size == self.size
        self._plan = plan
        self._by_path = {f.path: f for f in fields}
        self.fingerprint = zlib.crc32(";".join(f"{f.byte}.{-1 if f.bit is None else f.bit}:{f.type}:{f.path}"
                                               for f in fields).encode())

    # ---- the simulator's side and the PLC's: a whole image ----------------------------------------------------------
    def pack(self, values: dict[str, dict]) -> bytes:
        """{device: {field: value}} -> the image; arrays as lists; what is missing is 0 (False)."""
        args = []
        for dev, bits, vals in self._plan:
            d = values.get(dev) or {}
            acc = 0
            for j, (n, arr, i) in enumerate(bits):
                v = d.get(n)
                if arr:
                    v = v[i] if v is not None and i < len(v) else False
                if v:
                    acc |= 1 << (j % 8)
                if j % 8 == 7:
                    args.append(acc)
                    acc = 0
            if len(bits) % 8:
                args.append(acc)
            for n, t, arr, i in vals:
                v = d.get(n)
                if arr:
                    v = v[i] if v is not None and i < len(v) else 0
                v = 0 if v is None else v
                args.append(_clip(t, v) if t in _INTS else float(v))
        return self._struct.pack(*args)

    def unpack(self, buf) -> dict[str, dict]:
        """The image -> {device: {field: value}}; arrays as lists."""
        if len(buf) != self.size:
            raise ValueError(f"an image of {len(buf)} bytes, the layout has {self.size}")
        raw = self._struct.unpack(buf)
        out, k = {}, 0
        for dev, bits, vals in self._plan:
            d: dict = {}
            nb = (len(bits) + 7) // 8
            for j, (n, arr, i) in enumerate(bits):
                b = bool(raw[k + j // 8] >> (j % 8) & 1)
                if arr:
                    d.setdefault(n, []).append(b)
                else:
                    d[n] = b
            k += nb
            for n, _t, arr, i in vals:
                if arr:
                    d.setdefault(n, []).append(raw[k])
                else:
                    d[n] = raw[k]
                k += 1
            out[dev] = d
        return out

    # ---- one value, as a PLC reads it ---------------------------------------------------------------------------------
    def field(self, path: str) -> Field:
        return self._by_path[path]

    def read(self, buf, path: str):
        f = self._by_path[path]
        if f.bit is not None:
            return bool(buf[f.byte] >> f.bit & 1)
        return struct.unpack_from(self._struct.format[0] + TYPES[f.type][0], buf, f.byte)[0]

    # ---- for the other side ------------------------------------------------------------------------------------------
    def describe(self) -> dict:
        """The layout as data (JSON): what LAYOUT_JSON answers."""
        return {"endian": self.endian, "size": self.size, "fingerprint": self.fingerprint,
                "devices": [{"id": d, "kind": k, "fields": [[s.type, s.name, s.count] for s in specs]}
                            for d, k, specs in self.devices]}

    @classmethod
    def from_description(cls, doc: dict) -> "Layout":
        return cls([(d["id"], d["kind"], [Spec(*f) for f in d["fields"]]) for d in doc["devices"]], doc.get("endian", "LE"))

    def table(self, title: str = "") -> str:
        """Offset table: byte.bit, PLC type, path."""
        lines = [f"{title}{' ' if title else ''}{self.size} bytes, {self.endian}, layout {self.fingerprint:08X}",
                 f"{'offset':>8}  {'type':6}  path"]
        for f in self.fields:
            at = f"{f.byte}.{f.bit}" if f.bit is not None else f"{f.byte}"
            lines.append(f"{at:>8}  {TYPES[f.type][2]:6}  {f.path}")
        return "\n".join(lines)
