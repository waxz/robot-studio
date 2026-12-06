"""The fieldbus channels as SIMATIC AX structured text (IEC 61131-3 ST), after plc_simulator's ax_export.py: what a PLC
project needs to exchange images with the gateway, generated from the same config (studio/fieldbus/tcp.py), so the
two can not drift apart.

    ~/.venv-studio/bin/python -m studio.fieldbus.st_export examples/fieldbus_line/fieldbus.yaml -o fieldbus.st
    ~/.venv-studio/bin/python -m studio.fieldbus.st_export fieldbus.yaml --channel plc --namespace Line.Io \\
        -o src/io/plc_io.st --vectors test/plc_io_test.st               (and AxUnit golden vectors)
    ~/.venv-studio/bin/python -m studio.fieldbus.st_export fieldbus.yaml -o fieldbus.st --check   (CI: 1 if stale)

Per channel and direction (inputs: simulation -> PLC, outputs: PLC -> simulation):
  a STRUCT per device (<Channel>_<Device>_In / _Out: its fields, arrays as ARRAY[0..n-1] OF ...), and the image's
  STRUCT (<Channel>_Inputs / <Channel>_Outputs: one member per device);
  DeserializeFromBytes / SerializeToBytes for the image STRUCT, at the layout's byte and bit offsets from startOffset
  (System.BitAccess GetBit / SetBit for a BOOL, System.Serialization for a value, in the channel's byte order); each
  first checks the buffer is long enough (too short: nothing done, it returns startOffset), else returns the offset
  after the image;
and CLASS FieldbusContract: the frame types, each channel's port, node, image sizes and layout fingerprints (what
LAYOUT_CHECK compares). Types as AX serializes them: BIT BOOL, BYTE BYTE, WORD UINT, INT INT, DWORD UDINT, DINT DINT,
REAL REAL, LWORD ULINT, LREAL LREAL. An image larger than the AX TcpClient's payload (4096 bytes) is refused.
--vectors writes AxUnit tests: sample values serialize to exactly the bytes the gateway's packer makes, and back.

This file needs only tcp.py: a PLC project can carry both.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a file beside tcp.py
    import tcp  # type: ignore
else:
    from studio.fieldbus import tcp

ST_TYPES = {"BIT": "BOOL", "BYTE": "BYTE", "WORD": "UINT", "INT": "INT", "DWORD": "UDINT", "DINT": "DINT",
            "REAL": "REAL", "LWORD": "ULINT", "LREAL": "LREAL"}
SIZES = {t: s for t, (_c, s, _p) in tcp.TYPES.items()}
PLC_MAX_PAYLOAD = 4096  # the SIMATIC AX TcpClient's payload (plc_simulator: ax_export.PLC_MAX_PAYLOAD)
_RESERVED = {"AND", "ANY", "ARRAY", "AT", "BY", "CASE", "CLASS", "CONSTANT", "DO", "ELSE", "ELSIF", "END_CASE",
             "END_FOR", "END_IF", "END_REPEAT", "END_STRUCT", "END_TYPE", "END_VAR", "END_WHILE", "EXIT", "FALSE",
             "FOR", "FUNCTION", "IF", "METHOD", "MOD", "NOT", "OF", "OR", "REPEAT", "RETURN", "STRUCT", "THEN", "TO",
             "TRUE", "TYPE", "UNTIL", "VAR", "WHILE", "XOR", "VALUE", "OFFSET", "TIME", "DATE", "STRING", "REF",
             *ST_TYPES.values(), "WORD", "DWORD", "LWORD", "SINT", "USINT", "LINT"}


class ExportError(ValueError):
    """The channels can not be exported as asked (the message says why)."""


def st_name(text: str) -> str:
    """An ST identifier: letters, digits and single underscores, not starting with a digit, not a keyword."""
    s = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_]", "_", str(text))).strip("_") or "x"
    if s[0].isdigit() or s.upper() in _RESERVED:
        s = "x" + s if s[0].isdigit() else s + "x"
    return s


class _Image:
    """One direction of a channel as ST: its device STRUCTs, the image STRUCT, and each field's member expression."""

    def __init__(self, chan: tcp.ChannelSpec, direction: str):
        self.chan, self.direction = chan, direction
        self.layout: tcp.Layout = chan.inputs if direction == "inputs" else chan.outputs
        cn = st_name(chan.name)
        self.name = f"{cn}_{'Inputs' if direction == 'inputs' else 'Outputs'}"
        suffix = "In" if direction == "inputs" else "Out"
        self.devices = []  # (member, struct type, [(member, st type, count)])
        member_of = {}
        for dev, _kind, specs in self.layout.devices:
            m = st_name(dev)
            members = []
            for s in specs:
                members.append((st_name(s.name), ST_TYPES[s.type], s.count))
                member_of[(dev, s.name)] = (m, st_name(s.name))
            if specs:
                self.devices.append((m, f"{cn}_{m}_{suffix}", members))
        self.fields = []  # (Field, member expression, st type)
        for f in self.layout.fields:
            base, _, idx = f.name.partition("[")
            m, fm = member_of[(f.device, base)]
            self.fields.append((f, f"{m}.{fm}" + (f"[{idx}" if idx else ""), ST_TYPES[f.type]))

    def check(self) -> None:
        seen: dict[str, str] = {}
        for _f, expr, _t in self.fields:
            if expr in seen:
                raise ExportError(f"{self.name}: two fields are the ST member {expr}")
            seen[expr] = expr
        devs = [m for m, _s, _f in self.devices]
        if len(set(devs)) != len(devs):
            raise ExportError(f"{self.name}: two devices have the same ST name")

    def types(self) -> list[str]:
        out = []
        for _m, sname, members in self.devices:
            out.append(f"    {sname} : STRUCT")
            for name, t, count in members:
                out.append(f"        {name} : {t if count is None else f'ARRAY[0..{count - 1}] OF {t}'};")
            out.append("    END_STRUCT;")
        lay = self.layout
        out.append(f"    // channel {self.chan.name} {self.direction} ({'simulation -> PLC' if self.direction == 'inputs' else 'PLC -> simulation'}):"
                   f" {lay.size} bytes, {lay.endian}, layout fingerprint {lay.fingerprint:08X}")
        out.append(f"    {self.name} : STRUCT")
        out += [f"        {m} : {sname};" for m, sname, _ in self.devices]
        out.append("    END_STRUCT;")
        return out

    def serde(self) -> list[str]:
        lay = self.layout
        endian = "Endianness#Little" if lay.endian == "LE" else "Endianness#Big"
        doc = ["// Byte mapping, relative to startOffset:"]
        for f, expr, _t in self.fields:
            if f.bit is not None:
                doc.append(f"//   {expr} -> byte {f.byte}, bit {f.bit}")
            else:
                last = f.byte + SIZES[f.type] - 1
                doc.append(f"//   {expr} -> {'byte ' + str(f.byte) if last == f.byte else f'bytes {f.byte}..{last}'}")
        doc.append(f"// Total serialized size: {lay.size} byte(s)")
        bit_bytes = sorted({f.byte for f, _e, _t in self.fields if f.bit is not None})
        out: list[str] = []
        for what in ("Deserialize", "Serialize"):
            fn = "DeserializeFromBytes" if what == "Deserialize" else "SerializeToBytes"
            buf = "source" if what == "Deserialize" else "dest"
            out += [f"// {self.name}: {what.lower()}", *doc, f"FUNCTION {fn} : UDINT",
                    "    VAR_INPUT", "        startOffset : UDINT := UDINT#0;", "    END_VAR", "    VAR_IN_OUT"]
            out += (["        source : ARRAY[*] OF BYTE;", f"        value : {self.name};"] if what == "Deserialize"
                    else [f"        value : {self.name};", "        dest : ARRAY[*] OF BYTE;"])
            out += ["    END_VAR", "    VAR_TEMP", "        offset : UDINT;", "        byteIdx : DINT;", "    END_VAR", "",
                    f"    IF UPPER_BOUND({buf}, 1) - LOWER_BOUND({buf}, 1) + DINT#1 < TO_DINT(startOffset) + DINT#{lay.size} THEN",
                    f"        {fn} := startOffset;          // too short: nothing done",
                    "        RETURN;", "    END_IF;",
                    f"    byteIdx := LOWER_BOUND({buf}, 1) + TO_DINT(startOffset);"]
            if what == "Serialize":
                out += [f"    dest[byteIdx + DINT#{b}] := BYTE#16#00;" for b in bit_bytes]  # padding bits: 0
            for f, expr, _t in self.fields:
                at = f"byteIdx + DINT#{f.byte}"
                if f.bit is not None:
                    out.append(f"    value.{expr} := GetBit(source[{at}], USINT#{f.bit});" if what == "Deserialize" else
                               f"    dest[{at}] := SetBit(value := dest[{at}], index := USINT#{f.bit}, bitValue := value.{expr});")
                elif what == "Deserialize":
                    out.append(f"    offset := Deserialize(startOffset + UDINT#{f.byte}, source, value.{expr}, {endian});")
                else:
                    out.append(f"    offset := Serialize(startOffset + UDINT#{f.byte}, value.{expr}, dest, {endian});")
            out += [f"    {fn} := startOffset + UDINT#{lay.size};", "END_FUNCTION", ""]
        return out


def _header(source: str) -> list[str]:
    return ["// -----------------------------------------------------------------------------",
            "// <auto-generated>",
            f"// Generated by robot_studio (studio/fieldbus/st_export.py) from {source}.",
            "// Do not edit by hand: regenerate.",
            "// -----------------------------------------------------------------------------"]


def images(chans: list[tcp.ChannelSpec], max_payload: int = PLC_MAX_PAYLOAD) -> list[_Image]:
    out = [_Image(c, d) for c in chans for d in ("inputs", "outputs")]
    out = [im for im in out if im.layout.fields]  # a direction with no fields: no STRUCT (an empty one is not ST)
    for im in out:
        im.check()
        if max_payload and im.layout.size > max_payload:
            raise ExportError(f"{im.name} is {im.layout.size} bytes, more than the PLC's {max_payload}-byte payload: "
                              "split the channel, or raise --max-payload if the PLC's buffers are bigger")
    names = [im.name for im in out]
    if len(set(names)) != len(names):
        raise ExportError("two channels have the same ST name")
    return out


def generate(chans: list[tcp.ChannelSpec], source: str = "a fieldbus config", namespace: str | None = None,
             max_payload: int = PLC_MAX_PAYLOAD) -> str:
    """The .st file: TYPEs, the serializers, the contract's constants."""
    ims = images(chans, max_payload)
    body = ["TYPE"]
    for im in ims:
        body += im.types()
    body += ["END_TYPE", ""]
    for im in ims:
        body += im.serde()
    body += ["CLASS PUBLIC FieldbusContract", "    VAR CONSTANT PUBLIC"]
    for name, v in (("IO", tcp.IO), ("LAYOUT_CHECK", tcp.LAYOUT_CHECK), ("TEXT", tcp.TEXT),
                    ("LAYOUT_JSON", tcp.LAYOUT_JSON), ("HOLD", tcp.HOLD)):
        body.append(f"        FRAME_TYPE_{name} : BYTE := BYTE#{v};")
    for c in chans:
        cn = st_name(c.name).upper()
        body += [f"        {cn}_PORT : UINT := UINT#{c.port};", f"        {cn}_NODE : BYTE := BYTE#{c.node};"]
        for d, lay in (("INPUTS", c.inputs), ("OUTPUTS", c.outputs)):
            body += [f"        {cn}_{d}_SIZE : UDINT := UDINT#{lay.size};",
                     f"        {cn}_{d}_FINGERPRINT : DWORD := DWORD#16#{lay.fingerprint:08X};"]
    body += ["    END_VAR", "END_CLASS"]
    if namespace:
        body = [f"NAMESPACE {namespace}", "", *body, "", "END_NAMESPACE"]
    return "\n".join([*_header(source), "USING System.Serialization;", "USING System.BitAccess;", "", *body, ""])


def sample_values(layout: tcp.Layout) -> list:
    """Deterministic values, exact in their types, one per field (layout.fields' order)."""
    out = []
    for i, f in enumerate(layout.fields):
        if f.type == "BIT":
            out.append((i * 7 + 3) % 3 != 0)
        elif f.type in ("REAL", "LREAL"):
            out.append((i % 17) * 1.25 - 4.5)
        elif f.type in ("INT", "DINT"):
            out.append(((i * 2654435761 + 97) % 20000) - 10000)
        else:
            out.append((i * 2654435761 + 97) % (1 << min(SIZES[f.type] * 8, 31)))
    return out


def _literal(v, t: str) -> str:
    if t == "BOOL":
        return "TRUE" if v else "FALSE"
    return f"{t}#{v!r}" if t in ("REAL", "LREAL") else f"{t}#{v}"


def generate_vectors(chans: list[tcp.ChannelSpec], source: str = "a fieldbus config",
                     namespace: str | None = None) -> str:
    """AxUnit tests: per image, sample values serialize to exactly the gateway packer's bytes, and back."""
    ims = images(chans, 0)
    space = namespace or "FieldbusIo"
    lines = [*_header(source), "USING AxUnit.Assert;", *([f"USING {namespace};"] if namespace else []), "",
             f"NAMESPACE {space}.Tests", "    {TestFixture}", "    CLASS FieldbusVectorsTest"]
    for im in ims:
        lay = im.layout
        if not lay.size:
            continue
        vals = sample_values(lay)
        expected = lay.pack_flat(vals)
        lines += ["        {Test}", f"        METHOD PUBLIC {im.name}_matches_the_gateway", "            VAR_TEMP",
                  f"                value : {im.name};", f"                back : {im.name};",
                  f"                bytes : ARRAY[0..{lay.size - 1}] OF BYTE;",
                  f"                expected : ARRAY[0..{lay.size - 1}] OF BYTE := "
                  f"[{', '.join(f'BYTE#16#{b:02X}' for b in expected)}];",
                  "                size : UDINT;", "                i : DINT;", "            END_VAR"]
        lines += [f"            value.{expr} := {_literal(v, t)};" for (_f, expr, t), v in zip(im.fields, vals)]
        lines += ["            size := SerializeToBytes(UDINT#0, value, bytes);",
                  f"            Equal(actual := size, expected := UDINT#{lay.size});",
                  f"            FOR i := 0 TO {lay.size - 1} DO",
                  "                Equal(actual := bytes[i], expected := expected[i]);", "            END_FOR;",
                  "            size := DeserializeFromBytes(UDINT#0, expected, back);",
                  f"            Equal(actual := size, expected := UDINT#{lay.size});"]
        lines += [f"            Equal(actual := back.{expr}, expected := value.{expr});" for _f, expr, _t in im.fields]
        lines.append("        END_METHOD")
    lines += ["    END_CLASS", "END_NAMESPACE", ""]
    return "\n".join(lines)


def _write(path: Path, text: str, check: bool) -> bool:
    """True when the file differs from text (written unless check)."""
    try:
        same = path.read_text() == text
    except OSError:
        same = False
    if not same and not check:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, newline="\n")
    return not same


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", help="the channels' config (a project folder: its fieldbus.yaml)")
    ap.add_argument("--channel", action="append", help="only this channel (again for more; default: all)")
    ap.add_argument("-o", "--out", help="the .st file (default: <config>.st beside the config)")
    ap.add_argument("--namespace", help="wrap it in NAMESPACE ... END_NAMESPACE")
    ap.add_argument("--vectors", metavar="FILE", help="also write AxUnit golden-vector tests")
    ap.add_argument("--max-payload", type=int, default=PLC_MAX_PAYLOAD, help="refuse an image larger (0: no limit)")
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 if a file is missing or out of date")
    a = ap.parse_args(argv)
    cfg = Path(a.config).expanduser()
    cfg = cfg / "fieldbus.yaml" if cfg.is_dir() else cfg
    try:
        chans = tcp.channels(cfg)
        if a.channel:
            chans = [tcp.channel(cfg, n) for n in a.channel]
        text = generate(chans, cfg.name, a.namespace, a.max_payload)
        files = {Path(a.out).expanduser() if a.out else cfg.with_suffix(".st"): text}
        if a.vectors:
            files[Path(a.vectors).expanduser()] = generate_vectors(chans, cfg.name, a.namespace)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    stale = [p for p, t in files.items() if _write(p, t, a.check)]
    for c in chans:
        print(f"{c.name}: port {c.port}, inputs {c.inputs.size} B ({c.inputs.fingerprint:08X}), "
              f"outputs {c.outputs.size} B ({c.outputs.fingerprint:08X})")
    for p in files:
        print(("OUT OF DATE " if a.check else "wrote ") + str(p) if p in stale else f"up to date {p}")
    return 1 if a.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
