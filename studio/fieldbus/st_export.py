"""One fieldbus channel as SIMATIC AX structured text (IEC 61131-3 ST), after plc_simulator's ax_export.py: what the
PLC (or device) on that channel needs to exchange its images with the gateway, generated from the same config
(studio/fieldbus/tcp.py), so the two can not drift apart. A file per channel: a PLC is a client of one channel.

    ~/.venv-studio/bin/python -m studio.fieldbus.st_export examples/fieldbus_line --channel plc -o plc.st
    ~/.venv-studio/bin/python -m studio.fieldbus.st_export fieldbus.yaml --channel plc --namespace Line.Io \\
        -o src/io/plc_io.st --vectors test/plc_io_test.st               (and AxUnit golden vectors)
    ~/.venv-studio/bin/python -m studio.fieldbus.st_export fieldbus.yaml --channel plc --check   (CI: 1 if stale)

In NAMESPACE Fieldbus.<channel> (or --namespace):
  TYPE: a STRUCT per device type and direction (<Type>In / <Type>Out, Type the config's type of the device: PhotoEyeIn,
  ConveyorOut; without one the device's name, Eye2In: its fields, arrays as ARRAY[0..n-1] OF ..., each with its byte
  and bit as a comment), and the images Inputs (simulation -> PLC) and Outputs (PLC -> simulation): a member per
  device. Devices of one type with the same fields share its STRUCT, each one's byte and bit then on its line in the
  image. A type with several sets of fields names each by what differs: its extra fields (PhotoEyeCountIn beside
  PhotoEyeIn), its array sizes (LaserBanner16In, LaserBanner24In; WheelSorter6Out); a number only when that is not
  enough. A direction without fields has no STRUCT (and no function).
  DeserializeFromBytes(startOffset, source, value: Inputs): the inputs from an IO frame's payload;
  SerializeToBytes(startOffset, value: Outputs, dest): the outputs into an IO frame's payload;
  DeserializeFromBytes(startOffset, source, value: Outputs): the outputs from the gateway's HOLD answer (what the
  line does now: the first outputs to write). Each checks the buffer is long enough (too short: nothing done, it
  returns startOffset), else returns the offset after the image; BOOLs through System.BitAccess GetBit / SetBit,
  values through System.Serialization in the channel's byte order.
  CLASS FieldbusContract: the channel's port and node, both images' sizes and layout fingerprints (what LAYOUT_CHECK
  compares) and the frame types.
Types as AX serializes them: BIT BOOL, BYTE BYTE, WORD UINT, INT INT, DWORD UDINT, DINT DINT, REAL REAL, LWORD ULINT,
LREAL LREAL. An image larger than the AX TcpClient's payload (4096 bytes) is refused. --vectors writes AxUnit tests:
sample values serialize to exactly the bytes the gateway's packer makes, and the gateway's bytes read back as them.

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
# every keyword of IEC 61131-3 (3rd edition) and SIMATIC AX ST, and the elementary type names: a name that is one
# (any case: ST is case-insensitive) gets an x (a source's "on" is member onx)
_RESERVED = {
    "ABSTRACT", "ACTION", "AND", "AND_THEN", "ARRAY", "AT", "BY", "CASE", "CLASS", "CONFIGURATION", "CONSTANT",
    "CONTINUE", "DO", "ELSE", "ELSIF", "EN", "ENO", "END_ACTION", "END_CASE", "END_CLASS", "END_CONFIGURATION",
    "END_FOR", "END_FUNCTION", "END_FUNCTION_BLOCK", "END_IF", "END_INTERFACE", "END_METHOD", "END_NAMESPACE",
    "END_PROGRAM", "END_PROPERTY", "END_REPEAT", "END_RESOURCE", "END_STEP", "END_STRUCT", "END_TRANSITION",
    "END_TYPE", "END_VAR", "END_WHILE", "EXIT", "EXTENDS", "F_EDGE", "FALSE", "FINAL", "FOR", "FROM", "FUNCTION",
    "FUNCTION_BLOCK", "GET", "IF", "IMPLEMENTS", "INITIAL_STEP", "INTERFACE", "INTERNAL", "INTERVAL", "METHOD", "MOD",
    "NAMESPACE", "NON_RETAIN", "NOT", "NULL", "OF", "ON", "OR", "OR_ELSE", "OVERLAP", "OVERRIDE", "PRIORITY",
    "PRIVATE", "PROGRAM", "PROPERTY", "PROTECTED", "PUBLIC", "R_EDGE", "READ_ONLY", "READ_WRITE", "REF", "REF_TO",
    "REFERENCE", "REPEAT", "RESOURCE", "RETAIN", "RETURN", "SET", "SINGLE", "STEP", "STRUCT", "SUPER", "TASK", "THEN",
    "THIS", "TO", "TRANSITION", "TRUE", "TYPE", "UNTIL", "USING", "VAR", "VAR_ACCESS", "VAR_CONFIG", "VAR_EXTERNAL",
    "VAR_GLOBAL", "VAR_IN_OUT", "VAR_INPUT", "VAR_OUTPUT", "VAR_TEMP", "WHILE", "WITH", "XOR",
    # elementary and generic types
    "BOOL", "BYTE", "WORD", "DWORD", "LWORD", "SINT", "INT", "DINT", "LINT", "USINT", "UINT", "UDINT", "ULINT",
    "REAL", "LREAL", "TIME", "LTIME", "DATE", "LDATE", "TIME_OF_DAY", "TOD", "LTOD", "DATE_AND_TIME", "DT", "LDT",
    "STRING", "WSTRING", "CHAR", "WCHAR", "ANY", "ANY_BIT", "ANY_BOOL", "ANY_DATE", "ANY_DERIVED", "ANY_ELEMENTARY",
    "ANY_INT", "ANY_MAGNITUDE", "ANY_NUM", "ANY_REAL", "ANY_SIGNED", "ANY_UNSIGNED", "ANY_STRING", "ANY_CHAR",
    "ANY_DURATION",
    # SIMATIC AX: its own keywords, and two names kept from before
    "ENUM", "DEFAULT", "VALUE", "OFFSET",
    *ST_TYPES.values(),
}


class ExportError(ValueError):
    """The channels can not be exported as asked (the message says why)."""


def st_name(text: str) -> str:
    """An ST identifier: letters, digits and single underscores, not starting with a digit, not a keyword."""
    s = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_]", "_", str(text))).strip("_") or "x"
    if s[0].isdigit() or s.upper() in _RESERVED:
        s = "x" + s if s[0].isdigit() else s + "x"
    return s


def pascal(text: str) -> str:
    """A type name in the program's style: eye_2 -> Eye2, chute_out -> ChuteOut, PhotoEye stays."""
    return "".join(p[:1].upper() + p[1:] for p in st_name(text).split("_")) or "X"


def _signal(n: str) -> str:
    """A member's signal name (onx is the signal on: a keyword renamed)."""
    return n[:-1] if n.endswith("x") and n[:-1].upper() in _RESERVED else n


def _variant_names(base: str, sigs: list[tuple]) -> list[str]:
    """The names of one device type's sets of members: the type's own name when it has one set; else each set named by
    what sets it apart: its fields the others do not all have (PhotoEyeCount: blocked and count, beside blocked
    alone), then its array sizes where they differ (LaserBanner16, LaserBanner24; WheelSorter6)."""
    if len(sigs) == 1:
        return [base]
    common = set.intersection(*({n for n, _t, _c in s} for s in sigs))
    sizes: dict[str, set] = {}
    for s in sigs:
        for n, _t, c in s:
            if c is not None:
                sizes.setdefault(n, set()).add(c)
    varying = {n for n, cs in sizes.items() if len(cs) > 1}
    out = []
    for s in sigs:
        extra = "".join(pascal(_signal(n)) for n, _t, _c in s if n not in common)
        dims = "x".join(str(c) for n, _t, c in s if n in varying)
        out.append(base + extra + dims)
    return out


def _share_types(devices: list, kinds: list[str], suffix: str) -> tuple[list, set]:
    """Each device's STRUCT type: <Type>In / <Type>Out, Type the config's type of the device (PhotoEye, Conveyor ...),
    else its own name in PascalCase (eye_2: Eye2In). Devices of one type with the same members (names, types, array
    sizes) share it; a type with several sets of members names each by what differs (_variant_names: PhotoEyeCountIn,
    LaserBanner24In), numbered only when that is not enough. From the config alone: a file saved from the studio and
    one made on the command line are the same. Returns the devices with their types, and the types several devices
    share."""
    groups: dict[tuple, list[int]] = {}
    for i, ((_m, _s, members), kind) in enumerate(zip(devices, kinds)):
        base = pascal(kind) if kind else pascal(devices[i][0])
        groups.setdefault((base, tuple((n, t, c) for n, t, c, _w in members)), []).append(i)
    by_base: dict[str, list[tuple]] = {}
    for base, sig in groups:
        by_base.setdefault(base, []).append(sig)
    names = {(base, sig): name for base, sigs in by_base.items() for sig, name in zip(sigs, _variant_names(base, sigs))}
    used = {m.upper() for m, _s, _f in devices} | {"INPUTS", "OUTPUTS", "FIELDBUSCONTRACT"}
    out, shared = list(devices), set()
    for key, idx in groups.items():
        name, k = f"{names[key]}{suffix}", 1
        while name.upper() in used:  # two sets that differ only in a field's data type, or a name taken
            k += 1
            name = f"{names[key]}{suffix}{k}"
        used.add(name.upper())
        if len(idx) > 1:
            shared.add(name)
        for i in idx:
            out[i] = (devices[i][0], name, devices[i][2])
    return out, shared


def _where(f, size: int) -> str:
    if f.bit is not None:
        return f"byte {f.byte}, bit {f.bit}"
    last = f.byte + size - 1
    return f"byte {f.byte}" if last == f.byte else f"bytes {f.byte}..{last}"


def _bytes(n: int) -> str:
    return f"{n} byte" + ("" if n == 1 else "s")


class _Image:
    """One direction of a channel as ST: its device STRUCTs, the image STRUCT, and each field's member expression."""

    def __init__(self, chan: tcp.ChannelSpec, direction: str):
        self.chan, self.direction = chan, direction
        self.layout: tcp.Layout = chan.inputs if direction == "inputs" else chan.outputs
        self.name = "Inputs" if direction == "inputs" else "Outputs"
        suffix = "In" if direction == "inputs" else "Out"
        where = {}
        for f in self.layout.fields:
            base = f.name.partition("[")[0]
            where.setdefault((f.device, base), []).append(f)
        self.devices = []  # (member, struct type, [(member, st type, count, where)])
        member_of, kinds = {}, []
        for dev, kind, specs in self.layout.devices:
            m = st_name(dev)
            members = []
            for s in specs:
                fs = where.get((dev, s.name), [])
                at = _where(fs[0], SIZES[s.type]) if len(fs) == 1 else "" if not fs else \
                    f"bits {fs[0].byte}.{fs[0].bit} .. {fs[-1].byte}.{fs[-1].bit}" if fs[0].bit is not None else \
                    f"bytes {fs[0].byte}..{fs[-1].byte + SIZES[s.type] - 1}, {SIZES[s.type]} each"
                n = st_name(s.name)
                if n != s.name and at:
                    at = f"{s.name}: {at}"  # renamed (a keyword or not an identifier): the signal's name stays readable
                members.append((n, ST_TYPES[s.type], s.count, at))
                member_of[(dev, s.name)] = (m, st_name(s.name))
            if specs:
                self.devices.append((m, "", members))
                kinds.append(kind)
        self.devices, self.shared = _share_types(self.devices, kinds, suffix)
        self.fields = []  # (Field, member expression, st type)
        for f in self.layout.fields:
            base, _, idx = f.name.partition("[")
            m, fm = member_of[(f.device, base)]
            self.fields.append((f, f"{m}.{fm}" + (f"[{idx}" if idx else ""), ST_TYPES[f.type]))

    def check(self) -> None:
        exprs = [e.upper() for _f, e, _t in self.fields]  # ST names are case-insensitive
        if len(set(exprs)) != len(exprs):
            raise ExportError(f"{self.name}: two fields have the same ST name")
        devs = [m.upper() for m, _s, _f in self.devices]
        if len(set(devs)) != len(devs):
            raise ExportError(f"{self.name}: two devices have the same ST name")

    def types(self) -> list[str]:
        lay = self.layout
        flow = "simulation -> PLC" if self.direction == "inputs" else "PLC -> simulation"
        out = [f"    // ---- {self.direction}: {flow}, {_bytes(lay.size)}, layout fingerprint {lay.fingerprint:08X}"]
        decl = {(m, n): f"        {n} : {t if c is None else f'ARRAY[0..{c - 1}] OF {t}'};"
                for m, _s, members in self.devices for n, t, c, _w in members}
        width = max(len(d) for d in decl.values()) + 2
        done = set()
        for m, sname, members in self.devices:
            if sname in done:
                continue
            done.add(sname)
            users = [d for d, s, _ in self.devices if s == sname]
            out.append(f"    {sname} : STRUCT    // {', '.join(users)}")
            if sname in self.shared:  # one type for several devices: their places are in the image STRUCT below
                out += [decl[m, n] for n, _t, _c, _w in members]
            else:
                out += [f"{decl[m, n]:<{width}}// {w}" for n, _t, _c, w in members]
            out.append("    END_STRUCT;")
        out.append(f"    {self.name} : STRUCT")
        lines = [(f"        {m} : {sname};", "; ".join(f"{n}: {w}" if ": " not in w else w for n, _t, _c, w in members)
                  if sname in self.shared else "") for m, sname, members in self.devices]
        width = max(len(a) for a, _ in lines) + 2
        out += [f"{a:<{width}}// {w}" if w else a for a, w in lines]
        out += ["    END_STRUCT;", ""]
        return out

    def _function(self, what: str, purpose: str) -> list[str]:
        lay = self.layout
        endian = "Endianness#Little" if lay.endian == "LE" else "Endianness#Big"
        read = what == "read"
        fn, buf = ("DeserializeFromBytes", "source") if read else ("SerializeToBytes", "dest")
        out = [f"// {self.name} {purpose}: {_bytes(lay.size)} at startOffset.",
               "// Returns the offset after them, or startOffset when the buffer is too short (then nothing is done).",
               f"FUNCTION {fn} : UDINT",
               "    VAR_INPUT", "        startOffset : UDINT := UDINT#0;", "    END_VAR", "    VAR_IN_OUT",
               *([f"        source : ARRAY[*] OF BYTE;", f"        value : {self.name};"] if read
                 else [f"        value : {self.name};", "        dest : ARRAY[*] OF BYTE;"]),
               "    END_VAR", "    VAR_TEMP", *([] if not any(f.bit is None for f in self.layout.fields) else
                                                ["        offset : UDINT;"]),
               "        byteIdx : DINT;", "    END_VAR",
               f"    IF UPPER_BOUND({buf}, 1) - LOWER_BOUND({buf}, 1) + DINT#1 < TO_DINT(startOffset) + DINT#{lay.size} THEN",
               f"        {fn} := startOffset;", "        RETURN;", "    END_IF;",
               f"    byteIdx := LOWER_BOUND({buf}, 1) + TO_DINT(startOffset);"]
        if not read:  # the bit bytes start at 0: the padding bits stay 0
            out += [f"    dest[byteIdx + DINT#{b}] := BYTE#16#00;" for b in sorted({f.byte for f in lay.fields if f.bit is not None})]
        for f, expr, _t in self.fields:
            at = f"byteIdx + DINT#{f.byte}"
            if f.bit is not None:
                out.append(f"    value.{expr} := GetBit(source[{at}], USINT#{f.bit});" if read else
                           f"    dest[{at}] := SetBit(value := dest[{at}], index := USINT#{f.bit}, bitValue := value.{expr});")
            elif read:
                out.append(f"    offset := Deserialize(startOffset + UDINT#{f.byte}, source, value.{expr}, {endian});")
            else:
                out.append(f"    offset := Serialize(startOffset + UDINT#{f.byte}, value.{expr}, dest, {endian});")
        return out + [f"    {fn} := startOffset + UDINT#{lay.size};", "END_FUNCTION", ""]

    def serde(self) -> list[str]:
        if self.direction == "inputs":
            return self._function("read", "from an IO frame's payload")
        return (self._function("write", "into an IO frame's payload") +
                self._function("read", "from the gateway's HOLD answer (the line as it is: the first outputs to write)"))


def _header(source: str, chan: tcp.ChannelSpec) -> list[str]:
    return ["// -----------------------------------------------------------------------------",
            "// <auto-generated>",
            f"// Generated by robot_studio (studio/fieldbus/st_export.py) from {source}, channel {chan.name}.",
            "// Do not edit by hand: regenerate.",
            "// -----------------------------------------------------------------------------"]


def images(chan: tcp.ChannelSpec, max_payload: int = PLC_MAX_PAYLOAD) -> list[_Image]:
    """The channel's images that have fields (an empty STRUCT is not ST)."""
    out = [im for im in (_Image(chan, "inputs"), _Image(chan, "outputs")) if im.layout.fields]
    for im in out:
        im.check()
        if max_payload and im.layout.size > max_payload:
            raise ExportError(f"{chan.name} {im.direction}: {im.layout.size} bytes, more than the PLC's {max_payload}-byte "
                              "payload: split the channel, or raise --max-payload if the PLC's buffers are bigger")
    return out


def default_namespace(chan: tcp.ChannelSpec) -> str:
    return f"Fieldbus.{st_name(chan.name)}"


def generate(chan: tcp.ChannelSpec, source: str = "a fieldbus config", namespace: str | None = None,
             max_payload: int = PLC_MAX_PAYLOAD) -> str:
    """The channel's .st file: TYPEs, the serializers, the contract's constants."""
    ims = images(chan, max_payload)
    body = ["TYPE"]
    for im in ims:
        body += im.types()
    body[-1:] = ["END_TYPE", ""]
    for im in ims:
        body += im.serde()
    endian = "little" if chan.endian == "LE" else "big"
    body += [f"// Channel {chan.name}: the gateway's TCP port {chan.port}, this client's node, the images ({endian}-endian)",
             "// as LAYOUT_CHECK compares them, the frame types.",
             "CLASS PUBLIC FieldbusContract", "    VAR CONSTANT PUBLIC",
             f"        PORT : UINT := UINT#{chan.port};", f"        NODE : BYTE := BYTE#{chan.node};"]
    for d, lay in (("INPUTS", chan.inputs), ("OUTPUTS", chan.outputs)):
        body += [f"        {d}_SIZE : UDINT := UDINT#{lay.size};",
                 f"        {d}_FINGERPRINT : DWORD := DWORD#16#{lay.fingerprint:08X};"]
    for name, v in (("IO", tcp.IO), ("LAYOUT_CHECK", tcp.LAYOUT_CHECK), ("TEXT", tcp.TEXT),
                    ("LAYOUT_JSON", tcp.LAYOUT_JSON), ("HOLD", tcp.HOLD)):
        body.append(f"        FRAME_{name} : BYTE := BYTE#{v};")
    body += ["    END_VAR", "END_CLASS"]
    ns = namespace or default_namespace(chan)
    return "\n".join([*_header(source, chan), "USING System.Serialization;", "USING System.BitAccess;", "",
                      f"NAMESPACE {ns}", "", *body, "", "END_NAMESPACE", ""])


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


def generate_vectors(chan: tcp.ChannelSpec, source: str = "a fieldbus config", namespace: str | None = None) -> str:
    """AxUnit tests: the gateway's input bytes read as the sample values; the sample outputs serialize to exactly the
    bytes the gateway's packer makes, and read back."""
    ns = namespace or default_namespace(chan)
    lines = [*_header(source, chan), "USING AxUnit.Assert;", f"USING {ns};", "",
             f"NAMESPACE {ns}.Tests", "    {TestFixture}", "    CLASS FieldbusVectorsTest"]
    for im in images(chan, 0):
        lay = im.layout
        vals = sample_values(lay)
        expected = lay.pack_flat(vals)
        reads = im.direction == "inputs"
        lines += ["        {Test}", f"        METHOD PUBLIC {im.name}_match_the_gateway", "            VAR_TEMP",
                  f"                value : {im.name};", f"                back : {im.name};",
                  f"                bytes : ARRAY[0..{lay.size - 1}] OF BYTE;",
                  f"                expected : ARRAY[0..{lay.size - 1}] OF BYTE := "
                  f"[{', '.join(f'BYTE#16#{b:02X}' for b in expected)}];",
                  "                size : UDINT;", "                i : DINT;", "            END_VAR"]
        lines += [f"            value.{expr} := {_literal(v, t)};" for (_f, expr, t), v in zip(im.fields, vals)]
        if not reads:
            lines += ["            size := SerializeToBytes(UDINT#0, value, bytes);",
                      f"            Equal(actual := size, expected := UDINT#{lay.size});",
                      f"            FOR i := 0 TO {lay.size - 1} DO",
                      "                Equal(actual := bytes[i], expected := expected[i]);", "            END_FOR;"]
        lines += ["            size := DeserializeFromBytes(UDINT#0, expected, back);",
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
    ap.add_argument("--channel", help="the PLC's channel (its name; may be left out when the config has one)")
    ap.add_argument("-o", "--out", help="the .st file (default: <channel>.st beside the config)")
    ap.add_argument("--namespace", help="its NAMESPACE (default Fieldbus.<channel>)")
    ap.add_argument("--vectors", metavar="FILE", help="also write AxUnit golden-vector tests")
    ap.add_argument("--max-payload", type=int, default=PLC_MAX_PAYLOAD, help="refuse an image larger (0: no limit)")
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 if a file is missing or out of date")
    a = ap.parse_args(argv)
    cfg = Path(a.config).expanduser()
    cfg = cfg / "fieldbus.yaml" if cfg.is_dir() else cfg
    try:
        chan = tcp.channel(cfg, a.channel)
        text = generate(chan, cfg.name, a.namespace, a.max_payload)
        files = {Path(a.out).expanduser() if a.out else cfg.parent / f"{chan.name}.st": text}
        if a.vectors:
            files[Path(a.vectors).expanduser()] = generate_vectors(chan, cfg.name, a.namespace)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    stale = [p for p, t in files.items() if _write(p, t, a.check)]
    print(f"{chan.name}: port {chan.port}, inputs {chan.inputs.size} B ({chan.inputs.fingerprint:08X}), "
          f"outputs {chan.outputs.size} B ({chan.outputs.fingerprint:08X})")
    for p in files:
        print(("OUT OF DATE " if a.check else "wrote ") + str(p) if p in stale else f"up to date {p}")
    return 1 if a.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
