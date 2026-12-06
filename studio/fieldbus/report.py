"""A fieldbus config, checked against the project and drawn: each channel's I/O image as a byte and bit map, every
variable with its offset, PLC address and type, the simulation's signal behind it, and what may go wrong (a signal
the line does not have, a value narrowed into a smaller type, an output two channels write). One HTML page, no
dependencies; --check prints the findings and exits 1 on an error (for a script or CI).

    ~/.venv-studio/bin/python -m studio.fieldbus.report examples/fieldbus_line                (its gateway's --config)
    ~/.venv-studio/bin/python -m studio.fieldbus.report examples/fieldbus_line --config fieldbus.yaml -o io_map.html
    ~/.venv-studio/bin/python -m studio.fieldbus.report examples/fieldbus_line --check

Addresses are IEC 61131-3 style, relative to the image's first byte (%IX3.2 is inputs byte 3, bit 2; %QD12 is the
DWORD at output byte 12): add your fieldbus module's start address on the PLC.
"""

from __future__ import annotations

import argparse
import html
import shlex
import sys
from pathlib import Path

from studio.fieldbus import tcp

_SIZE = {"BYTE": "B", "WORD": "W", "INT": "W", "DWORD": "D", "DINT": "D", "REAL": "D", "LWORD": "L", "LREAL": "L"}
_RANGE = {"BYTE": (0, 255), "WORD": (0, 65535), "DWORD": (0, 2**32 - 1), "LWORD": (0, 2**64 - 1),
          "INT": (-2**15, 2**15 - 1), "DINT": (-2**31, 2**31 - 1)}
_FLOATS = {"REAL", "LREAL"}


def address(direction: str, f: tcp.Field) -> str:
    io = "I" if direction == "inputs" else "Q"
    return f"%{io}X{f.byte}.{f.bit}" if f.bit is not None else f"%{io}{_SIZE[f.type]}{f.byte}"


def variable(f: tcp.Field) -> str:
    return f"{f.device}_{f.name}".replace("[", "_").replace("]", "")


def conversion(src: str, dst: str) -> tuple[str, str] | None:
    """(level, note) when the simulation's type src goes into the channel's type dst with a change."""
    if src == dst:
        return None
    if dst == "BIT":
        return ("warn", f"{src} as BIT: any non-zero value is 1") if src != "BIT" else None
    if src == "BIT":
        return None  # 0 or 1 fits everything
    if src in _FLOATS and dst in _FLOATS:
        return ("info", "LREAL as REAL: 7 significant digits") if dst == "REAL" else None
    if src in _FLOATS:
        lo, hi = _RANGE[dst]
        return ("warn", f"{src} rounded to a whole number, clipped to {lo}..{hi}")
    if dst in _FLOATS:
        return ("info", f"{src} as REAL: exact up to 16 777 216") if dst == "REAL" and src in ("DWORD", "DINT", "LWORD") else None
    (slo, shi), (dlo, dhi) = _RANGE[src], _RANGE[dst]
    if slo < dlo or shi > dhi:
        return ("warn", f"{src} into {dst}: clipped to {dlo}..{dhi}")
    return None


def analyse(project, specs: list[tcp.ChannelSpec]) -> dict:
    """The channels against the project's line (studio/fieldbus/devices.py): rows per direction and the findings."""
    from studio.fieldbus.devices import channel_of_project

    line = channel_of_project(project)
    sim = {"inputs": {f.path: f for f in line.inputs.fields}, "outputs": {f.path: f for f in line.outputs.fields}}
    issues: list[tuple[str, str, str]] = []   # (level, where, text)
    owners: dict[str, list[str]] = {}
    ports: dict[int, str] = {}
    chans = []
    for s in specs:
        if s.port in ports:
            issues.append(("error", s.name, f"port {s.port} is channel {ports[s.port]}'s too"))
        ports[s.port] = s.name
        sides = {}
        for d, lay, src in (("inputs", s.inputs, s.sources), ("outputs", s.outputs, s.targets)):
            rows = []
            for f in lay.fields:
                sp = src.get(f.path, f.path)
                sf = sim[d].get(sp)
                level, note = "ok", ""
                if sf is None:
                    other = "outputs" if d == "inputs" else "inputs"
                    level = "error"
                    note = (f"the line has no {d[:-1]} {sp}" + (f" (it is one of its {other}: the other direction)"
                                                                 if sp in sim[other] else " (left 0)"))
                else:
                    c = conversion(sf.type, f.type) if d == "inputs" else conversion(f.type, sf.type)
                    if c:
                        level, note = c
                    if d == "outputs":
                        owners.setdefault(sp, []).append(s.name)
                if level in ("error", "warn"):
                    issues.append((level, f"{s.name} {d} {f.path}", note))
                rows.append({"f": f, "addr": address(d, f), "var": variable(f), "src": sp,
                             "src_type": sf.type if sf else "", "level": level, "note": note})
            sides[d] = {"layout": lay, "rows": rows}
        chans.append({"spec": s, **sides})
    for path, who in owners.items():
        if len(who) > 1:
            issues.append(("error", path, f"an output of channels {', '.join(who)}: they overwrite each other"))
    held: dict[str, list[str]] = {}
    for p in sim["outputs"]:
        if p not in owners and not p.startswith("clock/"):
            dev, name = p.split("/", 1)
            held.setdefault(dev, []).append(name)
    if "clock/ack_ns" not in owners:
        issues.append(("info", "clock", "no channel writes clock/ack_ns: the simulator logs no round trip"))
    return {"line": line, "channels": chans, "issues": issues, "held": held}


# ---- the page ------------------------------------------------------------------------------------------------------------
_CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mut:#6b6a66;--line:#e2e0da;--card:#fff;--ok:#2f7d4f;--warn:#a66300;--err:#b3261e;
--info:#3a5f9e;--chip:#f1efe9}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--mut:#a3a19b;--line:#33322f;--card:#1f1e1c;
--ok:#6fcf97;--warn:#f2b45a;--err:#ff8a80;--info:#8fb3ff;--chip:#2a2926}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 4px}
h2{font-size:18px;margin:36px 0 6px;padding-top:8px;border-top:1px solid var(--line)}h3{font-size:14px;margin:20px 0 8px;
color:var(--mut);text-transform:uppercase;letter-spacing:.04em}.mut{color:var(--mut)}code,.mono{font-family:ui-monospace,
SFMono-Regular,Menlo,monospace;font-size:12.5px}.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.chip{background:var(--chip);border-radius:999px;padding:2px 10px;font-size:12.5px}
.sum{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin:14px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card b{font-size:16px}.lvl{font-weight:600}.lvl.error{color:var(--err)}.lvl.warn{color:var(--warn)}
.lvl.info{color:var(--info)}.lvl.ok{color:var(--ok)}ul.issues{margin:6px 0;padding-left:18px}
.grid{display:grid;gap:2px;font-size:11px;margin:4px 0 6px;min-width:900px}
.g-off{color:var(--mut);text-align:right;padding-right:6px;align-self:center;font-family:ui-monospace,monospace}
.g-byte{text-align:center;color:var(--mut);font-family:ui-monospace,monospace;border-bottom:1px solid var(--line)}
.g-bitno{text-align:center;color:var(--mut);font-size:9px;font-family:ui-monospace,monospace}
.g-cell{min-height:30px;border-radius:3px;color:#111;overflow:hidden}.g-bit{min-height:96px}
.g-bit span{display:block;writing-mode:vertical-rl;transform:rotate(180deg);font-size:10px;white-space:nowrap;
overflow:hidden;text-overflow:ellipsis;max-height:92px;margin:2px auto}
.g-val{padding:4px 6px;white-space:nowrap;text-overflow:ellipsis;font-size:11.5px}.g-val i{opacity:.7;font-style:normal;
font-size:10px}.g-cont{opacity:.85}.g-pad{background:repeating-linear-gradient(135deg,transparent 0 4px,var(--line) 4px 5px);
border:1px dashed var(--line)}.mapwrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid
var(--line);vertical-align:top}th{font-weight:600;color:var(--mut);font-size:12px;position:sticky;top:0;background:var(--bg)}
td.sw{width:10px;padding:0}td.sw span{display:block;width:10px;height:20px;border-radius:3px}
.wrap{overflow-x:auto}pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;
overflow-x:auto;font-size:12px}.legend{display:flex;flex-wrap:wrap;gap:8px 14px;font-size:12px;margin:4px 0 10px}
.legend span i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
details summary{cursor:pointer;color:var(--mut);margin:8px 0}
"""
_PALETTE = ["#9ecae1", "#fdd0a2", "#c7e9c0", "#dadaeb", "#fcbba1", "#d9d9d9", "#fde0ef", "#c6dbef", "#e5f5e0",
            "#fee6ce", "#bcbddc", "#a1d99b", "#fdae6b", "#9ebcda", "#f2d0a9", "#cfe8f3"]


def _e(x) -> str:
    return html.escape(str(x))


def _colors(layout: tcp.Layout) -> dict[str, str]:
    return {d: _PALETTE[i % len(_PALETTE)] for i, (d, _k, _s) in enumerate(layout.devices)}


def _byte_map(layout: tcp.Layout, direction: str, per_row: int = 4) -> str:
    """The image bit by bit: a row is per_row bytes (8 cells each, bit 0 first); a BIT is one cell, a value spans its
    bytes' bits (on into the next row when it crosses one); colored by device, named, the address on hover."""
    col = _colors(layout)
    width = {t: s for t, (_c, s, _p) in tcp.TYPES.items()}
    bits: dict[int, dict[int, tcp.Field]] = {}
    starts: dict[int, tcp.Field] = {}
    for f in layout.fields:
        if f.bit is not None:
            bits.setdefault(f.byte, {})[f.bit] = f
        else:
            starts[f.byte] = f
    owner: dict[int, tuple[tcp.Field, int]] = {}
    for b, f in starts.items():
        for k in range(width[f.type]):
            owner[b + k] = (f, k)
    ncols = per_row * 8
    head = ['<div class="g-off"></div>'] + [f'<div class="g-byte" style="grid-column:span 8">+{j}</div>'
                                            for j in range(per_row)]
    head += ['<div class="g-off"></div>'] + [f'<div class="g-bitno">{i}</div>' for _ in range(per_row) for i in range(8)]
    rows = []
    for r in range(0, layout.size, per_row):
        cells = [f'<div class="g-off">{r}</div>']
        b, end = r, min(r + per_row, layout.size)
        while b < end:
            if b in bits:
                for i in range(8):
                    f = bits[b].get(i)
                    if f is None:
                        cells.append(f'<div class="g-cell g-pad" title="byte {b}, bit {i}: padding"></div>')
                    else:
                        tip = f"{address(direction, f)}  BOOL  {f.path}"
                        cells.append(f'<div class="g-cell g-bit" style="background:{col[f.device]}" title="{_e(tip)}">'
                                     f'<span>{_e(f.device)}/<b>{_e(f.name)}</b></span></div>')
                b += 1
            elif b in owner:
                f, k = owner[b]
                n = min(width[f.type] - k, end - b)  # this row's part of it
                tip = (f"{address(direction, f)}  {tcp.TYPES[f.type][2]}  {f.path}  (bytes {f.byte}.."
                       f"{f.byte + width[f.type] - 1})")
                label = (f'{_e(f.device)}/<b>{_e(f.name)}</b> <i>{tcp.TYPES[f.type][2]}</i>' if k == 0
                         else f'&#8627; {_e(f.name)}')
                cells.append(f'<div class="g-cell g-val{" g-cont" if k else ""}" style="grid-column:span {8 * n};'
                             f'background:{col[f.device]}" title="{_e(tip)}">{label}</div>')
                b += n
            else:
                cells.append('<div class="g-cell g-pad" style="grid-column:span 8"></div>')
                b += 1
        rows.append("".join(cells))
    legend = "".join(f'<span><i style="background:{c}"></i>{_e(d)}</span>' for d, c in col.items())
    grid = f'<div class="grid" style="grid-template-columns:44px repeat({ncols},minmax(0,1fr))">{"".join(head + rows)}</div>'
    return f'<div class="legend">{legend}</div><div class="mapwrap">{grid}</div>'


def _table(side: dict, direction: str) -> str:
    col = _colors(side["layout"])
    head = ("<tr><th></th><th>offset</th><th>address</th><th>type</th><th>variable</th><th>channel field</th>"
            f"<th>{'from' if direction == 'inputs' else 'to'} the simulation</th><th>check</th></tr>")
    rows = []
    for r in side["rows"]:
        f = r["f"]
        at = f"{f.byte}.{f.bit}" if f.bit is not None else str(f.byte)
        same = r["src"] == f.path
        src = (f'<span class="mut">same</span>' if same else _e(r["src"])) + (
            f' <span class="mut">{_e(r["src_type"])}</span>' if r["src_type"] and r["src_type"] != f.type else "")
        chk = f'<span class="lvl {r["level"]}">{"ok" if r["level"] == "ok" else _e(r["note"])}</span>'
        rows.append(f'<tr><td class="sw"><span style="background:{col[f.device]}"></span></td><td class="mono">{at}</td>'
                    f'<td class="mono">{_e(r["addr"])}</td><td class="mono">{tcp.TYPES[f.type][2]}</td>'
                    f'<td class="mono">{_e(r["var"])}</td><td class="mono">{_e(f.path)}</td><td class="mono">{src}</td>'
                    f"<td>{chk}</td></tr>")
    return f'<div class="wrap"><table>{head}{"".join(rows)}</table></div>'


def declarations(chan: dict) -> str:
    """IEC 61131-3 declarations of a channel's variables at their addresses (relative to the images' start)."""
    s = chan["spec"]
    out = [f"(* channel {s.name}: TCP {s.host}:{s.port}, node {s.node}, {s.endian}; addresses from the images' "
           "first byte *)"]
    for d, kw in (("inputs", "VAR_INPUT"), ("outputs", "VAR_OUTPUT")):
        out.append(f"{kw}  (* {chan[d]['layout'].size} bytes, layout {chan[d]['layout'].fingerprint:08X} *)")
        for r in chan[d]["rows"]:
            f = r["f"]
            out.append(f"    {r['var']:<28} AT {r['addr']:<9}: {tcp.TYPES[f.type][2]:<6};  (* {r['src']} *)")
        out.append("END_VAR")
    return "\n".join(out)


def render(a: dict, title: str, config: str) -> str:
    lv = {k: sum(1 for i in a["issues"] if i[0] == k) for k in ("error", "warn", "info")}
    verdict = ("error", f"{lv['error']} error{'s' * (lv['error'] != 1)}") if lv["error"] else (
        ("warn", f"{lv['warn']} warning{'s' * (lv['warn'] != 1)}") if lv["warn"] else ("ok", "every signal maps"))
    cards = []
    for c in a["channels"]:
        s = c["spec"]
        n = [r["level"] for d in ("inputs", "outputs") for r in c[d]["rows"]]
        bad = sum(x == "error" for x in n)
        cards.append(f'<div class="card"><b>{_e(s.name)}</b> <span class="mut">port {s.port} · node {s.node}</span><br>'
                     f'inputs {c["inputs"]["layout"].size} B · {len(c["inputs"]["rows"])} signals<br>'
                     f'outputs {c["outputs"]["layout"].size} B · {len(c["outputs"]["rows"])} signals<br>'
                     f'<span class="lvl {"error" if bad else "ok"}">{bad} unmapped</span></div>')
    issues = "".join(f'<li><span class="lvl {lvl}">{lvl}</span> <code>{_e(w)}</code>: {_e(t)}</li>'
                     for lvl, w, t in sorted(a["issues"], key=lambda i: ("error", "warn", "info").index(i[0])))
    held = "".join(f'<span class="chip"><b>{_e(d)}</b> {_e(", ".join(ns))}</span>' for d, ns in a["held"].items())
    parts = [f"<main><h1>{_e(title)}</h1><div class='mut'>{_e(config)} · {len(a['channels'])} channels · the line: "
             f"{len(a['line'].devices)} devices, inputs {a['line'].inputs.size} B, outputs {a['line'].outputs.size} B</div>",
             f'<div class="sum"><div class="card"><b class="lvl {verdict[0]}">{verdict[1]}</b><br>'
             f'{lv["error"]} errors · {lv["warn"]} warnings · {lv["info"]} notes</div>{"".join(cards)}</div>',
             f'<h3>Findings</h3><ul class="issues">{issues or "<li class=mut>none</li>"}</ul>',
             '<h3>Outputs no channel writes</h3><div class="mut">The gateway holds them where the line has them '
             f'(a stopped conveyor stays stopped).</div><div class="chips">{held or "<span class=mut>none</span>"}</div>']
    for c in a["channels"]:
        s = c["spec"]
        parts.append(f'<h2>Channel {_e(s.name)} <span class="mut">· TCP {_e(s.host)}:{s.port} · node {s.node} · '
                     f'{s.endian}</span></h2>')
        for d, what in (("inputs", "simulation → client"), ("outputs", "client → simulation")):
            lay = c[d]["layout"]
            parts.append(f'<h3>{d} · {what} · {lay.size} bytes · layout {lay.fingerprint:08X}</h3>')
            if not lay.fields:
                parts.append('<div class="mut">none</div>')
                continue
            parts.append(_byte_map(lay, d) + _table(c[d], d))
        parts.append(f"<details><summary>PLC declarations (IEC 61131-3)</summary><pre>{_e(declarations(c))}</pre></details>")
    parts.append('<h3>Structured text for the PLC</h3><div class="mut">STRUCTs, DeserializeFromBytes / SerializeToBytes '
                 'and the contract\'s constants (SIMATIC AX): <code>python -m studio.fieldbus.st_export '
                 f'{_e(config)} --channel NAME -o NAME.st</code> (a file per channel: the code of the PLC on it)</div>')
    parts.append("</main>")
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{_e(title)}</title><style>{_CSS}</style></head>'
            f'<body>{"".join(parts)}</body></html>')


def config_of_project(project) -> str | None:
    """The --config of the project's gateway (studio:fieldbus_gateway), if it has one."""
    for c in project.controllers:
        if c.use == "studio:fieldbus_gateway":
            a = shlex.split(c.args or "")
            for i, x in enumerate(a):
                if x == "--config" and i + 1 < len(a):
                    return a[i + 1]
                if x.startswith("--config="):
                    return x.split("=", 1)[1]
    return None


def main(argv=None) -> int:
    from studio.project import load_project

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", help="the project (folder or project.yaml)")
    ap.add_argument("--config", help="the channels' config (default: its gateway's --config)")
    ap.add_argument("-o", "--out", help="the page to write (default: <config>.html beside the config)")
    ap.add_argument("--check", action="store_true", help="print the findings, write no page; exit 1 on an error")
    a = ap.parse_args(argv)
    proj = Path(a.project).expanduser()
    proj = proj / "project.yaml" if proj.is_dir() else proj
    project = load_project(proj)
    cfg = a.config or config_of_project(project)
    if not cfg:
        ap.error("no --config, and the project's gateway has none")
    cpath = Path(cfg).expanduser()
    cpath = cpath if cpath.is_absolute() or cpath.exists() else proj.parent / cpath
    try:
        specs = tcp.channels(cpath)
    except ValueError as e:  # a config that does not read: that is the finding
        print(f"error: {cpath}: {e}", file=sys.stderr)
        return 1
    res = analyse(project, specs)
    for lvl, where, text in res["issues"]:
        print(f"{lvl:5}  {where}: {text}")
    errors = sum(1 for i in res["issues"] if i[0] == "error")
    if not a.check:
        out = Path(a.out).expanduser() if a.out else cpath.with_suffix(".html")
        out.write_text(render(res, f"I/O map · {project.name}", str(cpath)))
        print(f"wrote {out}")
    return 1 if errors and a.check else 0


if __name__ == "__main__":
    sys.exit(main())
