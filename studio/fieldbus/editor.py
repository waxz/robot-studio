"""The fieldbus config as data for the web UI's Fieldbus tab: the line's equipment and signals to choose from, the
config as an editable model, the model back to a config file, and the project's fieldbus controllers wired to it.

The model (JSON):

    {"host": "127.0.0.1", "endian": "LE",
     "channels": [{"name": "plc", "port": 5001, "node": 1, "program": "plc.py",      (program: plc_mock runs it on
                   "inputs":  [{"dev": "eye_2", "from": "eye_2",                       this channel; "": a client of
                                "fields": [{"type": "BIT", "name": "blocked",          your own connects)
                                            "count": null, "src": "blocked"}]}],
                   "outputs": [...]}]}

A device's "from" is the simulation's device it reads or writes, "dev" its name on the channel; a field's "src" is the
simulation's field ("field" in "from", or "device/field"), "name" its name on the channel.
"""

from __future__ import annotations

import shlex
from pathlib import Path

from studio.fieldbus import tcp

GATEWAY, PLC_MOCK, INNER = "studio:fieldbus_gateway", "studio:plc_mock", "studio:fieldbus.py"


def catalog(project) -> dict:
    """The line's devices and every signal they have: {"devices": [{id, kind, equipment, doc, inputs, outputs}]} with
    fields as [type, name, count, what it is]; inputs are what a client reads (feedback), outputs what it writes
    (commands). kind: the fieldbus kind (devices.KINDS: PhotoEye, Conveyor ...), equipment: the project's kind."""
    from studio.fieldbus.devices import CLOCK_FIELDS, KINDS, channel_of_project

    line = channel_of_project(project)
    outs = {d: specs for d, _k, specs in line.outputs.devices}
    equipment = {e.id: getattr(e, "kind", "") for e in project.elements}
    devs = []
    for d, kind, specs in line.inputs.devices:
        k = KINDS.get(kind)
        docs = k.fields if k else CLOCK_FIELDS if d == "clock" else {}
        row = lambda s: [s.type, s.name, s.count, docs.get(s.name, "")]  # noqa: E731
        devs.append({"id": d, "kind": kind, "equipment": equipment.get(d, ""),
                     "doc": k.doc if k else "the simulation's clock: its time in, the round trip out" if d == "clock" else "",
                     "inputs": [row(s) for s in specs], "outputs": [row(s) for s in outs.get(d, [])]})
    return {"devices": devs, "types": list(tcp.TYPES)}


# ---- config file <-> model ---------------------------------------------------------------------------------------------
def _side_model(doc: dict | None) -> list[dict]:
    out = []
    for dev, d in (doc or {}).items():
        dev = str(dev)
        sim_dev, items = (str(d.get("from", dev)), d.get("fields") or []) if isinstance(d, dict) else (dev, d or [])
        kind = str(d.get("type") or "") if isinstance(d, dict) else ""
        fields = []
        for item in items:
            s, src = tcp.parse_field(item)
            fields.append({"type": s.type, "name": s.name, "count": s.count, "src": src or s.name})
        out.append({"dev": dev, "from": sim_dev, "type": kind, "fields": fields})
    return out


def with_types(model: dict, project) -> dict:
    """The model with each device's type: the one it has, else the simulation's kind of its device (PhotoEye,
    Conveyor, Source, Robot, Clock ...), so the file the tab writes names every device's type."""
    kinds = {d["id"]: d["kind"] for d in catalog(project)["devices"]}
    kinds.setdefault("clock", "Clock")
    for c in model.get("channels") or []:
        for side in ("inputs", "outputs"):
            for d in c.get(side) or []:
                if not d.get("type") and kinds.get(d.get("from") or d.get("dev")):
                    d["type"] = kinds[d.get("from") or d.get("dev")]
    return model


def model_of_doc(doc: dict) -> dict:
    tcp.channels(doc)  # it reads (raises ValueError when it does not)
    chans = []
    for name, c in (doc.get("channels") or {}).items():
        c = c or {}
        chans.append({"name": str(name), "port": int(c["port"]), "node": int(c.get("node", 1)), "program": "",
                      "watchdog": float(c.get("watchdog", doc.get("watchdog", tcp.WATCHDOG))),
                      "inputs": _side_model(c.get("inputs")), "outputs": _side_model(c.get("outputs"))})
    return {"host": str(doc.get("host", "127.0.0.1")), "endian": str(doc.get("endian", "LE")), "channels": chans}


def _field_text(f: dict) -> str:
    t = f"{f['type']} {f['name']}" + ("" if f.get("count") in (None, 0) else f"[{int(f['count'])}]")
    src = f.get("src") or f["name"]
    return t if src == f["name"] else f"{t} = {src}"


def _quote(s: str) -> str:
    """A YAML flow-list item: quoted when it has [ ] , = : or # in it."""
    return f'"{s}"' if any(c in s for c in "[],=:#{}") else s


def _side_doc(side: list[dict]) -> dict:
    out = {}
    for d in side:
        if not d.get("fields"):
            continue
        items = [_field_text(f) for f in d["fields"]]
        if d.get("from", d["dev"]) == d["dev"] and not d.get("type"):
            out[d["dev"]] = items
        else:
            out[d["dev"]] = {**({"from": d["from"]} if d.get("from", d["dev"]) != d["dev"] else {}),
                             **({"type": d["type"]} if d.get("type") else {}), "fields": items}
    return out


def doc_of_model(model: dict) -> dict:
    return {"host": model.get("host", "127.0.0.1"), "endian": model.get("endian", "LE"),
            "channels": {c["name"]: {"port": int(c["port"]), "node": int(c.get("node", 1)),
                                     "watchdog": float(c.get("watchdog", tcp.WATCHDOG)),
                                     "inputs": _side_doc(c.get("inputs") or []),
                                     "outputs": _side_doc(c.get("outputs") or [])} for c in model.get("channels") or []}}


def text_of_model(model: dict) -> str:
    """The config file, one device a line (what a person reads; tcp.py: the format)."""
    doc = doc_of_model(model)
    lines = ["# The fieldbus gateway's channels (studio/fieldbus/tcp.py: the format), written by the studio's Fieldbus tab.",
             "# One TCP port per channel; the fields its client reads (inputs) and writes (outputs). A field is",
             '# "TYPE name" (the simulation\'s field of that name) or "TYPE name = field"; {from: device} names a device,',
             "# type: its data type in the PLC's code (PhotoEye, Conveyor ...).",
             f"host: {doc['host']}", f"endian: {doc['endian']}", "channels:"]
    progs = {c["name"]: c.get("program") or "" for c in model.get("channels") or []}
    for name, c in doc["channels"].items():
        lines += [f"  {name}:" + (f"   # plc_mock runs {progs[name]}" if progs.get(name) else ""), f"    port: {c['port']}",
                  f"    node: {c['node']}"]
        if c["watchdog"] != tcp.WATCHDOG:
            lines.append(f"    watchdog: {c['watchdog']:g}   # s: no outputs this long: the safe state (0: off)")
        for side in ("inputs", "outputs"):
            if not c[side]:
                lines.append(f"    {side}: {{}}")
                continue
            lines.append(f"    {side}:")
            for dev, d in c[side].items():
                if isinstance(d, dict):
                    head = "".join(f"{k}: {d[k]}, " for k in ("from", "type") if k in d)
                    lines.append(f"      {dev}: {{{head}fields: [{', '.join(_quote(x) for x in d['fields'])}]}}")
                else:
                    lines.append(f"      {dev}: [{', '.join(_quote(x) for x in d)}]")
    return "\n".join(lines) + "\n"


def specs_of_model(model: dict) -> list[tcp.ChannelSpec]:
    """The channels of a model (ValueError when one does not read: a name, a port, a field)."""
    try:
        doc = doc_of_model(model)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"a channel is missing {e} or has a wrong value") from e
    names = [c.get("name") for c in model.get("channels") or []]
    if len(set(names)) != len(names):
        raise ValueError("two channels have the same name")
    ports = [int(c["port"]) for c in model.get("channels") or []]
    if len(set(ports)) != len(ports):
        raise ValueError("two channels have the same TCP port")
    return tcp.channels(doc)


# ---- the project's controllers ----------------------------------------------------------------------------------------
def _args(s: str) -> dict:
    a, out = shlex.split(s or ""), {}
    for i, x in enumerate(a):
        if x.startswith("--") and "=" in x:
            k, v = x[2:].split("=", 1)
            out[k] = v
        elif x.startswith("--") and i + 1 < len(a) and not a[i + 1].startswith("--"):
            out[x[2:]] = a[i + 1]
    return out


def config_file(project) -> str | None:
    for c in project.controllers:
        if c.use == GATEWAY:
            return _args(c.args).get("config")
    return None


def load(project, project_dir: Path | None) -> dict:
    """What the tab opens with: the catalog, the config file's model (or an empty one), the file's name."""
    import yaml

    name = config_file(project) or "fieldbus.yaml"
    path = (project_dir / name) if project_dir else None
    model, error = {"host": "127.0.0.1", "endian": "LE", "channels": []}, None
    if path is not None and path.exists():
        try:
            model = with_types(model_of_doc(yaml.safe_load(path.read_text()) or {}), project)
        except (ValueError, OSError, yaml.YAMLError) as e:
            error = f"{name}: {e}"
    progs = {}
    for c in project.controllers:
        if c.use == PLC_MOCK and c.enabled:
            a = _args(c.args)
            if a.get("channel"):
                progs[a["channel"]] = a.get("program", "")
    for ch in model["channels"]:
        ch["program"] = progs.get(ch["name"], "")
    return {"file": name, "exists": bool(path and path.exists()), "model": model, "error": error,
            "wired": any(c.use == GATEWAY for c in project.controllers), **catalog(project)}


def controllers_for(project, model: dict, file: str) -> list[dict]:
    """The project's controllers with the fieldbus ones made to match: the inner studio:fieldbus.py, the gateway on
    the config, a plc_mock per channel that has a program. Every other controller as it was, in its place."""
    out, inner = [], False
    for c in project.controllers:
        if c.use in (GATEWAY, PLC_MOCK):
            continue
        if c.use == INNER:
            inner = True
        out.append(c.model_dump(exclude_defaults=True))
    if not inner:
        out.insert(0, {"use": INNER})
    q = shlex.quote
    out.append({"use": GATEWAY, "type": "external", "args": f"--config {q(file)}"})
    for ch in model.get("channels") or []:
        if ch.get("program"):
            out.append({"use": PLC_MOCK, "type": "external",
                        "args": f"--config {q(file)} --channel {q(ch['name'])} --program {q(ch['program'])}"})
    return out
