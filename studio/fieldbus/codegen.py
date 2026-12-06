"""PLC code generators for a fieldbus channel: each turns one channel's spec (studio/fieldbus/tcp.py) into a source
file for one PLC platform, the code of the PLC or device on that channel. The web UI's Fieldbus tab lists them; add
one to GENERATORS (an id, a label, a file suffix, its options and generate(spec, source, options) -> text)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Generator:
    id: str
    label: str
    suffix: str                                   # the file: <channel><suffix>
    generate: Callable[..., str]
    options: dict = field(default_factory=dict)   # name -> (label, default)
    description: str = ""


def _ax(spec, source: str, options: dict) -> str:
    from studio.fieldbus import st_export

    return st_export.generate(spec, source, options.get("namespace") or None,
                              int(options.get("max_payload") or st_export.PLC_MAX_PAYLOAD))


def _ax_tests(spec, source: str, options: dict) -> str:
    from studio.fieldbus import st_export

    return st_export.generate_vectors(spec, source, options.get("namespace") or None)


GENERATORS: dict[str, Generator] = {g.id: g for g in [
    Generator("ax", "SIMATIC AX (structured text)", ".st", _ax,
              {"namespace": ("namespace", ""), "max_payload": ("max payload (bytes)", 4096)},
              "the channel's Inputs and Outputs STRUCTs, DeserializeFromBytes / SerializeToBytes, FieldbusContract; "
              "namespace default Fieldbus.<channel>"),
    Generator("ax_tests", "SIMATIC AX: AxUnit golden vectors", "_test.st", _ax_tests, {"namespace": ("namespace", "")},
              "tests: the gateway's bytes read as sample values; sample outputs serialize to the gateway's bytes"),
]}


def listing() -> list[dict]:
    return [{"id": g.id, "label": g.label, "suffix": g.suffix, "description": g.description,
             "options": {k: {"label": l, "default": d} for k, (l, d) in g.options.items()}} for g in GENERATORS.values()]
