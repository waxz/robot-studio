"""PLC code generators for the fieldbus channels: each turns the channel specs (studio/fieldbus/tcp.py) into a
source file for one PLC platform. The web UI's Fieldbus tab lists them; add one to GENERATORS (an id, a label, a file
extension, its options and generate(specs, source, options) -> text)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Generator:
    id: str
    label: str
    ext: str
    generate: Callable[..., str]
    options: dict = field(default_factory=dict)   # name -> (label, default)
    description: str = ""


def _ax(specs, source: str, options: dict) -> str:
    from studio.fieldbus import st_export

    return st_export.generate(specs, source, options.get("namespace") or None,
                              int(options.get("max_payload") or st_export.PLC_MAX_PAYLOAD))


def _ax_tests(specs, source: str, options: dict) -> str:
    from studio.fieldbus import st_export

    return st_export.generate_vectors(specs, source, options.get("namespace") or None)


GENERATORS: dict[str, Generator] = {g.id: g for g in [
    Generator("ax", "SIMATIC AX (structured text)", ".st", _ax,
              {"namespace": ("namespace", ""), "max_payload": ("max payload (bytes)", 4096)},
              "STRUCTs per device and image, DeserializeFromBytes / SerializeToBytes, the contract's constants"),
    Generator("ax_tests", "SIMATIC AX: AxUnit golden vectors", ".st", _ax_tests, {"namespace": ("namespace", "")},
              "tests: sample values serialize to the gateway's bytes, and back"),
]}


def listing() -> list[dict]:
    return [{"id": g.id, "label": g.label, "ext": g.ext, "description": g.description,
             "options": {k: {"label": l, "default": d} for k, (l, d) in g.options.items()}} for g in GENERATORS.values()]
