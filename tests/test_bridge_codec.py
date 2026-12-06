"""The IO bridge's binary format (studio/bridge_codec.py): a frame decodes to the inputs it was made from."""

import numpy as np

from studio.bridge_codec import Decoder, Encoder, LAYOUT


def _blocks(enc, units, robots=None, pallets=None):
    out = []
    for sec, d in (("units", units), ("pallets", pallets or {}), ("robots", robots or {})):
        for k, v in d.items():
            out.append(((sec, k), *enc.block((sec, k), v)))
    return out


def test_a_frame_decodes_to_its_inputs_and_a_new_shape_sends_a_new_layout():
    units = {"belt": {"kind": "belt", "speed": 0.5, "set": 0.5, "run": True, "traction": "kinematic", "grip": 1},
             "eye": {"kind": "ir_sensor", "blocked": False, "beams": [False, True], "edges": 3},
             "ws": {"kind": "wheel_sorter", "steer": [0.0, 1.5], "wheels": [[1.0, 2.0], [3.0, 4.0]]},
             "chute": {"kind": "chute", "stats": {"total": 4, "per_min": 2.5}, "refill_in": None}}
    robots = {"arm": {"joints": {"j1": 0.1, "j2": -0.2}, "tool": {"pos": [1.0, 2.0, 3.0], "quat": [1.0, 0, 0, 0]},
                      "holding": False, "status": {"state": "idle", "id": 7}}}
    pallets = {"p": [{"id": "p/box0", "pos": np.array([0.1, 0.2, 0.3]), "yaw_deg": np.float64(90.0)}]}
    enc, dec = Encoder(), Decoder()
    counts, rows = np.array([2, 0], np.int32), np.array([[0.1, 0.0, 0.2], [0.5, 0.01, 0.2]])
    changed, raw = enc.encode(1.25, _blocks(enc, units, robots, pallets), ["belt", "ws"], counts, rows)
    assert changed and enc.layout.startswith(b"{") and LAYOUT.encode() in enc.layout
    assert dec.feed(raw) is None and dec.missing == 1  # no layout yet
    assert dec.feed(enc.layout) is None
    fr = dec.feed(raw)
    assert fr.t == 1.25
    assert fr.get("units")["eye"] == units["eye"] and type(fr.get("units")["eye"]["edges"]) is int
    assert fr.to_dict() == {"t": 1.25, "units": units, "robots": robots, "parcels_on": {"belt": rows.tolist(), "ws": []},
                            "pallets": {"p": [{"id": "p/box0", "pos": [0.1, 0.2, 0.3], "yaw_deg": 90.0}]}}
    assert fr.value("units/eye/edges") == 3 and fr.value("units/ws/wheels").tolist() == [1.0, 2.0, 3.0, 4.0]
    assert fr.parcels_on("belt").shape == (2, 3) and fr.parcels_on("nope").shape == (0, 3)
    assert dec.feed(b'{"t": 2.0}') == {"t": 2.0}  # the bridge's json format passes through

    units = {**units, "belt": {**units["belt"], "speed": 0.25}}  # numbers change: the same layout (fresh dicts, as
    # the flow's state() gives: the encoder keeps the last value of each block to compare)
    changed, raw = enc.encode(1.5, _blocks(enc, units, robots, pallets), ["belt", "ws"], counts, rows)
    assert not changed and dec.feed(raw).get("units")["belt"]["speed"] == 0.25
    units = {**units, "eye": {**units["eye"], "notes": {"ack": 3, "who": "plc"}}}  # a note: a new layout, the old frames still read
    changed, raw2 = enc.encode(1.75, _blocks(enc, units, robots, pallets), ["belt", "ws"], counts, rows)
    assert changed and dec.feed(raw2) is None
    dec.feed(enc.layout)
    assert dec.feed(raw2).get("units")["eye"]["notes"] == {"ack": 3, "who": "plc"}
    assert dec.feed(raw).get("units")["belt"]["speed"] == 0.25
    assert Decoder().feed(enc.layout) is None
