"""The fieldbus line's second TCP client, run by studio:plc_mock on the channel "unloader" (fieldbus.yaml, port 5002):
whoever empties chute_out, with names of its own (CHUTE/full, CHUTE/parcels, CHUTE/empty: the simulation's
chute_out/full, chute_out/count, chute_out/empty). It empties the chute once it has been full for 5 s; the line's
PLC (plc.py) stops the source while it is full.
"""

WAIT = 5.0   # s full before it is emptied


def reset(plc):
    plc.memory.update(full_at=None)
    plc.log("unloader started: CHUTE emptied 5 s after it is full")


def step(plc):
    i, o, m = plc.inputs["CHUTE"], plc.outputs["CHUTE"], plc.memory
    if not i["full"]:
        m["full_at"] = None
    elif m["full_at"] is None:
        m["full_at"] = plc.t
    empty = m["full_at"] is not None and plc.t - m["full_at"] >= WAIT
    if empty and not o["empty"]:
        plc.log(f"CHUTE full ({i['parcels']} parcels): emptied")
    o["empty"] = empty
