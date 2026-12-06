"""Forwards the simulation's signals to an external PLC program and the PLC's outputs back into the simulation.

An inner controller: it runs in the simulator's loop, once per scan (physics.mujoco.scan, 4 ms of simulated time
by default, paced to the wall clock while playing). The PLC is an external controller, a process
of its own (studio/external_controller.py runs a step(io) file there with the same io as an inner controller has).
It is the line's fieldbus:

  inputs  (simulator -> PLC, every scan; fastmq topic studio_plc_inputs, studio/robot_link.py)
          {"t", "units": {id: its live state: speeds, counts, a sensor's beams and edges, a pallet's boxes left ...},
           "pallets": {id: the boxes on it, top first}, "parcels_on": {conveyor id: positions in its frame},
           "robots": {id: {"joints", "tool", "holding", "connected", "status"}}}
  outputs (PLC -> simulator, its answer to each scan's inputs, applied at the next scan; studio_plc_outputs)
          {"ack": the inputs' t, "commands": [{"element": id, ...}: speed, run, push, level, steer, on, empty ...],
           "notes": {id: {name: value}} (shown in Explore)}

params: lockstep 1 waits (up to 1 s) each scan for the PLC's answer to it: repeatable runs, a slow PLC; 0 (the
default) runs on, the PLC's outputs applied when they come.
"""

NAME = "IO bridge (to an external PLC)"
DESCRIPTION = "forwards sensors, conveyors, pallets and robots to an external PLC program each scan, applies its commands"


def _round(x, nd=4):
    t = type(x)  # exact types first: this runs over every unit's and robot's state each scan
    if t is dict:
        return {k: _round(v, nd) for k, v in x.items()}
    if t is float:
        return round(x, nd)
    if t is list or t is tuple:
        return [_round(v, nd) for v in x]
    if isinstance(x, float):  # numpy's
        return round(float(x), nd)
    return x


def reset(io):
    from studio import robot_link as rl

    close(io)
    io.memory["inputs"] = rl.Writer(rl.topic(rl.BRIDGE, "inputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY)
    io.memory["outputs"] = rl.Reader(rl.topic(rl.BRIDGE, "outputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY)
    io.memory["plc"] = None


def close(io):
    for k in ("inputs", "outputs"):
        if io.memory.get(k) is not None:
            io.memory[k].close()
            io.memory[k] = None


def _pallet(io, eid: str) -> list[dict]:
    """io.pallet(eid), rounded as arrays (a pallet has dozens of boxes and is sent every scan)."""
    ids, pos, top, yaw, size = io._pallet_rows(eid)
    return [{"id": k, "pos": p, "top": t, "yaw_deg": y, "size": s}
            for k, p, t, y, s in zip(ids, pos.round(4).tolist(), top.round(4).tolist(), yaw.round(4).tolist(),
                                     size.round(4).tolist())]


def _parts(io) -> dict:
    """The inputs, each part JSON-encoded: a unit's state again only when it changed, a pallet's boxes only when they
    moved (io.memory keeps the encoded parts), the parcels on the conveyors formatted from arrays (in C when the
    flow's kernel is there, studio/workers/ckernel.py)."""
    import json

    import numpy as np

    from studio.workers import ckernel

    dumps = lambda x: json.dumps(x, separators=(",", ":"))  # noqa: E731
    mem = io.memory
    conveyors = mem.get("conveyors")
    if conveyors is None:  # the line's equipment is fixed for a build (the bridge is loaded again with it)
        conveyors = mem["conveyors"] = io.ids("belt", "roller", "curved_belt", "curved_roller", "polygon_belt",
                                              "diverter", "wheel_sorter", "elevator")
        mem["unit_ids"] = io.ids()
    ucache = mem.setdefault("unit_json", {})
    units, pallet_ids = [], []
    for u in mem["unit_ids"]:
        st = io.state(u)
        hit = ucache.get(u)
        if hit is None or hit[0] != st:
            hit = ucache[u] = (st, dumps(u) + ":" + dumps(_round(st)))
        units.append(hit[1])
        if st["kind"] == "pallet" or "stacked" in st:
            pallet_ids.append(u)
    pcache = mem.setdefault("pallet_json", {})
    pallets = []
    for u in pallet_ids:
        key = io._pallet_key(u)
        if pcache.get(u, (None,))[0] != key:
            pcache[u] = (key, dumps(_pallet(io, u)))
        pallets.append(f"{dumps(u)}:{pcache[u][1]}")
    robots = {}
    for rid in io.robots():
        r = io.robot(rid)
        robots[rid] = {"joints": r.joints, "tool": r.tool, "holding": r.holding, "connected": r.connected,
                       "status": r.status}
    texts = io._parcels_on_json(conveyors)  # all in one C call
    if texts is None:
        texts = []
        for c in conveyors:
            a = io._parcels_on_array(c)
            txt = ckernel.json_rows(a, 4) if len(a) else "[]"
            texts.append(txt if txt is not None else dumps(np.round(a, 4).tolist()))
    names = mem.get("conveyor_keys") or mem.setdefault("conveyor_keys", [dumps(c) + ":" for c in conveyors])
    on = [k + t for k, t in zip(names, texts)]
    return {"t": dumps(round(io.t, 6)), "units": "{" + ",".join(units) + "}", "pallets": "{" + ",".join(pallets) + "}",
            "parcels_on": "{" + ",".join(on) + "}", "robots": dumps(_round(robots))}


def _encode(parts: dict) -> bytes:
    return ("{" + ",".join(f'"{k}":{v}' for k, v in parts.items()) + "}").encode()


def inputs(io) -> dict:
    """The inputs as the PLC gets them (each scan)."""
    import json

    return json.loads(_encode(_parts(io)))


def apply(io, out: dict) -> None:
    for cmd in out.get("commands") or []:
        cmd = dict(cmd)
        eid = cmd.pop("element", "") or ""
        try:
            io.command(eid, **cmd)
        except (KeyError, ValueError) as e:
            io.error(f"PLC command {eid or '(line)'} {cmd}: {e}")
    for eid, values in (out.get("notes") or {}).items():
        try:
            io.note(eid, **values)
        except KeyError:
            pass


def step(io):
    import time

    m = io.memory
    if m.get("inputs") is None:
        reset(io)
    if m["outputs"].connected:  # a PLC there (its outputs topic comes first, external_controller.py): build and send
        m["inputs"].send_json(_encode(_parts(io)))  # the inputs; without one a scan costs nothing
    outs = m["outputs"].drain()
    if io.params.get("lockstep") and m["outputs"].connected:
        end = time.monotonic() + 1.0
        while not any(float(o.get("ack", -1)) >= io.t - 1e-9 for o in outs) and time.monotonic() < end:
            o = m["outputs"].receive(timeout=0.05)
            if o is not None:
                outs.append(o)
    connected = m["outputs"].connected
    if connected != m.get("plc"):
        m["plc"] = connected
        (io.info if connected else io.warn)("external PLC " + ("connected" if connected else "not connected"))
    for o in outs:
        apply(io, o)
