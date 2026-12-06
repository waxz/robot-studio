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
    """The inputs, each part JSON-encoded; the pallets' lists only when their boxes changed (io.memory caches them)."""
    import json

    import numpy as np

    dumps = lambda x: json.dumps(x, separators=(",", ":"))  # noqa: E731
    conveyors = io.ids("belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter",
                       "elevator")
    units = {u: io.state(u) for u in io.ids()}
    cache = io.memory.setdefault("pallet_json", {})
    pallets = []
    for u, st in units.items():
        if st["kind"] == "pallet" or "stacked" in st:
            key = io._pallet_key(u)
            if cache.get(u, (None,))[0] != key:
                cache[u] = (key, dumps(_pallet(io, u)))
            pallets.append(f"{dumps(u)}:{cache[u][1]}")
    robots = {}
    for rid in io.robots():
        r = io.robot(rid)
        robots[rid] = {"joints": r.joints, "tool": r.tool, "holding": r.holding, "connected": r.connected,
                       "status": r.status}
    parcels_on = {c: np.round(io.parcels_on(c), 4).tolist() for c in conveyors}
    return {"t": dumps(round(io.t, 6)), "units": dumps(_round(units)), "pallets": "{" + ",".join(pallets) + "}",
            "parcels_on": dumps(parcels_on), "robots": dumps(_round(robots))}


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
