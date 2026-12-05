"""Forwards the simulation's signals to an external PLC program and the PLC's outputs back into the simulation.

An inner controller: it runs in the simulator's loop, once per frame. The PLC is an external controller, a process
of its own (studio/external_controller.py runs a step(io) file there with the same io as an inner controller has).
It is the line's fieldbus:

  inputs  (simulator -> PLC, every frame; fastmq topic studio_plc_inputs, studio/robot_link.py)
          {"t", "units": {id: its live state: speeds, counts, a sensor's beams and edges, a pallet's boxes left ...},
           "pallets": {id: the boxes on it, top first}, "parcels_on": {conveyor id: positions in its frame},
           "robots": {id: {"joints", "tool", "holding", "connected", "status"}}}
  outputs (PLC -> simulator, its answer to each frame; studio_plc_outputs)
          {"ack": the inputs' t, "commands": [{"element": id, ...}: speed, run, push, level, steer, on, empty ...],
           "notes": {id: {name: value}} (shown in Explore)}

params: lockstep 1 waits (up to 1 s) each frame for the PLC's answer to it: repeatable runs, a slow PLC; 0 (the
default) runs on, the PLC's outputs applied when they come.
"""

NAME = "IO bridge (to an external PLC)"
DESCRIPTION = "forwards sensors, conveyors, pallets and robots to an external PLC program each frame, applies its commands"


def _round(x, nd=4):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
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


def inputs(io) -> dict:
    conveyors = io.ids("belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter",
                       "elevator")
    units = {u: io.state(u) for u in io.ids()}
    pallets = {u: io.pallet(u) for u, st in units.items() if st["kind"] == "pallet" or "stacked" in st}
    robots = {}
    for rid in io.robots():
        r = io.robot(rid)
        robots[rid] = {"joints": r.joints, "tool": r.tool, "holding": r.holding, "connected": r.connected,
                       "status": r.status}
    return _round({"t": io.t, "units": units, "pallets": pallets, "parcels_on": {c: io.parcels_on(c) for c in conveyors},
                   "robots": robots})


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
        m["inputs"].send(inputs(io))  # the inputs; without one this frame costs nothing (a fifth of a pallet frame)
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
