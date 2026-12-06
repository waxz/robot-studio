"""The line's fieldbus: every scan, the devices' feedback as a raw input image to the fieldbus gateway (a TCP server,
studio/fieldbus/gateway.py) and the PLC's output image back, applied as commands.

An inner controller (once per scan, physics.mujoco.scan: 4 ms by default, paced to the wall clock while playing).
The channel comes from the line's equipment (studio/fieldbus/devices.py: conveyors, diverters, elevators, wheel
sorters, sources, pallets, chutes, sensors; then the clock), the same one a PLC program computes from the project
file. Over fastmq (studio/robot_link.py: topic("fieldbus", "inputs" | "outputs")):

  to the gateway    b"L" + the channel's two layouts (JSON) at the start and once a second; b"I" + the input image
  from the gateway  an output image (raw), the PLC's; the newest one each scan; a command acts when it changes

The PLC copies the inputs' clock (t_ns) into its outputs (ack_ns): the round trip, simulated time from the inputs to
the answer applied, is logged every 10 s of simulated time. Nothing is built while no gateway is there. The gateway
gone after a PLC's outputs came (its process ended): every device to the safe state (devices.safe), as the gateway's
watchdog does for a channel whose PLC is lost.

params: big_endian 1 (the channel's byte order; little-endian by default).
"""

NAME = "Fieldbus (raw I/O images to a TCP gateway)"
DESCRIPTION = "the line's feedback as a raw binary image each scan, to the fieldbus gateway (TCP) and a PLC; its commands back"


def reset(io):
    from studio import robot_link as rl

    close(io)
    m = io.memory
    m["w"] = rl.Writer(rl.topic("fieldbus", "inputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY)
    m["r"] = rl.Reader(rl.topic("fieldbus", "outputs"), rl.BRIDGE_SIZE, rl.BRIDGE_CAPACITY, raw=True)
    m.update(chan=None, last=None, scan=0, layout_at=None, gateway=None, plc=False, rt=[], rt_at=0.0)


def close(io):
    for k in ("w", "r"):
        if io.memory.get(k) is not None:
            io.memory[k].close()
            io.memory[k] = None


def _channel(io, states):
    import json

    from studio.fieldbus.devices import channel_of_states

    m = io.memory
    chan = channel_of_states(states, "BE" if io.params.get("big_endian") else "LE")
    m["chan"] = chan
    m["kinds"] = [(d, k) for d, k, _ in chan.devices]
    m["layout"] = b"L" + json.dumps({"inputs": chan.inputs.describe(), "outputs": chan.outputs.describe()}).encode()
    io.info(f"fieldbus channel: {len(chan.devices)} devices, inputs {chan.inputs.size} B "
            f"({chan.inputs.fingerprint:08X}), outputs {chan.outputs.size} B ({chan.outputs.fingerprint:08X})")


def _safe(io):
    """The gateway is gone: what the PLC last commanded, to the safe state."""
    from studio.fieldbus.devices import KINDS, commands, safe

    m = io.memory
    last, kinds = m["last"], dict(m["kinds"])
    new = {d: safe(KINDS[kinds[d]], b) if kinds.get(d) in KINDS else b for d, b in last.items()}
    for d, b in new.items():
        if d in kinds and kinds[d] in KINDS:
            for c in commands(KINDS[kinds[d]], b, last[d]):
                try:
                    io.command(d, **c)
                except (KeyError, ValueError) as e:
                    io.error(f"fieldbus command {d} {c}: {e}")
    m["last"], m["plc"] = new, False
    io.warn("fieldbus: the gateway is gone: the PLC's outputs to the safe state (stopped, pushers home, sources off)")


def step(io):
    import time

    from studio.fieldbus.devices import commands, feedback

    m = io.memory
    if m.get("w") is None:
        reset(io)
    up = m["r"].connected  # the gateway writes the outputs topic: it is there
    if up != m["gateway"]:
        m["gateway"] = up
        (io.info if up else io.warn)("fieldbus gateway " + ("connected" if up else "not connected"))
        if not up and m["last"]:
            _safe(io)
    if not up:
        return
    ids = m.get("ids")
    if ids is None:
        ids = m["ids"] = io.ids()
    states = {u: io.state(u) for u in ids}
    if m["chan"] is None:
        _channel(io, states)
    chan = m["chan"]
    now = time.monotonic()
    if m["layout_at"] is None or now - m["layout_at"] > 1.0:  # the gateway may have started after this
        m["layout_at"] = now if m["w"].send_json(m["layout"]) else None
    m["scan"] += 1
    vals = {d: feedback(k, states[d]) for d, k in m["kinds"]}
    vals["clock"] = {"t_ns": int(round(io.t * 1e9)), "scan": m["scan"]}
    m["w"].send_json(b"I" + chan.inputs.pack(vals))

    img = None
    for raw in m["r"].drain():
        if len(raw) == chan.outputs.size:
            img = raw
    if img is None:
        return
    new = chan.outputs.unpack(img)
    if not m["plc"]:
        m["plc"] = True
        io.info("fieldbus: a PLC's outputs arrived")
    last = m["last"] or {}
    for d, k in m["kinds"]:
        if d not in new:
            continue
        for c in commands(k, new[d], last.get(d)):
            try:
                io.command(d, **c)
            except (KeyError, ValueError) as e:
                io.error(f"fieldbus command {d} {c}: {e}")
    m["last"] = new
    ack = new["clock"]["ack_ns"]
    if ack:
        m["rt"].append(io.t - ack * 1e-9)
    if io.t - m["rt_at"] >= 10.0 and m["rt"]:
        rt = sorted(m["rt"])
        io.info(f"fieldbus: round trip (inputs -> PLC -> applied) p50 {1e3 * rt[len(rt) // 2]:.1f} ms, "
                f"max {1e3 * rt[-1]:.1f} ms over {len(rt)} scans")
        m["rt"], m["rt_at"] = [], io.t
