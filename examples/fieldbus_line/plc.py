"""The fieldbus line's PLC program, run by studio:plc_mock (a TCP client of the simulation's fieldbus gateway, the
channel "plc" of fieldbus.yaml: port 5001, the signals it lists) on each input image. It sees only what a PLC would: plc.inputs[device][field] (the feedback image: bits, levels, sizes) and
writes plc.outputs[device][field] (the command image, kept from cycle to cycle). No parcel positions, no notes: the
same line logic as examples/conveyor_line/controller.py, written as a PLC writes it, with edge counters and timers.
The channel carries only what this program reads (fieldbus.yaml): a photo eye's beam bit, not its parcel count; a
parcel is a rising edge of the beam (an R_TRIG), as in the PLC's own code.

- the photo eye eye_2 picks every second parcel; diverter_1 pushes it into the reject chute when eye_div sees it
  arrive (a queue of decisions between the two eyes, as parcels may queue there)
- lift_1 loads at the bottom until eye_lift sees the parcel at its deck end, stops belt_2 and lifts to the top,
  unloads, and comes back down when its deck has been empty for a while
- eye_3 at the end of the upper curve makes the wheel sorter send every second parcel down the side chute
- the light curtain scan_1 measures each parcel: its size goes to the log
- chute_out keeps parcels: while it is full, source_1 stops (unloader.py, on its own channel, empties it)
- the loop (a long_line beside it): loop_src on while fewer than LOOP_FILL of its parcels are out; eye_loop's count
"""

TOP = 1             # lift_1's top level (levels: 2)
SETTLE = 0.8        # s the deck stays empty before the lift goes down
LOOP_FILL = 200     # parcels kept on the loop


def rising(plc, eye: str) -> int:
    """1 when a parcel reaches a photo eye in this cycle: its beam's rising edge (an R_TRIG on blocked; a beam already
    blocked at the first cycle is not an edge)."""
    b = bool(plc.inputs[eye]["blocked"])
    was = plc.memory.setdefault("beams", {}).get(eye, b)
    plc.memory["beams"][eye] = b
    return int(b and not was)


def timer(plc, name: str, seconds: float, start: bool) -> bool:
    """An on-delay timer (TON): True once `start` has been true for `seconds`."""
    t0 = plc.memory.setdefault("ton", {})
    if not start:
        t0.pop(name, None)
        return False
    t0.setdefault(name, plc.t)
    return plc.t - t0[name] >= seconds


def pulse(plc, name: str, after: float, hold: float) -> None:
    """Queue an output pulse: on `after` s from now, off `hold` s later."""
    plc.memory.setdefault("pulses", []).append((name, plc.t + after, plc.t + after + hold))


def pulses_active(plc, name: str) -> bool:
    keep, on = [], False
    for n, t_on, t_off in plc.memory.get("pulses", []):
        if plc.t < t_off:
            keep.append((n, t_on, t_off))
            on = on or (n == name and plc.t >= t_on)
    plc.memory["pulses"] = keep
    return on


def reset(plc):
    plc.memory.update(trace=False, seen2=0, queue=[], pushes=0, seen3=0, phase="load", measured=None)
    plc.log("PLC program started: diverter, lift, sorter, measuring, source")


def step(plc):
    i, o, m = plc.inputs, plc.outputs, plc.memory

    # diverter: every second parcel on eye_2, pushed when eye_div sees it (0.5 s after, for 0.9 s)
    for _ in range(rising(plc, "eye_2")):
        m["seen2"] += 1
        m["queue"].append(m["seen2"] % 2 == 0)
    for _ in range(rising(plc, "eye_div")):
        if m["queue"] and m["queue"].pop(0):
            pulse(plc, "push", 0.5, 0.9)
            m["pushes"] += 1
    o["diverter_1"]["push"] = pulses_active(plc, "push")

    # lift: load -> lift -> unload -> lower
    lift = i["lift_1"]
    at_bottom, at_top = abs(lift["level"]) < 0.005, abs(lift["level"] - TOP) < 0.005
    phase = m["phase"]
    if phase == "load":
        o["lift_1"].update(level=0, run=at_bottom)
        o["belt_2"]["run"] = True
        if at_bottom and i["eye_lift"]["blocked"]:
            phase = "lift"
    if phase == "lift":
        o["lift_1"].update(level=TOP, run=False)
        o["belt_2"]["run"] = False
        if at_top:
            phase = "unload"
    if phase == "unload":
        o["lift_1"]["run"] = True
        if timer(plc, "deck_empty", SETTLE, lift["on_deck"] == 0):
            phase = "lower"
    if phase == "lower":
        o["lift_1"].update(level=0, run=False)
        if at_bottom:
            phase = "load"
    if phase != m["phase"]:
        m["phase"] = phase
        if plc.memory.get("trace"):  # trace=True in reset(): each phase in the log
            plc.log(f"lift_1: {phase} (level {lift['level']:.2f}, on deck {lift['on_deck']})")

    # wheel sorter: every second parcel on eye_3 to the side, 0.3 s after, for 1.8 s
    for _ in range(rising(plc, "eye_3")):
        m["seen3"] += 1
        if m["seen3"] % 2 == 0:
            pulse(plc, "steer", 0.3, 1.8)
    angle = -35.0 if pulses_active(plc, "steer") else 0.0
    o["sorter_1"]["steer"] = [angle] * len(o["sorter_1"]["steer"])

    # the light curtain's measurement
    s = i["scan_1"]
    if s["measured"] and s["measured"] != m["measured"]:
        m["measured"] = s["measured"]
        plc.log(f"parcel {s['measured']}: {s['length'] * 1000:.0f} x {s['width'] * 1000:.0f} mm")

    # the loop: keep about LOOP_FILL parcels on it; count them passing eye_loop (a lap counter, logged each minute)
    o["loop_src"]["on"] = i["loop_src"]["active"] < LOOP_FILL
    m["laps"] = m.get("laps", 0) + rising(plc, "eye_loop")
    if plc.t - m.setdefault("lap_t", plc.t) >= 60.0:
        plc.log(f"loop: {i['loop_src']['active']} parcels out, {m['laps']} passed eye_loop in the last minute")
        m["lap_t"], m["laps"] = plc.t, 0

    # chute_out full: the source stops until it is emptied (by the unloader, on its own channel)
    o["source_1"]["on"] = not i["chute_out"]["full"]
