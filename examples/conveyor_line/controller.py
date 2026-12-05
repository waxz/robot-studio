"""The conveyor line's logic (its PLC program): run once per frame while the simulation plays, after the sensors are
read. What `io` offers, and the blocks used here: studio/workers/controls.py.

- the photo-eye eye_2 picks every second parcel; the diverter pushes it into the reject chute when eye_div
  sees it arrive
- the elevator loads at the bottom, stops belt_2 while it lifts, unloads at the top and comes back
- the eye at the end of the upper curve makes the wheel sorter send every second parcel down the side chute
- the light curtain over the gap after belt_in measures each parcel: its size goes to the log
"""

from studio.workers.controls import DivertOnSensor, ElevatorCycle, SteerOnSensor

LOGIC = [
    DivertOnSensor("diverter_1", "eye_2", every=2, delay=0.5, hold=0.9, confirm="eye_div"),
    ElevatorCycle("lift_1", infeed="belt_2"),
    SteerOnSensor("sorter_1", "eye_3", angle=-35, every=2, delay=0.3, hold=1.8),
]


def step(io):
    for block in LOGIC:
        block.step(io)
    m = io.measured("scan_1")
    if m and m["count"] != io.memory.get("measured"):
        io.memory["measured"] = m["count"]
        io.log(f"parcel {m['count']}: {m['length'] * 1000:.0f} x {m['width'] * 1000:.0f} mm")
        io.note("scan_1", last=f"{m['length'] * 1000:.0f} x {m['width'] * 1000:.0f} mm")
