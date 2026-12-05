"""The merge line's logic (its PLC program), once per frame while it plays. What io offers, and the blocks:
studio/workers/controls.py.

- each side induction stops while a parcel waits at its gate eye and the main belt is busy where the induction joins
  it (zipper merging: no collisions in the merge)
- the wheel deck sends every second parcel the sort eye sees down the branch; the rest go straight on
- the light curtain after the first belt measures each parcel: its size goes to the log
"""

from studio.workers.controls import MergeGate, SteerOnSensor

LOGIC = [
    MergeGate("gate_left", ["ind_left"], "main", merge_at=1.5),
    MergeGate("gate_right", ["ind_right"], "main", merge_at=3.5),
    SteerOnSensor("sorter", "eye_sort", angle=-30, every=2, delay=0.1, hold=0.9),
]


def step(io):
    for block in LOGIC:
        block.step(io)
    m = io.measured("scan")
    if m and m["count"] != io.memory.get("measured"):
        io.memory["measured"] = m["count"]
        io.log(f"parcel {m['count']}: {m['length'] * 1000:.0f} x {m['width'] * 1000:.0f} mm")
