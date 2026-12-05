"""This line's throughput: the parcels each gate eye lets into the merge and the sort eye sees, and their rate, in
each sensor's live block; a debug line per parcel and an info line each simulated minute.

Add it in the Project tab (Controllers, + Add controller: This project), next to controller.py.
"""

NAME = "Merge throughput"
DESCRIPTION = "parcels per sensor (both gates, the sort eye) and per minute; a log line each minute"

SENSORS = ["gate_left", "gate_right", "eye_sort"]


def reset(io):
    io.memory.clear()


def step(io):
    counts = io.memory.setdefault("counts", {s: 0 for s in SENSORS})
    for sensor in SENSORS:
        new = io.new_edges(sensor)
        if new:
            counts[sensor] += new
            io.debug(f"{sensor}: parcel {counts[sensor]}")
        rate = 60.0 * counts[sensor] / io.t if io.t > 1.0 else 0.0
        io.note(sensor, parcels=counts[sensor], per_min=round(rate, 1))
    minute = int(io.t // 60)
    if minute > io.memory.get("minute", 0):
        io.memory["minute"] = minute
        io.info(f"minute {minute}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
