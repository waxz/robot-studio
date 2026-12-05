"""Counts the parcels every sensor sees and their rate, on any line: each sensor's live block shows its count and
parcels per minute, and the log a line each simulated minute.

An example controller: add it as it is, or copy it into the project and change it.
"""

NAME = "Parcel counter"
DESCRIPTION = "every sensor's parcel count and rate (per minute) in its live block, a log line each minute"


def reset(io):
    io.memory.clear()


def step(io):
    counts = io.memory.setdefault("counts", {})
    for sensor in io.ids("ir_sensor", "laser_banner"):
        n = counts[sensor] = counts.get(sensor, 0) + io.new_edges(sensor)
        rate = 60.0 * n / io.t if io.t > 1.0 else 0.0
        io.note(sensor, parcels=n, per_min=round(rate, 1))
    minute = int(io.t // 60)
    if minute > io.memory.get("minute", 0):
        io.memory["minute"] = minute
        io.log("parcels seen: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
