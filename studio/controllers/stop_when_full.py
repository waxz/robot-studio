"""Stops the line while a chute is full: when any chute that keeps its parcels reaches its capacity, every conveyor
and source stops; when it is emptied (its Empty button), they run again. Works on any line with "keep" chutes.

An example controller: add it as it is, or copy it into the project and change it.
"""

NAME = "Stop when a chute is full"
DESCRIPTION = "every conveyor and source stops while a keep-mode chute is full, and runs again once it is emptied"

MOVERS = ("belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter", "elevator")


def reset(io):
    io.memory["stopped"] = False


def step(io):
    full = [c for c in io.ids("chute") if io.state(c).get("full")]
    if full and not io.memory.get("stopped"):
        io.memory["stopped"] = True
        for eid in io.ids(*MOVERS):
            io.command(eid, run=False)
        for eid in io.ids("source"):
            io.command(eid, on=False)
        io.log(f"stopped: {', '.join(full)} full")
    elif not full and io.memory.get("stopped"):
        io.memory["stopped"] = False
        for eid in io.ids(*MOVERS):
            io.command(eid, run=True)
        for eid in io.ids("source"):
            io.command(eid, on=True)
        io.log("running again")
    for c in io.ids("chute"):
        io.note(c, line="stopped" if c in full else "running")
