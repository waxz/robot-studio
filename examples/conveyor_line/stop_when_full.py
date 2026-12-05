"""This line's end guard: chute_out keeps its parcels and is full at 8. While it is full the whole line stops (the
source and every conveyor); once it is emptied (its Empty button in Explore) the line runs again.

Add it in the Project tab (Controllers, + Add controller: This project), next to controller.py.
"""

NAME = "Stop when chute_out is full"
DESCRIPTION = "the source and every conveyor stop while chute_out is full, and run again once it is emptied"

CHUTE = "chute_out"
SOURCES = ["source_1"]
CONVEYORS = ["belt_in", "curve_1", "roller_1", "diverter_1", "belt_2", "lift_1", "belt_up", "curve_2", "sorter_1",
             "belt_out"]


def reset(io):
    io.memory["stopped"] = False


def step(io):
    state = io.state(CHUTE)
    io.note(CHUTE, guard="line stopped" if io.memory.get("stopped") else f"{state['inside']} of {state['capacity']}")
    if state["full"] and not io.memory.get("stopped"):
        io.memory["stopped"] = True
        for eid in CONVEYORS:
            io.command(eid, run=False)
        for eid in SOURCES:
            io.command(eid, on=False)
        io.warn(f"{CHUTE} is full: the line stopped (empty it to go on)")
    elif not state["full"] and io.memory.get("stopped"):
        io.memory["stopped"] = False
        for eid in CONVEYORS:
            io.command(eid, run=True)
        for eid in SOURCES:
            io.command(eid, on=True)
        io.info(f"{CHUTE} emptied: the line runs again")
