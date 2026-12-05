"""This conveyor line's logic: its PLC program. The studio runs step(io) once per frame (about 33 ms of simulated
time) while the simulation plays in MuJoCo, after the sensors are read, and reset(io) when it starts over. Edit,
save, then Reload (top bar). Everything `io` offers, and ready-made blocks: studio/workers/controls.py.

Replace the ids below with your elements' ids (Explore lists them).
"""

from studio.workers.controls import DivertOnSensor, ElevatorCycle, RunWhen, SteerOnSensor  # noqa: F401

LOGIC = [
    # DivertOnSensor("diverter_1", "eye_1", every=2, delay=1.0, hold=0.8),
    # SteerOnSensor("sorter_1", "eye_2", angle=-30, every=3, delay=0.3, hold=1.5),
    # ElevatorCycle("lift_1", infeed="belt_2"),
    # RunWhen("belt_out", lambda io: not io.state("chute_1")["full"], "chute_1 not full"),
]


def reset(io):
    for block in LOGIC:
        block.reset(io)


def step(io):
    for block in LOGIC:
        block.step(io)
    # your own logic, for example:
    # if io.new_edges("eye_1"):
    #     io.log("a parcel at eye_1")
    #     io.later(1.5, "belt_2", speed=1.0)
