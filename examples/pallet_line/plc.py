"""The pallet cell's PLC program: an external controller, a process of its own beside the simulation (the studio
starts it: Project tab, External controllers; by hand: python -m studio.external_controller plc.py --project .).

It reads the simulation through the IO bridge (the inner controller studio:io_bridge.py forwards the signals every
frame) and asks the robot's program (another external controller: studio.robot_program --robot arm) for a pick or a
place, following its answer, as a PLC asks a robot controller. It never moves the robot itself.

- pick: the top box of pallet_in (io.pallet: what a camera over the pallet would report)
- place: that box 1 m along belt_1, its long side along the travel, once no box is still there
- a failed task is logged and tried again after a pause
"""

ARM, PALLET, BELT = "arm", "pallet_in", "belt_1"
PLACE_AT = 1.0   # m along the belt, on its centre line
CLEAR = 0.5      # m: the place is free when no parcel on the belt is closer than this to it
RETRY = 2.0      # s after a failed task


def place_is_clear(io) -> bool:
    return all(abs(p[0] - PLACE_AT) > CLEAR for p in io.parcels_on(BELT))


def step(io):
    m = io.memory
    arm = io.robot(ARM)
    if not arm.connected:
        if not m.get("waiting"):
            io.warn("waiting for the robot program (external controller: studio:robot_program --robot arm)")
            m["waiting"] = True
        io.note(PALLET, robot="no program")
        return
    if m.get("waiting"):
        io.info("robot program connected")
        m["waiting"] = False
    job = m.get("job")
    if job is not None:  # a task out: follow it
        if arm.done(job):
            m["job"] = None
            if m.get("carrying"):  # a place done
                m["carrying"] = False
                m["placed"] = m.get("placed", 0) + 1
                io.note(PALLET, placed=m["placed"])
            else:  # a pick done: the box is in the gripper
                m["carrying"] = True
        elif arm.failed(job):
            io.error(f"task {job} failed: {arm.status.get('message')}")
            m["job"], m["retry_at"] = None, io.t + RETRY
        return
    if io.t < m.get("retry_at", 0.0) or not arm.idle:
        return
    if m.get("carrying"):
        if not place_is_clear(io):
            io.note(PALLET, robot="waiting: a box is still on the place")
            return
        belt = io.element(BELT)
        top = belt["params"]["height"] + m["box_height"] + 0.005  # the box's top when it stands on the belt
        m["job"] = arm.request("place", pos=io.to_world(BELT, [PLACE_AT, 0.0, top]), yaw_deg=belt["yaw_deg"])
        io.note(PALLET, robot="placing")
        return
    boxes = io.pallet(PALLET)
    if not boxes:
        io.note(PALLET, robot="pallet empty")
        return
    box = boxes[0]
    m["box_height"] = box["size"][2]
    m["job"] = arm.request("pick", pos=box["top"], yaw_deg=box["yaw_deg"])
    io.note(PALLET, robot="picking")
