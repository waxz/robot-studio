# Generic controllers

Controllers that ship with the studio and work on any project, with no element ids written in them. The Project
tab's "+ Add controller" lists them under "Generic (studio)", and a project names one as `use: studio:NAME.py`.

A controller is a Python file with `step(io)` (and optionally `reset(io)`, `NAME`, `DESCRIPTION`); everything `io`
offers is in `studio/workers/controls.py`. `io.ids(*kinds)` lists the line's equipment, so a generic controller finds
what it works on by itself.

A controller written for one line, naming its conveyors and sensors, belongs with that line's project instead (for
example `examples/merge_demo/parcel_counter.py`, `examples/conveyor_line/stop_when_full.py`). The built-in joint hold
is not a file here: it runs inside the physics step.

`io_bridge.py` is the line's fieldbus to an external PLC program: an inner controller (it runs in the simulator's
loop) that forwards every frame's signals to the PLC and applies its commands. The PLC itself is an external
controller (`type: external` in the project): a step(io) file run in its own process by
`studio/external_controller.py`, with the same io (see examples/pallet_line/plc.py).
