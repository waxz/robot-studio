# Robot Studio

A local web application to inspect, check and analyse robot models, and to build simulation scenes with them. It
loads URDF and xacro robots straight from ROS description packages (no ROS needed), moves their joints with a
collision check, checks their physical properties, analyses their kinematics (Jacobians, singularities, IK, the
operating space), and with MuJoCo or Isaac Sim installed adds physics. Everything runs in your browser from one
Python process; `studio check` does the model checks from the command line.

![Six arms in one world: the robot bar, the explorer tree and a link's details](docs/images/overview.jpg)

```bash
uv venv --python 3.12 ~/.venv-studio && uv pip install --python ~/.venv-studio/bin/python -e ".[dev,visual]"
~/.venv-studio/bin/studio serve examples          # then open http://127.0.0.1:8090
```

## What it does

### Explore a robot

The tree of links and joints of every robot (props and generated shapes too), the details of the selected one (mass,
inertia, centre of mass, world pose; a joint's type, axis and limits), with links to its parent and children. Click a
part in the 3D view to select it; the robot bar above the tabs is shared by Explore, Checks and Kinematics.

Move a joint with its slider, or drag its handle in the 3D view: a move handle on a lever beside the joint, so the
joint follows the angle you sweep around its axis. With the collision check on, a move stops at the first new
contact and the two parts turn red; "Free range" sweeps the joint to both limits. "Drag mode" keeps the selection
while you work in the 3D view.

![A joint's drag handle and its details](docs/images/joint_handle.jpg)

### Physics (MuJoCo, Isaac Sim)

Play, pause and step the simulation, with gravity and, as a controller, a PD hold on every joint (kp, kd); moving a
joint while it runs sets that joint's target. Contacts are drawn and counted. Pick the simulator per project:
Built-in (plain Python, no physics), MuJoCo or Isaac Sim (PhysX).

Playing is locked to the wall clock, so a controller running beside it (a PLC) sees simulated seconds as real ones:
choose the speed (0.1x to 8x, or as fast as it goes) and the bar shows the speed it really runs at, how far the
simulated time is behind the clock, and the slips (when the computer could not keep up and the schedule restarted).
A slow frame is made up in the next ones, so 1x stays at 1x on average (0.999x on the 240-parcel long line).

![ANYmal D after 3 s of MuJoCo, joints held, standing on 4 contacts](docs/images/physics.jpg)

### Check a model

The Checks tab, step by step, for one robot or all of them:

1. **Mass and density**: each link's mass, the volume of its geometry and the density (a link heavier than any metal
   is an error; one far too light is a note), centre of mass inside its geometry.
2. **Inertia**: valid, and compared with a uniform solid of the link's own shape and mass (a factor of 10 is usually
   a unit error).
3. **Static joint torques**: what each joint must hold against gravity at the current pose, against its effort limit.
4. **Joint limits**: limits, current value and margin, soft limits, effort and velocity, and the contact-free range
   at this pose.
5. **Mirror symmetry** (optional): pairs links across a plane and compares them.

![Checks: mass, density and inertia of ANYmal D](docs/images/checks.jpg)

![Checks: joint torques and joint limits with contact-free ranges (UR5e)](docs/images/checks_limits.jpg)

### Kinematics and the arm's design

Degrees of freedom, the Jacobian of any link (heatmap, singular values, rank, manipulability, condition number,
singularities and the directions they lose), Pinocchio's gravity torques, and the **arm design**: every joint axis
as a line (parallel, intersecting, offsets), the DH parameters read from the geometry, the wrist (spherical or
offset), and whether the IK has a closed form. "Axis lines" draws them in the 3D view.

![Arm design of the FANUC CRX-10iA: offset wrist, axis lines](docs/images/arm_design.jpg)

### Inverse kinematics, with your own solvers

Pick a solver: the built-in numerical one (damped least squares), every analytical solution (closed form, or the
1-D search for the FANUC CRX), the examples, or your own file in the workspace's `ik_solvers/` folder. Type a
target or drag it in the 3D view; every solution is checked against Pinocchio and listed with its configuration
(front/back, elbow up/down, wrist flip), its error and whether it is within the limits.

![Every analytical solution of the KUKA KR 6 for a target, the 3D target](docs/images/ik_solutions.jpg)

"New solver..." copies an example into your workspace: edit `solve(problem)`, save (it is reloaded), then "Solve and
move" or "Benchmark" (30 random reachable targets). You see the time, the error, what your solver printed, and any
traceback. How to design a solver from the robot's geometry: [docs/ik_solver_guide.md](docs/ik_solver_guide.md).

![Your own solver: the damped-least-squares example, a benchmark and its output](docs/images/ik_custom.jpg)

### Operating space and arm comparison

Where the arm can reach: every joint sampled over its limits, collision-free configurations kept, the J5 axis centre
(as in the makers' catalogues) or the tool, shown in 3D, from the side and from above, with the reach, height and
volume. For the FANUC LR Mate 200iD the reach figures equal its catalogue's (717 mm in front, 617 behind, 997 mm up,
277 mm below the base). "Compare arms" runs the same IK benchmark on every arm in the world.

![The operating space of the FANUC LR Mate 200iD](docs/images/operating_space.jpg)

![Six arms compared: layout, closed form, analytical against numerical IK](docs/images/compare_arms.jpg)

### Factory layouts and equipment

Put a plant's floor plan on the floor: a DXF drawing (DWG through the ODA File Converter), its units read from the
file, blocks expanded, dimensions and hatches left out, each layer shown or hidden. Layers given a height become walls
and fences that the collision check and the physics see. The drawing's block references are placement points: one
click moves a robot onto a robot base drawn in the plan, turned the way the block is.

![A DXF floor plan: walls and the cell fence from its layers, its blocks as placement points](docs/images/layout.jpg)

Conveyor equipment is generated from a few numbers, as in plc_simulator: belt and roller conveyors, a pusher
diverter, a wheel sorter and an elevator, the belt top at 0.75 m. Change a number in the Designer tab and the parts
follow. `examples/factory_layout` has both: the drawing comes from `tools/make_example_layout.py`.
An operator's control panel (push buttons and lamps, named and counted as you like) stands beside the line. To add a
kind of device of your own (its parameters, simulation, 3D view, forms and fieldbus signals): [docs/new_device_guide.md](docs/new_device_guide.md).

![Generated equipment: a belt, a pusher diverter and an elevator, and the elevator's numbers](docs/images/equipment.jpg)

Belts come straight, curved, or of any outline: a polygon belt (its corners, the direction it carries along one of
its edges, guide rails on the edges you choose) is the triangular merge piece where a side induction meets the main
line flush, or the wedge after a wheel sorter.

The Designer tab manages the robots, the equipment and the layout. In View mode it lists them by kind (robots,
conveyors, sources and chutes, sensors, shapes, layouts) with a form for the one selected: its position (typed,
dragged with the handle, or "Move to a click"), a robot's base (fixed to the world, or floating), an equipment's
numbers. Sketch and Place lay a line out in the 3D view, like a CAD tool, with Top, Front, Side, Iso, Fit and Focus
(the selection) views, in the bar under Play on every tab, beside the view lock. While sketching or placing the view is locked: no rotating, while clicks, panning (right
button) and zooming still work. Leaving the tab ends Sketch and Place, so clicks select again everywhere else.

- Sketch: lines (a chain), rectangles (two corners, the sides at an angle you set, or three points: a side's
  direction and length, then the width), circles, arcs; trim (the piece between crossings), extend (to the next line
  or arc), erase. Sketches are kept in the project (several; the tools draw into the active one), and their lines and
  arcs are listed to select (in the list or with Select in the 3D view), edit by their numbers, or delete. Walls
  stand on what you choose: the selected line (a wall) or arc (a curved wall), or every line and arc of a sketch, at
  a height and thickness, as elements (one undo step); Place → Wall or Curved wall works from the sketch too. DXF
  floor plans are imported here, picked in a folder browser or uploaded from the computer the browser runs on
  (either way kept in the project's drawings/ folder when they come from elsewhere). Right after an import a dialog
  shows the whole drawing (zoom with the slider or the wheel, pan with the right button): drag a rectangle over the
  part to keep (or type it), check the units, and set where it goes
  (the crop's lower-left corner) and its turn, or pick the spot in the 3D view; "Crop and place…" on the drawing
  opens it again later.
- Copy and paste: Ctrl+C copies the selected element, Ctrl+V (or Duplicate…) shows the copy where you click (R turns
  it 90°), Create or Enter places it, and more clicks place more until Esc. Delete (or Remove) asks first; everything
  undoes with Ctrl+Z.
- Nothing is added at the click: every placement shows a preview first (filled green, with its direction), and
  Create or Enter adds it, Reverse (R) turns it round, Esc drops it; the Place card says what is being placed and
  which click comes next. Undo and redo (Ctrl+Z, Ctrl+Shift+Z) work from the panel and the 3D view.
- Place, by clicks: a conveyor from its start click to its end click (the next one starts where it ended), a polygon
  belt from its corners, a curve from its centre, start and end, the rest where you click (a sensor or source on a
  conveyor turns with it and takes its height). Or from the sketch: a straight conveyor along a line, a curved belt or
  roller along an arc, a polygon belt filling a closed shape (click the edge it carries along), each the way it was
  drawn or reversed. The first click previews it (the sketch line it follows in orange, the conveyor's outline and
  its direction in green); Create, Enter or a second click adds it, R turns it round, Esc drops it.
- Every click snaps to what is switched on: endpoints and block references, ends of equipment, midpoints, centres,
  intersections, a point on a line, alignment (x or y lined up with any of those points or the last one: CAD's object
  tracking, with an orange guide line), polar (15° steps from the last point), the grid (its size set). The snapped
  point follows the pointer live, marked as CAD marks it (a square on an end, a triangle on a midpoint, a circle on
  a centre, an X on a crossing), with a preview of the line, rectangle, circle or arc being drawn. Or type the
  point: `x,y`, `@dx,dy` (from the last point), `length<angle`, or a radius.
- Keys, in the panel or the 3D view: Esc drops the piece in progress and, pressed again, leaves Sketch or Place;
  Enter ends a line chain (or closes a polygon belt); C closes a line chain back to its start (a triangle, any
  outline).
- A sketch line's ends, or an arc's centre, start and end, can be picked in the 3D view (they snap like any click)
  instead of typed. A conveyor drawn from another one takes its height, so a line stays level.
- Where conveyors meet, their side frames are cut back automatically (no frame stands over another conveyor), and
  belts run full length (no seam at a joint).

The Project tab keeps the project's own settings: the file, the name and a description, the simulator, physics, the
controllers, the display options and the mass table. Every element has a note too (its form in the Designer; shown in
Explore). They are what to write instead of YAML comments, which do not survive the studio saving the file: a
hand-written project's comments become its description and notes the first time the studio reads it.

Explore lists robots (links and joints) and equipment (filtered by kind). The details card shows how a part hangs
together: a link's owner robot, parent and children; a joint's parent and child links (and its angle, to set); an
equipment's owner, what it stands on or carries, which conveyors feed it and which it feeds, its trigger sensor and
whether the controller uses it; a conveyor's speed and on/off. "Edit in Designer" opens its form.

![Explore: the equipment by kind, a belt's details: fed by the first belt and both merges, feeding the sorter](docs/images/explore_equipment.jpg)

![The Designer tab: sketch mode, the sketch manager with a line selected (orange) to edit, the top view](docs/images/layout_tab.jpg)

With MuJoCo the line runs. Sources drop parcels (random sizes and masses in a range, every interval, when their area is
clear), conveyors carry them at their motors' speeds (straight and curved belts and rollers, a wheel sorter with a
steer motor per row and a motor per wheel, an elevator's deck), the diverter's pusher and the elevator's carriage
move, IR photo-eyes and laser banners see the parcels, and chutes count them (removing them, or keeping them until
full). Parcels ride the conveyors the way plc_simulator's kinematic traction does: they take the surface's speed,
turn with a curve and stay upright, while falling, stacking and pushing are MuJoCo's physics. Select any of it in
Explore to see its motors and counts live and to command it (speed, run and stop, push, go to a level, steer a row,
and how it carries: its traction model, the time a parcel takes to reach its speed, its grip); a card at the top of
Explore shows the parcels out and delivered and clears them or switches the sources. Rollers and belts carry the
same way (rollers are only drawn differently). Chutes count their parcels per minute and per hour. Chutes can have a slide from the conveyor's height,
and a diverter's discharge side (or a wheel sorter's, or any belt's, or gaps in it where conveyors merge) has no frame
in the way. A laser banner mounted on top, over the gap between two conveyors, measures each parcel's length and width.

A project runs a list of controllers, none by default, added from a menu found the way the IK solvers are: the
built-in joint hold (offered when there is a robot: a PD on every robot joint, its kp and kd, with Reset joints;
without it the joints are limp), the project folder's controller files, the workspace's shared `controllers/` and
the generic ones that ship with the studio (`studio/controllers/`: no element ids in them; add one as it is or copy
it into the project). Several run together, in order, each on or off; clicking one shows its details: what it does,
where it comes from, whether it runs, its scans, and its own log (`io.debug`, `io.info`, `io.warn`, `io.error`; its
errors), filtered by level, followed live, and cleared. The examples carry controllers of their own:
`merge_demo/parcel_counter.py` (throughput per gate) and `conveyor_line/stop_when_full.py` (the line stops while its
end chute is full). Changing the hold's gains or
switching it off does not restart the simulation. A line's logic is a Python file whose `step(io)` runs once per
scan (`physics.mujoco.scan`, 4 ms), like a PLC's cycle,
reading sensors and commanding motors (`studio/workers/controls.py` lists what `io` offers and has ready-made blocks:
push on a sensor, steer on a sensor, an elevator cycle, a zipper merge gate, an interlock), each with its own
`io.memory` (`io.ids()` lists the line's equipment, so a controller can work on any line). "New from template"
writes one into the project folder. `examples/conveyor_line` and `examples/merge_demo` run whole
lines.

![The conveyor line running: parcels, sensor beams, the diverter's live state](docs/images/conveyor_line.jpg)

`examples/long_line` is a 113 m loop at 2 m/s with up to 300 parcels from one source, to measure the flow's speed:
`tools/bench_flow.py examples/long_line` runs it without a browser and reports the real-time factor and where each
frame's time goes (the simulation alone: about 3x real time with 170 parcels on w1; the app plays it at 1x).
`tools/bench_plc.py` is the test bed for a PLC beside it: it fills the long line, then plays it in the real app with
the IO bridge and a PLC process and reports the PLC's scan timing and the round trip from a sensor edge to the PLC's
command coming back (8 ms, two 4 ms scans, at 1x and 2x on w1; MuJoCo's own contacts limit it to about 2.8x).
The traction and the bridge's per-scan formatting run in C (`studio/workers/flowkern.c`, compiled with the system's C
compiler on first use into `~/.cache/robot_studio/kernels` and loaded with ctypes); without a compiler, or with
`STUDIO_NO_CKERNEL=1`, the same numpy code runs (slower, the same results).
While playing, the top bar shows the simulation's own cost over the last 2 s: the compute per physics step, the
physics steps per second, and the scan cycle (the PLC's cycle) with the share of its wall-time budget it uses (the
cycle divided by the speed; at 100 % it cannot keep up). On the filled long line one 4 ms cycle costs about 1.2 ms
(MuJoCo 0.75, the scan 0.3, the traction 0.1), about 30 % at 1x. A 1/30 s display frame holds 8 or 9 cycles, so it
is the frame, not the cycle, that takes 10-14 ms. The physics options trade speed for accuracy: `integrator: Euler`
costs about 20 % less per step than `implicitfast` with the same results on a conveyor line (no joint damping;
long_line uses it), `solver: CG` about 13 % less but softer contacts (more tilt), and a larger timestep makes the
scan longer too (the scan is whole steps) and lets parcels sink through each other above 4 ms with implicitfast.
📈 plot next to it opens the last 2 minutes under the bar (speed, cycle budget, compute per step, lag; CSV export).
The lag is how far the simulated time is behind the wall clock: it grows while the budget is over 100 % and shrinks
when it is back under; at 500 ms the clock is given up (a slip). A GPU does not help here: MuJoCo Warp on the RTX
3070 takes 4.1 ms for one step of the full fieldbus_line (the CPU 0.74 ms); it pays off only for many worlds at once.
The browser is off the simulation's cycle: the next frame's steps go to the worker before the last frame is drawn,
so the worker keeps scanning while the app updates the 3D view and the panel (before, it waited up to 7 ms a frame).

Parcels can also come on a pallet and leave on one. A **pallet** (Designer: Place, Pallet) is a loaded pallet: boxes
of one size in layers (every other layer turned when as many fit), held there until a robot's gripper takes one; an
empty pallet is replaced after `refill` seconds (or with Refill in Explore). A **chute** in `keep` mode with
`stack: pallet` stacks each parcel it receives on a pallet in the bin, no robot needed: rows, then layers up to
`stack_height`; it is full at its capacity or when the stack is, and Empty takes the pallet away.

A project's controllers are of two types (Project tab, `controllers:` with `type: inner | external`):

- **inner controllers** run in the simulator's loop, once per scan (MuJoCo; `physics.mujoco.scan`, 4 ms of
  simulated time by default, paced to the wall clock while playing): `step(io)` files and the built-in joint
  hold. They deal with signals: a line's interlocks, and the **IO bridge** (`studio:io_bridge.py`), which forwards
  the simulation's signals (sensors, conveyors, chutes, the boxes on the pallets, the robots) to an external PLC
  every scan and applies the PLC's commands at the next one: a sensor change reaches the PLC and its answer
  acts within two scans (8 ms by default), at any speed the machine keeps up with. The inputs go as a fixed
  binary frame per scan (`studio/bridge_codec.py`): a layout message, sent when the shape changes, names every
  value's slot (`tags`, e.g. `units/eye_lap/edges`), and each scan sends only the numbers (float64) and the parcels'
  positions, so a PLC in C reads `values[slot]` and the Python runner builds a unit's state only when asked
  (about 20 us against 110 us to parse the JSON on the filled long line). `json: 1` in its params sends a JSON
  document per scan instead.
- **external controllers** are standalone processes the studio starts beside the simulation (MuJoCo, the project
  saved), shows (state, command line, their output as a log by level) and stops: Start, Stop, Restart, or switch one
  off, or ■ Stop all (each stays stopped until started again). They keep running through rebuilds and resets and
  re-attach by themselves; a changed entry restarts its process; they stop when another project opens (the panel
  asks first, naming each running one) or when the project does not build, and die with the studio. Three kinds:
  - a **robot program** (`use: studio:robot_program`, `args: --robot arm`): it moves a robot whose `control` is
    `external` (Designer) as a robot controller moves a real one. The simulator only executes its joint commands
    (positions and velocities, at every physics step) and the robot's suction gripper (`grip` takes the box under
    the tool; `tool`: auto finds tool0, tcp, ee_link or flange), and sends the robot's state back after every scan.
    The program takes tasks (pick, place, home, stop), plans them with the Kinematics tab's IK solvers (`--solver`,
    default `num`) and smooth joint-space moves timed in simulated seconds (it pauses with the simulation, keeps up
    at 4x), and streams the joint commands;
  - a **PLC program**: a `step(io)` file (`use: plc.py`), run by `studio.external_controller` with the same `io` as
    an inner controller, through the IO bridge; its `io.robot("arm").request("pick", pos=..., yaw_deg=...)` sends a
    task to that robot's program, `done()` / `failed()` follow it; `io.pallet(id)` lists the boxes on a pallet (what
    a camera would report);
  - **any command** (a C++ driver, ...), with `STUDIO_PROJECT` and `STUDIO_LINK_NS` set.

  A project's external controllers run commands on your machine, so each one starts only after you allow it once in
  the Project tab ("Allow and start", which shows the exact command); the studio remembers it for that project
  (`~/.config/robot_studio/trusted_controllers.json`). The studio's own programs need no approval (the robot program,
  the fieldbus gateway, a PLC mock without a program). A PLC mock running a program file is asked about too (saving
  it in the Fieldbus tab allows it), and so is an inner controller file of the project: Python run in the
  simulation, left out of the build until you "Allow and build" it. Listing the IK solvers reads their files without
  running them. Stop ends the process and everything it started.

The panel's API takes requests only from the studio's own page: a token per session, and checks of the Host and
Origin headers, so another website open in your browser cannot drive the studio, nor frame it. Only a request from
this machine itself (a loopback peer, with no proxy's `X-Forwarded-For` / `Forwarded` / `X-Real-IP` header; on Linux,
a socket of the user the studio runs as, so another account on a shared machine signs in too) skips the sign-in: served on another address (`--host 0.0.0.0`) or behind a proxy, every other request signs in with the access
key (a proxy must pass the browser's Host or a forwarding header; nginx's default sends neither, so add
`proxy_set_header X-Forwarded-For $remote_addr`). The fieldbus gateway (127.0.0.1 unless `host:` says otherwise) has no
sign-in of its own, like a real fieldbus: keep it off networks you do not trust. Its watchdog puts a channel's outputs
to a safe state (conveyors and sources stopped, pushers home) when its PLC disconnects or goes quiet for `watchdog:`
seconds (0.5 by default; docs/fieldbus.md).
Behind a reverse proxy or a tunnel (Cloudflare) that keeps its public host name, add the name to `[server]
allowed_hosts` in studio.toml (or `studio serve --allow-host NAME`): requests by that name must sign in at `/login`
with the access key (`STUDIO_ACCESS_KEY`, `[server] access_key`, or one made at each start and printed), which sets a
cookie. The studio runs commands on its machine (external controllers), so also put the proxy's own access control in
front of a public URL (Cloudflare Access).

They all talk over fastmq shared memory (`studio/robot_link.py`: per robot `state`, `command`, `task`, `status`; the
bridge's `inputs` and `outputs`; JSON messages). The fastmq Python binding goes into the studio's venv and the
MuJoCo worker's (Install, below); without it the scene still runs, with a warning, and an external robot stays where it is. Its subscribers
re-attach by themselves (one may start before its publisher; a publisher that restarts is followed), so any of the
processes can start in any order and restart. With `sync: lockstep` on a robot (and `lockstep: 1` in the IO bridge's
params) the simulator waits each scan for the program's (the PLC's) answer: repeatable runs; `free` (the default)
runs on with the clock.

`examples/pallet_line`: a FANUC CRX-10iA unloads a pallet onto a belt that ends in a stacking chute: the IO bridge
(inner), `plc.py` (the cell's PLC program, external) and the arm's robot program (external), started by the studio:

    ~/.venv-studio/bin/studio serve examples --project pallet_line                       # then Play

![A merge line: two inductions zipper-merging, the wheel deck sorting, the controller's log of measured parcels](docs/images/merge_line.jpg)

**A PLC over TCP (the fieldbus, `studio/fieldbus`).** plc_simulator's protocol: framed TCP (magic `12 34 56 78`,
node id, frame type, length, payload, magic again) carrying raw I/O images, so a PLC reads each signal at a fixed
byte offset with no parser. Each kind of device has its feedback (to the PLC) and its commands (from it):
conveyors (running, speed; run, speed set point), diverters (push), elevators (level), wheel sorters (a steer angle
per row), sources and pallets (on, refill), chutes (full, count; empty), sensors (blocked, count; a laser banner each beam; a top
curtain's measurement). An image packs every single BOOL first (eight to a byte, padded to a byte), then each BOOL
array from a byte of its own (a 16-beam banner: 2 bytes), then the values grouped by type (BYTE, WORD, INT, DWORD, DINT, REAL, LWORD, LREAL), unaligned, the clock last,
little-endian by default (plc_simulator's rule: all single bits first); the line's channel lists its devices kind by
kind. The inner controller
sends the whole line to the gateway (fastmq); the gateway gives each TCP client a channel of its own: a config file
(`fieldbus.yaml`) lists each channel's port and the fields of its input and output images, in its order and under
its names, and the client reads the same file (`studio/fieldbus/tcp.py`: the format; it is all a client needs).
Both ends check the channel's CRC-32 fingerprint when a client connects. The pieces, any order:

    controllers:
      - {use: "studio:fieldbus.py"}                                   # inner: the images, every scan (4 ms)
      - {use: "studio:fieldbus_gateway", type: external, args: "--config fieldbus.yaml"}   # a TCP port per channel
      - {use: "studio:plc_mock", type: external, args: "--config fieldbus.yaml --channel plc --program my_plc.py"}

    # fieldbus.yaml
    channels:
      plc:
        port: 5001
        inputs:  {eye_1: [BIT blocked, DWORD count], clock: [LWORD t_ns, DWORD scan]}
        outputs: {belt_in: [BIT run], clock: [LWORD ack_ns, DWORD scan]}
      panel:                                                          # names of its own
        port: 5002
        inputs:  {EYE: {from: eye_1, fields: ["DWORD parcels = count"]}}

An output belongs to one channel at most; the gateway keeps the others where the line has them (and answers a
client's HOLD with its outputs as they are, its first image: connecting changes nothing). Without `--config` the
gateway serves the whole line on `--port`, and plc_mock without one takes the gateway's layout (LAYOUT_JSON).
`python -m studio.fieldbus.gateway examples/fieldbus_line --write-config all.yaml` writes a config of every signal
to cut down.
`python -m studio.fieldbus.report examples/fieldbus_line` checks the config against the line and writes an I/O map
page beside it (`fieldbus.html`): per channel an assignment list of both images as in TIA Portal (a row per byte, bits 7..0, B, W, DWORD, LWORD; details on hover), each variable's offset, IEC address
(`%IX3.2`, `%QD12`) and type, the simulation's signal behind it, IEC 61131-3 declarations to paste, and the findings
(a signal the line lacks, a value narrowed into a smaller type, an output two channels write); `--check` prints the
findings only and exits 1 on an error. `python -m studio.fieldbus.st_export examples/fieldbus_line --channel plc -o plc.st`
writes the code of the PLC on one channel as SIMATIC AX structured text, as plc_simulator's ax_export does (in
NAMESPACE Fieldbus.plc): a STRUCT per device and the images Inputs and Outputs, `DeserializeFromBytes` / `SerializeToBytes` at the layout's offsets (GetBit / SetBit, System.Serialization),
the port, node, sizes and fingerprints as constants (`--vectors` adds AxUnit golden-vector tests, `--check` fails when the
file is stale); like plc_mock it needs only `tcp.py`. The fieldbus needs MuJoCo: Isaac has no material flow yet (a warning says so).

The wire protocol (frames, the session: layout check, HOLD, cyclic I/O), the image packing and how to use the
generated PLC code: [docs/fieldbus.md](docs/fieldbus.md).

The web UI's **Fieldbus** tab does all of this without editing a file: pick a channel (or add one: name, TCP port,
node, and the PLC program plc_mock runs on it, empty when a PLC of your own connects), tick the signals each
equipment gives it (inputs: what it reads; outputs: what it writes, greyed out when another channel writes them),
set a signal's type and its name on the channel. Sizes, fingerprints and the findings follow as you go; "Open I/O
map" opens the report. "Save and restart" writes `fieldbus.yaml`, sets the project's controllers (the gateway on the
file, a plc_mock per channel with a program; the project file is written only when they change) and restarts them.
Under "PLC code" a code generator (`studio/fieldbus/codegen.py`: SIMATIC AX now, more to add there) makes the
selected channel's code (the PLC on that channel): Preview shows it there, and it follows your changes; Download, or
Save to project.

`examples/fieldbus_line` runs these with two clients (`~/.venv-studio/bin/studio serve examples --project
fieldbus_line`, then Play): `plc.py` on the channel "plc" (port 5001) and `unloader.py` on "unloader" (port 5002, the
chute it empties under names of its own); a PLC of your own can connect to a port beside them. Beside the line it has a 120 m loop the PLC keeps
at 200 parcels (4 ms Euler steps, as long_line): at 1x with the gateway and the PLC the cycle uses 45-50 % of its
budget on w1 when the loop is full (peaks near 80 %). A sensor is read only while a parcel is near it and a motor's parts move only when it moves, so idle
equipment costs almost nothing; the rest is MuJoCo's contacts.
`python -m studio.fieldbus.plc_mock examples/fieldbus_line --config fieldbus.yaml --channel plc --print-layout`
prints the channel's offset and PLC type of each signal for the PLC's side. A `my_plc.py` has `step(plc)` with `plc.inputs["eye_1"]["count"]`, `plc.outputs["belt_in"]["run"]
= False`. The PLC copies the inputs' clock into its outputs: at 1x its answer is applied at the next scan (4.0 ms of
simulated time, every scan, measured through fastmq, TCP and a Python PLC). The same frames and layouts connect two
programs without the simulator: a robot cell as a TCP server with its `Robot` channel (start, program, target in;
ready, busy, task done, joints, tool out), a PLC as its client (`studio/fieldbus/tcp.py`, `devices.py`).

### Projects, workspaces and the robot library

A workspace is a folder of projects; switch between them from the project name in the top bar, or create one. The
Designer tab edits the scene (robots, ground, equipment, boxes, spheres, cylinders, capsules, stairs, ramps, walls;
poses, sizes, masses, friction) and the Project tab the simulator and its physics settings, with undo, save and a
move handle in the 3D view.
Robot models live in the workspace's robot library, `robots/`, and projects share them as `asset: lib://NAME`.

![The project switcher](docs/images/projects.jpg)

![Adding a robot from the library](docs/images/library.jpg)

## Install

`tools/setup.sh` installs everything, each simulator in its own venv, and points `studio.toml` at them:

```bash
tools/setup.sh                    # all: cuda, studio, mujoco, isaac
tools/setup.sh studio mujoco      # or only some parts
tools/setup.sh --dry-run          # print the commands, change nothing
tools/setup.sh driver             # what is wrong with the NVIDIA driver, if anything; --fix fixes it
tools/setup.sh mujoco --mujoco 4 --mujoco-venv ~/.venv-mujoco4   # MuJoCo 4 (the default) in a venv of its own
~/.venv-studio/bin/studio doctor --smoke   # then check: starts each simulator once
```

| Part | What | Where |
|---|---|---|
| `cuda` | the CUDA toolkit (nvcc) from NVIDIA's apt repository, matched to the driver; `--driver` also installs Ubuntu's recommended NVIDIA driver (then reboot and run it again) | `/usr/local/cuda` |
| `studio` | the app: viser, Pinocchio, python-fcl, yourdfpy, xacro, EAIK, ezdxf, Playwright | `~/.venv-studio` |
| `mujoco` | MuJoCo 4.1 or newer (about 30 % faster than 3.11 on the conveyor lines), MuJoCo Warp, the mesh loaders, PyTorch for the driver's CUDA (`--no-torch`, `--torch VER`) | `~/.venv-mujoco` |
| `isaac` | Isaac Sim 6.2 with urdf-usd-converter and PyTorch 2.11 (`--isaacsim`, `--isaac-torch`); asks you to accept the NVIDIA Omniverse EULA (`--accept-eula`). Needs an RTX GPU with 8 GB or more and Ubuntu 22.04 or newer; about 25 GB | `~/.venv-isaac-sim` |

It is safe to re-run: existing venvs (`--mujoco-venv`, `--isaac-venv`, `--studio-venv`) are reused and nothing installed
is upgraded; a venv with another MuJoCo major version is left alone (`--upgrade-mujoco` changes it). Every run first
checks the NVIDIA driver: the loaded kernel module, the module on disk for the running kernel and the user-space
libraries must agree. The usual break is an unattended upgrade of the driver while it runs (`nvidia-smi`: "Driver/library
version mismatch"): the fix is a reboot, and `driver --fix` also keeps unattended-upgrades off the driver
(`/etc/apt/apt.conf.d/51robot-studio-nvidia`); a module not built for a new kernel (`dkms autoinstall`), one not
loaded (Secure Boot, nouveau) and a missing driver are told apart too. With a broken driver the GPU parts stop rather
than install CPU-only builds. fastmq (`--fastmq SRC`) goes into the studio and MuJoCo venvs. Keep venvs on a Linux filesystem (ext4), not NTFS. PyTorch and Isaac Sim bring their own CUDA runtime;
the toolkit is only for building CUDA code. `tools/setup.sh --help` lists every option.

By hand, the studio alone (no physics):

```bash
uv venv --python 3.12 ~/.venv-studio
uv pip install --python ~/.venv-studio/bin/python -e ".[dev,visual]"
~/.venv-studio/bin/studio config init                 # writes ~/.config/robot_studio/studio.toml
~/.venv-studio/bin/studio doctor                      # the machine, CUDA, the simulators; add --smoke, --gif, --json
~/.venv-studio/bin/python -m pytest -q
```

External controllers (robot programs, a PLC program; see the material flow above) talk over
[fastmq](https://github.com/waxz/fastmq) shared memory. Its Python binding goes into the studio's venv and the MuJoCo
worker's (it builds with a C++17 compiler and CMake; pybind11 is fetched):

```bash
uv pip install --python ~/.venv-studio/bin/python git+https://github.com/waxz/fastmq   # or a local clone's path
uv pip install --python ~/.venv-mujoco/bin/python git+https://github.com/waxz/fastmq
```

A simulator venv is named in `studio.toml` as `python = ".../bin/python"` under `[simulators.mujoco]` or
`[simulators.isaac]` (Isaac also needs `accept_eula = true`); `studio doctor` lists what it is missing. The worker tests run the
interpreter `studio.toml` names (or `STUDIO_TEST_MUJOCO_PYTHON`).

## Command line

```bash
studio serve examples                                   # a workspace: switch between its projects in the UI
studio serve examples --project industrial_arms         # ... starting with this one (default: the last one used)
studio serve --robot ur.urdf.xacro --arg ur_type:=ur5e --arg name:=ur   # one robot, no project
studio projects examples                                # the projects of a workspace
studio robots examples                                  # its robot library (lib://NAME)
studio check robot.urdf                                 # validate a model, no simulator
studio check ur.urdf.xacro --arg ur_type:=ur5e --arg name:=ur --html report.html --json
studio doctor                                           # check the machine and the simulator environments
```

Open http://127.0.0.1:8090 (one port: the page, its API and the 3D view under /viser/; from another machine
`ssh -L 8090:127.0.0.1:8090 HOST`). ROS packages (`package://`, `$(find ...)`) are found in the model's own repository
or workspace, `ROS_PACKAGE_PATH` / `AMENT_PREFIX_PATH`, the robot library, `--package-path`, or `[ros] package_paths`.

Tools: `tools/vendor_model.py` copies a model from a ROS package or a GitHub repository into a library entry (the
expanded URDF, the meshes it uses, its license); `tools/validate_models.py` checks 14 open-source models from GitHub;
`tools/screenshot.py` takes a picture of the studio without a display; `tools/readme_screenshots.sh` makes the images
above.

## Examples

- `examples/anymal_d`: ANYmal D with the GrandTour Boxi payload (64.49 kg).
- `examples/industrial_arms`: FANUC CRX-10iA and LR Mate 200iD, ABB IRB 1200, KUKA KR 6 R900, Universal Robots
  UR5e and Franka FR3 in one world, each in the same task pose.
- `examples/factory_layout`: a DXF floor plan (24 x 14 m hall, walls, a fenced robot cell) with generated conveyors, a
  diverter, a wheel sorter and an elevator, and two arms placed on the plan's robot bases.
- `examples/conveyor_line`: a running line in MuJoCo: a source, belts, curved belt and rollers, a diverter on a
  photo-eye, a reject chute, a laser banner, an elevator to a second level, a wheel sorter and a chute that fills.
- `examples/merge_demo`: a merge line after plc_simulator's demo: two side inductions with merge gates and triangular
  merge pieces, a measuring light curtain, a wheel sorter with a wedge and a branch, chutes with slides; its logic in
  `controller.py`.
- `examples/pallet_line`: a robot arm unloads a pallet onto a belt; a chute at its end stacks the boxes on a pallet.
  The cell's PLC program and the arm's robot program are external controllers (their own processes); the IO bridge
  is the inner one.
- `examples/fieldbus_line`: conveyor_line run by a PLC over TCP: the fieldbus inner controller, the gateway (a TCP
  port per channel of `fieldbus.yaml`) and two clients run by plc_mock: `plc.py`, the line's logic as a PLC program
  on raw I/O images (edge counters, timers, a photo eye at the lift's deck end), and `unloader.py`, which empties a
  chute on its own channel; and a 120 m loop of 200 parcels. Measured at 1x: every answer
  applied at the next 4 ms scan, 45-50 % of the cycle budget used.
- `examples/robots`: the shared robot library they use.

## Documentation

- [docs/design.md](docs/design.md): the design, every feature, and what was measured.
- [docs/ik_solver_guide.md](docs/ik_solver_guide.md): designing an IK solver, numerical or analytical, from the
  robot's geometry (the industrial spherical wrist, the FANUC CRX's offset wrist, 7-axis arms).
