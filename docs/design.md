# Robot Studio: design

Robot Studio is a local web application for robot models and simulation scenes. Python serves the web UI. The core
needs no simulator: it loads URDF and xacro models (ROS packages resolved without ROS), moves joints, checks
collisions and physical properties in plain Python (the built-in backend, section 3.11). A simulator (MuJoCo or Isaac
Sim, one per project) adds physics. A `studio` command-line tool also checks the machine and the installed
software.

Status (2026-12-06): M0, M1 and M2 are done; M3 and M4 are partly done (physics plays in MuJoCo and Isaac,
constraints are not built yet). Beyond the first plan, the studio grew a kinematics workbench (M5), layouts and
generated equipment (M6), a running material flow with controllers (M7) and a CAD-like Designer (M8): section 9
lists what each holds and what is next. 158 tests (`pytest`), MuJoCo ones with `~/.venv-robot`.

History: design agreed on 2026-12-03 (frontend changed to viser the same day); M0 and M1 on 2026-12-03; M2 and the
redesign (the core runs without a simulator, 3.11) on 2026-12-04, with kinematics, the robot library and
workspaces; layouts, equipment, the material flow and the Designer on 2026-12-05 and 2026-12-06.

## 1. Decisions

| # | Decision |
|---|---|
| D1 | One backend per project, set globally in the project file (`simulator: builtin \| mujoco \| isaac`; new projects: `builtin`). Only one worker runs at a time. Changing it restarts the worker. |
| D1b | **The core needs no simulator** (redesign, 3.11): model loading, kinematics, the collision check, the physical-property checks, editing and the web UI are plain Python (numpy, trimesh, yourdfpy, python-fcl, xacro). Simulators are optional backends for physics and their own asset formats (MJCF, USD). `studio check` validates models from the command line. |
| D1c | Robot models are ROS description packages: `package://`, `$(find)` and xacro are resolved by the studio, without ROS, and every backend receives the same prepared URDF (absolute paths). |
| D2 | Each simulator runs in a **worker process** inside its own Python environment. MuJoCo and Isaac Sim cannot share a process: Isaac needs its own Python, the Kit runtime and a EULA, and on w1 it has a separate venv (`~/.venv-isaac`). The web server stays light: no torch, no Isaac. |
| D3 | Rendering: the backend sends the geometry once, then streams body poses; the browser draws with three.js. We do not write this layer: the 3D view is **viser** (React + three.js client), and the MuJoCo worker uses **mjviser**'s geometry conversion. The controls, explorer and reports are the studio's own page next to it (section 3.8). The simulator is the single source of truth (see section 3). |
| D4 | Assets are checked against the active backend. Built-in: URDF and xacro. MuJoCo: URDF (prepared) and MJCF. Isaac: USD, and URDF (prepared) converted once with urdf-usd-converter, cached. Every name the project refers to must exist in the **compiled** model. |
| D5 | Physics settings belong to one simulator and are written in that simulator's own terms, in one section per simulator. Nothing is mapped between simulators. Settings for the inactive simulator are kept but ignored. Visual settings (lights, sky) are shared, because viser draws them. |
| D6 | The project contains **elements** (robots, props, ground, generated shapes such as stairs) and **constraints** (weld, ball, slider, tether, each with an optional release time). This also covers "hang the robot in the air". |
| D7 | Edits change the project model, never the running simulation. The scene is rebuilt from the project after each edit. This gives undo/redo, save and reload, and the same result on every backend. |
| D8 | Extensions (simulator adapters, converters, generators, doctor checks, and later controllers) are Python entry points. Config files only enable or disable them. |
| D9 | Local and single user: the viser server listens on `127.0.0.1` by default (reach it from another machine with an SSH tunnel), and the file browser is limited to the configured workspace folders. |
| D10 | This is a separate repository from `robot_world`. |
| D11 | Conveyor equipment is generated from a few numbers (`generator` elements, 3.15), never drawn by hand: the parts, the conveying surfaces and the moving groups come from `studio/workers/shapes.py`, the same for every backend. The material flow (parcels, motors, sensors) runs in MuJoCo only, with kinematic traction (3.16): parcels take the surface's speed instead of being dragged by friction. |
| D12 | Plugins are Python files found in folders, read without being imported to list them: IK solvers (3.12, `ik_plugins.py`) and controllers (3.19, `controller_plugins.py`). Each is built in, the project's or the workspace's own, or a shipped example; a project names the ones it uses. |
| D13 | Every edit the 3D view makes is previewed and confirmed (placing, pasting, equipment from the sketch), every removal asks first, and one user action is one undo step (`edit_many`). Sketch and Place end when the Designer tab is left, so a tool never swallows clicks elsewhere. |
| D14 | The panel draws what viser cannot do itself in the panel's own DOM, and reaches into the 3D view only through the same-origin iframe (view lock, hover, keys); snapping, previews and marks are computed by the server and drawn as viser scene nodes. |

## 2. Architecture

```
 browser: the studio page (panel: HTML/CSS/JS) + the 3D view (viser client, in an iframe), one port
     |  JSON API + server-sent events (panel)      viser WebSocket under /viser/ (meshes once, then poses)
     v
 studio app (Python, light venv: viser, pydantic, numpy, trimesh, yourdfpy, python-fcl, xacro; no simulator)
     |-- project model (Pydantic), edits, undo/redo                       studio/project.py, editing.py
     |-- robot assets: ROS packages, xacro -> prepared URDF                 studio/urdf/packages.py, prepare.py
     |-- `studio check`: model validation                                   studio/urdf/validate.py
     |  worker protocol (multiprocessing.connection: local TCP + auth key, standard library only)
     v
 one worker process
     builtin_worker (the studio's own venv: studio/urdf/model.py, collision.py; no physics)
  or mujoco_worker (~/.venv-robot, mjviser.conversions)   or   isaac_worker (~/.venv-isaac, PhysX)
```

The worker protocol needs only the standard library and numpy (decided in M1, instead of ZeroMQ + msgpack): the
simulators' venvs need no extra package, and a worker loads the studio package from its own file location without
installing it there. The full message list is in `studio/protocol.py`.

The studio app does not import a simulator. Workers send neutral geometry (glTF or vertex/face arrays plus
primitives), and the app turns it into viser scene nodes. Pose frames are applied inside one viser `atomic()` block, so
the browser never shows a half-updated robot.

Worker protocol (the "unified adapter"):

| Message | Direction | Content |
|---|---|---|
| `build(project)` | server → worker | full project; the worker compiles the scene |
| `scene` | worker → server | bodies, geometry (glTF meshes and primitives), materials, total mass and mass per robot, warnings |
| `control` | server → worker | play, pause, step n, reset, set joint targets, release constraint |
| `poses` | worker → server | sim time, then position and quaternion for every body, as a flat float32 array |
| `error` / `warning` | worker → server | messages tied to an element or constraint id |

Worker base class (sketch):

```python
class SimWorker(ABC):
    formats: set[str]                                   # {"urdf", "mjcf"} or {"usd", "urdf", "mjcf"}
    def check(self, project) -> list[Issue]: ...        # assets, names, unsupported constraints
    def build(self, project) -> SceneGeometry: ...
    def step(self, n: int) -> None: ...
    def poses(self) -> PoseFrame: ...
    def control(self, cmd: Command) -> None: ...
```

## 3. Frontend

### 3.1 Where the physics runs: three.js on the backend's data, or MuJoCo WASM

MuJoCo WASM (DeepMind's official `@mujoco/mujoco` npm package) is MuJoCo **compiled to run in the browser**, not a
separate renderer. Its demo viewer, and community viewers such as `zalo/mujoco_wasm` and `mujoco-react`, still draw
with three.js. The real choice is therefore *where the physics runs*.

| | A. three.js, physics on the backend | B. MuJoCo WASM, physics in the browser | C. Hybrid: WASM only for drawing |
|---|---|---|---|
| How it works | backend sends meshes once, then streams poses | browser loads the MJCF, simulates and draws | browser compiles the MJCF for geometry, backend streams `qpos`, browser computes body poses locally |
| Isaac | same messages, works unchanged | impossible (no browser build of PhysX or Isaac) | MuJoCo only, Isaac would need path A anyway |
| Source of truth | one: the backend | browser, so it can disagree with the backend run | backend, but two compilers (browser and Python MuJoCo versions must match) |
| Backend Python, GPU, torch policies, custom actuator models | yes | no | yes |
| Assets | backend reads the disk | every mesh must be sent to the browser's virtual file system | same as B |
| URDF | yes (compiled on the backend) | needs MuJoCo's URDF compiler in WASM, which does not support every ROS feature | same as B |
| Bandwidth | about 7 floats per body per frame; trivial on localhost | none after loading | `nq` floats per frame, smallest |
| Smoothness | limited by the websocket; 60 Hz is fine on localhost | best | good |
| Static, shareable page without a server | no | yes | no |
| Work | one geometry exporter per worker plus a generic three.js scene | MuJoCo-specific frontend | both paths |

**Choice: A.** It is the only option that keeps D1 (either simulator), D2 (worker processes) and D7 (one source of
truth). B is worth adding later as an optional "export a MuJoCo project as a static web page" feature. C saves
bandwidth we do not need.

### 3.2 Which library: viser, not our own three.js app

Existing three.js robot libraries, checked on 2026-12-03:

| Library | What it does | Verdict |
|---|---|---|
| **viser** (Python; React + three.js client) | Python sends meshes once and then updates poses over a WebSocket. Also GUI panels written in Python, move/rotate gizmos (`add_transform_controls`), all light types, primitives, glTF and batched meshes, a URDF helper (`viser.extras.ViserUrdf`). | **Used.** It is option A already built, and it works with any simulator. Already used on w1 (viser 1.1.1). |
| **mjviser** | Turns a compiled MuJoCo model into viser meshes (`mjviser.conversions`) and updates poses from `mjData`. | **Used** in the MuJoCo worker for its geometry conversion (mjviser 0.0.17 on w1). |
| urdf-loader (gkjohnson, from NASA JPL) | Mature URDF loader for three.js, with joint control. | Not used: it reads the URDF in the browser, but we draw the *compiled* scene, which also contains MJCF, props, generated shapes and constraints. |
| three-urdf | Young TypeScript URDF loader with a react-three-fiber example. | Not used, for the same reason. |
| MuJoCo WASM, mujoco-react | MuJoCo in the browser. | Option B; possible later as the static-page export. |
| three.js `USDLoader`, Needle usd-viewer, `@openusd-wasm/three-loader` | USD in the browser (basic, or full OpenUSD in WebAssembly). | Not used: the Isaac worker exports meshes on the backend. Maybe later for a "preview a USD file" feature. |

What viser gives us:
- The web UI is written entirely in Python. There is no Node.js and no build step, and there is nothing in the repo to build.
- Panels (folders, tabs, number and vector inputs, dropdowns, buttons, modals, file upload) are generated from the
  Pydantic models of the project, the physics section of the active simulator and the element types. Adding a field to
  a model adds it to the UI.
- Gizmos move and rotate elements. On release, the gizmo writes the new pose to the project (D7) and the scene is rebuilt.
- Lights from `visual` map one to one to viser's light nodes.

Limits and the way out:
- viser's panels cannot do docked layouts, a drag-and-drop tree or a custom file dialog. The project tree is a folder
  list, and files are chosen from a dropdown of the workspace folders.
- If the editor outgrows this after M3, extend viser's open-source React client (custom components) instead of
  starting a new frontend. The worker protocol stays neutral, so that change would not touch the workers.

Coordinate frames: the simulators and viser both use Z up, so poses pass through unchanged. viser's quaternions are
`wxyz`, the same as MuJoCo's. Isaac's must be checked when its worker is written.

### 3.3 MuJoCo scene building (M1)

- Each robot is attached with `MjSpec.attach` under the prefix `<element id>/`.
- **Fixed links are never fused** (`fusestatic` off for the whole scene; `attach` ignores a robot file's own
  setting). Every link of the file stays a body, so the body tree matches the file and no mass is merged away. With
  fusion on, MuJoCo fuses a fixed-base robot's jointless root into the world body, with its mass. ANYmal D has 89
  bodies this way, 13 with fusion; rigidly attached bodies simulate like one. A `fusestatic` option can come with
  the physics panel (M2) if speed needs it.
- **Mass check against data**: every robot's mass in the compiled scene is compared with a reference: the sum of a
  URDF's `<mass>` values, or an MJCF compiled on its own. A difference above 1e-4 of the mass is a warning.
- Option settings inside a robot file (timestep, integrator) are not used: the project's physics section decides
  (D5). MuJoCo's attach warnings are shown in the UI, so this is visible (ANYmal D's file asks for 0.0025 s and
  `implicitfast`).
- A floating base adds a free joint `floating_base` to the root body if the file has none; a fixed base removes it.
- Geometry is sent per body, kind (`visual`: geoms without contacts, `collision`) and texture: geoms with different
  textures are never merged into one mesh, which would drop every texture. Elements without separate visual
  geometry show their collision geometry.
Visual check: `tools/screenshot.py` starts the studio on a project and saves a screenshot from headless Chromium
(Playwright, software WebGL), so changes to the UI can be looked at without a display.

### 3.4 Robot assets: how a robot gets its looks (generic, both simulators)

Rule: the asset file is the only source of a robot's looks, written in standard terms. The studio adds nothing per
robot. If a robot looks wrong, the asset is fixed (at the tool that writes it), not the studio.

Where a visual's look can come from, in this order (both paths below follow it):
1. the mesh file's own materials: OBJ + MTL (`Kd`, `map_Kd`), DAE (effects), GLB/glTF. STL has none;
2. the URDF `<material>`: inline in the `<visual>`, or a named robot-level one; `<color rgba>` and/or
   `<texture filename>` (a texture needs UVs in the mesh);
3. otherwise the simulator's default grey.

| | MuJoCo (studio worker) | Isaac Sim (M4) |
|---|---|---|
| converter | `studio/workers/mujoco_urdf.py`: MuJoCo's URDF import ignores all of the above and loads only STL/OBJ/MSH | NVIDIA's `urdf-usd-converter` (the engine of Isaac Sim 6's URDF importer), in the Isaac venv |
| how | URDF rewritten for MuJoCo's parser (`package://` resolved, visuals removed, other collision mesh formats converted to OBJ); every visual added back as visual-only geoms, one per material (trimesh splits meshes per material; parts written as OBJ with UVs, textures as PNG); cached per URDF and mesh files | URDF -> USD with UsdPreviewSurface materials, textures copied, per-material face subsets |
| runs | in the worker, about 1 s for ANYmal D (cached afterwards) | as plain Python, without starting Isaac Sim: 0.8 s for ANYmal D. It avoids `omni.kit.asset_converter`, which does not load on Ubuntu 26.04 (missing `libxml2.so.2`) |
| `package://` | the URDF's parent folders (a folder of that name, or a `package.xml` with that name), then `ROS_PACKAGE_PATH` | `--package name=path` |
| physics | URDF semantics: a link without `<inertial>` is massless (`inertiafromgeom` off unless the file's `<mujoco>` block sets it; MuJoCo's default gave ANYmal D 116.2 kg instead of 64.5 kg). The added geoms have no contacts and no mass | URDF masses as given |
| sharing | one conversion per mesh file and scale, one texture per image: ANYmal D has 14 textures, not 37 copies | the same: 14 textures copied |

Checks: the worker reports per robot how many visual geoms are textured, coloured or default grey, shown in the
robot's panel; a robot with only default grey gets a warning. The M4 worker should report the same from the USD.
Test asset: `tests/assets/looks_pkg` (one link per source of look, a DAE collision mesh, `package://`); both
converters agree on it.

Found on the way:
- trimesh gives an OBJ without MTL a placeholder material (grey, a 2x2 image). It must not count as the mesh's own
  look, or it hides the URDF's material: the converter checks the file for `mtllib`.
- urdf-usd-converter 0.3.2 gives an inline `<material>` without `<color>` the colour (0, 0, 0, 0), so opacity 0: a
  texture-only material renders as clear glass in Isaac. Write `<color rgba="1 1 1 1"/>` next to every `<texture>`.
- MuJoCo 3.11's `MjSpec.to_xml` cannot be trusted to write a URDF-derived model: with `fusestatic` on, the fused
  bodies' `<inertial>` is not written (base 0.0001 kg instead of 39.3 kg), and `inertiafromgeom="false"` is not
  written (+14.48 kg). The studio therefore never writes MJCF; it attaches specs directly.

Example: `examples/robots/anymal_d/` (a robot library entry) is self-contained: `urdf/anymal_d_grandtour.urdf` (PolicyIK's GrandTour URDF; Boxi's
own meshes added as visuals instead of its bounding box, physics byte-for-byte unchanged), the original ANYbotics
meshes (`anymal_d_simple_description/`, COLLADA with JPEG textures, BSD-3) and Boxi's meshes (`grand_tour_box/`,
coloured COLLADA, MIT), referenced as `package://` URIs. Both paths read it as is, with no conversion done by hand:

| | MuJoCo (studio) | Isaac (urdf-usd-converter, rendered with RTX) |
|---|---|---|
| mass | 64.49221 kg, as in the URDF | 64.49221 kg |
| looks | 64 visual geoms: 37 textured, 26 coloured, 1 grey | 41 meshes, 40 with materials (14 textured) |
| the grey part | Boxi's spider mount: its file has no material | the same, unbound |
| time | 9 s the first time (DAE conversion), 4 s with the conversion cached, 0.2 s per reload | 1.1 s |

Also found:
- MuJoCo's URDF default `discardvisual=true` drops every geom without contacts at compile time. The converter turns it
  off; inside the studio it was hidden because `attach` uses the scene's compiler.
- the browser gets textures scaled to at most 1024 px, and GLBs are cached across rebuilds: encoding 37 PNGs of 2048 px
  took 7.4 s of a 10 s build. The model keeps its full textures.
- `base.dae` contains a line object (`LineSet`); neither path draws it.

### 3.5 Isaac worker, first stage: the USD reader

`studio/workers/isaac_worker.py` runs in the Isaac venv with plain `pxr`, numpy and trimesh, without starting Isaac
Sim (about 1 s instead of about 10 s, and no EULA needed). It reads exactly what Isaac loads:
- a URDF is converted with urdf-usd-converter (cached in `~/.cache/robot_studio/isaac/`); a USD asset is read as is;
- bodies are the prims with `RigidBodyAPI`, masses come from `MassAPI`, geometry with its materials and textures
  from the `Mesh`/`Cube`/`Sphere`/`Cylinder`/`Capsule` prims under each body (per-subset materials, UVs);
- joints are posed with the USD joint frames, the ones PhysX uses: child = parent * frame0 * motion(q) * frame1^-1. A
  joint target that is a plain Xform inside a body (ANYmal D's `box_base`) is resolved to that body. At load, the
  frames are checked against the authored pose.

Checked on ANYmal D: 64.49221 kg, the same looks as the MuJoCo worker (37 textured, 26 coloured, 1 grey), and the
same foot position as MuJoCo after the same joint moves (within 1e-5 m; a test). PhysX itself (collision check,
physics) needs Isaac Sim (SimulationApp) and comes with M4; until then the scene's `capabilities` say so and the UI
greys out the collision check.

### 3.5b Isaac collision check with PhysX

With `accept_eula = true` (and `physx = true`, the default) under `[simulators.isaac]`, the Isaac worker starts Isaac
Sim headless when it starts (about 9 s), before importing `pxr`, so everything in the worker uses Isaac's own USD; the
URDF conversion runs as a subprocess for the same reason. PhysX runs a copy of the scene: every robot link a kinematic
body with contact reports and no sleeping, joints switched off, the floor a static plane. A query moves the links with
kinematic targets to the poses from the joint frames and runs two steps; the contact reports give the separation per
pair of collision shapes, kept as a running set (PhysX reports only found / persists / lost) and reduced to the
deepest contact per link pair. The rules for limiting moves are shared with MuJoCo (`ContactLimits` in
`studio/workers/base.py`).

Learned while building it:
- teleporting kinematic bodies (`set_transforms`) produced contact events only for the first move; kinematic targets
  (`set_kinematic_targets`) work every time;
- a kinematic target is reached during the step, so the step that sets it still reports the old contacts: two steps;
- contact reports are per shape pair: ANYmal D's foot has a sphere and the end of the shank cylinder, and keying by
  link pair let the cylinder's shallow contact hide the sphere's.

Checked against MuJoCo on ANYmal D (a test): without the floor both stop LF_HAA at -0.663 rad on base ↔ LF_HFE_drive
and give LF_HFE the same free range; with the floor they stop at -0.064 (MuJoCo) and -0.077 (PhysX) rad, about 1 mm
at the foot. A checked move costs 0.1-0.3 s with PhysX, 0.01-0.02 s with MuJoCo.

### 3.6 Explorer and joints

- Layout: three tabs (Explore, Checks, Scene) and, below them, Details, visible from every tab.
  - Explore: layered filters: element (each robot, later equipment), then type (all / links / joints), then a search
    box; the results are a row of buttons (viser's dropdown is always a searchable text input, hard-coded in its
    frontend). With an empty search and "all", the element and its joints. Clicking a part in the 3D view selects its
    link.
  - Details: the properties in a fixed-height scroll window (HTML), so the controls below never jump; then rows of
    buttons for what the selection connects to (a link's robot, joint, parent, children, child joints; a joint's parent
    and child link; a robot's root link and joints), click to jump; "Isolate"; and, only for a joint, the joint
    controls (slider and number input in degrees, "Free range") and a drag ring.
  - Scene: display options, collision check, drag ring, reload and reset, mass and warnings.
- "Free range" results are dropped when any joint moves (they depend on every joint), and the sweep uses the same
  0.02 rad step as checked moves (a fixed 180 steps over +-540 degrees was 6 degrees per step and could miss a contact);
  "unlimited" joints are swept one turn each way.
- Isolate: shows only the selection (a link's rigid part, a joint's two links, a robot); the floor stays. Isolation
  follows the selection until "Show all". Workers report each body's rigid group for this (MuJoCo `body_weldid`;
  Isaac: bodies joined by fixed joints).
- The selection is highlighted: the link's whole rigid part (links welded to it: what moves with it) in orange, its
  frame axes, and the joint axis.
- Dragging (evaluated): viser cannot drag a mesh itself (meshes only report clicks), but its transform controls can.
  A selected joint gets a ring (drei pivot control) at the joint, its local x axis on the joint axis, only that ring
  active, limited to the joint's range; a sliding joint gets an arrow. Each drag update turns the joint through the
  worker with the collision check; while a check runs, newer drag positions replace the waiting one, so PhysX's slower
  checks do not queue up. At the end of a drag the ring snaps back onto the joint. Dragging a link to a target pose
  (inverse kinematics) would be the next step.
- Collision check (MuJoCo, and Isaac with PhysX): a joint move walks its path in 0.02 rad (or m) steps and stops at the last contact-free
  point (bisection inside the blocked step); the panel says which contact stopped it. "Free range" sweeps a joint to
  each limit and reports the contact-free interval and what blocks it. Rules:
  - a move may not create a contact, or deepen an existing one by more than 2 mm, compared with before the move;
  - overlaps between a robot's own bodies in its initial pose are allowed up to their initial depth (URDF collision
    shapes often overlap at the joints);
  - parent-child pairs are checked (MuJoCo's physics filters a body against its parent's whole weld group, which would
    let a knee fold the shank through the thigh); bodies welded together never collide.
- Found with it: in the ANYmal D example, straight legs reach 0.6785 m below the base, so the old height of 0.62 m put
  the feet 5.9 cm into the floor. The example now stands at 0.69 m.

Joint handle (Explore, joint details), replacing the rotation ring: a move handle like the IK target (arrows and a
plane square, drawn on top) on a lever beside the joint, pointing from the axis toward the centre of what the joint
moves, at least the handle size long. A hinge: the handle moves in the plane normal to the axis and the joint turns
by the angle the lever sweeps, accumulated update by update (no jump past 180 degrees, any distance from the axis);
a slide: an arrow along the axis. On release the handle returns to the lever at the new angle. (The old ring read
its start position through a view of viser's position array, which viser overwrites in place: a slide never moved,
and the same bug hit the new handle until the position was copied.)

Joint drag mode (Explore, joint details): the drag ring is drawn on top of the robot (no depth test), but a small
ring inside a link was hard to grab, because a click on the link selected the link. "Drag mode" locks the selection:
clicks on parts in the 3D view no longer change it, so the ring is what the pointer grabs; the ring's size is set
next to it (0.05-1 m).

### 3.7 Checks: physical properties

`studio/workers/inspect.py`, run by every worker on its own data (the built-in model, MuJoCo's compiled model, or the
USD's MassAPI and collision shapes), at the current pose. Nothing is changed. The Checks tab goes in this order (the
physics first; symmetry is a last, optional step):

1. **Mass and density.** Every link's mass; its volume (the convex hulls of its own geometry, collision shapes, else
   visual) and density = mass / volume, shown with a material for scale (plastic, aluminium, steel...). Hulls include
   the empty space in shells, so real parts read lighter than their material; the checks only flag what cannot be:
   above 20 t/m³ (denser than tungsten) is an error (mass too high or geometry too small), below 50 kg/m³ a note.
   Centre of mass inside the geometry. Mass on links without geometry is checked with its rigid part. Placeholder
   masses (<= 1 g on a link with geometry) are listed.
2. **Inertia.** Positive and possible (triangle inequality); the model's principal moments against the hulls filled
   uniformly with the link's mass (warning outside 0.25 to 4 times; a factor of 10 is usually a unit error). MuJoCo
   refuses an impossible inertia at load ("use balanceinertia"), so on MuJoCo that case is a build error; the
   built-in backend and the USD reader load it and the check reports it.
3. **Static joint torques.** The torque (force for a slide joint) each hinge and slide joint needs to hold the
   current pose against gravity, with the robot's base held in place, no friction, no motion:
   tau = -axis . sum over the bodies the joint carries of (com - anchor) x (m g). Workers give each joint's world
   anchor and axis (`inspect_joints`); g is the simulation bar's. Shown with the mass carried, the lever (distance of
   that mass's centre from the axis) and the load |tau| / effort limit (from the simulator, else from the URDF): over
   100 % is an error, over 80 % a warning. Pose the robot with the joint controls, then run again. Checked: the
   test arm's 1 kg link 0.15 m from its hip needs 0 hanging and m g L = 1.4715 N·m horizontal; ANYmal D's 12 joints
   agree with MuJoCo's to 3 decimals; UR5e arm stretched horizontally: shoulder lift 59.8 N·m (40 % of 150 N·m).
   Limit: a standing legged robot is supported at its feet, not its base (the legs then carry the body: a later
   "supported at the feet" mode).
4. **Joint limits.** Each moving joint: its limits (a bar), the current value and its margin, the contact-free
   range at this pose when asked ("contact-free ranges": a sweep to each limit, other joints held, for the selected
   robot), soft limits (the URDF's safety controller), effort and velocity limits from the URDF. Issues: a revolute
   or prismatic joint without limits, lower not below upper, the value outside the limits or at one, a range over a
   turn, soft limits outside the hard ones, effort or velocity 0, a contact-free range under the limits. FANUC LR
   Mate 200iD's URDF against its catalogue: J1 340, J2 245, J4 380, J5 250, J6 720 degrees and every velocity
   (450, 380, 520, 550, 545, 1000 degrees/s) equal; J3 275 against 420 (FANUC measures J3 from the horizontal);
   every effort 0 (the ROS-Industrial support packages have none).
5. **Mirror symmetry (optional, off by default).** For robots built symmetric: a plane through a frame (any link:
   "Use as mirror frame" also switches the check on) and the plane's normal axis, with a tolerance. Links are paired
   geometrically, not by name: a link's centre of mass, mirrored, must land within the tolerance of its partner's.
   Pairs are compared on mass (2 %), principal moments (5 %) and the mirrored centre of mass (5 mm); links on the
   plane and links without a partner are listed. At the current pose. ANYmal D (x-z plane of `base`): 15 pairs
   equal, 11 links on the plane; without a partner: Boxi (centre of mass 19 mm off the plane) and the depth cameras
   (point symmetric, not mirrored).

The robot selector is shared by Explore, Checks and Kinematics (one bar under the tabs; Kinematics has no "All";
Explore also lists props and generated shapes): choosing a robot in one tab chooses it in all, and a click on a robot
in the 3D view selects it (Explore's "All" stays all). Each chip: the robot's mass and its count of errors and
warnings from the last checks. (Before: one robot selector per tab, with its mass and its count of errors
and warnings) filters everything in the tab: the checks run on all robots at once, the tab shows the chosen one. If the
mirror frame is on another robot, the mirror card offers to move it to the chosen robot's root. Example world: the
ABB IRB 1200's links all come out at 1.09 t/m³ (the ROS-Industrial masses look computed from the meshes at one
density), and its flange link_6 at 22 t/m³ (0.137 kg in a 6 cm³ mesh: impossible).

Every issue has a category (mass, torque, mirror); the tab shows count tiles (total mass, errors, warnings, the peak
hold load), the issues with a filter per category, then the four steps, each a sortable table and a plotly chart
(mass per link; model against estimated inertia on log axes with the 0.25-4 band; load per joint with 80 % and 100 %
lines; mirror differences). `studio check` reports the same, with the torques at the initial pose.

### 3.8 The studio page: 3D view and the studio's own panel (replaces the viser panels)

viser's widgets (buttons, folders, script-less HTML) limit how far a debug tool's UI can go, so viser now only draws:
the scene, the selection highlight, contacts that stopped a move (red), the joint drag ring, and clicks on parts. Its
own control panel is minimized. Everything else is the studio's own page (`studio/web.py`, `studio/web/`):
- `studio serve` opens one page on one port: the 3D view on the left (in an iframe at `/viser/`), a splitter, and the
  panel on the right. viser runs on an internal port (127.0.0.1 only) behind the studio's server: plain requests are
  forwarded with "Connection: close", the websocket upgrade is piped byte for byte. viser's client opens its websocket
  at its page URL (without the trailing slash: `/viser`), so it works unchanged. Plain HTML/CSS/JS, no build step;
  plotly.js comes from the plotly package.
- The panel talks to the studio through a JSON API (`/api/state`, `/api/select`, `/api/joint`, `/api/free_range`,
  `/api/display`, `/api/isolate`, `/api/mirror`, `/api/checks`, `/api/reset`, `/api/reload`) and receives what changes
  as server-sent events (`/api/events`: a click in the 3D view, joint values, contacts, the mirror plane, a new report).
  Standard library only (ThreadingHTTPServer).
- Panel: a header (project, simulator, Reload, Reset joints) and tabs. Reload re-reads the project file and restarts the
  external controllers (they read their own files only at start); with unsaved edits or running ones it asks first.
  - Explore: element chips, a type switch (all / links / joints) and a search box over one tree (expand and collapse;
    a joint sits above the link it moves and shows its value; links show their mass, an issue dot after the checks,
    and the mirror-frame tag). Below it, the details: properties, the structure as clickable chips, Isolate, "Use as
    mirror frame" for a link, and for a joint the controls (value, slider, number input in degrees, Free range).
  - Checks: the mirror plane (frame chip, normal, tolerance), Run checks, and one report: count tiles, clickable
    issues, a sortable table of links (mass bar, model and estimated inertia, ratio chips, centre of mass), charts
    (inertia model against estimate on log axes, mass per link, mirror differences; click a point to select), mass on
    links without geometry, the mirror pairs, links on the plane and without a partner.
  - Scene: display switches (visual, collision, frames, drag ring, collision check), mass and warnings.
- Collision warning: a move stopped by a contact draws the links in contact red in the 3D view, shows a red alert
  in the joint's details with the contact as clickable chips, and a toast; the next move clears it.
- Tests drive the panel's API over HTTP (`tests/test_web.py`); `tools/screenshot.py` opens the whole page.

### 3.9 Physics (gravity) and joint markers

- Physics (MuJoCo, `mj_step` at the project's timestep): a simulation bar in the panel with Play / Pause, Step, the
  simulation time, gravity (on/off and magnitude) and "hold joints" (a PD on every hinge and slide joint towards its
  target, gains kp and kd; off: the joints are limp). It runs in real time in a studio thread (one frame of steps per
  1/30 s); poses go to the 3D view every frame, joint values and the contact count to the panel about 10 times a
  second; contact points are drawn as red dots. During play, moving a joint sets its target instead of placing it.
  Reset joints also resets the physics (time 0, no velocity). A simulation that becomes unstable (NaN) is reset.
- ANYmal D from 0.69 m: limp, it folds onto the floor (base at 0.11 m, about 15 contacts); holding its joints
  (kp 300, kd 8) it lands on its four feet and stands (base about 0.63 m). Tested.
- Isaac (with PhysX): a second PhysX scene, the dynamic one: each robot keeps its articulation; a floating base has
  the converter's `root_joint` switched off (it fixes `base` to the robot's top Xform, which is not a body, i.e. to
  the world); every hinge and slide joint gets a PhysX drive, whose stiffness and damping are the hold's kp and kd
  (0 when limp); self-collision inside an articulation is off (as usual for legged robots in Isaac; the link shapes
  overlap where links are welded or jointed, and with it on the joints jammed: limp ANYmal sank 3 cm in 2 s instead
  of folding). Step 0.005 s. After each step the joint values and the root pose are read (tensor API) and the forward
  kinematics gives the link poses. Contact points are kept as a running set (reports are changes). The worker
  switches between the two scenes: physics builds the dynamic one from the current pose (at rest); a contact check
  or a kinematic move rebuilds the kinematic one from the current pose.
- ANYmal D from 0.69 m, Isaac against MuJoCo: limp 0.112 m in both; held (kp 300, kd 8) 0.677 m (PhysX drives) and
  about 0.63 m (MuJoCo PD). Tested.
- Joint markers in the 3D view, distinct from link frames, drawn in the moved link's frame: an arrow along the joint
  axis, a 270-degree arc with an arrowhead showing the positive direction (right-hand rule; a double arrow for a
  sliding joint), and for the selected joint its frame (x along the axis). Scene option "Joint axes" shows the
  markers of all joints at once.

### 3.10 Project editing, props and generated shapes (M2)

- Edits are pure functions (`studio/editing.py`): `apply_edit(project, edit)` returns a new, validated `Project` or
  raises; the old one is untouched, so undo and redo are two stacks of Projects (100 steps). Every edit rebuilds the
  scene from the project (D7: the project is the truth). Actions: add (box, sphere, cylinder, capsule, stairs, ramp,
  wall, robot, ground), update (deep merge; `id` renames; changing a generator's kind drops its params), remove,
  duplicate, physics (one simulator's section), project (name, simulator: switching restarts the worker).
- New elements get defaults that do not start inside the floor (a box rests on it). Ids stay unique (`box`, `box1`).
- Save writes `project.yaml`; "save as" into another folder rewrites relative robot asset paths for the new folder.
  Open reads another file and clears the undo history; a file that does not read leaves the current project.
- The panel's Project tab: the project's own settings: file actions (undo, redo, save, save as, open; Ctrl+Z,
  Ctrl+Shift+Z, Ctrl+S), name and simulator, the controller, the active simulator's physics settings (MuJoCo:
  timestep, integrator, gravity; Isaac: dt, gravity magnitude), the display switches and the mass table (the old
  Scene tab). The Designer tab holds adding robots (library), the element list grouped by kind and searchable, and a
  form for the selected element (pose, "Move to a click", shape and size, dynamic and mass, generator numbers with
  their defaults, a polygon belt's edges, colour, friction; a robot's asset and base).
- Move handle: selecting an element (robot, prop, generated shape) shows a viser transform handle at its pose; while
  dragging, the element's parts follow it (drawing only); on release the pose goes into the project (one undo step)
  and the scene rebuilds. Hidden while the physics plays. A click on one step of the stairs selects the whole stairs.
- Shapes (`studio/workers/shapes.py`, numpy only, shared by both workers): `expand(element)` turns a prop or a
  generator into primitives with world poses. Stairs climb +x from the origin, a ramp rises along +x, a wall runs
  along +x. Generators are always static.
- MuJoCo: one body per primitive (a free joint when dynamic); static shapes have no mass (density 0), so the total
  mass is the robots' and dynamic props' only. Isaac: one scene body per primitive. The kinematic contact scene has
  them as static colliders (dynamic props as kinematic bodies); the physics scene as static colliders or dynamic
  rigid bodies with mass, read back after each step through a rigid-body view. Checks (inspect) stay robots only.
- Tested in both: a 2 kg box dropped above the first step of the stairs rests on it at z = 0.25 m (rise 0.15 + half
  of 0.2); reset puts it back.

### 3.11 The core without a simulator: built-in backend, ROS packages, `studio check` (redesign)

Why: most of what the studio does (show a model, move its joints, find self-collisions, check inertia and symmetry,
edit a scene) is geometry and kinematics; it does not need a physics engine. Requiring MuJoCo or Isaac for it made the
studio heavy to install and hid model errors behind simulator errors. Most robot models come as ROS description
packages (xacro, `package://`, `$(find)`), so the loader must handle them, without a ROS install.

Layers (studio venv only):

| Module | Does | Libraries |
|---|---|---|
| `studio/urdf/packages.py` | find ROS packages: explicit folders (project `packages`, `[ros] package_paths`), `ROS_PACKAGE_PATH`, `AMENT_PREFIX_PATH`/`COLCON_PREFIX_PATH` `share/`, the model's own repository or workspace (searched below for `package.xml`, by its `<name>`, not the folder name), last a parent folder with the package's name | standard library (the simulator workers import it too) |
| `studio/urdf/prepare.py` | xacro expanded (`$(find)` answered by the index above, arguments from the project), every `package://`, `model://`, `file://` and relative path made absolute; missing files listed; cached by content and arguments under `~/.cache/robot_studio/urdf/` | xacro (pip, no ROS) |
| `studio/urdf/model.py` | links (topological), joints (revolute/continuous = hinge, prismatic = slide, mimic followed, floating/planar held), forward kinematics, mass properties, visual and collision geometry with their looks (mesh files' own materials, else the URDF material); COLLADA `<unit>` applied (trimesh ignores it) | yourdfpy (parsing), trimesh |
| `studio/urdf/collision.py` | penetration depth per pair of bodies: URDF boxes, cylinders, spheres exactly, meshes as convex hulls (like MuJoCo and PhysX), ground as a box; one rigid part never collides with itself | python-fcl |
| `studio/urdf/validate.py` | `studio check`: files, structure, joints, mass of moving parts, mesh units, self-contact at the initial pose, inertia and mirror checks (studio/workers/inspect.py) | the above |
| `studio/workers/builtin_worker.py` | the worker protocol on top: build (robots, ground, props, generators), checked joint moves and free ranges (ContactLimits, the same rules as MuJoCo and Isaac), checks, highlight meshes; no `step` | the above |

- The studio prepares every URDF/xacro robot before any worker sees it (`worker_payload`); MuJoCo and Isaac read the
  same prepared URDF, so package resolution and xacro are the same everywhere.
- Viewer meshes are GLB per link (textures at most 1024 px), cached next to the prepared URDF, keyed by the sizes and
  times of the files it references: ANYmal D builds in 5.6 s the first time, 0.4 s after.
- Self-contact: pairs in the same rigid part, or rigid parts joined by one joint, are "adjacent" (MuJoCo filters a
  body against its parent's weld group the same way): they touch at joints by design. Other overlaps at the initial
  pose are reported; joint moves allow initial overlaps up to their depth (unchanged rule).
- Limits: no physics (Play needs MuJoCo or Isaac); floating and planar joints are not moved; mesh collisions are
  convex hulls (a concave part collides as its hull, as in MuJoCo); MJCF and USD need their simulator.

Agreement with MuJoCo (same prepared URDF): ANYmal D 64.492 kg in both, all 89 link positions identical, contact-free
ranges of LF_HAA, LF_HFE, LF_KFE, RH_KFE identical to 0.1 degree with the same blocking pairs, the same check results
(15 mirror pairs, 5 notes). Tested (`tests/test_builtin.py` compares a two-arm scene with MuJoCo).

Open-source models (`tools/models.yaml`, `tools/validate_models.py --mujoco`), cloned from GitHub, no ROS installed.
All 14 load and resolve every package and mesh; where MuJoCo compiles them, the mass and every link position agree.

| Model | Format | Links | DoF | kg | Errors / warnings | What | MuJoCo (same URDF) |
|---|---|---:|---:|---:|---|---|---|
| r2d2 (urdf_tutorial) | xacro | 16 | 8 | 57.250 | 0 / 15 | tutorial inertias, 2 overlaps | 57.250 kg, FK equal |
| UR5e | xacro + args | 13 | 6 | 21.700 | 0 / 0 | | 21.700 kg, FK equal |
| UR10e | xacro + args | 13 | 6 | 33.104 | 0 / 0 | | 33.104 kg, FK equal |
| Franka FR3 + hand | xacro + args | 26 | 8 (+1 mimic) | 18.604 | 0 / 4 | 2 overlaps, inertia | 18.604 kg, FK equal |
| ANYmal C | URDF | 78 | 12 | 52.135 | 5 / 11 | impossible inertias (triangle inequality) | refuses: the same inertias |
| Unitree Go1 | xacro | 46 | 12 | 13.101 | 0 / 12 | inertia against shape | 13.101 kg, FK equal |
| Unitree Go2 | xacro | 32 | 12 | 16.166 | 1 / 12 | `trunk.dae` missing upstream (the file is `base.dae`) | 16.166 kg, FK equal |
| Unitree H1 | URDF | 25 | 19 | 59.338 | 0 / 17 | inertia against shape | 59.338 kg, FK equal |
| Solo 12 | URDF | 17 | 12 | 2.500 | 0 / 4 | 4 overlaps | 2.500 kg, FK equal |
| TALOS (reduced) | URDF (xacro ns) | 60 | 32 | 90.272 | 5 / 31 | zero inertias, 20 overlaps of simplified shapes | 90.272 kg, FK equal |
| Panda | URDF | 13 | 8 | 17.452 | 0 / 8 | | 17.452 kg, FK equal |
| ABB IRB 2400 | xacro, 2 packages | 9 | 6 | 0 | 6 / 7 | no inertials, effort 0 (kinematic-only support package) | refuses: massless moving bodies |
| KUKA KR 210 | xacro | 11 | 6 | 4879.265 | 0 / 7 | effort 0 | 4879.265 kg, FK equal |
| KUKA LBR iiwa 14 | xacro | 10 | 7 | 0 | 8 / 7 | no inertials, malformed `base_link.dae` upstream | refuses: that DAE |

Found on the way: KUKA's KR 210 visuals are COLLADA in inches; trimesh ignores `<unit>`, so they were drawn 39 times too
large in both the built-in backend and the MuJoCo worker. Both apply the unit now. example-robot-data uses
`package://example-robot-data/...` while its package.xml says `example_robot_descriptions`: found by the folder-name
fallback.

### 3.11b Collision check: joint interfaces and exact meshes (FANUC LR Mate 200iD)

A false stop: the LR Mate 200iD's J3 stopped at 23 degrees (FANUC's catalogue LR Mate iD(J)-07c: J3 moves 420
degrees; the URDF allows -70 to 205). The pair was link_2 / link_3, upper arm and forearm, joined by J3: their
convex hulls (the shapes every simulator collides) overlap 107 mm at the joint by design, and a hull's shape changes
as the joint turns (121 mm at 30 degrees), so "no deeper than at the start + 2 mm" failed. The real meshes intersect
at every angle too (the joint housings interpenetrate), so they cannot tell a joint from a collision either. Two
rules now:

1. **Joint interfaces are not checked** (`ContactLimits.joint_interfaces`, every worker): a pair of links joined
   directly by a joint (counting the links welded to each) that already overlaps in the initial pose, beyond
   touching (0.1 mm), is left out, as MoveIt disables "adjacent" and "default" pairs. Joined links that start apart
   are still checked: ANYmal's base against its hip drives (the LF_HAA stop), the test arm's link against its base.
2. **Hull contacts are confirmed on the exact meshes** (built-in backend, `CollisionScene(exact=True)`): a contact
   between hulls counts only if the triangle meshes intersect too (FCL mesh-mesh; primitives are exact already).
   After rule 1, LR Mate's J3 still stopped at -41 and 195 degrees: link_2 against link_4 (the wrist housing folding
   into the upper arm's hull), 5-20 mm into the hull while the meshes never touch. The depth stays the hulls' (an
   overestimate); a part wholly inside another, with no surfaces crossing, is not seen.

LR Mate free ranges now: J3 -70 to 205 (the URDF limits), J2 up to 77 (the wrist meets the floor), J5 to 121.5 (the
flange meets the wrist housing). MuJoCo and Isaac get rule 1; their contacts stay their own (hulls).

### 3.11c Operating space

Where the arm can reach: `ArmDesign.workspace_samples` / `workspace`, the Kinematics tab's "Operating space" card.
Every joint of the chain is sampled over its limits: n scrambled-Sobol configurations (4000, 8000 or 16000; evenly
spread) plus a J2 x J3 grid with the other joints random (61 x 61: the boundary of the arm's plane, where the reach is, so the
reach figures are within a millimetre rather than left to sampling). Configurations where the robot hits itself are dropped (the worker's
`contact_free`, in batches, the collision rules of joint moves), and on request those that touch the floor. The
point: the J5 axis centre (the makers' convention; the wrist centre of a spherical wrist) or the analysed link's
origin (the tool). Results: reach in front of and behind axis 1, the highest and lowest point, the closest approach
to axis 1, the volume (the side region swept about axis 1 over joint 1's range, 20 mm cells: 1.375 / 1.445 / 1.462
m³ for the LR Mate at 4000 / 8000 / 16000 samples), the side view (each point in its own arm plane: forward from
axis 1, negative behind; height), the top view, and the points in the 3D view coloured by height.

FANUC LR Mate 200iD, J5 centre, no self-collision, against its catalogue diagram: reach 717 mm in front, 617
behind, top 997 mm, 277 mm below the base, joint 2 axis 330 mm up: all within a millimetre (tested). 9681 configurations, 9077
collision-free, 6 s. Tool origin: reach 795 mm. FANUC CRX-10iA tool: 1247-1250 mm (rated 1249). Not reproduced: the
catalogue top view's inner radii (R150, R200): in the model the J5 centre reaches axis 1.

### 3.12 Kinematics with Pinocchio: DoF, Jacobians, singularities, IK

`studio/kinematics.py`, in the studio process (not a worker): Pinocchio (`pin`, 4.1) builds the model from the same
prepared URDF (or MJCF), mimic joints as Pinocchio mimic joints (not variables). The robot's root link is held where
the scene has it (its world pose comes from the current scene, so it also works after the physics moved a floating
base). Joint values are the studio's; continuous joints are converted to Pinocchio's (cos, sin).

- **DoF:** joint variables, nq, nv, joint types, mimic joints; the chain of joints from the root to a chosen frame.
- **Jacobian** of a frame's origin at the current pose, world axes (`LOCAL_WORLD_ALIGNED`), only the columns of the
  joints that move it; shown as a heatmap. Its singular values give: the rank (also split into translation and
  rotation), redundancy (joints beyond 6), the manipulability (product of the first min(6, n) singular values,
  Yoshikawa's measure generalised), and the condition number. **Singular** = fewer independent directions than the
  joints normally give (min(6, n)); the lost directions (velocity and rotation) are the left singular vectors of the
  vanishing singular values. A frame moved by fewer than 6 joints (a 3-joint leg) is under-actuated, not singular:
  said separately, and the IK form switches to position-only targets. UR5e at its zero pose: rank 5 of 6, rotation
  about x lost (two wrist axes aligned); a bent pose: rank 6.
- **IK:** damped least squares (damping grows with the error), steps capped at 0.5 rad, joint limits enforced every
  iteration, position only or position and orientation. When the current pose does not lead to the target, up to
  12 more starts from seeded random values within the limits; among converged results the one nearest the current
  pose wins. Reachable random targets (forward kinematics of random values, solved from 0): UR5e 40/40, FR3 (7 DoF)
  40/40, ANYmal D foot (position) 40/40, median error under 0.05 mm, 20-70 ms each. The result is applied to the
  robot as one move (optionally with the collision check: it stops at the first new contact). In the 3D view, a
  draggable target solves while dragging (no restarts: the robot follows smoothly) and once more on release.
- **One target, two views.** The 3D handle and the target fields are the same target: dragging updates the fields;
  "Solve" and "Find all solutions" move the handle to the typed target, so the two never drift apart. Dragging uses
  the chosen solver: numerical (one solution, no restarts while dragging, with restarts on release) or analytical
  (every solution at each update, the arm takes the one nearest its current pose, and the panel shows the table and
  the error, as "Find all solutions" does).
- **IK solvers, built in and yours alike** (`studio/ik_plugins.py`). Every solver is a file with the same contract:
  the built-in ones in `studio/ik_solvers/` (`numerical.py`, id "num": damped least squares with seeded restarts,
  the solver that was `Kinematics.ik`; `analytical.py`, id "all": every exact solution through the arm's geometry,
  EAIK or the CRX 1-D search) are the reference for yours; the examples sit beside them (damped least squares;
  cyclic coordinate descent, position only); yours go in the workspace's `ik_solvers/` folder. The studio runs all of
  them through `ik_plugins.solve`: the Solve button, the 3D target (while dragging `options = {"restarts": 0}`; on
  release a full solve), the benchmark, the arm comparison. `problem.options` carries such requests to a solver,
  `problem.info` carries what it reports back (iterations, starts, method); `problem.limited` marks the joints with
  limits (`clip` leaves continuous joints alone). The menu groups them: built in, yours, examples. Built in also:
  `offset_wrist.py` (id `crx`, the CRX 1-D search); example: `spherical_wrist_example.py` (the industrial closed form
  from the axes with subproblems; EAIK's solution set on the LR Mate, ABB and KUKA). The guide to designing a solver:
  docs/ik_solver_guide.md.
  A solver is `solve(problem) -> joint vector | list of them | None`; `problem` gives the chain's joints and limits,
  the seed (the current values), the target (root frame), `fk`, `jacobian` (matches `error`), `error`, `axes` (for
  geometric solvers), `clip`, `random`. The studio verifies every solution with Pinocchio (reached: 0.1 mm and
  1e-3 rad; within the limits), times the call, counts its fk and jacobian calls, and shows what it printed and any
  traceback; the file is reloaded when it changes on disk (edit, save, solve). "New solver..." copies the example
  into `ik_solvers/` with your name; "Benchmark" runs any solver (built-in or yours) on 30 random reachable targets
  from the zero pose (success, median and slowest time, error). Solvers also drive the 3D target (dragging applies
  the first reached solution). Files run in the studio's process, only from `ik_solvers/` folders. UR5e, 30
  targets: the damped-least-squares example 97 %, median 3.3 ms.
- **Gravity torques** from Pinocchio's RNEA, at the same pose: an independent computation of Checks step 3. They
  agree to 1e-14 N·m on ANYmal D, UR5e and FR3. Note: Pinocchio's `computeTotalMass` leaves out the links welded to
  the fixed root (ANYmal D: 25.2 of 64.5 kg), so the studio's own mass totals stay.
- Kinematics tab: robot and frame (a list with the chain ends first: tools, TCPs, hands, feet), DoF card, Jacobian
  card (metrics, singularity verdict, heatmap, singular values), IK card (target position and roll-pitch-yaw, "from
  current pose", "solve and move", drag in 3D, collision check, the result: reached, errors, iterations, starts,
  joints at a limit), gravity card. API: `/api/kinematics`, `/api/ik`, `/api/ik_target`. Tested
  (`tests/test_kinematics.py`: a planar two-link arm with its analytic Jacobian, workspace and gravity; the app on
  the built-in backend; UR5e from GitHub).

### 3.13 Arm design: how the joint axes make the IK easy (industrial arms against UR and FR3)

`studio/arm_design.py`, in the Kinematics tab ("Arm design", "Compare arms", and "all analytical solutions" in the
IK card). Example world: `examples/industrial_arms` (FANUC LR Mate 200iD, ABB IRB 1200-5/0.9, KUKA KR 6 R900 sixx,
UR5e, Franka FR3), each vendored from its ROS-Industrial or vendor package with `tools/vendor_model.py` (expanded URDF,
only the meshes used, license, SOURCE.md with repository and commit), all in the same task pose (tool 0.45 m ahead,
0.45 m up, pointing down: the analytical solution nearest the zero pose).

What it computes from the model (Pinocchio, zero pose): each joint axis as a line; for each pair of neighbours,
parallel / intersecting / skew with the offset; the DH parameters (modified, Craig) recovered from the lines; whether
the last three axes meet (spherical wrist, residual); the kinematic family and whether a closed form is known (EAIK,
subproblem decomposition, BSD-3; built from the same axes and the studio's tool frame); every analytical solution,
each checked with Pinocchio's forward kinematics; the reach; and a benchmark: random reachable targets (forward
kinematics of random values within the limits) solved by both solvers. In the 3D view, "axis lines" draws the chain's
axes as long lines and the wrist centre, so parallel and intersecting axes are seen.

DH parameters recovered from the URDFs (mm) match the manufacturers' published values: FANUC LR Mate 200iD
a1 50, a2 330, a3 35, d4 335, d6 80; ABB IRB 1200 a2 448, a3 42, d4 451, d6 82; KUKA KR 6 R900 a1 25, a2 455, a3 35,
d4 420, d6 80; UR5e a2 425, a3 392.2, d4 133.3, d5 99.7, d6 99.6 (tested).

| Arm | Axes | Layout (EAIK family) | Exact solutions (within limits) | Analytical | Numerical: success, median, slowest |
|---|---:|---|---|---|---|
| FANUC LR Mate 200iD | 6 | spherical wrist, axes 2 ∥ 3 | 7.2 (4.7) | 23 µs | 97 %, 1.5 ms, 370 ms |
| ABB IRB 1200 | 6 | spherical wrist, axes 2 ∥ 3 | 8.0 (5.1) | 25 µs | 98 %, 1.1 ms, 380 ms |
| KUKA KR 6 R900 | 6 | spherical wrist, axes 2 ∥ 3 | 7.6 (5.0) | 20 µs | 98 %, 1.5 ms, 390 ms |
| UR5e | 6 | axes 2 ∥ 3 ∥ 4, offset wrist | 6.9 (6.9) | 33 µs | 100 %, 1.9 ms, 235 ms |
| Franka FR3 | 7 | redundant; joint 7 held and swept (24 values): spherical shoulder | 76 per sweep (20) | 0.29 ms | 97 %, 33 ms, 380 ms |

(30–50 targets each, studio process alone; inside the running studio the times roughly double. Analytical error:
1e-13 to 1e-10 mm, i.e. floating point. Numerical: damped least squares from the zero pose, up to 12 restarts,
stopping at 0.1 mm.)

Evaluation:
- **The industrial layout is designed for the IK.** FANUC, ABB and KUKA make the same two choices: the last three axes
  meet in one point (a spherical wrist) and axes 2 and 3 are parallel. The first separates position from
  orientation (Pieper, 1968): the wrist centre is the tool point minus the fixed tool offset along the tool axis, it
  depends on axes 1-3 only; axis 1 turns toward it, axes 2 ∥ 3 reach it as a planar two-link arm (cosine law); the
  wrist's three axes then produce the orientation as Euler angles. Every step is closed form: up to 8 exact
  solutions (front/back × elbow up/down × wrist flip/no flip), the configuration an industrial controller asks the
  programmer to choose (FANUC's configuration string). No iteration, no convergence question, microseconds; the
  singularities are also simple to state (wrist: axes 4 and 6 aligned, joint 5 at 0; elbow: arm stretched; shoulder:
  wrist centre on axis 1), so the controller can avoid or handle them by rule. The small offsets (FANUC a1 50 mm,
  a3 35 mm; KUKA a1 25, a3 35) do not break this: they keep axes parallel or intersecting.
- **UR trades the spherical wrist for three parallel axes.** Its wrist axes are offset (the last three miss a common
  point by 50 mm), but axes 2, 3, 4 are parallel, which still gives a closed form with up to 8 solutions. The offsets
  let every joint turn ±360° without the links colliding (all solutions within limits: 6.9 of 6.9) and keep the
  hollow-shaft modular joints identical; the price is a sideways shoulder–wrist offset (d4 133 mm): to put the tool
  straight ahead of the base, axis 1 turns 17° (example world), and its singularities are less intuitive (wrist
  singularity when axes 2-4's plane contains axis 6).
- **A 7-axis arm cannot be "solved", only parameterised.** FR3 has one redundant axis: the solutions form a family.
  Holding one joint (joint 7, as in Franka's analytical IK) leaves a 6-axis arm with a closed form; sweeping it gives
  dozens of solutions per target. Numerical IK is 15-20 times slower here (one solution, from one start); the
  redundancy is used for other goals (elbow position, joint limits, obstacles).
- **Numerical IK is general but unreliable in the tail**: 97-100 % success and a slowest case of several hundred
  ms (restarts) even on these arms, where the analytical solver never fails and takes the same time for every
  target. This is the practical reason industrial controllers use closed forms, and why the mechanical design keeps
  them possible.
- Not covered: whether the real robot matches its model (calibration, 3.12 note); collision-free choice among the
  solutions (each can be applied with the collision check; picking automatically is a next step).

### 3.14 FANUC CRX: an offset wrist, solved by a 1-D search

The CRX-10iA is vendored from FANUC's official ROS 2 description (FANUC-CORPORATION/fanuc_description, Apache-2.0)
into `examples/robots/fanuc_crx10ia` (the robot library) and stands next to the LR Mate. Its axes, from the model: 1 meets 2,
**2 ∥ 3 (540 mm)**, 3 meets 4, 4 ⟂ 5 meet, 5 ⟂ 6 meet; the 4-5 and 5-6 points are 150 mm apart along axis 5 (DH d5),
so the last three axes have no common point: no spherical wrist, no Pieper decoupling, and EAIK knows no closed form.

`studio/ik_solvers/offset_wrist.py` (a solver file, id `crx`; also what the analytical solver uses for this layout) solves it after Abbes & Poisson (Robotics 13(6) 91, 2024; also crx_kinematics): the 5-6
point W and axis 6 follow from the target; axis 5 is perpendicular to axis 6, so joint 4's origin lies on a circle of
radius 150 mm around W (angle q); joints 1-3 place it (the arm plane through axis 1, the elbow closing the triangle
shoulder-elbow-O4, up or down); the forearm must be perpendicular to axis 5: f(q) = 0, one scalar equation. Roots:
720 samples per elbow branch, Brent's method, plus a check at the reach boundary (the stretched elbow, where f stops
being defined: a root there was missed at first, 1 target in 30). Each root gives joints 1-6 by rotating one axis at
a time (subproblem 1), joint 1 facing or turned away: up to 16 solutions. The layout is detected from the axis lines,
not from names, so any arm built this way (CRX-5iA ... 30iA) uses it.

Checked on 200 random reachable targets: every solution exact (Pinocchio FK, 1e-10 mm), the generating configuration
found in 200 of 200, 4 / 8 / 12 solutions for 12 / 178 / 10 targets (16 is possible at special poses; Abbes & Poisson
report 0, 4, 8, 12, 16). 50 targets: 8.1 solutions, all within the limits; 13.8 ms in Python (the crx_kinematics C++
reports about 50 µs), against 23 µs for the LR Mate's closed form; numerical IK 100 %, 1.3 ms median, 180 ms slowest.

Evaluation of a report on CRX IK (received 2026-12-04): correct: no spherical wrist, so no Pieper decoupling; up to
16 solutions; a 1-D reduction with closed-form steps around it; crx_kinematics at about 50 µs. Wrong or misleading:
"J2/J3 perpendicular" (they are parallel, 540 mm, as on the LR Mate; the difference from UR is J4 ⟂ J3 instead of
J4 ∥ J3); "d6 ≠ 0" as a cause (every arm has a tool offset; the cause is d5 ≠ 0, the 4-5 and 5-6 points apart);
"the free angle is J1 or J6" (the parameter is the direction of axis 5 around axis 6, equivalent to J6 only up to the
remaining unknowns); "seeding guarantees branch continuity" (seeding helps; continuity on a path is kept by tracking
the configuration, and the analytic set lets a controller pick the same branch). Unverified: the controller's "dual"
configuration flags (a third-party documentation site; Abbes & Poisson note Roboguide gives only 8 of the 16);
repeatability ±0.03 mm (FANUC's sheets give ±0.04 mm for the CRX-10iA); 0.3-0.5 mm absolute accuracy, reducer types
and per-joint torque sensors (a vendor blog, not FANUC). The accuracy argument ("a spherical wrist concentrates
tolerances") is weak: a calibrated model of any arm has the same number of kinematic parameters, and once identified
the real axes of a "spherical" wrist do not meet exactly either, so a calibrated controller corrects the nominal
closed form iteratively in both cases.

### 3.15 Layouts (DXF floor plans) and generated equipment

A plant layout is drawn in 2D CAD. A `layout` element puts one on the floor (`studio/cad/dxf.py`, ezdxf, MIT):
modelspace flattened to line pieces (5 mm chord error), blocks expanded (layer-0 entities take the reference's
layer, as in AutoCAD), texts always and dimensions, hatches and leaders by default left out, 3D solids left out with
a warning. Units from `$INSUNITS`; a unitless drawing is taken as millimetres with a warning, and a result over 3 km
or under 0.5 m is flagged. The drawing's lower-left corner goes to the element's pose (plant drawings sit far from
their own 0,0), or its own 0,0. The read is cached per file version: a 1.7 MB drawing (8,100 entities, 51,000
pieces) reads in 1.5 s.

- The studio reads the drawing (the workers stay free of ezdxf) and draws it as one line-segment node in the layer
  colours (white and pale ones darkened for the light floor); the ground grid grows to cover it.
- `walls: {LAYER: height}` makes each piece of those layers a static box (`wall_thickness`), sent to the worker like
  a generator's boxes, so the built-in collision check, MuJoCo and Isaac all see the walls and fences. At most 3,000.
- The drawing's block references (INSERT: name, position, rotation, layer) are placement points: "Place" moves a
  robot or a prop onto one, with the block's rotation, as one edit (`POST /api/place`). A robot base drawn as a
  block, rotated to face its conveyor, places the robot facing it.
- DWG is a closed format: it is read only through the ODA File Converter (`ezdxf.addons.odafc`), when installed;
  otherwise the message says to install it or to save the drawing as DXF. LibreDWG (GPL-3) is not packaged on
  Ubuntu 26.04.

Equipment follows plc_simulator's numbers (`heights.py`, `equipment_geometry.py`): the origin at the start of the
equipment on the floor, travel along +x, the belt or roller top at `height` (0.75 m). Each kind is built from boxes and
cylinders (`studio/workers/shapes.py`), the element's colour on the frame:

| Kind | Parameters | Parts |
|---|---|---|
| `belt` | length, width, height, frame, leg_pitch, drum_d | belt, two drums, side frames, legs and braces |
| `roller` | length, width, height, roller_d, pitch, frame, leg_pitch | rollers (at most 200), side frames, legs |
| `diverter` | length, width, height, stroke (0 home .. 1 across), side (+1 pushes to +y), push_speed, reach (m past the far edge at a full stroke: 0 the edge, the default; was 85 % of the width) | a belt section, a paddle pusher beside it: body, guide rods, push plate (as plc_simulator's `pusher_parts`) |
| `wheel_sorter` | length, width, height, rows, columns, steer_deg | a deck of pop-up wheels turned by the steer angle, side frames, legs |
| `elevator` | length, width, height, levels, level_height, platform (level, 0 .. levels - 1) | four masts, top beams, a carriage with a roller deck at the platform's height, level marks |

Also: `curved_belt` and `curved_roller` (origin at the circle's centre; radius of the centre line, width, start_deg,
end_deg: larger end turns counter-clockwise), `source`, `chute`, `ir_sensor`, `laser_banner`, `control_panel` (section 3.16). The
built-in backend and Isaac show all of it as static geometry; MuJoCo runs it.

### 3.16 Material flow in MuJoCo

`studio/workers/flow.py` runs between MuJoCo's steps; the parts of the equipment are tagged by `shapes.py` (a conveying
`surface`, a moving `group`, drawn-only).

- Motors, ramped like plc_simulator's `drive.py`: a conveyor's belt (m/s, `accel`); a diverter's stroke; an elevator's
  lift (levels) and deck; a wheel sorter's steer motor per row and drive motor per wheel. `speed` is the set speed at
  the start; commands change everything while running (`POST /api/command`, the Explore panel).
- Traction. The surfaces are slippery (geom priority `physics.mujoco.surface_priority`, 1, and friction
  `surface_friction`, 0.001; the parcels' own friction against everything else `parcel_friction`, 0.5; all in the
  Project tab's physics card), so the traction is the only drive. `physics.mujoco.traction: kinematic` (default,
  plc_simulator's): a parcel on conveyors takes their surface velocity (each conveyor its share of the contacts) eased
  over the conveyor's `catch_up` time (0.1 s), turns with a curve (its velocity turned with the surface each step, or
  the easing lags and drifts outwards: 10 cm over a quarter circle before), roll and pitch held at zero. `friction`:
  pulled towards the surface velocity by at most grip * m * g (a conveyor's `friction`, shown as grip μ; it slips on
  hard starts; its time constant scaled by catch_up the same way), roll and pitch damped. Each conveyor can choose its
  own (`traction: project | kinematic | friction`): a parcel follows the conveyor it touches most. Explore changes
  traction, catch-up and grip live while it runs (commands), "Keep" writes them into the project. Either way a parcel
  a machine touches (the pusher plate) is left to the contact, and gravity, falls and parcel-parcel contacts are
  MuJoCo's.
- Rollers carry as belts do: a roller conveyor (straight, curved, an elevator's deck) collides on one flat surface,
  not drawn (`draw: False`: the workers skip its meshes; MuJoCo puts it in geom group 4), and its rollers are drawn
  only. Before, each roller was a contact: a bumpier ride and many more contacts.
- Found on the way: a 12 mm belt slab made resting parcels jump (MuJoCo box-box contact against a very thin box); the
  belt is a 50 mm slab. On frictionless surfaces a box rocks on its edges forever: the kinematic model holds roll and
  pitch, the friction model damps them.
- Moving parts are mocap bodies placed by their motors every step: they push and lift parcels by contact.
- Sources: MuJoCo cannot add bodies while running, so each source has a pool (`pool`) of boxes, sizes and masses drawn
  (seeded) from its ranges, parked under the floor with no contacts and gravity compensated until spawned into its
  area, every `interval` +- `jitter`, while the area is clear. Collisions are switched per geom and per body (the
  broad phase keeps a per-body mask compiled from the geoms: setting only the geom left parcels falling through).
- Chutes: a parcel's centre inside the bin counts it; `delete` returns it to the pool, `keep` leaves it and the chute
  is full at `capacity` until emptied. Each keeps the times it counted: its rates per minute and per hour (averaged
  since counting started) and the count of the last minute, reset with its count. `wall: 0` leaves the walls out (a
  table: it counts parcels up to 0.4 m above its floor); `open_side` (none, entry, far, left, right) leaves one wall out
  to pick parcels from. A box part of size 0 is never built (MuJoCo refuses it).
- Held parcels: out of the pool but held still by the code, not the physics (no contacts, gravity compensated, no
  velocity): on a pallet's stack, at a robot's tool, gliding onto a stack. They are out of the traction, the chutes'
  counts, the sources' area checks and the robot's place check.
- Pallets (`kind: pallet`, a source): a full pallet's boxes (`pallet_grid`: one size, columns along x, rows along y, a
  1 cm gap, every other layer turned 90 degrees when as many fit) plus `spare` make the pool; loaded at a reset, again
  `refill` s after it is empty (if the pool has them back), or by the `refill` command. The boxes are held until a
  gripper takes one.
- Robots moved by a robot program (`control: external`; `ExternalArm` in flow.py, studio/robot_link.py,
  studio/robot_program.py). The split is a real cell's: the simulator is the robot's drives and gripper, the line's
  controller (`step(io)`) is the PLC, the robot program is the robot controller, a separate process.
  - First version (replaced): a `Picker` in flow.py planned and ran the arm inside the physics loop (its own IK on a
    scratch MjData, the task logic, the trajectory). That made the simulator the robot controller: a real program
    could not take its place, nothing was fed back, and the IK duplicated the Kinematics tab's solvers.
  - The simulator: at every physics step the joints follow the latest command's reference q + dq (t - t_cmd), held
    at most `robot_link.HOLD` (0.1 s) ahead, within their limits, set kinematically (ideal position servos; gravity
    compensated), and set again after the frame's last step so the state reported is the reference. The suction
    gripper: while `grip` is on and nothing is held, the box whose top face is within 3 cm under the tool body's
    origin is taken off its pallet and follows the tool; off, it is a free parcel where it is. After every scan the
    state goes out (joints, velocities, tool pose, holding).
  - The program: tasks queue; a pick or a place is planned when it starts (IK through studio.ik_plugins on the robot's
    own URDF with Pinocchio, the tool pointing down at the yaw or yaw + 180 degrees, whichever moves the joints
    less; its approach axis found from the last joint), then sampled at the time of each state (simulated seconds:
    it pauses with the simulation, follows 4x) and answered with a command. Grip and release wait for the
    simulator's `holding` (1 s, else an error with the reason). Time going backwards (a reset, a rebuild): tasks
    dropped, the reference starts where the robot is.
  - The link: fastmq shared memory, one writer and one reader per topic, JSON. A writer starts a fresh segment, a
    reader re-attaches when its writer is gone (closed or dead), so either side restarts freely; the worker closes
    the old scene's topics when it rebuilds. `sync: lockstep`: after publishing a state the worker waits (up to 1 s)
    for the command that answers it; the pallet line runs 4.6 x real time that way with the program in its own
    process, and the test runs it.
  - Found on the way: the fastmq binding's subscriber with `connect_timeout=0` never attached (the C++ connect loop
    runs only while the timeout lasts); the binding now gives it at least 100 ms after it has found the segment.
- Inner and external controllers (`ControllerRef.type`). Inner: in the simulator's loop, once per scan (step(io)
  files, the joint hold): signals and fast logic. External: standalone processes (studio/external.py), the parts a
  real cell runs on their own computers: the robot controller (studio.robot_program) and the PLC (a step(io) file
  run by studio.external_controller), or any command. Their lifetime: a sync after each build starts, stops or
  restarts them to match the project; opening another project stops the last one's before it builds (they ran on
  until the new one had built), and a project that does not build stops them too (it returned before the sync: the
  last project's PLC and gateway ran on); the panel asks before a switch, open or new project while any runs, and
  Stop all stops them together (kept as stopped: an edit's sync leaves them so).
  - The IO bridge (studio/controllers/io_bridge.py, an inner controller) is the fieldbus between them: every scan it
    sends the inputs (every unit's live state, the pallets' boxes, the parcels on each conveyor, the robots as the
    simulator has them) and applies the PLC's outputs (commands, notes). The external runner gives the PLC file the
    same io as an inner controller, built on those messages; so a cell's logic moves out of the simulator unchanged
    (examples/pallet_line: controller.py became plc.py). `lockstep: 1` in its params waits for the PLC's answer.
  - The inputs' format (studio/bridge_codec.py). JSON was the first: self-describing, any language parses it, easy
    to read in a log; but it is formatted and parsed every scan, 250 times a second, though almost all of it is the
    same numbers in the same places. Now a layout message (JSON, sent when the shape changes: a note appears, a box
    leaves a pallet, a robot's status changes; to a PLC that connects; once a second) holds everything that is not
    a number and each number's slot, and each scan sends a binary frame: a 32-byte header (b"SBF1", the layout's
    id, counts, t), the numbers as float64, the parcels per conveyor (int32) and their positions (float64 x 3).
    The encoder keeps each block (a unit, a pallet, a robot) while its value is the same and its tree's JSON while
    only its numbers change; the parcels come from one C call (flowkern.c parcels_on_rows). The decoder reads a
    block only when the program asks for it. Measured (tests/_bridge_check.py, the filled long line): encode 108 us
    (JSON 140), decode one unit 21 us (JSON 112), 5.0 kB a frame (5.5); decoded, it equals the JSON to its 4-decimal
    rounding. The outputs (PLC -> simulator) stay JSON: a few commands now and then, not a full image every scan.
    `json: 1` in the bridge's params sends the JSON document per scan of before.
  - Each topic has one reader: the robot's `task` and `status` are the PLC's, so the simulator no longer reads them
    (the robot program puts its status into its commands too, for Explore). io.robot in an inner controller only
    reads the robot.
  - The studio runs the external ones while the project is open, saved and on MuJoCo; a changed entry restarts its
    process, a removed or switched-off one stops; rebuilds and resets do not touch them (they re-attach). Their
    output is a log: "<t> <LEVEL> <text>" lines at that level and simulated time, others at info (error for a
    traceback or an "error" line). They die with the studio: SIGTERM by the kernel (PR_SET_PDEATHSIG) when it dies
    however it dies, all started from one long-lived thread (the signal follows the starting thread: started from a
    web request's thread, a process died when the request ended); atexit stops them on a normal exit. The signal
    is set by studio/_launch.py in the child, which then execs the command (preexec_fn is unsafe with threads), and
    it exits at once if the studio died before. Each process leads its own process group; Stop signals the group,
    so what the process started goes too. Output is read as UTF-8 with bad bytes replaced.
  - Approval (after a safety audit, 2026-12-06): a project's entries run only once the user allowed them, per
    project file, `use` and `args`, remembered in ~/.config/robot_studio/trusted_controllers.json; changed
    arguments ask again; the studio's robot program is exempt. Opening someone else's project runs nothing by itself.
  - The web API (studio/web.py) answers only this machine's own page: Host must be an address or localhost (DNS
    rebinding), a foreign Origin is refused, and every POST to /api/ carries the session's token (X-Studio-Token,
    from a <meta> tag in the page). Before this, any website open in the browser could add an external controller
    and run a command. The requests that change the project or the processes run one at a time (one lock).
  - fastmq subscribers reconnect by themselves (the binding): one made before its publisher attaches when it comes;
    one whose publisher is gone and whose topic is a new segment (another inode and ctime) re-attaches; the size check
    runs at every attach. So the processes start in any order and restart freely.
- Stacking chutes (`mode: keep`, `stack: pallet`): a pallet on the bin's floor (the slide ends on it); a parcel that
  lands is held and glides (0.6 s, an arc) to its place: rows along x, the next row along y, the next layer on the
  tallest of the last (a shelf packing, long side along x); `stack_height` caps it, then `stack_full` and the next
  parcels stay where they fall. Empty parks the stack (a new pallet).
- Sensors: `mj_ray` against geom group 3 (parcels only); blocked state, rising edges; the app draws the beams green or
  red, redrawn only when a beam changes.
- The controller (the line's PLC program): `controller:` in the project names a Python file; the worker loads it at
  every build and calls `step(io)` once per scan after the sensors, `reset(io)` on a reset (or each block's reset if
  it only lists LOGIC). `io` (flow.ControllerIO): time, element states, sensors (blocked, new edges since the last
  scan, a curtain's measurement), parcels on a conveyor in its frame, commands now or later, notes shown in the
  element's live block, a memory, a log. An exception stops the controller and is shown, the scene keeps running.
  `studio/workers/controls.py` has blocks: DivertOnSensor, SteerOnSensor, ElevatorCycle, MergeGate (zipper merge:
  an induction waits at its gate eye while the main belt is busy where it joins), RunWhen (interlock). This replaced
  the diverter's and elevator's built-in automatic modes. A PLC link (MQTT / TCP) would drive the same commands.
- Chutes can have a `slide` from `entry_height` down into the bin (its entry wall removed, low friction); a
  diverter's discharge side has no frame (a rail below the belt instead), belts and rollers have `open_side` and
  `openings` ("left:1.6-2.4, right:2.6-3.4": gaps where conveyors merge), a wheel sorter `open_side`.
- A laser banner with `mount: top` hangs vertical beams across the conveyor (in a gap between two): it scans at the
  physics rate; a parcel's width is the spread of the blocked beams (one pitch resolution), its length the distance
  it travels under them (the hit parcel's own speed, as an encoder would give). Within 1 cm on a 400 x 300 mm box.
  A laser banner has 16, 24 or 32 beams (shapes.banner_beams; another number in a project: the next of these), so
  its beam bits fill whole bytes of a fieldbus image.
- Parcels: clear all (asks first), all sources on or off, the number out, delivered and the delivery rate: a card at
  the top of Explore, there only when the project has a source; a source has no mass of its own.
- The app redraws only bodies that moved (a line has hundreds of static parts): examples/conveyor_line (349 bodies,
  up to 24 parcels) plays in real time; MuJoCo alone runs it at about 1.5 x real time.
- An edit rebuilds the world but redraws only what changed: each body's frame stays (found by its name, moved to its
  new pose) and each mesh whose GLB is the same (a digest); the rest (lights, floor, layouts, beams, highlights) is
  removed and drawn again. examples/fieldbus_line, a sensor moved: 0 of 850 meshes (1.3 MB) sent again, the edit
  0.3 s instead of 0.75 s in the studio (and no re-parse in the browser).
- Performance with hundreds of parcels (examples/long_line: a 113 m loop, 2 m/s, 240 parcels; `tools/bench_flow.py`
  runs a project in the worker without a browser and reports the real-time factor and where a frame goes; the worker
  times its traction, MuJoCo's steps, the per-frame flow and the state it sends). First measured at 0.19 x real
  time (175 ms a 33 ms frame). Three fixes:
  - every request and reply waited about 40 ms: Nagle's algorithm holding a message's payload for the ACK of its
    length header, which the other side delays. TCP_NODELAY on both ends (`protocol.no_delay`): 42 ms to 1.3 ms;
  - the traction looped in Python over every contact at every step: now arrays over the contacts and the parcels
    (`np.unique` of the parcel-conveyor pairs, a conveyor's surface velocities for all its parcels at once,
    `Unit.surface_velocities`): 93 ms to 12 ms a frame. Checked against the loop on the same state: the same
    velocities (1e-21);
  - the app moved every parcel's frame (two messages each): the parcels are one instanced node (a unit box scaled to
    each, `add_batched_meshes_simple`), one update a frame: 17 ms to 0.3 ms.
  Then MuJoCo's contacts (about 1100) are most of a frame: 36 ms at 2 ms steps. The kinematic traction needs no
  fine step: at 4 ms the worker runs the loop at 1.3 x real time (5 ms: 1.4 x), and the app with a browser keeps real
  time with 230 parcels. The long line uses 4 ms.
- Speed (the simulation bar): the speed asked for (0.1x to 8x, or max: frames back to back) and the speed it really
  runs at, simulated over wall seconds across the last 2 s, with the lag and the slips; green when it keeps up.
- Locked to the wall clock (`app._loop`), so a controller running beside it (a PLC, D11's line logic over a link)
  sees simulated seconds as real ones. The simulated time is due to be speed x the wall time since play (or since the
  speed changed); each frame runs the steps that bring it there, up to CATCH_UP (4) frames' worth, so a slow frame
  is made up in the next ones; frames wake on absolute deadlines 1/30 s apart, so oversleeping does not add up.
  Behind by more than MAX_LAG (0.5 s): the machine cannot keep up, the schedule restarts from now and the slip is
  counted. Before, each frame stepped 1/30 s and slept the rest: rounding (8 steps of 4 ms for 33.3 ms) and every
  late frame were lost, 1x ran at 0.95x. Now 1x runs at 0.998-0.999x with 0.1 ms of lag (the long line, no browser);
  at 2x it reaches what the machine can do (1.93-1.96x there, a slip when the line is fullest).
  Next for a PLC: a time source both sides share (the simulated time published with the I/O), or lockstep (the
  controller advances the simulation a cycle at a time) when it must not drift at all.
- The scan (`physics.mujoco.scan`, 4 ms of simulated time; whole physics steps, at least one). Sources, chutes,
  sensors, the inner controllers (the IO bridge to a PLC) and the robots' states run every scan, counted across the
  worker's step calls, not once per 1/30 s frame. While playing, each frame asks for the steps up to where the
  simulated time is due at the frame's end and the worker paces them: each scan waits until its own simulated time
  is due on the wall clock (`step(pace=...)`), so an external PLC gets its inputs every scan period in real time.
  Measured on the pallet line (PLC and robot program as processes): before, the PLC scanned once per frame, 34 ms
  of simulated time apart at 1x and 134 ms at 4x (a frame's 67 steps back to back, then a sleep); a sensor change
  took up to two frames to act on (about 68 ms at 1x). Now its scans are 4.0 ms apart in simulated and in wall time
  (p99 4.17 ms wall at 1x) and every answer arrives before the next scan, so a change acts within two scans (8 ms).
  At 4x it holds 4.0x with no slips, the worker busy about 27 of each frame's 33 ms: scans run back to back when it
  falls behind, and 82-96 % of the answers make the next scan (the rest the one after, 4 ms later). To afford 250 scans a second
  the scan's and the step's costs came down (17 steps of the pallet line: 11.8 to 7.0 ms of worker time): the
  conveyor traction keeps its contact grouping while the contact pairs stay the same (205 to 70 us a step), the
  bridge sends a pallet's boxes again from cached JSON until one moves and rounds with numpy, and fastmq's
  `publisher_alive` holds the verified writer by a pidfd (7 to 0.7 us; the bridge asks it every scan). A chute
  finds the parcels inside it with one array test instead of a loop over the pool: the long line (4 ms steps, so a
  scan every step) runs a frame in 12.6 ms (11.6 with a scan per frame, 15.5 before the chute's change).
- Speed against accuracy (the filled long line, 182 parcels, 30 s each, mj_step alone; tools: the line's own
  outcomes: eye_lap edges, parcels into the chute, deepest parcel-parcel penetration, tilt rate, speed error):
  implicitfast/Newton 0.96 ms a step; Euler 0.77, the same outcomes to the digit (nothing on the line is damped, so
  the implicit part does no work); CG 0.83, a chute parcel fewer, penetration 28 mm (23) and 3x the tilt; Euler+CG
  0.68 but a 405 mm penetration; PGS 1.05; a dense Jacobian 8.4; islands off within noise; no warm start 0.95 and
  more tilt. A 6-10 ms timestep runs 1.5-2.3x faster per simulated second, but with implicitfast parcels sink
  through each other (410-620 mm) and the chute gets 85 in place of 97; 8 ms Euler holds (16 mm) but the scan
  follows the timestep, so the PLC's cycle would be 8 ms. Hence long_line uses Euler at 4 ms, `solver` and
  `iterations` are project options, and the default stays implicitfast (robots: joint damping, stiff actuators).
  The top bar shows the cost while playing (step ms, steps/s, the scan cycle's share of its wall-time budget).
  📈 plot beside it opens the history of the last 2 minutes (speed actual and asked, the cycle budget with lines at
  70 and 100 %, the time per step and the lag; sampled with each state while playing, CSV export).
- The flow with many units (examples/fieldbus_line: conveyor_line, a PLC over TCP and a 120 m loop of 200 parcels
  beside it; 2 ms implicitfast then): 0.78x real time in the worker, the flow's own Python 1.2 ms a step, as much as
  MuJoCo. Three fixes: a sensor (beams and light curtains) is read only while a parcel is near it (its beams' box,
  widened by the largest parcel's half diagonal, tested against the active parcels' positions with one array test;
  a beam already blocked is always read, so its falling edge is not missed); a motor's mocap bodies are placed only
  when one of its motors moved (a stopped or steady diverter, lift or sorter costs nothing; a belt has none); the
  motor ramp without numpy scalars. The flow went to 0.18 ms a step (1.3x), then 4 ms Euler (as long_line): 2.4x
  in the worker, and in the app with the gateway and the PLC at 1x the cycle uses 59 % of its budget with no slips
  and every answer applied at the next scan. What is left is MuJoCo's collision (about 970 contacts: broad phase
  0.23 ms, narrow 0.14, building the constraints 0.2-0.35 ms a step); next would be parked parcels (in a full chute,
  on a stopped belt) out of the broad phase.
  Measured again with the loop full (90 s in, about 190 parcels, 970 contacts) a step cost 2.0-3.6 ms in the app,
  50-90 % of the budget, sometimes over: the lag grows while it is over 100 % and a slip comes at 500 ms. The scan's
  own work was 0.79 ms of it: a source waiting for its area to clear tested every parcel slot in Python each scan,
  and the loop's source always waits (the PLC keeps it on below 200 parcels; the loop is dense enough that its area
  is rarely clear, so it stays near 182). Now one array test, and the free parcels' positions are gathered once per
  simulated instant for every source, chute and sensor (cleared when a parcel is activated, parked or held), the
  beams' directions once: the scan's work 0.31-0.41 ms, a step 1.5-1.7 ms in the worker (x2.2-2.6 real time).
  In the app (150 s at 1x, the gateway and the PLC running): a step 1.8-2.0 ms, 45-50 % of the budget, peaks of
  3.0-3.3 ms (75-81 %; not yet explained), no slips. The history plot sits in the panel under the simulation bar,
  four charts (the lag on its own, with the 500 ms slip line).
- MuJoCo on the GPU, evaluated (the filled fieldbus_line exported: 205 parcels, about 1000 contacts, 1944 dof;
  MuJoCo Warp 4.1 on the RTX 3070, a CUDA graph per step): one world takes 4.1 ms a step, 5.5x the CPU's 0.74 ms and
  more than the 4 ms timestep, so it could not even keep real time; 4.4 ms with the state copied to the CPU and
  back each step, as the flow (traction, sensors, chutes, the PLC's commands) needs. A GPU wins on many worlds at
  once: 16 worlds 0.43 ms per world-step, 128 worlds 0.15 ms (5x the CPU's throughput); 512 do not fit in 8 GB.
  That is for batch work (many copies of a line for tuning or RL), not one line in real time with a PLC. Found on
  the way: MuJoCo 4.1 on the CPU steps the same state in 0.72-0.75 ms against 3.11's 1.04-1.07 (with 968 contacts
  against 1035: its collisions changed), a 30 % gain worth an upgrade once checked.
- MuJoCo 4.1 (2026-12-06): a venv of its own (`~/.venv-mujoco4`: mujoco 4.1, numpy, trimesh with its loaders,
  mjviser, fastmq) named in studio.toml; the code needed no change (186 tests pass; the tests now take the
  interpreter studio.toml names). Outcomes against 3.11, same simulated time: conveyor_line, long_line and
  pallet_line the same to the parcel, fieldbus_line one lift parcel more; merge_demo not: about half its parcels
  reach the sorter (eye_sort 24 against 52 in 90 s). Its parcels stop at the sorter's entry, where the wheels stand
  8 mm above the belt feeding it (`wheel_sorter`: tops at height + 8 mm) after a 48 mm gap: each parcel climbs
  that step on its leading edge, and MuJoCo 4's native CCD (one point against a wheel's cylinder) leaves some on
  the edge, caught by the end frames. Native CCD off gives merge_demo 3.11's counts but changes conveyor_line's
  sorter (5 to 1 parcels down its chute), and flush wheels change merge_demo's split on 3.11 too (44:22 in place
  of 24:39). Not the simulator's to fix: merge_demo's two side inductions are not gated against each other, so
  parcels meet at the sorter's entry and any change in contact handling moves where they jam; the induction
  control (the PLC's) should keep them apart. Speed in the app, fieldbus_line full (150 s at 1x, gateway and PLC): a
  step 1.5-1.8 ms, 37-45 % of the budget, peaks 55-60 % (3.11: 1.8-2.0, peaks 75-81 %).
- Fewer contacts, evaluated (fieldbus_line full, MuJoCo 4.1): 989 contacts, 913 of them parcel on belt, box face
  on box face: 4 corners per pair (a box needs 3 to stand), already condim 1 (one constraint row each: the
  traction sets the speed, no friction needed); the other contacts have condim 3. Per step 740 us: collision 235
  (broad phase 102, narrow 133), constraints made 104, solved 250 (4 iterations, 187 islands). Legs and braces
  out of the collision (327 geoms, 5 contacts) save 5 % (the broad phase); the frames carry parcels (268 contacts
  go with them), so they stay. Fewer points per parcel would need another parcel shape (spheres under a box), a
  change of behaviour, not a setting.
- The browser and the simulation's cycle. The TCP gateway and the PLC are processes of their own; the browser's
  work was not: each frame the app sent the worker a frame's steps, waited for the reply, then drew it (the poses
  into viser, the contacts, the panel's events) before sending the next, and the worker sat idle meanwhile, its next
  scans late by that much and then run back to back. Measured on fieldbus_line at 1x (40 s, 86 parcels in view):
  the worker idle between frames p50 0.6 / p95 1.9 / max 3.2 ms without a browser, 0.8 / 3.6 / 7.4 ms with one.
  Now the loop is pipelined (`WorkerClient.submit` / `collect`): the next frame's steps go out as soon as a reply is
  read, before it is drawn, so the worker never waits for the app (idle 0.02 ms p95, max 0.04, either way); a
  request from the panel meanwhile keeps the submitted reply aside. Targets dragged in the panel reach the worker
  one frame later (33 ms). What remains is contention: a browser rendering the 3D view on the same machine takes
  CPU from the worker (headless Chromium renders WebGL in software: the worker's compute per frame 14 to 23 ms,
  the cycle budget 43 to 73 %; a GPU browser costs less).
- fastmq for the web side, evaluated: the worker's reply is 37 KiB a frame (poses as float32 arrays 33 KiB, the
  flow 4 KiB), 0.05 ms to pickle and 0.07 to unpickle, and with the pipeline it is off the cycle; the browser cannot
  read shared memory, its links are viser's websocket and the panel's events (7 KiB of flow JSON 10 times a second,
  0.2-0.3 ms). Shared memory would save about 0.1 ms a frame, nothing the cycle sees. It would matter for a viewer
  in a process of its own (several browsers, a remote one, a recorder) reading the newest state without the app;
  not needed now.
- The PLC test bed (tools/bench_plc.py): the long line filled (60 s, 182 parcels), then played in the real app with
  the IO bridge and a PLC process that answers each edge of eye_lap with a note; the round trip is the simulated time
  from the inputs showing the edge to the inputs showing the note. Profiled there (per 4 ms step, one scan each):
  traction 408 us (the contacts change every step on a moving line, so the grouping cache rarely helps), the bridge
  700 us (parcels_on one Python float at a time, 8 json.dumps of nested lists), the chute 44 us, MuJoCo 1030 us. Now:
  - the traction in C (flowkern.c's traction(), ctypes; compiled with the system's cc on first use, cached by the
    source's hash): the contacts grouped per parcel in fixed slots, the main conveyor, the pushed parcels, and the
    kinematic update for straight and curved conveyors; a wheel sorter under a kinematic parcel hands the step back to
    the numpy code, the friction traction stays in Python. 408 to 40 us a step; tests/test_flow.py checks it against
    the numpy code state by state (velocities within 1e-12, the parcels per conveyor equal).
  - unit.touch is built only when read (parcels_on, an elevator's deck), from the pairs the traction returns.
  - the bridge: every conveyor's parcels_on formatted in one C call from those pairs (fixed point by integers: printf's
    %f was 0.25 us a number), a unit's state JSON kept while the state is equal. 700 to about 130 us a scan.
  - the fell-off-the-world check over the parcel pool as one array test.
  Long line at 1x: 25.4 to 13.6 ms of worker time a frame (MuJoCo 9.5 of it); 2x now holds 2.0x (was 1.37x); 4x
  reaches 2.84x, MuJoCo's contacts alone (0.93 ms a 4 ms step) allow about 3x. The round trip is 8.0 ms of simulated
  time at every speed (two scans), 8.0 ms of wall time at 1x (p99 8.4).
- Found on the way: the conveyor line's diverter pushed a fixed 1.9 s after its photo-eye. When the elevator stops
  belt_2 the parcels queue and the push lands on the wrong one; the outcome then hung on the last bits of floating
  point (1, 4 or 7 of 8 rejects from the same run). `DivertOnSensor(confirm=...)`: decisions queued at the first eye,
  carried out when an eye at the diverter sees that parcel arrive (eye_div): 7 of 7, the same with either traction
  code.

Found while testing in MuJoCo: the global joint hold (kp 300, kd 8 on every joint, applied as an explicit force) makes
the FANUC CRX-10iA unstable at a 2 ms step (its light wrist); MuJoCo then resets the state itself, which looked like a
clock stuck near zero. The worker now reports MuJoCo's own resets as unstable (the app pauses and says so). The real
fix is per-joint gains or implicit damping and motor inertia (armature). The KUKA KR 6 and LR Mate models have no
inertia and cannot run in MuJoCo at all.

Polygon belts (`polygon_belt`): `outline` "x,y x,y ..." in the element's frame, `travel_deg` (the direction it
carries), `frame_edges` (edge i: corner i to i + 1). The slab is a new primitive, `prism` (an extruded polygon,
`shapes.prism_mesh`): one piece when the outline is convex, else ear-clipped triangles, since every backend collides
convex shapes (built-in: FCL convex hull; MuJoCo: a mesh geom, its hull; Isaac: a USD mesh, convexHull). The merge
demo's induction ends where its first side corner reaches the main belt's edge, and a triangle fills the rest flush
along that edge; its branch starts with a wedge flush against the deck's open side: 90 s, 75 parcels, none lost.

Control panels (`control_panel`): an operator's post with push buttons and lamps. `buttons` and `leds` are lists of
"name:colour" ("start:green, stop:red, reset:yellow"; colours green, red, yellow, amber, blue, white, black, gray;
names start with a letter, then letters, digits, _), as many as wanted, in rows of `columns` on a face tilted
`tilt_deg` towards +x at `height`; lamps in the top rows. Its state: `buttons` (name: held), `leds` (name: lit),
`presses` (counts). Commands: `press` (+ `seconds`; the panel's `press_time` when not given, 0 held until `release`),
`release`, `led` + `lit`, `leds` {name: lit}. A controller reads `io.state(id)["buttons"]` and lights
`io.command(id, led="running", lit=True)`; on the fieldbus each button is a BIT input and each lamp a BIT output.
Pressed by hand: a click on a button in the 3D view (pressed for press_time) or Explore (held while the mouse button
is down; a lamp button there lights or puts out a lamp, a lamp test). The 3D view draws the buttons and lamps as
nodes of their own, their colour and depth changed in place (an Explore click and the sim loop redraw them from two
threads: re-adding the nodes raced, viser superseding a node mid-creation).
Adding a device of another kind, layer by layer, with the panel as the example: `docs/new_device_guide.md`.

### 3.17 The Designer tab: sketch, place, snap, views (formerly the Layout tab)

Explicit modes (View, Sketch, Place); a tool is a click handler on viser's scene click (a ray met with the floor),
`POST /api/tool`. Every point goes through one path, clicked or typed (`tool_input`: `x,y`, `@dx,dy`, `length<angle`,
a bare number: a radius, or a length along the last direction).

- Sketch (`studio/cad/sketch.py`, numpy): lines `[x0, y0, x1, y1]` and arcs `[cx, cy, r, a0, a1]` (degrees,
  counter-clockwise; a circle 0 -> 0) in a layout element with no file. Tools: line (a chain; Finish ends it), rect,
  circle (centre and a point or radius), arc (centre, start, end the shorter way), trim (the entity under the click
  cut at its crossings with the others, the piece under the click removed; a circle needs two cuts), extend (the line
  end nearest the click grown to the first line or arc ahead), erase. The sketch is drawn and snapped like a drawing
  (arcs as 3 degree pieces) and can become walls.
- Place: `place` (one click), `conveyor` (start, end; the next starts at the end), `polygon` (corners; closed on the
  first corner again or with Finish; the frame at the first corner, x along the first edge), `curve` (centre, start,
  end), `along` (the straight run of drawing lines through the clicked one). A sensor or source on a conveyor takes
  its direction (the tangent on a curve), height and width.
- Snaps, each switched on or off, grid size set: endpoints, block references and equipment ends (rank 0), centres and
  intersections (rank 0.5, so an end wins where lines meet; crossings of the lines passing near the click and the sketch's true arcs), midpoints (rank
  1), the nearest point on a line, then tracking (`_track`): align (x or y within 0.6 radius of a feature point or the
  last point, the nearest such point; both: their crossing; with polar: where the polar ray meets the alignment line;
  the free coordinate on the grid) and polar (from the last point, a multiple of 15° when the pointer is within 0.6
  radius of that ray; the length on the grid), each with guide lines; then the grid; else the free point. The radius
  grows with the distance to the camera. Align and polar are off unless the panel asks (scripts keep plain snaps).
- Hover (`POST /api/hover {u, v}`, `app.hover`): the panel listens to pointer moves in the 3D view (same origin) and
  sends the position over the canvas, one request at a time; the server makes the ray from the camera of the browser
  that moved last (viser: position, wxyz, fov, aspect; +z forward, +y down), snaps it like a click and draws the
  marker (blue: a point, orange: tracking, grey: grid), the guide lines and a preview of the piece being drawn (a
  line from the last point, the rectangle, the circle, the arc, a picked point's line or arc). Checked in a browser:
  the hover ray and the click ray met the floor 1 cm apart (one pixel).
- Pick (`mode: pick`, `target {sketch, kind, index, which}`): the next click (snapped) moves a line's start or end,
  or an arc's centre, start or end (radius kept); then Select again with it selected. Move (`mode: move`, `target
  {element}`): the next click moves the element there (height and turn kept), then the tool ends.
- Height: a conveyor added by a tool whose ends or corners lie on another conveyor takes that one's height.
- Leaving the Designer tab ends Sketch and Place (a tool swallows 3D clicks, so selecting in Explore would not work).
- Hover camera: the panel sends its canvas size; the server takes the client whose camera reports that image size
  (CSS or device pixels), the latest moved among equals. Before, with a second browser open (a preview pane), the
  ray came from the other camera: the mark landed 0.65 m off. A curve's centre snaps as a centre (circle), not an end.
- Every placement is a preview first, by clicks too (`place`, `conveyor`, `curve`, a closed `polygon`): `_add` is
  captured into `tool.pending` (filled translucent green, outlined, with a travel arrow; a one-click item: its
  length x width or span, facing), the Place card's banner shows it with Create, Reverse, Cancel, and further clicks
  are ignored until it is created (Enter) or dropped (Esc). Reverse on a click-made one: a straight conveyor from its
  far end, a curve's start and end swapped, a polygon belt's travel or anything else turned half round. The banner
  also says what is being placed and the next click (step n of m).
- Rect: `rect` takes the tool's `yaw` as its sides' angle (two opposite corners in that frame); `rect3`: a corner,
  the end of the first side, then the width (a point, signed, or a typed number: to the left of the first side)
  (`_rect_corners`).
- Walls are elements (`wall`; `curved_wall`: radius, start_deg, end_deg, height, thickness, chords of at most 5°,
  the origin at the circle's centre): `walls_from_sketch` (`POST /api/walls`) stands them on the chosen sketch lines
  and arcs, or on all of a sketch, in one edit (`edit_many`: several edits, one undo step, one rebuild); a sketch's
  old whole-sketch wall height (`walls: {SKETCH: h}`) is removed with it. The Place tools take walls along a sketch
  line and curved walls along an arc, previewed. An update replaces a `walls` map whole (as `params`): before,
  removing a layer's wall height in the table left it in place.
- Drawing import: `POST /api/browse {path}` (a folder's subfolders and DXF / DWG files; places: the project folder,
  the workspaces, home) and `POST /api/import_drawing {path, copy}` (inside the project: used where it is; from
  elsewhere: copied into drawings/, a different file of the same name gets _1 ...).
- Upload: `POST /api/upload_drawing?name=FILE` with the file's bytes (the panel's file picker): saved in drawings/
  (the same bytes again: the same file; different ones: _1 ...), added as a layout.
- Crop and placement: a layout's `crop` [x0, y0, x1, y1] (m, the drawing as read) is applied where it is read, in
  the app and for the workers' walls (`dxf.crop`: Liang-Barsky clipping, block references outside dropped; with the
  lower_left origin the crop's corner becomes 0,0, so the pose places that corner). `POST /api/layout_preview` gives
  the uncropped drawing (the longest 40000 pieces of a huge one) for the dialog: an SVG with y up (zoom 1-40x: the
  slider, + / -, the wheel around the pointer, Fit, Zoom to crop; pan: right-drag or Shift+drag), a rectangle
  dragged or typed, the units (changing them re-reads the drawing and drops the crop), position and turn, optionally
  a click in 3D afterwards (the move tool). It opens after an import (upload or browse) and from the drawing's
  form, its sketch-manager row and Explore.
- Copy and paste: Ctrl+C keeps the selected element's id in the panel; Ctrl+V or Duplicate… starts the `paste` tool
  (target: the element): a click previews the copy (`_element_outline`: a generator's footprint, a prop's size, the
  box around a robot's links; at the click, turned), R adds a quarter turn, Create runs `paste` (a duplicate then
  its pose: one undo step), the tool stays for more copies. Delete (key or Remove) and removing a sketch, a drawing
  or a sketch line ask first in a dialog (Enter: yes, Esc: no).
- Undo / redo: the Designer's buttons and Ctrl+Z, Ctrl+Shift+Z, Ctrl+Y, in the panel or with the 3D view focused (a
  waiting preview is dropped first: it is not an edit).
- Snap marks are drawn in their own frame at the target (`position=`), under a name of their own: a node re-added
  under a name another kind of node had (the dot) kept that node's place, so the square was drawn where the last dot
  had been.
- From the sketch (`along`, `shape`): the click builds a preview (`_prepare`: the tool's own code run with `_add`
  captured, plus the sketch lines followed), drawn as the source lines (orange), the footprint (green) and a travel
  arrow; the same click again (the same adds) or `{finish}` adds it (`_confirm`), `{reverse}` re-prepares it turned,
  `{cancel}` drops it.
- Snap marks (`_snap_glyph`): green line segments around the target, as CAD draws them: a square (an end, an
  equipment end, a block, the first corner), a triangle (a midpoint), a circle (a centre), an X (an intersection), an
  hourglass (a point on a line); the grid and tracking keep the ball.
- Keys (panel and 3D view; the panel listens in the view's window too, since a click there takes the focus): Esc:
  `{cancel}` drops the points so far (`cancel_tool`), and when there were none the panel leaves Sketch or Place (or
  stops a one-off tool); Enter: `{finish}`; C: `{finish, close}` adds a line from the chain's last point back to its
  first (`tool["chain"]`, set on a chain's first click).

### 3.18 Explore: equipment, relations

- Type filter: All, Robots, Equipment (by category: conveyors, sources and chutes, sensors, shapes, layouts; grouped,
  with live speed or beam state), Links, Joints. Under All and Equipment, a category row and a kind row (belt, roller, diverter,
  ir sensor, laser banner ...): one filter (S.eqCat, S.eqKind, filterChips) for Explore, the Designer's element list
  and the Fieldbus tab. The camera views and the view lock are a bar of their own under the simulation bar. The robot bar holds robots only; clicking one also selects it.
- `app.relations()` (in the state as `relations`), from the project so it holds in every simulator: `on`/`carries`
  (a sensor's position or a source's centre on a conveyor's footprint), `feeds`/`fed_by` (a conveyor's exit points,
  8 cm past its end, a curve's end along the tangent, a polygon belt's edges facing its travel without a rail, a
  diverter's push side, a wheel sorter's sides, on another conveyor's footprint or in a chute), `triggered_by`/
  `triggers` (a `trigger` param), `infeed`/`infeed_of`, `controller` (the controller file names the element).
- The details card: an owner row (a link's or joint's robot; a robot's or equipment's project), the relations as
  chips, a conveyor's motor (live in MuJoCo; otherwise its set speed and on/off, saved), "Edit in Designer".
- From the sketch: `along` (a straight conveyor along a sketch line as drawn, else a drawing's straight run; a curved
  conveyor along a sketch arc, counter-clockwise as drawn), `shape` (a polygon belt filling the closed loop through
  the clicked line, followed turning as far left as possible at each corner, carrying along that line); reverse
  flips each.
- `emit(event_type, /, **payload)`: positional-only, so a toast's `kind` reaches the panel (before, every
  `emit("toast", kind=...)` raised a TypeError instead: the instability and worker-error toasts too).
- Automatic frame joins (`project._frame_cuts`, `shapes._trim_frame`): each conveyor gets the nearby conveyors'
  surfaces (convex footprints: rectangles, a curve's 5 degree pieces, a polygon belt's pieces) and its side frames
  are cut where they would stand over them (Cyrus-Beck, the footprints shrunk 4 mm so touching ends do not cut).
  Belts run their full length (the drums under the slab): no seam where conveyors meet.

### 3.19 Controllers

`Project.controllers`: a list of `{use, enabled, params}`. `use` is a built-in (`BUILTIN_CONTROLLERS`: `joint_hold`,
params kp, kd) or a Python file with `step(io)` relative to the project, or `studio:NAME.py` (a generic one shipped in
studio/controllers/). A file written before the list (`controller: FILE`) loads as that file. A project has no
controller unless one is added (the joints are limp); the joint hold is offered only when there is a robot. The app's joint hold
(`sim.hold`, kp, kd, sent with every physics step) follows the project (`_sync_hold`); `/api/sim` still overrides it
for the session. An edit that changes only built-in controllers does not rebuild the scene
(`_same_but_builtin_controllers`): the physics keeps running. The worker gets the enabled files' absolute paths
(`controller_files`, `studio:NAME.py` resolved to studio/controllers/, the generic ones); the flow loads each (an error stops only that
one), runs them in order after the sensors, each with its own `io.memory`, and reports `controllers` [{file, running,
error, steps, log}] and the shared `log` (and `controller`, the first, as before). A controller's log holds its own
entries {t, level, text} (`io.log(level=)`, `io.debug/info/warn/error`; a load error or the error that stopped it, at
level error; 200 kept): the details card filters it (that level and above), follows the newest, and clears it
(`/api/command {clear_log: FILE}`). Hover: the camera of the browser that last clicked in the 3D view (its pointer
events carry the client), when its canvas fits; the mark goes when the pointer leaves the view or the tool changes
(before, a mark stayed behind after a tool ended). Hidden sketches give no snap points.
- Hover calibration (`_calibrate`, `_hover_axes`): viser offers no hover event, so the hover ray is the server's
  model of the browser's camera; a model that is off (a stale aspect, a zoom, a page scaled differently than
  measured) misplaces the mark. Every click fixes that from facts: the panel reports where it saw the pointer go down
  (`/api/hover {down}`), viser's click carries the true ray; the ray in the camera's frame (x/z, y/z) against the
  panel's position, per axis, over the last 8 clicks on a canvas of this size, gives a line (two clicks apart) or
  the model's slope shifted onto one click. The hover then maps through it. Each click prints a line in the server's
  terminal: viser's pixel and the panel's, the true and the modelled camera-frame position, fov, aspects, the
  origin's distance to the camera (a stale pose). The panel sends the canvas's own aspect with every hover. No controller by
default (the joints limp); an old `controller: FILE` becomes that file. `POST /api/controllers`
(studio/controller_plugins.py, like ik_plugins) lists the menu without importing anything (ast: the docstring, NAME,
DESCRIPTION, a step function): the joint hold (an error "needs a robot" without one; the panel hides it), the
project folder's step(io) files (helpers left out), the workspace's `controllers/`, the examples; and the ones in use
with their descriptions. `new_controller(source)` copies an example or a shared one into the project (the copy
replaces it in the list), or writes the template. The panel: the list (order, on/off, kind, status), an Add panel
grouped by origin (Add, Copy to project, New from template, Rescan), and a details card for the selected one.
- Views: every browser's camera framed on the scene (bodies and drawings): top (straight down, +y up on screen; the
  up direction is set first, setting it re-aims the camera), front (from -y), side (from +x), iso, fit (the same
  direction), focus (the same direction, framed on the selected sketch line or arc, else the selected element, else
  the active sketch).
- Lock: viser cannot switch its camera controls off from the server, but the 3D view is served through the studio's
  own port (/viser/), so the panel reaches into it: a capture listener swallows pointer moves with the left button
  down (rotation) before the camera controls see them; clicks, right-button panning and the wheel pass. On in Sketch
  and Place. Checked in a browser: an unlocked drag moved the camera 5.7 m, a locked one 0, a locked click placed.
- Sketch manager: several sketches (layouts without a file); the active one (chosen, else the first) takes the
  tools; select a line or arc (list or Select tool: nearest within the snap radius; drawn orange, 6 px) to edit its
  numbers, pick its points in 3D, or delete it; show or hide a sketch; DXF import lives here.
- Polygon belts: an edges table (length, angle; carry along the edge either way, which sets `travel_deg`; a guide rail
  on it, which sets `frame_edges`). Rails stand `frame` above the belt (from under the slab), as guides, where a
  straight belt's side frame hangs from just above the belt down.
- The fieldbus (studio/fieldbus), after plc_simulator (tcp_framed_transport.py, io_layout.py, device_kinds.py):
  - Wire: magic 12 34 56 78, node id, frame type, payload length (the channel's byte order, LE by default), payload,
    the magic again; frame types IO 1, LAYOUT_CHECK 7, TEXT 9 (plc_simulator's numbers), LAYOUT_JSON 12 (ours: the
    layouts as JSON), HOLD 13 (ours: the client's output image as the line is now, its first one). The parser drops a byte at a time to the next magic on anything that is not a frame. The
    server keeps per client a writer thread with the newest frame per (type, node): a slow client is skipped ahead,
    never queued behind, and never holds up the simulation. The client reconnects by itself.
  - Image (tcp.py: Layout): packed as a whole, as plc_simulator packs a frame (paddng_component: every single bit
    first): all BITs of all devices first (bit 0 first, the last byte padded), then the values unaligned, grouped by
    type (BYTE, WORD, INT, DWORD, DINT, REAL, LWORD, LREAL; declaration order within a type), the "clock" device
    last. Packed device by device each one wasted a byte on a few bits (fieldbus_line's plc channel: 62 -> 57 B in,
    43 -> 39 B out). One struct.Struct packs a whole image. The fingerprint is a CRC-32
    of every field's offset, bit, type and path; LAYOUT_CHECK carries both directions' fingerprint and size, the
    answer the server's and a verdict (1 match, 0 not, 2 no layout yet); plc_mock writes outputs only on 1.
  - Channel configs (tcp.py: channels): the gateway and each client read one file; a channel is a port (and node,
    host, byte order) and its two images, each a list of devices with typed fields ("TYPE name", "TYPE name[n]",
    "= field" or "= device/field" for the simulation's, {from: device} for a device named otherwise). tcp.py is the
    standard library only (PyYAML for YAML), so a client needs no other file of the studio; plc_mock imports only it.
  - Channels (devices.py): a Kind per device family with feedback and command fields (arrays sized per instance:
    beams, rows) and a line on what each field is (the Fieldbus tab shows it). A PhotoEye (ir_sensor) has blocked and
    count (parcels that passed); a LaserBanner each beam too, and width, length, measured when it hangs on top. A
    ControlPanel: a BIT input per button (held), a BIT output per lamp (off when the link drops). The line's channel: kind by kind in KINDS' order, natural id order within, then the clock (t_ns,
    scan in; ack_ns, scan out), computed both from the project (the PLC) and from the unit states (the simulator).
    Commands act when they change (a PLC writes its whole image every cycle), pulses on a rising edge. A Robot kind
    is a robot cell's own channel for a cell program serving TCP to a PLC (tested; not yet in robot_program.py).
  - Processes: the inner controller studio:fieldbus.py sends b"L" + the whole line's layouts (at start, once a
    second) and b"I" + the input image on fastmq every scan, and applies the newest output image; it knows nothing
    of channels. studio:fieldbus_gateway opens a TCP server per channel and maps fields by path (gateway.py: Router,
    flat value lists, no I/O, tested alone): each input image is unpacked once and packed per channel; a channel's
    output image sets the simulation's fields it owns in one kept list of output values, which starts as the hold
    (devices.py hold(): each device as its feedback says, a stopped conveyor at the project's speed; again when the
    simulation's clock goes back) and goes whole to the simulator. An output owned by two channels, two channels on
    one port: config errors; a field the simulation lacks: a warning, left 0. Without a config: one channel, the
    whole line. studio:plc_mock takes its channel from the config (or LAYOUT_JSON), checks it, asks HOLD for its
    first outputs, runs step(plc) on each image (or every --scan s) and answers with ack_ns when its channel has it.
    Two clients of one program in a project are two processes (external.py keys "use", "use#2", ...).
  - The I/O map (report.py): the config against the project's line (devices.py), drawn as one HTML page per config:
    an assignment list per image as in TIA Portal (a row per byte IB0/QB0, bits 7..0, then B, W, DWORD, LWORD, a value
    over the rows of its bytes; device colors, the address, type and source on hover), a table per direction with IEC addresses relative to the image, the source signal and a check
    (missing signal, BIT from a value, REAL rounded or an integer clipped into a smaller type, an output of two
    channels, no channel writing clock/ack_ns), and VAR_INPUT/VAR_OUTPUT declarations.
  - ST export (st_export.py, after plc_simulator's ax_export.py): a file per channel (the PLC or device on it is a
    client of that channel alone), in NAMESPACE Fieldbus.<channel>: a STRUCT per device and direction
    (<device>_In/_Out, each member's byte and bit as a comment) and the images Inputs and Outputs;
    DeserializeFromBytes for Inputs (IO frames), SerializeToBytes for Outputs and DeserializeFromBytes for Outputs
    (the HOLD answer), each with a length guard, bit bytes cleared then SetBit, values through System.Serialization at
    their offset and the channel's Endianness; CLASS FieldbusContract (port, node, sizes, fingerprints, frame types); optional
    AxUnit vectors from Layout.pack. AX types: WORD UINT, DWORD UDINT, LWORD ULINT. An image over 4096 bytes (the AX
    TcpClient's payload) is refused. tests/test_fieldbus.py runs the generated serializer through a small
    interpreter and compares its bytes with Layout.pack (LE and BE).
  - The Fieldbus tab (editor.py, codegen.py; POST /api/fieldbus op load | preview | save | generate): the line's
    devices and signals (devices.channel_of_project) as a catalog; the config as a JSON model (channels with a
    program each, devices with "from", fields with "src") that round-trips the file exactly (fingerprints, sources);
    preview runs report.analyse on the model (sizes, fingerprints, issues, the file's text, the HTML on request).
    save refuses error-level issues, writes the file (one device a line), replaces the gateway and plc_mock
    controllers (the gateway with --config, a plc_mock per channel with a program, the rest kept in place; the inner
    studio:fieldbus.py added when missing), saves the project only when they changed and restarts the running gateway
    and plc_mock processes. Files go only inside the project's folder, never a .py or project.yaml. A code generator
    is an entry of codegen.GENERATORS (id, label, file suffix, options, generate(spec, source, options): one channel);
    "ax" and "ax_tests" now. The tab previews the selected channel's code as the model changes.
  - Measured
    (tests/test_fieldbus.py, conveyor_line at 1x): every answer applied at the next scan, 4.0 ms of simulated time.

## 4. Configuration

| File | Where | Content |
|---|---|---|
| App config | `~/.config/robot_studio/studio.toml` | host, port, workspace folders, Python interpreter for each simulator, enabled plugins |
| Project | `<project>/project.yaml` (assets in `<project>/assets/`, cache in `<project>/.studio/`) | `schema_version`, simulator, visual, physics per simulator, elements, constraints |
| Doctor rules | `studio/doctor/rules/*.yaml` | version-compatibility tables, install hints |

Every file has a Pydantic model and a `schema_version`. Migrations upgrade old files when they are loaded.

Example app config:

```toml
[server]
host = "127.0.0.1"
port = 8090
workspaces = ["~/dev/robot_projects"]

[simulators.mujoco]
python = "~/.venv-robot/bin/python"

[simulators.isaac]
python = "~/.venv-isaac/bin/python"
accept_eula = false
```

## 5. Project file

```yaml
schema_version: 1
name: anymal_harness_test
simulator: mujoco                   # global: mujoco | isaac

visual:                             # shared, drawn by viser
  lights: [{type: directional, dir: [-1, -1, -2], intensity: 1.0}]

physics:                            # one section per simulator; only the active one is used
  mujoco:
    timestep: 0.002
    gravity: [0, 0, -9.81]
    integrator: implicitfast        # Euler | RK4 | implicit | implicitfast
  isaac:
    dt: 0.005
    gravity: [0, 0, -9.81]          # PhysX scene: the magnitude along -z

controllers:                        # run in order while the physics plays (3.19); none by default
  - {use: joint_hold, params: {kp: 300, kd: 8}}   # built in: a PD on every robot joint
  - {use: controller.py}                          # a line's logic: step(io) once per scan (MuJoCo)

elements:
  - {id: ground, type: ground, shape: plane}
  - id: stairs1
    type: generator
    kind: stairs
    params: {steps: 6, rise: 0.15, run: 0.30, width: 1.5}
    pose: {pos: [2.0, 0, 0]}
  - id: ramp1
    type: generator
    kind: ramp
    params: {length: 2.0, width: 1.5, angle_deg: 15}
    pose: {pos: [-2.5, 0, 0]}
  - id: box1
    type: prop
    shape: box
    size: [0.3, 0.3, 0.3]
    dynamic: true
    mass: 2.0
    color: [0.2, 0.5, 0.9]
    friction: 0.8
    pose: {pos: [1, 1, 0.15], rpy_deg: [0, 0, 30]}
  - id: anymal
    type: robot
    asset: assets/anymal_d.urdf
    base: floating
    pose: {pos: [0, 0, 0.8]}
    initial_joints: {LF_HFE: 0.6}

constraints:                        # M3: not built yet
  - id: harness
    type: tether
    a: {element: world, point: [0, 0, 1.6]}
    b: {element: anymal, link: base}
    stiffness: 5000
    damping: 100
    rest_length: 0.8
    release_at: 1.0              # seconds, or "manual"
```

Element types:

| Type | Purpose |
|---|---|
| `robot` | URDF/MJCF/USD asset, pose, fixed or floating base, initial joint angles |
| `prop` | primitive (box: full extents; sphere: radius; cylinder, capsule: radius and length along z); static or dynamic; mass; colour; friction. Meshes later |
| `generator` | shape described by a few numbers. Terrain: stairs (steps, rise, run, width), ramp (length, width, angle_deg, thickness), wall (length, height, thickness), curved_wall (radius, start_deg, end_deg, height, thickness). Equipment (3.15, 3.16): belt, roller, curved_belt, curved_roller, polygon_belt (an outline, its travel, guide rails), diverter, wheel_sorter, elevator, source, chute, ir_sensor, laser_banner, control_panel. The numbers stay in the file; the parts are generated when the scene is built |
| `layout` | a 2D drawing on the floor. Imported (DXF; DWG with the ODA File Converter): file, units (auto from `$INSUNITS`), origin (lower-left corner or the drawing's 0,0), crop (a rectangle of it, 3.17), pose, hidden layers, skipped entity types, walls (layer -> height) and their thickness (3.15). A sketch drawn in the studio: no file, `lines` and `arcs` (3.17) |
| `ground` | plane (heightfield later) |

Every element has a `note` and the project a `description` (free text, edited in the panel). YAML comments do not
survive the studio writing the file (it dumps the model), so a hand-written file's comments become those fields the
first time it is read (`project._comments_to_fields`: the top block -> the description; above an element or at the
end of its lines -> its note; elsewhere -> the description, with its section); empty ones are left out of the file,
several lines are written as YAML blocks.

Constraints and how each simulator does them:

| Constraint | MuJoCo | Isaac (PhysX) |
|---|---|---|
| `weld` | `equality weld` (`solref` makes it soft) | fixed joint |
| `ball` | `equality connect` | spherical joint |
| `slider` | mocap body + slide joint | prismatic joint |
| `tether` | spatial tendon with a spring and a length limit | D6 joint with a spring drive (approximate, gives a warning) |
| release | `eq_active` switched off while running | joint disabled while running |

Several robots in MuJoCo are combined with `MjSpec.attach`, using the element id as a name prefix. In Isaac they are
USD references under `/World/<id>`.

## 6. `studio doctor`

- Reports the OS, CPU, RAM, disk, GPU (model, VRAM, compute capability) and the NVIDIA driver with its CUDA version.
- Runs a small probe script with **each configured interpreter**: Python, torch with its CUDA build and
  `cuda.is_available()`, MuJoCo, mujoco-warp/Warp, Isaac Sim, Isaac Lab, the EULA flag.
- Checks that versions fit together, using the rules files: driver vs torch CUDA, GPU and VRAM against Isaac's
  requirements, free disk space.
- For each problem it prints the fix as commands to run. It never runs `sudo` itself.
- `--json` output is used by the web UI's "System" panel.
- `--smoke` also runs a small program with each simulator's interpreter (`studio/doctor/smoke/`) and checks the
  result, not only that packages import:
  - MuJoCo: a box falls onto the floor; `MjSpec.attach` combines two robots (names and total mass checked);
    mujoco-warp steps the box on the GPU, if installed. About 3 s.
  - Isaac Sim: starts headless, builds a floor and a box with plain USD physics, runs the timeline for 2 s and checks
    where the box lands. About 10 s when the caches are warm, minutes on the first start. Runs only if the EULA is accepted.
  - `--gif` (implies `--smoke`) also renders each simulation to `~/.cache/robot_studio/doctor/<simulator>_smoke.gif`,
    so a person can check that it looks right. MuJoCo: the box and two attached robots swinging their legs
    (offscreen, EGL without a display). Isaac Sim: the box tumbling, RTX through a Replicator camera. A rendering
    failure is a warning, not a failure: the physics can still be fine. The report's `file` field gives the path.
  - Errors in the output that do not stop the test but break features later (extensions that fail to load, missing
    system libraries) become warnings. The patterns are in the rules file. The full output is saved in
    `~/.cache/robot_studio/doctor/<simulator>_smoke.log`.

## 7. Command-line interface

```
studio serve [TARGET] [--project NAME]     the web UI on a workspace; TARGET: a workspace folder, a project folder or
                                           project.yaml (its parent becomes the workspace); default: [server]
                                           workspaces in studio.toml. First project: --project, else the last one
                                           opened there (~/.cache/robot_studio/last_projects.json), else the first
studio serve --robot FILE [--arg k:=v]     one robot on a ground plane, no project
studio projects [WORKSPACE...] [--json]    the projects in workspaces
studio check MODEL... [--arg] [--json]     validate URDF / xacro models (no simulator)
studio doctor [--json] [--smoke]           check the machine and the simulator environments
studio config show|init
```

Workspaces (`studio/workspace.py`): a workspace is a folder of projects (each a folder with a project.yaml), scanned
3 levels deep (hidden folders and meshes/, urdf/, build/ ... skipped). The web UI switches between them: the project
name in the top bar opens a switcher (search, simulator and robot count per project, when it last changed, "New
project" with a name and a simulator); unsaved changes are confirmed before they are discarded. Opening, creating and
"save as" stay inside the workspaces (D9): `/api/open`, `/api/save` outside them are refused. A workspace without a
project starts with an unsaved "untitled" project. API: `GET /api/projects`, `POST /api/new`.

Robot library (`studio/library.py`): robot models shared by projects. A project names one as `asset: lib://NAME`
(or `lib://NAME/file` for another file of the entry) instead of a path; several projects use the same files, and a
model is fixed or updated in one place. A library is a folder of entries, one folder per model, each with an optional
`robot.yaml` (name, file, xacro_args, base, tip, description, source, license; without it, the folder's only
URDF / xacro / MJCF / USD). Libraries: the `robots/` folder of each workspace, the `robots/` next to the project's
folder, `[library] paths` in studio.toml. The studio resolves `lib://` before any worker sees it (the entry's
default xacro arguments, overridden by the project's), and library folders are ROS package roots, so a description
package copied into a library resolves its `package://` and `$(find)`. The panel's "Robot…" button lists the library
(name, `lib://` id, description, default base, "in this project") with a file path as the alternative; the asset
field suggests `lib://` names. `studio robots [WORKSPACE]` lists it; `studio check` takes an entry folder or
`lib://NAME`; `tools/vendor_model.py` writes `robot.yaml`, so a vendored model is an entry. Examples:
`examples/robots/` (ANYmal D, FANUC CRX-10iA and LR Mate 200iD, ABB IRB 1200, KUKA KR 6, UR5e, Franka FR3), used by
`examples/anymal_d` and `examples/industrial_arms`.

## 8. Repository layout

```
robot_studio/
  pyproject.toml
  studio/
    cli.py              studio serve | check | doctor | config | robots | projects
    config.py           app config;  workspace.py: workspaces, projects;  library.py: the robot library (lib://)
    project.py          project model;  editing.py: edits, undo
    doctor/             probes, checks, rules/*.yaml, smoke/
    app.py              3D view (viser) and the state behind the panel: selection, checks, physics, the Designer's
                        tools (snaps, hover, previews), relations, controllers, drawings
    web.py + web/       the page (index.html, app.js, app.css), the JSON API, server-sent events
    urdf/               no simulator: packages.py, prepare.py, model.py, collision.py, looks.py, validate.py
    cad/                dxf.py (reading, cropping, walls), sketch.py (trim, extend, intersections)
    kinematics.py       Pinocchio: DoF, Jacobians, IK;  arm_design.py: axis geometry, analytical IK
    ik_plugins.py + ik_solvers/            IK solver plugins (built in, examples)
    controller_plugins.py + controllers/   controller plugins (generic ones that ship; io_bridge.py, the fieldbus)
    external.py         external controllers: the studio's process manager
    external_controller.py                 runs a step(io) file as an external PLC program, over the IO bridge
    robot_program.py    the robot program (tasks, IK, joint moves);  robot_link.py: fastmq topics, JSON messages
    protocol.py         worker messages
    workers/            base.py, inspect.py, shapes.py (terrain, equipment), builtin_worker.py, mujoco_worker.py
                        (+ mujoco_urdf.py), isaac_worker.py, flow.py (material flow), controls.py (control blocks),
                        controller_template.py
  examples/             anymal_d, industrial_arms, factory_layout, conveyor_line, merge_demo, long_line, pallet_line;
                        robots/ (the
                        library)
  tools/                screenshot.py, readme_screenshots.sh, setup.sh, make_example_layout.py, vendor_model.py,
                        validate_models.py + models.yaml, bench_flow.py
  tests/
  docs/                 design.md, ik_solver_guide.md, images/
```

## 9. Milestones

| | Delivers | Done when |
|---|---|---|
| M0 | Project skeleton, app config, `studio doctor` (text and JSON) | it reports w1 correctly for both venvs |
| M1 | MuJoCo worker (mjviser conversion); viser view of one robot; body tree; mass panel | ANYmal D is drawn and shows its compiled mass (64.49 kg with Boxi). **Done**: 64.495 kg compiled vs 64.492 kg in the URDF's `<mass>` values (the file's `boundmass` gives 27 massless frame links 0.1 g each) |
| M2 | New/open/save project; props, ground, stairs, ramp; MuJoCo physics panel; asset check; undo | editing, saving and reloading keep the same scene. **Done** (3.10): edits with undo/redo, save, save as, open; props and stairs, ramp, wall in MuJoCo and Isaac; physics settings per simulator; move handle |
| M3 | Play, pause, step, reset; joint targets; constraints (weld, tether, release). **Partly done**: play, pause, step, reset, gravity, joint targets driven by the joint hold (3.9, 3.19), in MuJoCo and Isaac. **Open**: constraints (section 5's table), nothing built in either worker | the robot hangs in the harness, is released at 1 s and lands |
| M4 | Isaac worker with PhysX (SimulationApp): collision check, physics; Isaac physics panel. **Mostly done**: the USD reader (3.5), the PhysX collision check (3.5b), physics with the joint hold, props and terrain, the physics panel. **Open**: the material flow (MuJoCo only, D11) | the same project runs after switching `simulator` |
| M5 | Kinematics workbench (3.11c-3.14): DoF, Jacobians, singularities, IK with solver plugins, every analytical solution, arm design, operating space, arm comparison. **Done** 2026-12-04/05 | six industrial arms solved and compared; the CRX by a 1-D search |
| M6 | Layouts and equipment (3.15): DXF floor plans (layers, walls, blocks, crop), generated conveyors, terrain. **Done** 2026-12-05/06 | the factory example: a plan, walls, equipment placed on it |
| M7 | Material flow and controllers (3.16, 3.19): parcels, motors, sources, chutes, sensors, measuring curtain; controllers as plugins with logs. **Done** 2026-12-05 | the merge demo: 90 s, 75 parcels, none lost |
| M8 | Designer (3.17, 3.18): sketch like CAD (snaps, tracking, live marks, trim and extend), placing with previews, walls from the sketch, copy and paste, undo and redo, drawing import with crop; Explore by equipment with relations. **Done** 2026-12-05/06 | checked in a browser (Playwright) after each change |
| M9 | The robot cell (3.16): pallets and stacking chutes; robots moved by an external robot program (tasks, IK, joint moves on the simulation clock); inner and external controllers, the IO bridge, the studio's process manager; fastmq shared memory with reconnecting subscribers. **Done** 2026-12-06 | examples/pallet_line: the PLC and the robot program in their own processes unload a pallet onto a belt, in lockstep in the test |
| Later | Custom viser client components if the panels are outgrown, simulator camera stream (video), sensors on robots, policies, record and replay, MuJoCo static-page export (option B) | |

### 9.1 Next steps (2026-12-06, updated after M9)

In this order:

1. **Constraints (finish M3).** Weld, ball, slider, tether with release, as section 5 plans them, in MuJoCo first
   (equality constraints, a tendon), then Isaac (joints); the harness test of M3's row as the acceptance test.
2. **Robots that cannot collide.** A URDF without `<collision>` (examples/robots/microduck: 70 visual meshes, none
   for collision) falls through the ground with no word from the studio. Warn when a physics simulator builds a
   robot without collision geometry, and offer a per-robot option to collide with its visual meshes (convex hulls).
   The same model's masses are placeholders (0.01 kg per link, 0.16 kg against about 0.8 kg): extend the checks
   with an expected total mass from the library entry (`robot.yaml`), checked against the compiled model.
3. **The robot cell, further (M9 is the first version).** A camera with detection in place of `io.pallet()` in the
   PLC; the PLC synchronised to an external real-time controller (a shared clock instead of lockstep); gripper force
   and suction failures; a C++ example node speaking the link with `fastmq::Blob`; the robot program's `--robot`
   pre-filled from the project's `control: external` robots.
   (Robots in the line's controllers, the former step 3, is done by M9: the PLC's `io.robot(id)` sends tasks to
   the robot program.)
4. **Material flow in Isaac** (D11), or the decision written down that it stays MuJoCo only. Until then an Isaac build of a project with
   flow equipment or controllers warns that they stand still (fieldbus_line builds and steps, static); a project
   with nothing that moves in PhysX (no robot, no dynamic prop) builds (it failed creating an empty contact view).
5. **Housekeeping.**
   - The README screenshots predate the Designer's previews, the controller cards and the crop dialog: regenerate
     them (`tools/readme_screenshots.sh`) and add those three.
   - examples/robots/microduck is a local git clone, not committed (`tests/test_library.py` takes whatever folders
     examples/robots holds): vendor it (`tools/vendor_model.py`, its robot.yaml fixed: floating base, its own tip)
     if it should ship.
   - `studio/app.py` holds 3,400 lines: move the Designer's tools (snaps, hover, previews, sketch actions) into
     their own module.
   - The hover's click calibration (3.17) waits for a check in a browser with a real GPU and page zoom: its
     per-click lines in the server's terminal say whether the plain model and the browser agree.
   - A drawing's file on its form is still a text field; the import dialog's browser should serve it too.

Not planned: several users at once, remote access without a tunnel, running two simulators at the same time.
