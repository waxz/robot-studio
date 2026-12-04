# Robot Studio: design

Robot Studio is a local web application for building robot simulation scenes. Python serves the web UI and runs one
simulator (MuJoCo or Isaac Sim) per project. A `studio` command-line tool also checks the machine and the installed
software.

Status: design agreed on 2026-12-03 (frontend changed to viser the same day). M0 and M1 done on 2026-12-03, M2 on 2026-12-04. Next step: M3
(constraints).

## 1. Decisions

| # | Decision |
|---|---|
| D1 | One simulator per project, set globally in the project file (`simulator: mujoco \| isaac`). Only one simulator worker runs at a time. Changing the simulator restarts the worker. |
| D2 | Each simulator runs in a **worker process** inside its own Python environment. MuJoCo and Isaac Sim cannot share a process: Isaac needs its own Python, the Kit runtime and a EULA, and on w1 it has a separate venv (`~/.venv-isaac`). The web server stays light: no torch, no Isaac. |
| D3 | Rendering: the backend sends the geometry once, then streams body poses; the browser draws with three.js. We do not write this layer: the 3D view is **viser** (React + three.js client), and the MuJoCo worker uses **mjviser**'s geometry conversion. The controls, explorer and reports are the studio's own page next to it (section 3.8). The simulator is the single source of truth (see section 3). |
| D4 | Assets are checked against the active simulator. MuJoCo accepts URDF and MJCF. Isaac accepts USD, and converts URDF and MJCF once with its importers, caching the result. Every name the project refers to must exist in the **compiled** model. |
| D5 | Physics settings belong to one simulator and are written in that simulator's own terms, in one section per simulator. Nothing is mapped between simulators. Settings for the inactive simulator are kept but ignored. Visual settings (lights, sky) are shared, because viser draws them. |
| D6 | The project contains **elements** (robots, props, ground, generated shapes such as stairs) and **constraints** (weld, ball, slider, tether, each with an optional release time). This also covers "hang the robot in the air". |
| D7 | Edits change the project model, never the running simulation. The scene is rebuilt from the project after each edit. This gives undo/redo, save and reload, and the same result on every backend. |
| D8 | Extensions (simulator adapters, converters, generators, doctor checks, and later controllers) are Python entry points. Config files only enable or disable them. |
| D9 | Local and single user: the viser server listens on `127.0.0.1` by default (reach it from another machine with an SSH tunnel), and the file browser is limited to the configured workspace folders. |
| D10 | This is a separate repository from `robot_world`. |

## 2. Architecture

```
 browser: viser client (React + three.js, shipped inside the viser package)
     |  viser WebSocket: scene nodes, meshes (once), pose updates, GUI panels and events
     v
 studio app (Python, light venv: viser, pydantic, numpy; no torch, no Isaac)
     |-- project model (Pydantic) + undo/redo history
     |-- ui/: panels, scene tree, gizmos, all written in Python with viser
     |  worker protocol (multiprocessing.connection: local TCP + auth key, standard library only)
     v
 one worker process, in the active simulator's venv
     mujoco_worker (~/.venv-robot, uses mjviser.conversions)   or   isaac_worker (~/.venv-isaac)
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

Example: `examples/anymal_d/` is self-contained: `urdf/anymal_d_grandtour.urdf` (PolicyIK's GrandTour URDF; Boxi's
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

### 3.7 Checks: physical properties

`studio/workers/inspect.py`, run by every worker on its own data (MuJoCo's compiled model, or the USD's MassAPI and
collision shapes), at the current pose. Nothing is changed.
- Every link with mass (> 1 g): inertia positive and possible (triangle inequality); against its own geometry (collision
  shapes, else visual): a rough inertia from mass and shape (the shapes' convex hulls filled uniformly) compared with
  the model's principal moments (warning outside 0.25 to 4 times), and the centre of mass inside the geometry. Mass on
  links without geometry is checked with its rigid part. Placeholder masses (<= 1 g on a link with geometry) are
  listed. (Density and "likely material" were tried and dropped: robot shells are mostly empty space.)
- MuJoCo refuses an impossible inertia at load ("use balanceinertia"), so on MuJoCo that case is a build error; the USD
  reader loads it and the check reports it.
- Mirror symmetry about a plane the user chooses: a frame (any link: "Use selected link as frame") and the plane's
  normal axis, with a tolerance. Links are paired geometrically, not by name: a link's centre of mass, mirrored, must
  land within the tolerance of its partner's. Pairs are compared on mass (2 %), principal moments (5 %) and the
  mirrored centre of mass (5 mm); links on the plane and links without a partner are listed. At the current pose.
- ANYmal D (plane: x-z of `base`): 15 pairs equal, 11 links on the plane; without a partner: Boxi (centre of mass 19 mm
  off the plane, as identified) and the depth cameras (front pair 43 mm to one side, rear pair to the other: point
  symmetric, not mirrored). Boxi is checked as its own link (inertia 1.2-1.3 times the uniform-solid estimate). The
  same from MuJoCo and from the USD (a test); USD stores masses as float32 (0.001 kg is 0.00100000005), so the 1 g
  threshold has a margin.
- Layout: two panels around the 3D view (viser's dockable panels). Left: the controls; its Checks tab has the mirror
  plane, "Run checks", count tiles, the issues and the flagged links. Right: a report panel with "Report" (HTML tables:
  each link's mass bar, model and estimated principal inertia, ratio chips; mirror pairs) and "Charts" (plotly: mass per
  link; model against estimated inertia on log axes with the 0.25-4 band; mirror differences).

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
- Panel: a header (project, simulator, Reload, Reset joints) and tabs.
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
- The panel's Project tab: file actions (undo, redo, save, save as, open; Ctrl+Z, Ctrl+Shift+Z, Ctrl+S), name and
  simulator, an "Add" button matrix, the element list, a form for the selected element (pose, shape and size,
  dynamic and mass, generator numbers with their defaults, colour, friction; a robot's asset and base), and the
  active simulator's physics settings (MuJoCo: timestep, integrator, gravity; Isaac: dt, gravity magnitude).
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
| `generator` | shape described by a few numbers: stairs (steps, rise, run, width), ramp (length, width, angle_deg, thickness), wall (length, height, thickness). The numbers stay in the file; the boxes are generated when the scene is built. Later: gap, terrain, plugins |
| `ground` | plane (heightfield later) |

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
studio doctor [--json]               check the machine and the simulator environments
studio serve [--port N] [project]    start the web UI
studio new <dir> [--simulator S]     create a project
studio check <project>               validate a project against its simulator, without the UI
studio convert <asset> --to usd|mjcf
```

## 8. Repository layout

```
robot_studio/
  pyproject.toml
  studio/
    cli.py
    config.py           app config
    project.py          project model, migrations, undo history
    doctor/             probes, checks, rules/*.yaml
    app.py              viser server, scene sync (worker geometry and poses -> viser nodes)
    ui/                 viser panels: project, elements, physics, simulation, system (doctor)
    protocol.py         worker messages
    workers/            base.py, mujoco_worker.py, isaac_worker.py
    generators/         stairs, ramp, wall, ...
    converters/
  tests/
  docs/
```

## 9. Milestones

| | Delivers | Done when |
|---|---|---|
| M0 | Project skeleton, app config, `studio doctor` (text and JSON) | it reports w1 correctly for both venvs |
| M1 | MuJoCo worker (mjviser conversion); viser view of one robot; body tree; mass panel | ANYmal D is drawn and shows its compiled mass (64.49 kg with Boxi). **Done**: 64.495 kg compiled vs 64.492 kg in the URDF's `<mass>` values (the file's `boundmass` gives 27 massless frame links 0.1 g each) |
| M2 | New/open/save project; props, ground, stairs, ramp; MuJoCo physics panel; asset check; undo | editing, saving and reloading keep the same scene. **Done** (3.10): edits with undo/redo, save, save as, open; props and stairs, ramp, wall in MuJoCo and Isaac; physics settings per simulator; move handle |
| M3 | Play, pause, step, reset; joint targets; constraints (weld, tether, release). **Started**: physics with gravity, joint hold and targets (MuJoCo) | the robot hangs in the harness, is released at 1 s and lands |
| M4 | Isaac worker with PhysX (SimulationApp): collision check, physics; Isaac physics panel. **Started**: the USD reader (3.5) loads URDF and USD, draws and poses them | the same project runs after switching `simulator` |
| Later | Custom viser client components if the panels are outgrown, simulator camera stream (video), sensors, controllers and policies, record and replay, MuJoCo static-page export (option B), plugins | |

Not planned: several users at once, remote access without a tunnel, running two simulators at the same time.
