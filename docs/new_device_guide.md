# Adding a new device

How to add a new kind of equipment (a device) to the studio, from the project file to the PLC. Each section is one
layer: what it is for, which file and which function, and what to write. The control panel (`control_panel`: push
buttons in, lamps out, any number of each, commit 39e0b4d) is the worked example throughout; its code is the reference.

| Layer | File | What to add |
|---|---|---|
| 1. Project schema | `studio/project.py`, `studio/editing.py`, `studio/workers/shapes.py` | the kind's name; its parameters and their defaults; word choices |
| 2. Geometry | `studio/workers/shapes.py` | `_equipment` branch: the static parts; a layout helper shared by every layer |
| 3. Simulation | `studio/workers/flow.py` | `Unit`: set-up, live state, per-step logic, commands; `scene_info` for the 3D view |
| 4. 3D drawing | `studio/app.py` | the live part: moving bodies (mocap) or overlay nodes updated in place; clicks |
| 5. Designer form | `studio/web/app.js` | the Add button, the kind group, the place tool, help text and units |
| 6. Explore live view | `studio/web/app.js`, `studio/web/app.css` | `flowBlock` (controls), `updateFlowLive` (state) |
| 7. Fieldbus | `studio/fieldbus/devices.py` | a `Kind`: signals, both channel builders, feedback, commands, hold, safe |
| 8. Tests | `tests/test_flow.py`, `tests/test_fieldbus.py`, `tests/test_layout.py` | simulation, 3D, fieldbus, geometry |
| 9. Docs | `docs/design.md` (3.16), this guide's table if a layer changes | what it is, its parameters, state and commands |

## 0. Decide first

Write these down before any code; every layer below reads from them, and the names are the API (the project file,
controllers, the fieldbus and the PLC code all use them):

- **The kind's name**: snake_case, the project file's `kind:` (`control_panel`). The fieldbus type: PascalCase
  (`ControlPanel`; the PLC code's `ControlPanelIn` / `ControlPanelOut`).
- **Parameters**: numbers, or words (a fixed choice, or free text). Every one needs a default. The panel: `buttons`,
  `leds` (free text, "name:colour" lists), `columns`, `height`, `tilt_deg`, `press_time`.
- **Live state** (what the simulation reports, JSON): the panel's `buttons` {name: held}, `leds` {name: lit},
  `presses` {name: count}.
- **Commands** (what Explore, a controller and the PLC can do): the panel's `press` (+ `seconds`), `release`, `led` +
  `lit`, `leds` {name: lit}.
- **Fieldbus signals**: feedback (to the PLC) and commands (from the PLC), each a typed field (BIT, WORD, DWORD,
  REAL ...; arrays sized per device). The panel: a BIT in per button, a BIT out per lamp.
- **Static or moving**: what moves with a motor (mocap bodies, section 4), what only changes colour (overlay nodes),
  what is fixed.

## 1. Project schema

A device is a `generator` element: a kind plus a few parameters, expanded into parts when the scene is built.

1. `studio/project.py`, `GeneratorElement.kind`: add the name to the `Literal` (otherwise loading a project with it
   fails validation).
2. `studio/editing.py`, `GENERATORS`: add it (the Add action accepts it; `new_element` gives it an id from the kind).
3. `studio/workers/shapes.py`, `EQUIPMENT_DEFAULTS`: every parameter with its default, with a comment saying what the
   device is. These defaults are the schema: the Designer builds its form from them (section 5), the app sends them to
   the page (`generator_defaults`), and `element.resolved()` merges an element's own `params` over them.
4. `GENERATOR_CHOICES` (same file): word parameters. A list is a fixed choice (a segmented control); `None` is free
   text (`"control_panel": {"buttons": None, "leds": None}`). Parameters not listed here are numbers.
5. `FLOW_KINDS` (same file) if the device runs in the simulation (it gets a `Unit`, section 3). Leave it out for
   plain static geometry.

Validate free text in one function and raise `ValueError` with a sentence the user can act on: the panel's
`panel_items(text, what)` checks names (a letter first, then letters, digits, _; each once) and colours, and says
which item is wrong. Every layer calls it, so a bad value fails the same way everywhere.

## 2. Geometry (every backend)

`shapes._equipment(kind, p)` returns the parts in the element's own frame: the origin on the floor at the device's
start, +x its direction. Each part is `_box(size, centre, rgba, q=, name=, **tags)` or `_cyl(radius, length,
centre, q=, rgba=, name=, **tags)`. The tags:

| Tag | Effect |
|---|---|
| `collide=False` | drawn only (buttons, lamps, sensor heads); parcels pass through |
| `role="surface"` | a conveying surface: slippery in MuJoCo, the flow's traction drives parcels on it |
| `group="..."` | a moving part: a MuJoCo mocap body, placed by its motor every step (`Unit.place_mocap`) |
| `draw=False` | a contact surface only, not drawn (a roller conveyor's flat surface) |

Name parts after what they are (`button_start`, `led_fault`): the names show in Explore and make the 3D nodes easy
to find.

Put the arithmetic that places things (rows, pitches, tilt, normals) in one helper and call it from every layer. The
panel's `panel_layout(p)` returns each button's and lamp's position, the face's size, centre, rotation and normal;
the geometry, the simulation (`Unit`, `scene_info`), the 3D overlay and the fieldbus all use it, so a button is where
it is drawn, clicked and wired. Two copies of the layout drift apart.

The built-in backend and Isaac draw these parts as static geometry; only MuJoCo runs the device (section 3).

## 3. Simulation (MuJoCo: `studio/workers/flow.py`)

A `Unit` per element of a `FLOW_KINDS` kind. Add the device in each of these places:

| Where | What | The panel |
|---|---|---|
| `Unit.__init__` | what follows from the parameters, fixed while running: motors, geometry, names | `self.buttons`, `self.leds` from `panel_layout(p)` |
| `Unit.reset` | the live state, back to the start (Reset, a restart) | `held = {}`, `presses`, `lit` |
| `Unit.state` | the live state as JSON: Explore, controllers and the fieldbus read it | `buttons`, `leds`, `presses` |
| `Flow.after_steps` (or `before_step`) | the per-step logic, after the physics steps (before: forces, traction) | a press ends after its time |
| `Flow.command` | the commands; check names, raise `ValueError` with the valid ones | `press`, `release`, `led`, `leds` via `_panel_name` |
| `Flow.scene_info` | what the app needs to draw, in world coordinates, once per scene | `panels`: normal, buttons and lamps with world positions |

Notes:

- Motors (`Motor(value, rate)`) ramp a set point at a rate; put them in `self.motors` and they step on their own.
  Moving parts tagged `group=` are placed from motors in `place_mocap` (add a branch for the new group).
- Keep per-step work cheap: `after_steps` runs every physics step for every unit (the panel does nothing unless a
  button is down).
- Commands are the one way in: Explore (`POST /api/command`), a controller (`io.command(id, ...)`, `io.later`) and the
  fieldbus (`devices.commands`, section 7) all end in `Flow.command`. Update its docstring with the new commands.
- A controller reads the state with `io.state(id)`; test the device with a small controller (section 8).

## 4. 3D drawing (`studio/app.py`)

The static parts come from section 2 with no extra work. What changes while it runs takes one of two ways:

- **It moves** (a pusher, a lift, wheels): tag the parts with `group=` (section 2) and place them in
  `Unit.place_mocap`. MuJoCo reports the bodies' poses; the 3D view follows like any body.
- **It changes look** (a lamp lit, a button sunk in, a beam red): overlay nodes the app draws from `scene_info` and
  the unit's state. The panel's `_draw_panels`, the sensors' `_draw_beams`:
  1. Called from `_flow_update` (every state from the worker) and from `_draw` (a rebuilt scene), after the dict of
     drawn nodes is reset there (`self._beam_state, self._beam_nodes, self._panel_nodes = {}, {}, {}`).
  2. Skip when the state that matters has not changed (`self._beam_state[id]`): most updates change nothing.
  3. **Draw the nodes once per scene and change them in place** (`handle.color`, `handle.position`, inside
     `self.server.atomic()`). Do not re-add a node of the same name per update: an Explore command (an HTTP thread)
     and the simulation loop both call `_flow_update`, and two threads re-adding one node raced in viser
     ("Cannot assign to 'visible' on a removed CylinderHandle"). Hold a lock (`self._panel_lock`) around drawing.
  4. If a scene rebuild removed the nodes meanwhile (a `RuntimeError` from viser), forget them and draw them anew
     next time.
  5. Put them under `/flow/<id>` with a frame node in `self._beam_nodes[id]`: isolating another element hides them
     with the rest (`_apply_visibility`).
- **Clicks**: `handle.on_click(lambda e: self._press(id, name, e))`. The handler runs in viser's thread: send the
  command through `self.command(...)` and catch errors as a toast (`self.emit("toast", kind="error", ...)`), never
  raise there.

## 5. Designer form (`studio/web/app.js`)

The form is generated from `EQUIPMENT_DEFAULTS` (section 1): a number becomes a number field, a word in
`GENERATOR_CHOICES` a segmented control, free text a text field, each with a "default" link once changed. Add:

| Constant | For |
|---|---|
| `ADD` | the Add button: `["control_panel", "⊞", "Control panel"]` (kind, glyph, label) |
| `TERRAIN` / `EQUIPMENT` / `FLOWPARTS` / `PANELS` | the kind control of the form: the kinds a device can switch between (a new family: a new list, and add it to the `find` in the generator form) |
| `PLACEABLE` | the Designer's place tool (placed by a click) |
| `EQ_CATS`, `categoryOf` | the Explore and Designer filter chips ("Operator panels") |
| `PARAM_HELP` (or `PARAM_HELP_KIND[kind]` when the name means something else for this kind) | the tooltip on each parameter |
| `PARAM_UNITS_MORE` | the unit after its label (`s`, `m`, `°`) |
| `INTEGER_PARAMS`, `SIGNED_PARAMS` | whole numbers; numbers that may be negative |

## 6. Explore live view (`studio/web/app.js`, `studio/web/app.css`)

The Explore details card of a flow device has a live block: its controls and its state, from `st().flow.units[id]`.

- `FLOW_KINDS` (the page's set): add the kind, or no live block is shown.
- `flowBlock(eid, d)`: the controls, a `row(label, ...inputs)` each, sending commands with `flowCmd(eid, {...})`
  (it posts `/api/command` and refreshes the state). Use the design system's controls (`btn small`, `seg`,
  `numInput`). The panel: a button per push button, pressed on `pointerdown` (`{press: name, seconds: 0}`) and released
  on `pointerup` / `pointercancel` / `lostpointercapture`; `setPointerCapture` inside `try` (a synthetic event has
  no pointer and throws, which stopped the press before it was sent). A lamp button toggles `{led, lit}`.
- `updateFlowLive()`: the state, redrawn on every update: pills, counts, and the `on` class of the block's own
  controls (a button shown pressed while it is down, from whatever pressed it: the mouse, the 3D view, a controller).
- `app.css`: styles under the device's own class names, with the tokens (`--brand`, `--line`, `--ok` ...), never raw
  colours for UI chrome (the panel's lamp colours are data: `data-color`).

## 7. Fieldbus (`studio/fieldbus/devices.py`)

A `Kind` maps the device to PLC signals; the gateway, the Fieldbus tab, the config files and the PLC code then follow
on their own.

1. `register(Kind(name, (sim_kind,), feedback, commands, doc, fields))`:
   - `name`: the PascalCase type (`ControlPanel`); the ST code's `ControlPanelIn` / `ControlPanelOut`, the
     config's `type:` default (`editor.with_types`).
   - `feedback(info)`, `commands(info)`: lists of `Spec(type, name, count)`, sized from the device's `info` (beams,
     rows; the panel: its button and lamp names). Fixed signals ignore `info`.
   - `doc`: one line; `fields`: {signal: what it is}, shown in the Fieldbus tab (signals named by the user, as the
     panel's, have none).
   - **Order**: registration order is the wire order (devices go kind by kind). Register before `Robot`; a new kind
     changes no existing project's layout, since a project without it has none of its devices.
2. `channel_of_project` (from the project file: what a PLC computes) and `channel_of_states` (from the unit states:
   the simulator) build each device's `info`. Both must give the same info, or the layout fingerprints differ and
   the PLC's LAYOUT_CHECK fails. The panel: names from `panel_items(params)` in one, from the state's dict keys in the
   other (the same order).
3. `feedback(kind, st)`: the unit's state as signal values (`{"start": True, ...}`).
4. `commands(kind, new, old)`: the command image as `Flow.command` messages, **only what changed** (`changed(k)`;
   `rose(k)` for a pulse). A PLC writes its whole image every cycle; resending all of it would repeat every action.
5. `hold(kind, fb)`: the command image that keeps the device as it is (when a PLC connects). Missing values pack as 0.
6. `safe(kind, cmd)`: where it falls when the PLC is lost (the watchdog): de-energized. Add its "on" signals to
   `SAFE_OFF`, or a branch (the panel: every lamp off).

Nothing else is needed for: the Fieldbus tab's device list and signal picker (`editor.catalog`), the channel config
files (`config_text`), the ST code (`st_export`: types shared between devices with the same signals, variants named
by what differs), the gateway's routing.

## 8. Tests

At least one test per layer, modelled on the panel's:

| Test | Checks |
|---|---|
| `tests/test_flow.py::test_control_panel_buttons_and_lamps` (MuJoCo) | a controller reads the state and sends commands (start latches `running`, stop drops it); a timed press ends, a held press waits for release; a bad name raises with the valid names |
| `tests/test_flow.py::test_control_panel_in_the_3d_view` (MuJoCo, a `StudioApp`) | the overlay nodes exist; a 3D click (`_press`) presses the button and the node changes **in place** (the same handle); a lamp command changes its node; a bad click is a toast, not an exception |
| `tests/test_fieldbus.py::test_a_control_panel_on_the_fieldbus` | parameter validation; both channel builders give the same fingerprint; feedback, commands (only changes), safe; the ST code's type |
| `tests/test_layout.py` | the generic geometry checks: add the kind to `test_flow_kinds_stand_on_the_floor` (or `test_equipment_kinds` if it is a conveyor: it checks length, width and the conveying height) and set its expected `collide` values |

Run the whole suite: `~/.venv-studio/bin/python -m pytest -q tests` (about 5 minutes).

## 9. Check it in the app

A test studio on a copy of an example, on its own port, so a running studio is not touched:

```bash
SP=/tmp/studio_check && mkdir -p $SP/ws && cp -r examples/fieldbus_line $SP/ws/
XDG_CONFIG_HOME=$SP/cfg ~/.venv-studio/bin/studio serve $SP/ws --project fieldbus_line --port 18090
```

Then, in the page (by hand or Playwright):

1. Designer: add the device from its Add button; change each parameter; a bad value gives a clear error.
2. Play (MuJoCo); Explore: select it; use every control; the state follows. Press the same thing from the 3D view.
3. Look at it in 3D from a few sides: where it stands, which way it faces, the parts' colours, and the live parts
   when they change.
4. Use the controls quickly, several times, while it runs (the threading bug of section 4 showed only then); no
   error toast, no traceback in the server's log, no page error.
5. Fieldbus tab: the device and its signals in the list; Save; the ST preview has its type.

## Pitfalls met with the control panel

- A test asserting the generic geometry of every kind (`test_equipment_kinds`) failed: it expects a conveyor's
  `length`. Decide which group of the parametrized tests a new kind belongs to.
- Two threads drawing the same 3D node (section 4): draw once, change in place, under a lock.
- `setPointerCapture` throws on an event without a live pointer (section 6): send the command first, capture in
  `try`.
- Validation in one helper (section 1), so the Designer, the simulation and the fieldbus reject a bad name with the
  same message.
