#!/usr/bin/env bash
# Regenerate the README's screenshots (docs/images/*.jpg). Needs the "visual" extra (playwright + chromium), the
# GitHub models in examples/robots, and MuJoCo for the physics shot. Run from the repository root:
#   bash tools/readme_screenshots.sh
set -euo pipefail
PY=${PY:-~/.venv-studio/bin/python}
OUT=docs/images
TMP=$(mktemp -d)
mkdir -p "$OUT"
shot() {  # name, then screenshot.py arguments
  local name=$1; shift
  "$PY" tools/screenshot.py "$@" "$TMP/$name.png" >/dev/null 2>&1 || "$PY" tools/screenshot.py "$@" "$TMP/$name.png"
  "$PY" - "$TMP/$name.png" "$OUT/$name.jpg" <<'EOF'
import sys
from PIL import Image
im = Image.open(sys.argv[1]).convert("RGB")
im.save(sys.argv[2], quality=84, optimize=True, progressive=True)
EOF
  echo "$OUT/$name.jpg"
}
ARMS=examples/industrial_arms
ANYMAL=examples/anymal_d
FACTORY=examples/factory_layout
LINE=examples/conveyor_line
MERGE=examples/merge_demo

# the six-arm world, Explore: the robot bar, the tree, a selected link
shot overview $ARMS --camera 4.4,0.6,2.2 --look-at 0,-0.4,0.3 --wait 10 --select ur5e/forearm_link
# Explore: a joint's drag handle on its lever, joint details
shot joint_handle $ARMS --camera 1.3,-3.0,0.9 --look-at 0.15,-2.2,0.45 --wait 10 --joint fanuc_lrmate200id/joint_3
# Project: the robot library picker
shot library $ANYMAL --simulator builtin --tab Project --wait 8 --click ".add-btn:has-text('Robot')" --click-wait 2
# the project switcher (workspace)
shot projects $ANYMAL --simulator builtin --wait 8 --click "#project-switch" --click-wait 3
# physics (MuJoCo): ANYmal dropped, joints held, contacts
shot physics $ANYMAL --simulator mujoco --camera 1.5,-1.4,0.9 --look-at 0,0,0.35 --wait 8 --play 3
# Checks: mass, density, inertia (ANYmal)
shot checks $ANYMAL --simulator builtin --checks --tab Checks --size 1600x1100 --wait 8
# Checks: joint limits with contact-free ranges (UR5e)
shot checks_limits $ARMS --tab Checks --size 1600x1100 --wait 10 --click ".robot-bar .chip:has-text('ur5e')" \
  --click "#checks-free + span" --click "#btn-checks" --click-wait 45 --scroll "#step-3"
# Kinematics: arm design of the CRX, axis lines in 3D
shot arm_design $ARMS --camera 2.0,-4.6,1.5 --look-at 0,-3.3,0.6 --tab Kinematics --size 1600x1000 --wait 10 \
  --click ".robot-bar .chip:has-text('fanuc_crx10ia')" --click "#kin-design input[type=checkbox] + span" --click-wait 4 \
  --scroll "#kin-design"
# Kinematics: every analytical solution, the 3D target
shot ik_solutions $ARMS --camera 1.6,-0.9,1.0 --look-at 0.3,0,0.4 --tab Kinematics --size 1600x1000 --wait 10 \
  --click ".robot-bar .chip:has-text('kuka_kr6r900')" \
  --before "K.solver = 'all'; renderKin()" --click "#kin-drag + span" --click "#kin-solve" --click-wait 6 --scroll "#kin-ik"
# Kinematics: your own solver (the damped-least-squares example) and a benchmark
shot ik_custom $ARMS --camera 1.6,0.2,1.0 --look-at 0.3,1.1,0.4 --tab Kinematics --size 1600x1000 --wait 10 \
  --click ".robot-bar .chip:has-text('ur5e')" \
  --before "K.solver = [...document.querySelectorAll('#kin-solver-sel option')].find(o => o.value.endsWith('dls_example.py')).value; renderKin()" \
  --click "#kin-solve" --click "#kin-bench" --click-wait 15 --scroll "#kin-ik"
# Kinematics: the operating space in 3D (LR Mate)
shot operating_space $ARMS --camera 2.4,-4.2,1.6 --look-at 0,-2.2,0.4 --tab Kinematics --size 1600x1000 --wait 10 \
  --click ".robot-bar .chip:has-text('fanuc_lrmate200id')" --click "#env-show + span" --click "#env-run" --click-wait 30 \
  --scroll "#kin-env"
# Kinematics: compare the six arms
shot compare_arms $ARMS --camera 4.4,0.6,2.2 --look-at 0,-0.4,0.3 --tab Kinematics --size 1600x1000 --wait 10 \
  --click "#kin-compare-run" --click-wait 70 --scroll "#kin-compare"
# a DXF floor plan as the layout: walls from its layers, its block references to place robots on
shot layout $FACTORY --camera 12,-6,17 --look-at 12,6.5,0 --wait 12 --eval "select(selRobot('plan'))" --click-wait 3
# generated equipment: a belt, a pusher diverter, an elevator; the elevator's parameters
shot equipment $FACTORY --camera 19.3,0.6,2.4 --look-at 21.2,3.6,0.8 --tab Project --wait 12 \
  --eval "S.editId='elevator_1'; renderProject()" --click-wait 2 --scroll "#el-form"
# the conveyor line running in MuJoCo: parcels, sensor beams, the diverter's live state
shot conveyor_line $LINE --camera=1.6,1.2,3.4 --look-at 5,5.2,0.9 --wait 12 --play 30 \
  --eval "select(selRobot('diverter_1'))" --click-wait 2
# the merge line: inductions zipper-merging, the wheel deck sorting, the controller's log
shot merge_line $MERGE --camera=3,-6.5,6 --look-at 7.5,0,0.6 --wait 12 --play 40 --tab Project \
  --scroll "#controller-card"
# Explore: the equipment filter, a conveyor's details (its relations: fed by, feeds, carries; the controller)
shot explore_equipment $MERGE --camera=2,-5.5,5 --look-at 5,0,0.6 --wait 12 --size 1600x1000 \
  --click "#type-seg button[data-type=equipment]" --click "#tree .row:has-text('main') >> nth=0" --click-wait 3
# the Designer tab: sketch mode (a rectangle, a circle, a line typed in), the sketch manager with a line selected,
# the top view
shot layout_tab $FACTORY --camera 12,-6,17 --look-at 12,6.5,0 --wait 12 --tab Designer --size 1600x1100 \
  --eval "(async () => { await setLayoutMode('sketch'); for (const [m, pts] of [['rect', ['15,7.5', '21,12']], ['circle', ['18,9.75', '1.4']], ['line', ['14,9.75', '22,9.75']]]) { await sketchTool(m); for (const p of pts) await toolApi({ input: p }); await toolApi({ finish: true }); } await sketchTool('select'); await selectEntity({ sketch: 'sketch', kind: 'line', index: 4 }); await api('/api/view', { view: 'top' }); })()" \
  --click-wait 8
rm -rf "$TMP"
