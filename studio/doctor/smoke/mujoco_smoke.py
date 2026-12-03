"""MuJoCo smoke test, run by `studio doctor --smoke` with the MuJoCo venv's interpreter.

Needs only mujoco (and numpy). Prints one line `STUDIO_SMOKE {json}` with a result per step.
"""

import json
import sys
import time

STEPS = []


def step(name):
    def wrap(fn):
        t = time.perf_counter()
        try:
            detail = fn()
            STEPS.append({"name": name, "ok": True, "detail": detail})
        except Exception as e:
            STEPS.append({"name": name, "ok": False, "detail": f"{type(e).__name__}: {e}"})
        STEPS[-1]["seconds"] = round(time.perf_counter() - t, 2)
        return fn
    return wrap


SCENE = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="box" pos="0 0 1"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
  </worldbody>
</mujoco>"""

ROBOT = """
<mujoco>
  <worldbody>
    <body name="base"><freejoint/><geom type="box" size="0.2 0.1 0.05" mass="5"/>
      <body name="leg" pos="0.2 0 0"><joint name="hip" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="1"/></body>
    </body>
  </worldbody>
  <actuator><position joint="hip" kp="50"/></actuator>
</mujoco>"""


@step("import")
def _():
    global mujoco
    import mujoco
    return f"mujoco {mujoco.__version__}"


@step("box falls onto the floor")
def _():
    m = mujoco.MjModel.from_xml_string(SCENE)
    d = mujoco.MjData(m)
    while d.time < 2.0:
        mujoco.mj_step(m, d)
    z = float(d.qpos[2])
    assert abs(z - 0.1) < 0.01, f"box rests at z={z:.3f}, expected 0.100"
    return f"rests at z={z:.3f} m after 2 s"


@step("MjSpec.attach: two robots in one scene")
def _():
    world = mujoco.MjSpec.from_string(SCENE)
    for i, prefix in enumerate(["a_", "b_"]):
        frame = world.worldbody.add_frame(pos=[i * 1.0, 1.0, 0.5])
        world.attach(mujoco.MjSpec.from_string(ROBOT), prefix=prefix, frame=frame)
    m = world.compile()
    d = mujoco.MjData(m)
    for _ in range(100):
        mujoco.mj_step(m, d)
    names = {m.body(i).name for i in range(m.nbody)}
    assert {"a_base", "b_base", "a_leg", "b_leg"} <= names, sorted(names)
    total = float(m.body_subtreemass[0])
    assert abs(total - 13.0) < 1e-6, f"total mass {total}, expected 13"  # box 1 + 2 robots x 6
    return f"{m.nbody - 1} bodies, {m.nu} actuators, total mass {total:g} kg"


@step("mujoco-warp on the GPU")
def _():
    try:
        import mujoco_warp as mjw
        import warp as wp
    except ImportError:
        return "skipped: mujoco-warp not installed"
    if not wp.get_cuda_device_count():
        return "skipped: no CUDA device"
    m = mujoco.MjModel.from_xml_string(SCENE)
    d = mujoco.MjData(m)
    d.qpos[2] = 0.3  # short drop: 0.5 s is enough, and each uncaptured GPU step costs a kernel launch series
    mw, dw = mjw.put_model(m), mjw.put_data(m, d)
    for _ in range(250):  # 0.5 s
        mjw.step(mw, dw)
    wp.synchronize()
    z = float(dw.qpos.numpy()[0, 2])
    assert abs(z - 0.1) < 0.01, f"box rests at z={z:.3f}, expected 0.100"
    return f"rests at z={z:.3f} m on {wp.get_device()}"


print("STUDIO_SMOKE " + json.dumps({"ok": all(s["ok"] for s in STEPS), "steps": STEPS}))
sys.exit(0)
