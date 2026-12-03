"""MuJoCo smoke test, run by `studio doctor --smoke` with the MuJoCo venv's interpreter.

Needs only mujoco (and numpy). Prints one line `STUDIO_SMOKE {json}` with a result per step.

    python -I mujoco_smoke.py [--gif PATH]

--gif also renders the scene offscreen (EGL when there is no display) and writes an animated GIF for a person to
look at; it needs Pillow. A failure there is reported as optional: physics can work without offscreen rendering.
"""

import json
import os
import sys
import time

GIF = sys.argv[sys.argv.index("--gif") + 1] if "--gif" in sys.argv else None
if GIF and not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"  # must be set before mujoco is imported

STEPS = []


def step(name, optional=False):
    def wrap(fn):
        t = time.perf_counter()
        try:
            detail = fn()
            STEPS.append({"name": name, "ok": True, "detail": detail})
        except Exception as e:
            STEPS.append({"name": name, "ok": False, "detail": f"{type(e).__name__}: {e}"})
        STEPS[-1]["seconds"] = round(time.perf_counter() - t, 2)
        STEPS[-1]["optional"] = optional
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


GIF_SCENE = """
<mujoco>
  <option timestep="0.002"/>
  <visual><global offwidth="480" offheight="320"/><headlight diffuse="0.5 0.5 0.5" ambient="0.3 0.3 0.3"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.6 0.75 0.9" rgb2="0.15 0.2 0.3" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.85 0.85 0.85" rgb2="0.6 0.6 0.6" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0 -1 4" dir="0 0.2 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="3 3 0.1" material="grid"/>
    <body name="box" pos="-0.4 -0.6 1"><freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1" rgba="0.9 0.5 0.1 1"/></body>
  </worldbody>
</mujoco>"""


if GIF:
    @step("render a GIF to look at", optional=True)
    def _():
        import numpy as np
        from PIL import Image, ImageDraw

        world = mujoco.MjSpec.from_string(GIF_SCENE)
        for i, (prefix, rgba) in enumerate([("a_", [0.2, 0.5, 0.9, 1]), ("b_", [0.3, 0.75, 0.35, 1])]):
            robot = mujoco.MjSpec.from_string(ROBOT)
            for g in robot.geoms:
                g.rgba = rgba
            frame = world.worldbody.add_frame(pos=[0.5 * i - 0.1, 0.2, 0.6 + 0.3 * i])
            world.attach(robot, prefix=prefix, frame=frame)
        m = world.compile()
        d = mujoco.MjData(m)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0, 0, 0.3]
        cam.distance, cam.azimuth, cam.elevation = 3.0, 120, -20
        frames, fps, duration = [], 25, 2.5
        with mujoco.Renderer(m, 320, 480) as r:
            while d.time < duration:
                d.ctrl[:] = 0.8 * np.sin(2 * np.pi * 1.5 * d.time)  # swing the legs so the motion is visible
                mujoco.mj_step(m, d)
                if len(frames) < d.time * fps:
                    r.update_scene(d, camera=cam)
                    img = Image.fromarray(r.render())
                    draw = ImageDraw.Draw(img)
                    draw.rectangle((0, 0, img.width, 22), fill=(30, 30, 30))
                    draw.text((8, 6), f"MuJoCo {mujoco.__version__}  t = {d.time:.2f} s", fill=(255, 255, 255))
                    frames.append(img)
        if np.asarray(frames[-1]).std() < 1:
            raise RuntimeError("rendered frames are blank")
        os.makedirs(os.path.dirname(os.path.abspath(GIF)), exist_ok=True)
        frames[0].save(GIF, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
        return f"{len(frames)} frames, {os.environ.get('MUJOCO_GL', 'default')} rendering: {GIF}"


print("STUDIO_SMOKE " + json.dumps({"ok": all(s["ok"] or s["optional"] for s in STEPS), "steps": STEPS}))
sys.exit(0)
