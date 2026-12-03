"""Isaac Sim smoke test, run by `studio doctor --smoke` with the Isaac venv's interpreter.

Starts Isaac Sim headless, builds a floor and a falling box with plain USD physics (no deprecated isaacsim.core.api),
runs the timeline for 2 s and checks where the box lands. Needs OMNI_KIT_ACCEPT_EULA=YES (the doctor sets it only
when the config accepts the EULA). Prints one line `STUDIO_SMOKE {json}`. About 10 s, minutes on the first start.

    python -I isaac_smoke.py [--gif PATH]

--gif also renders the fall with RTX through a Replicator camera and writes an animated GIF for a person to look at
(needs Pillow). A failure there is reported as optional: physics can work without rendering.
"""

import json
import os
import sys
import time

GIF = sys.argv[sys.argv.index("--gif") + 1] if "--gif" in sys.argv else None
STEPS = []


def record(name, t0, ok, detail, optional=False):
    STEPS.append({"name": name, "ok": ok, "detail": detail, "seconds": round(time.perf_counter() - t0, 2),
                  "optional": optional})
    return ok


def finish(app=None):
    ok = all(s["ok"] or s["optional"] for s in STEPS)
    print("STUDIO_SMOKE " + json.dumps({"ok": ok, "steps": STEPS}), flush=True)
    if app is not None:
        app.close()  # may take a while; the doctor's timeout covers it
    os._exit(0)


t = time.perf_counter()
try:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
except Exception as e:
    record("start Isaac Sim (headless)", t, False, f"{type(e).__name__}: {e}")
    finish()
from importlib.metadata import version  # noqa: E402

ISAAC_VERSION = version("isaacsim")
record("start Isaac Sim (headless)", t, True, f"isaacsim {ISAAC_VERSION}")

t = time.perf_counter()
try:
    import omni.timeline
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    scene = UsdPhysics.Scene.Define(stage, "/World/physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)

    floor = UsdGeom.Cube.Define(stage, "/World/floor")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    floor.AddScaleOp().Set(Gf.Vec3f(6, 6, 0.1))
    floor.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.38, 0.42)])
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

    box = UsdGeom.Cube.Define(stage, "/World/box")
    box.CreateSizeAttr(0.2)
    box.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1.0))
    box.AddRotateXYZOp().Set(Gf.Vec3f(20, 30, 0))  # lands on an edge and tumbles: more to see than a flat drop
    box.CreateDisplayColorAttr([Gf.Vec3f(0.9, 0.5, 0.1)])
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
    UsdPhysics.MassAPI.Apply(box.GetPrim()).CreateMassAttr(1.0)
    record("build a USD physics scene", t, True, "floor + 0.2 m box at z = 1 m")
except Exception as e:
    record("build a USD physics scene", t, False, f"{type(e).__name__}: {e}")
    finish(app)

annot = None
if GIF:
    t = time.perf_counter()
    try:
        import omni.kit.app

        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("omni.replicator.core", True)
        import omni.replicator.core as rep

        UsdLux.DomeLight.Define(stage, "/World/sky").CreateIntensityAttr(150)
        sun = UsdLux.DistantLight.Define(stage, "/World/sun")
        sun.CreateIntensityAttr(600)
        sun.AddRotateXYZOp().Set(Gf.Vec3f(-40, 30, 0))
        cam = UsdGeom.Camera.Define(stage, "/World/camera")
        eye, target = Gf.Vec3d(2.2, -2.2, 1.4), Gf.Vec3d(0, 0, 0.4)
        view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
        cam.AddTransformOp().Set(view.GetInverse())
        cam.CreateFocalLengthAttr(18.0)
        rp = rep.create.render_product(cam.GetPath().pathString, (480, 320))
        annot = rep.AnnotatorRegistry.get_annotator("rgb")
        annot.attach([rp])
        for _ in range(20):  # let RTX settle before the first frame
            app.update()
    except Exception as e:
        record("render a GIF to look at", t, False, f"camera setup: {type(e).__name__}: {e}", optional=True)
        annot = None

t = time.perf_counter()
frames = []
try:
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    while timeline.get_current_time() < 2.0:
        app.update()
        if annot is not None:
            data = annot.get_data()
            if data is not None and getattr(data, "size", 0):
                frames.append((timeline.get_current_time(), data[..., :3].copy()))
    sim_time = timeline.get_current_time()
    timeline.pause()
    z = UsdGeom.Xformable(box.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2]
    ok = abs(z - 0.1) < 0.02
    record("box falls onto the floor", t, ok,
           f"rests at z={z:.3f} m after {sim_time:.2f} s" + ("" if ok else ", expected 0.100"))
except Exception as e:
    record("box falls onto the floor", t, False, f"{type(e).__name__}: {e}")

if annot is not None:
    t = time.perf_counter()
    try:
        import numpy as np
        from PIL import Image, ImageDraw

        if not frames:
            raise RuntimeError("the camera returned no frames")
        images = []
        for sim_t, rgb in frames[::2]:  # 60 Hz app updates -> 30 fps GIF
            img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, img.width, 22), fill=(30, 30, 30))
            draw.text((8, 6), f"Isaac Sim {ISAAC_VERSION}  t = {sim_t:.2f} s", fill=(255, 255, 255))
            images.append(img)
        if np.asarray(images[-1]).std() < 1:
            raise RuntimeError("rendered frames are blank")
        os.makedirs(os.path.dirname(os.path.abspath(GIF)), exist_ok=True)
        images[0].save(GIF, save_all=True, append_images=images[1:], duration=33, loop=0)
        record("render a GIF to look at", t, True, f"{len(images)} frames, RTX rendering: {GIF}", optional=True)
    except Exception as e:
        record("render a GIF to look at", t, False, f"{type(e).__name__}: {e}", optional=True)

finish(app)
