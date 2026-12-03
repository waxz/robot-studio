"""Isaac Sim smoke test, run by `studio doctor --smoke` with the Isaac venv's interpreter.

Starts Isaac Sim headless, builds a floor and a falling box with plain USD physics (no deprecated isaacsim.core.api),
runs the timeline for 2 s and checks where the box lands. Needs OMNI_KIT_ACCEPT_EULA=YES (the doctor sets it only
when the config accepts the EULA). Prints one line `STUDIO_SMOKE {json}`. Takes about a minute, more the first time.
"""

import json
import os
import time

STEPS = []


def record(name, t0, ok, detail):
    STEPS.append({"name": name, "ok": ok, "detail": detail, "seconds": round(time.perf_counter() - t0, 2)})
    return ok


def finish(app=None):
    print("STUDIO_SMOKE " + json.dumps({"ok": all(s["ok"] for s in STEPS), "steps": STEPS}), flush=True)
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

record("start Isaac Sim (headless)", t, True, f"isaacsim {version('isaacsim')}")

t = time.perf_counter()
try:
    import omni.timeline
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    scene = UsdPhysics.Scene.Define(stage, "/World/physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)

    floor = UsdGeom.Cube.Define(stage, "/World/floor")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    floor.AddScaleOp().Set(Gf.Vec3f(10, 10, 0.1))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

    box = UsdGeom.Cube.Define(stage, "/World/box")
    box.CreateSizeAttr(0.2)
    box.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1.0))
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
    UsdPhysics.MassAPI.Apply(box.GetPrim()).CreateMassAttr(1.0)
    record("build a USD physics scene", t, True, "floor + 0.2 m box at z = 1 m")
except Exception as e:
    record("build a USD physics scene", t, False, f"{type(e).__name__}: {e}")
    finish(app)

t = time.perf_counter()
try:
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    while timeline.get_current_time() < 2.0:
        app.update()
    sim_time = timeline.get_current_time()
    timeline.pause()
    z = UsdGeom.Xformable(box.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2]
    ok = abs(z - 0.1) < 0.02
    record("box falls onto the floor", t, ok,
           f"rests at z={z:.3f} m after {sim_time:.2f} s" + ("" if ok else ", expected 0.100"))
except Exception as e:
    record("box falls onto the floor", t, False, f"{type(e).__name__}: {e}")
finish(app)
