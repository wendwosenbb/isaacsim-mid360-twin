# Minimal use of the Mid-360 twin on Isaac Sim 6.1: reference the asset, stream the measured
# pattern, read the points. Uses the same calls as probe/mid360_probe.py, which ran them on 6.1;
# this short file itself has not been run on a GPU yet.
#
# Run (inside the Isaac Sim 6.1 container; 4 lidar prims need more open files than the default):
#   bash -c 'ulimit -n 65536 && /isaac-sim/python.sh examples/stream_mid360.py'

import os
import sys

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

try:
    import numpy as np
    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    import omni.replicator.core as rep
    from isaacsim.sensors.experimental.rtx import Lidar
    from pxr import Gf, Sdf, UsdGeom

    ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    sys.path.insert(0, ROOT)
    from mid360_streamer import EmitterStateStreamer, load_pattern

    # 1. A scene (here: an empty stage with a floor; use your own instead)
    stage = stage_utils.create_new_stage() or stage_utils.get_current_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    floor = UsdGeom.Cube.Define(stage, "/World/Floor")
    floor.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(floor).SetTranslate(Gf.Vec3d(0, 0, -0.05))
    UsdGeom.XformCommonAPI(floor).SetScale(Gf.Vec3f(20, 20, 0.1))

    # 2. The Mid-360: reference the asset onto an untyped prim under a mount Xform
    mount = UsdGeom.Xform.Define(stage, "/World/Mount")
    UsdGeom.XformCommonAPI(mount).SetTranslate(Gf.Vec3d(0, 0, 1.0))         # your mount pose
    mid360 = stage.DefinePrim("/World/Mount/Mid360")
    mid360.GetReferences().AddReference(os.path.join(ROOT, "assets", "Mid360.usdc"))
    mid360.GetVariantSets().GetVariantSet("build").SetVariantSelection("lasers4_states40")
    paths = [f"/World/Mount/Mid360/laser_{k}" for k in range(4)]
    lidars = [Lidar(p) for p in paths]                                       # keep them alive

    # 3. The streamer, created BEFORE play() (it writes pattern frame 0 into s001)
    streamer = EmitterStateStreamer(stage, paths, load_pattern(os.path.join(ROOT, "assets", "mid360_pattern_own.npz")))

    # 4. One render product + annotator per laser prim
    annotators = []
    for p in paths:
        stage.GetPrimAtPath(p).CreateAttribute("_replicator:rendervar:GenericModelOutput:channels",
                                               Sdf.ValueTypeNames.StringArray, custom=True).Set(["BASIC"])
        rp = rep.create.render_product(p, resolution=(1, 1))
        ann = rep.AnnotatorRegistry.get_annotator("IsaacCreateRTXLidarScanBuffer")
        ann.initialize(outputAzimuth=True, outputElevation=True, outputDistance=True,
                       outputTimestamp=True, outputEmitterId=True, transformPoints=False)
        ann.attach([rp.path])
        annotators.append(ann)

    # 5. Play, warm up, start streaming, run
    app_utils.play()
    for _ in range(10):
        simulation_app.update()
    streamer.start()                       # timeline clock: no update counting needed
    last = [None] * 4
    for step in range(60 * 3):             # 3 s at 60 updates/s
        streamer.before_update()           # right before EVERY update
        simulation_app.update()
        for k, ann in enumerate(annotators):
            data = ann.get_data()
            if not data or np.size(data.get("distance")) <= 1:
                continue
            ts = np.atleast_1d(data["timestamp"])
            if ts[0] == last[k]:
                continue                   # the same buffer again (lidar 10 Hz, app 60 Hz)
            last[k] = ts[0]
            if k == 0:
                print(f"t={step / 60:.2f} s  laser_0: {np.size(data['distance'])} points")
    streamer.stop()
    app_utils.stop()
finally:
    simulation_app.close()
