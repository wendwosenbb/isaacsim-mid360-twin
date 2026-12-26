# Build assets/Mid360.usdc: a Livox Mid-360 RTX lidar asset for Isaac Sim, from the measured
# scan pattern (assets/mid360_pattern_own.npz, written by bag_to_pattern.py).
#
# Run (plain OpenUSD, no GPU, no Isaac Sim):
#   python tools/build_mid360_asset.py               build, then validate()
#   python tools/build_mid360_asset.py --check       validate an existing Mid360.usdc only
#   python tools/build_mid360_asset.py --overbudget  Mid360_c3_overbudget.usdc for the probe's c3
#
# Layout (one OmniLidar prim per laser, like NVIDIA's shipped profiles):
#   /Mid360                 Xform, kind = component, defaultPrim     <- put the mount pose here
#       housing             reference to ./Mid360_housing.usdc (step_to_usd.py), ACTIVE
#       variant set "build":
#         lasers4_states40  laser_0..laser_3: 4 OmniLidar prims, 40 states x 5,000 emitters each
#         single_states16   laser_all: 1 OmniLidar prim, all 4 lasers interleaved, 16 x 20,000
#
# On Isaac Sim 6.1 the renderer plays ONLY state s001 of each prim (docs/isaacsim61_findings.md):
# drive the prims with mid360_streamer.py to play the whole pattern. On 6.3, which cycles states
# natively, the authored states play by themselves (not yet tested here).
#
# Rules (each measured or read from NVIDIA's shipped profiles in 6.1):
#   - Per state k apply the token "OmniSensorGenericLidarCoreEmitterStateAPI:sNNN" and author
#     omni:sensor:Core:emitterState:sNNN:<field>. Applying a schema creates no attributes.
#   - Author ONLY azimuthDeg, elevationDeg (float[]), fireTimeNs, channelId (uint[]): 16 B per
#     emitter. Every array of a state has exactly numberOfEmitters entries; channelId counts from 1.
#   - Budget: about 5 MiB of emitter data per prim (ZVISION ML-Xs ships 4.12 MiB in one).
#   - Plain OpenUSD has no NVIDIA schema plugin: prim.AddAppliedSchema(token) (no check: spell it
#     exactly), CreateAttribute(name, type, custom=False), and Xformable.AddTranslateOp, because
#     XformCommonAPI returns False on the unknown type "OmniLidar" without raising.
#   - RTX azimuth increases toward -Y: author -azimuth (the pattern is in Livox's convention,
#     +Y positive). Measured: captured ranges fit the room to 6 mm only with the sign flipped.
#   - Optics: copy the shipped Example_Solid_State's power/optics settings (OPTICS below). With
#     the fallback values only ~2% of beams return, at random (measured: 2% -> 99%).
#   - The housing stays active: a lidar whose rays start inside a closed mesh does not register
#     it (measured on 6.1: bit-identical captures with and without the housing).

import os
import sys

import numpy as np
from pxr import Kind, Sdf, Usd, UsdGeom, Vt

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ASSETS = os.path.join(ROOT, "assets")
NPZ = os.path.join(ASSETS, "mid360_pattern_own.npz")
OUT = os.path.join(ASSETS, "Mid360.usdc")
OUT_C3 = os.path.join(ASSETS, "Mid360_c3_overbudget.usdc")
HOUSING = "./Mid360_housing.usdc"     # relative: the two files travel together

FRAME_NS = 100_000_000                # one Mid-360 frame (10 Hz)
LASERS = 4
BUDGET = 5 * 2**20                    # bytes of emitter data per prim
SCHEMA_STATE = "OmniSensorGenericLidarCoreEmitterStateAPI"
CORE_SCHEMAS = ["OmniSensorGenericLidarCoreAPI", "OmniSensorAPI"]
STATE_NS = "omni:sensor:Core:emitterState:"
FIELDS = {"azimuthDeg": "float[]", "elevationDeg": "float[]",   # the only fields authored,
          "fireTimeNs": "uint[]", "channelId": "uint[]"}         # with their USD type names
OPTICAL_CENTER_Z = 0.047              # m above the mounting face (Livox Mid-360 user manual)
IMU_OFFSET_M = (0.011, 0.02329, -0.04412)   # IMU in the point-cloud frame (user manual)
OPTICS = dict(focusDistM=0.05, peakPowerW=0.06, pulseTimeNs=6, rangeCount=1, rangeResolutionM=0.004)

# --- 1. The pattern ------------------------------------------------------------------------------
# (lasers, frames, firings) = (4, 40, 5000): laser k's firings in frame j, in time order.
pattern = np.load(NPZ)
azimuth, elevation = pattern["azimuthDeg"], pattern["elevationDeg"]
fire_time, channel_id = pattern["fireTimeNs"], pattern["channelId"]
lasers, n_frames, per_frame = azimuth.shape
if lasers != LASERS:
    raise SystemExit(f"expected {LASERS} lasers, got {lasers}")
if float(pattern["unreliable_fraction"]) > 0.01:
    raise SystemExit(f"unreliable_fraction {float(pattern['unreliable_fraction']):.2%} > 1%: re-record")


def interleave(x, n=16):
    """(4, n, 5000) -> (n, 20000) in firing order: firing j of lasers 0, 1, 2, 3, then j + 1."""
    return x[:, :n].transpose(1, 2, 0).reshape(n, -1)


def single_prim_arrays(n):
    ch = np.tile(np.arange(1, lasers * per_frame + 1, dtype=np.uint32), (n, 1))
    return interleave(azimuth, n), interleave(elevation, n), interleave(fire_time, n), ch


# --- 2. One OmniLidar with all its states --------------------------------------------------------
def author_lidar(stage, path, az, el, t_ns, ch):
    """az/el/t_ns/ch shaped (n_states, n_emitters); az in Livox's convention (negated here)."""
    n_states, n_emitters = az.shape
    prim = stage.DefinePrim(path, "OmniLidar")
    UsdGeom.Xformable(prim).AddTranslateOp().Set((0, 0, OPTICAL_CENTER_Z))   # beams start here
    for s in CORE_SCHEMAS:
        prim.AddAppliedSchema(s)
    settings = {
        "scanType": (Sdf.ValueTypeNames.Token, "SOLID_STATE"),
        "rayType": (Sdf.ValueTypeNames.Token, "IDEALIZED"),
        "numberOfEmitters": (Sdf.ValueTypeNames.UInt, n_emitters),
        "numberOfChannels": (Sdf.ValueTypeNames.UInt, n_emitters),
        "scanRateBaseHz": (Sdf.ValueTypeNames.UInt, 10),
        "reportRateBaseHz": (Sdf.ValueTypeNames.UInt, 10),
        "patternFiringRateHz": (Sdf.ValueTypeNames.UInt, 10),
        "stateResolutionStep": (Sdf.ValueTypeNames.UInt, 1),
        "nearRangeM": (Sdf.ValueTypeNames.Float, 0.1),        # datasheet: 0.1 m blind zone
        "farRangeM": (Sdf.ValueTypeNames.Float, 40.0),        # datasheet: 40 m @ 10% reflectivity
        "maxReturns": (Sdf.ValueTypeNames.UInt, 1),
        "intensityMappingType": (Sdf.ValueTypeNames.Token, "LINEAR"),
        "minReflectance": (Sdf.ValueTypeNames.Float, 0.1),
        "rangeAccuracyM": (Sdf.ValueTypeNames.Float, 0.02),   # datasheet: <= 2 cm @ 10 m
        "azimuthErrorStd": (Sdf.ValueTypeNames.Float, 0.0),   # ideal directions (noise: your choice)
        "elevationErrorStd": (Sdf.ValueTypeNames.Float, 0.0),
        "accumulateOutputs": (Sdf.ValueTypeNames.Bool, True),
        "intensityProcessing": (Sdf.ValueTypeNames.Token, "NORMALIZATION"),
        "skipDroppingInvalidPoints": (Sdf.ValueTypeNames.Bool, False),
        "focusDistM": (Sdf.ValueTypeNames.Float, OPTICS["focusDistM"]),
        "peakPowerW": (Sdf.ValueTypeNames.Float, OPTICS["peakPowerW"]),
        "pulseTimeNs": (Sdf.ValueTypeNames.UInt, OPTICS["pulseTimeNs"]),
        "rangeCount": (Sdf.ValueTypeNames.UInt, OPTICS["rangeCount"]),
        "rangeResolutionM": (Sdf.ValueTypeNames.Float, OPTICS["rangeResolutionM"]),
    }
    for name, (vtype, value) in settings.items():
        prim.CreateAttribute(f"omni:sensor:Core:{name}", vtype, custom=False).Set(value)
    for k in range(n_states):
        inst = f"s{k + 1:03d}"
        prim.AddAppliedSchema(f"{SCHEMA_STATE}:{inst}")
        pre = f"{STATE_NS}{inst}:"
        prim.CreateAttribute(pre + "azimuthDeg", Sdf.ValueTypeNames.FloatArray, custom=False).Set(
            Vt.FloatArray.FromNumpy(np.ascontiguousarray(-az[k], np.float32)))         # RTX sign
        prim.CreateAttribute(pre + "elevationDeg", Sdf.ValueTypeNames.FloatArray, custom=False).Set(
            Vt.FloatArray.FromNumpy(np.ascontiguousarray(el[k], np.float32)))
        prim.CreateAttribute(pre + "fireTimeNs", Sdf.ValueTypeNames.UIntArray, custom=False).Set(
            Vt.UIntArray.FromNumpy(np.ascontiguousarray(t_ns[k], np.uint32)))
        prim.CreateAttribute(pre + "channelId", Sdf.ValueTypeNames.UIntArray, custom=False).Set(
            Vt.UIntArray.FromNumpy(np.ascontiguousarray(ch[k], np.uint32)))
    return prim


# --- 3. The asset ---------------------------------------------------------------------------------
def new_asset_stage(out_path):
    """Stage, /Mid360 root (component, defaultPrim), active housing reference, provenance."""
    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Mid360")
    stage.SetDefaultPrim(root.GetPrim())
    Usd.ModelAPI(root.GetPrim()).SetKind(Kind.Tokens.component)
    for key in ("source", "frames", "no_return_fraction", "unreliable_fraction"):
        if key in pattern.files:
            v = pattern[key]
            root.GetPrim().SetCustomDataByKey(f"mid360:{key}", v.item() if v.ndim == 0 else str(v.tolist()))
    root.GetPrim().SetCustomDataByKey("mid360:imuOffsetM", Vt.Vec3dArray([IMU_OFFSET_M])[0])
    housing = UsdGeom.Xform.Define(stage, "/Mid360/housing")
    housing.GetPrim().GetReferences().AddReference(HOUSING)
    return stage, root


def build(out_path):
    stage, root = new_asset_stage(out_path)
    variants = {   # variant -> list of (prim name, az, el, t, ch)
        "lasers4_states40": [(f"laser_{k}", azimuth[k], elevation[k], fire_time[k], channel_id[k])
                             for k in range(lasers)],
        "single_states16": [("laser_all", *single_prim_arrays(16))],
    }
    vset = root.GetPrim().GetVariantSets().AddVariantSet("build")
    for name, lidars in variants.items():
        vset.AddVariant(name)
        vset.SetVariantSelection(name)            # the edit context writes into the SELECTED variant
        with vset.GetVariantEditContext():
            for prim_name, az, el, t, ch in lidars:
                author_lidar(stage, root.GetPath().AppendChild(prim_name), az, el, t, ch)
    vset.SetVariantSelection("lasers4_states40")
    stage.GetRootLayer().Save()
    print(f"{out_path}: {os.path.getsize(out_path) / 2**20:.2f} MiB")


# --- 4. Validate what is on disk ------------------------------------------------------------------
EXPECTED = {"lasers4_states40": (4, 40, 5000), "single_states16": (1, 16, 20000)}


def source_arrays(variant, prim_name):
    """What build() wrote into this prim, in the AUTHORED (RTX) convention."""
    if variant == "single_states16":
        az, el, t, ch = single_prim_arrays(16)
    else:
        k = int(prim_name.split("_")[1])
        az, el, t, ch = azimuth[k], elevation[k], fire_time[k], channel_id[k]
    return {"azimuthDeg": (-az).astype(np.float32), "elevationDeg": el, "fireTimeNs": t, "channelId": ch}


def validate(out_path):
    stage = Usd.Stage.Open(out_path)                   # fresh open: test what's ON DISK
    stage.SetEditTarget(stage.GetSessionLayer())       # variant switching must not dirty the file
    root = stage.GetDefaultPrim()
    vset = root.GetVariantSets().GetVariantSet("build")
    failures = 0

    def check(cond, msg):
        nonlocal failures
        failures += not cond
        print(f"  {'PASS' if cond else 'FAIL'}  {msg}")

    check(root.GetPath() == Sdf.Path("/Mid360"), f"defaultPrim {root.GetPath()}")
    check(vset.GetVariantSelection() == "lasers4_states40", f"default variant {vset.GetVariantSelection()!r}")
    check(sorted(vset.GetVariantNames()) == sorted(EXPECTED), f"variants {vset.GetVariantNames()}")
    housing = root.GetChild("housing")
    check(housing.IsActive() and len(housing.GetChildren()) == 4,
          f"housing active, reference resolves ({[c.GetName() for c in housing.GetChildren()]})")

    for variant, (n_prims, n_states, n_emit) in EXPECTED.items():
        vset.SetVariantSelection(variant)
        print(f"\n[{variant}]")
        lidars = [p for p in root.GetChildren() if p.GetTypeName() == "OmniLidar"]
        check(len(lidars) == n_prims, f"{len(lidars)} OmniLidar prims (want {n_prims})")
        for prim in lidars:
            name = prim.GetName()
            # Raw apiSchemas metadata: without NVIDIA's plugin GetAppliedSchemas() hides our tokens.
            applied = list(prim.GetMetadata("apiSchemas").GetAddedOrExplicitItems())
            states = [s for s in applied if s.startswith(SCHEMA_STATE + ":")]
            check(all(s in applied for s in CORE_SCHEMAS), f"{name}: core schemas applied")
            check(states == [f"{SCHEMA_STATE}:s{k:03d}" for k in range(1, n_states + 1)],
                  f"{name}: {len(states)} emitter-state schemas, s001..s{n_states:03d}")
            core = lambda f: prim.GetAttribute(f"omni:sensor:Core:{f}").Get()
            check(core("numberOfEmitters") == n_emit, f"{name}: numberOfEmitters {core('numberOfEmitters')}")
            check(core("scanType") == "SOLID_STATE", f"{name}: scanType {core('scanType')}")
            check(all(abs(float(core(k)) - v) < 1e-6 for k, v in OPTICS.items()),
                  f"{name}: optics as the shipped Example ({', '.join(f'{k} {core(k)}' for k in OPTICS)})")
            z = UsdGeom.Xformable(prim).GetLocalTransformation().ExtractTranslation()
            check(np.allclose(z, (0, 0, OPTICAL_CENTER_Z)), f"{name}: at the optical centre {tuple(z)}")
            authored = [a for a in prim.GetAuthoredAttributes() if a.GetName().startswith(STATE_NS)]
            extra = {a.GetName().split(":")[-1] for a in authored} - set(FIELDS)
            check(not extra and len(authored) == n_states * len(FIELDS),
                  f"{name}: {len(authored)} state attributes, extra fields {sorted(extra) or 'none'}")
            src = source_arrays(variant, name)
            bad, nbytes = [], 0
            for k in range(n_states):
                inst = f"s{k + 1:03d}"
                for field, type_name in FIELDS.items():
                    attr = prim.GetAttribute(f"{STATE_NS}{inst}:{field}")
                    if not attr or str(attr.GetTypeName()) != type_name or attr.IsCustom():
                        bad.append(f"{inst}:{field} missing/wrong type/custom")
                        continue
                    a = np.asarray(attr.Get())
                    nbytes += a.nbytes
                    if a.size != n_emit:
                        bad.append(f"{inst}:{field} length {a.size}")
                        continue
                    if not np.array_equal(a, src[field][k]):
                        bad.append(f"{inst}:{field} differs from the pattern")
                    if field == "fireTimeNs" and (a.max() >= FRAME_NS or np.any(np.diff(a.astype(np.int64)) < 0)):
                        bad.append(f"{inst}: fireTimeNs outside 0..{FRAME_NS} or decreasing")
                    if field == "channelId" and not np.array_equal(a, np.arange(1, n_emit + 1)):
                        bad.append(f"{inst}: channelId is not 1..{n_emit}")
            check(not bad, f"{name}: {n_states} states x 4 arrays x {n_emit} (type, length, timing, "
                           f"channelId, == pattern){'' if not bad else ': ' + '; '.join(bad[:5])}")
            check(nbytes <= BUDGET, f"{name}: {nbytes / 2**20:.2f} MiB emitter data, "
                                    f"headroom {(BUDGET - nbytes) / 2**20:.2f} MiB")
    print(f"\n{'PASS' if failures == 0 else f'FAIL ({failures} checks)'}: {out_path}")
    return failures == 0


# --- 5. A deliberately over-budget asset (the probe's c3 experiment) -------------------------------
# One prim, all 4 lasers interleaved, all 40 frames: 40 x 20,000 x 16 B = 12.2 MiB, ~2.4x the budget.
# Same root, housing and settings as Mid360.usdc so the budget is the only difference.
def build_overbudget(out_path):
    stage, root = new_asset_stage(out_path)
    author_lidar(stage, root.GetPath().AppendChild("laser_all"), *single_prim_arrays(n_frames))
    stage.GetRootLayer().Save()
    stage = Usd.Stage.Open(out_path)      # keep the stage in a variable: a prim dies with it
    prim = stage.GetPrimAtPath("/Mid360/laser_all")
    n_states = sum(t.startswith(SCHEMA_STATE + ":") for t in prim.GetMetadata("apiSchemas").GetAddedOrExplicitItems())
    nbytes = n_states * prim.GetAttribute("omni:sensor:Core:numberOfEmitters").Get() * 16
    print(f"{out_path}: {n_states} states, {nbytes / 2**20:.2f} MiB = {nbytes / BUDGET:.1f}x the budget")
    return nbytes > BUDGET


if __name__ == "__main__":
    if "--overbudget" in sys.argv:
        sys.exit(0 if build_overbudget(OUT_C3) else 1)
    if "--check" not in sys.argv:
        build(OUT)
    if not validate(OUT):
        sys.exit(1)
