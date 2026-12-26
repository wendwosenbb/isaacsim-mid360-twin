# What Isaac Sim 6.1 does with a multi-state RTX lidar: findings

These are the measurements behind this repo, made on Isaac Sim 6.1.0 (container
`nvcr.io/nvidia/isaac-sim:6.1.0`, NVIDIA L4 and A10G) in December 2026. Each finding comes from a
controlled run of [`probe/mid360_probe.py`](../probe/mid360_probe.py), checked with
[`analysis/check_mid360.py`](../analysis/check_mid360.py). The per-run numbers are in
[`evidence/summary.json`](../evidence/summary.json).

## How the runs were set up

- **One experiment per process** (`--exp NAME`). A crash or a stuck renderer in one run can't
  affect the next.
- **A closed test room**, 6 × 4 × 3 m, with the sensor off-centre at (1.0, 0.5) and its optical
  centre at z = 1.047 m. Every beam must hit a wall between 1.50 and 5.10 m, so a missing point
  always means something. Because the four walls sit at different distances, a mirrored or
  rotated azimuth shows up as wrong ranges.
- **States are identified by geometry, not by timestamps.** With zero angle noise, every returned
  direction must equal one of the pattern's directions exactly, so each frame is matched to the
  pattern frame its points come from. A match error of 0.000° means it's certainly that frame.
- **One change per run, plus controls:** NVIDIA's shipped `Example_Solid_State` in the same
  room, and negative controls for the housing. Changes are made on the probe's own stage, so
  the asset file is never edited.
- **Yield = points per 0.1 s frame ÷ `numberOfEmitters`.** The renderer drops failed beams
  before the annotator sees them (`Enabled compaction: 1` in the log), so "returned 100% of
  what was delivered" says nothing.

## The runs

| Run | One change | Result |
|---|---|---|
| `c1` | the asset, fallback optics | **1.9%** of points, every frame = state s001 |
| `ctl_example` | NVIDIA `Example_Solid_State`, same room | 99.7%, so the room is fine |
| `c1_example_optics` | + the Example's 5 optics settings | **99.0%**, but every frame = s001 |
| `c1_tickrate` | + `omni:sensor:tickRate` = 10 | still s001 |
| `c1_rotary` | `scanType` ROTARY, 10 firings/s | 0 points |
| `c1_scan1` | scan and tick at 1 Hz | 1 point per call |
| `c1_rotary400(_report)` | ROTARY, 400 firings/s | 0 points |
| `c1_rotary400_t` | + fire times ÷ 40 (a state fits 2.5 ms) | **s001 → s040 in order**, −9° per firing |
| `c1_rot200_t` | 200 firings/s (20 per scan) | s001…s020, **then s001 again**; s007 and s017 skipped |
| `c1_rot10_t6` | ROTARY 10/s, fire times ÷ 6 | 0 points |
| `c1_stream` | **s001 rewritten every 0.1 s from Python** | every frame = the frame written; **74%** |
| `c1_stream0` | timed on the sensor clock, at the boundary | 82% |
| `c1_stream1` | timed on the sensor clock, **1 tick early** | **98.9%**, frames in order, 0 stray points |
| `s1_updates` / `s1_timeline` | the `EmitterStateStreamer` class, 2 clocks | 99.0% each, identical captures |
| `s4` | 4 laser prims streamed | 98.9–99.0% each, **all 4 on the same frame** |
| `s4_housing` | + housing active | **bit-identical** to `s4` |
| `s_single` | 1 prim × 20,000, streamed | 99.0%, all 40 frames (the variant holds only 16 states) |
| `c1_stream_h1_off0` | housing on, `rangeOffsetM` 0 | unchanged |
| `c1_stream_h1_near0` | housing on, `nearRangeM` 0.01 | unchanged |
| `c1_stream_shell` | a 6 cm cube around the sensor, outside the asset | unchanged (98.7%) |

## Finding 1: the optics defaults return about 2% of beams

With only the scan pattern authored, about 2% of beams return. Which ones return changes from
frame to frame, the intensity is around 0.005, and only the farthest wall shows up. NVIDIA's
`Example_Solid_State` authors five power and optics settings that a hand-built profile leaves at
their defaults:

```
focusDistM 0.05   peakPowerW 0.06   pulseTimeNs 6   rangeCount 1   rangeResolutionM 0.004
```

Copying them gives 99%. Which of the five actually matters hasn't been isolated. The detection
model is a probability, so wrong optics don't produce an error: you just get *some* points.
**Copy the physical settings of a working profile, not only its pattern.**

## Finding 2: RTX azimuth increases toward −Y

Every captured direction was the negative of the authored azimuth. With the y axis flipped, the
predicted wall ranges match the captured ones to 6 mm (95th percentile). As authored, they're off
by up to 1.7 m. NVIDIA's 6.3 Mid-360 tutorial says the same ("USD azimuth increases toward −Y").
`rotationDirection` (CW by default) doesn't change this for SOLID_STATE. The builder and the
streamer both author **−azimuth**, so the captured azimuth comes out in Livox's own convention.

## Finding 3: Isaac Sim 6.1 plays only the first emitter state

- **SOLID_STATE:** all 40 authored states load (`GetAppliedSchemas()` lists them on the VM), but
  every frame is s001. Neither `omni:sensor:tickRate`, nor `stateResolutionStep`, nor a slower
  scan rate changes that.
- **ROTARY:** it does cycle states, one per firing (`patternFiringRateHz`), turning the azimuth
  by 360° × `scanRateBaseHz` / `patternFiringRateHz` per firing. But the index **restarts at
  s001 every scan**, so the longest loop is one scan (0.1 s at 10 Hz). Slower scans and 10
  firings/s return nothing at all, and a state's fire times must fit within one firing period.
  At 200 firings/s with 60 app updates/s, two firings per scan were dropped. That's consistent
  with a forum note that ROTARY steps states per simulation tick, so the firing rate should
  divide evenly into ticks.
- So **on 6.1 no profile loops longer than 0.1 s.** The real Mid-360 builds up coverage over
  seconds.
- Isaac Sim 6.3 fixes this: NVIDIA's [Livox Mid-360 tutorial](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/sensors/isaacsim_sensors_rtx_lidar_livox_mid360.html)
  uses SOLID_STATE with 300 states and `omni:sensor:tickRate` = `scanRateBaseHz`.

## Finding 4: the renderer accepts runtime changes to s001, if they land one tick early

The renderer picks up changes to an emitter state's arrays while it runs. Writing the next
frame's four arrays into s001 once per 0.1 s plays any number of frames. Timing decides the
yield:

| When the write lands | Points per frame | Why |
|---|---|---|
| sim time since the capture started (`c1_stream`) | 66–83% | 1–2 ticks late. Ticks the renderer processed before the write are **lost**, not filled with the old frame. |
| the sensor clock, on the frame boundary (`c1_stream0`) | 82% | still one tick late |
| **the sensor clock, one tick (16.7 ms) before the boundary** (`c1_stream1`) | **98.9%** | full frames, 0 points from the wrong frame |

The sensor's clock starts at `play()`, not when your own loop starts. When turning time into a
frame index, add an epsilon (`int(t / 0.1 + 1e-6)`): 18 × (1/60) = 0.29999… otherwise rounds
down a tick late. On the first frame after streaming starts, the next boundary may already be
too close to write in time. Pattern frame 0 then plays through it, which is why captures show
frames "0, 0, 1, 2, …".

## Finding 5: a lidar doesn't see a closed mesh around itself

On the working setup, housing on and housing off gave **bit-identical** captures. With
`rangeOffsetM` 0, or even `nearRangeM` 0.01, the housing still blocked nothing. A separate 6 cm
cube around the sensor, outside the asset, blocked nothing either, even though its walls sit at
3 cm, beyond the 1 cm near range. On 6.1, rays that start inside a closed mesh only meet its
back-facing inner sides, and those don't register as hits. That's why the housing can stay
visible. Not tested: a cover whose normals face inward, toward the sensor, would probably block.

## Practical notes

- **4 lidar prims need more open files.** Each render product shares GPU buffers with CUDA
  through file descriptors. At the container's default soft limit of 1,024, the first 4-prim
  run crashed with `dup failed … file descriptor`, then "device lost", and the process **never
  exited**. Start Isaac Sim with `ulimit -n 65536`, and kill any leftover process before the
  next run.
- **`get_data()` can return a 0-d scalar** at a scan boundary. Test with `np.size()`, not
  `len()`.
- **`objectId` stays empty unless `auxOutputType` ≥ EXTRA.** Setting it on the prim didn't take
  effect in 6.1 (the renderer kept logging aux type 1). Still open.
- **Changing the app step rate:** `omni.timeline` `set_target_framerate` didn't change the
  16.7 ms step in a headless SimulationApp. Still open, so the dt-alignment question above is
  unresolved.
- **`IsaacCreateRTXLidarScanBuffer`** works in 6.1 but logs a deprecation warning. Moving to
  the `GenericModelOutput` annotator is future work.
