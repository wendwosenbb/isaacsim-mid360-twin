# Livox Mid-360 twin for Isaac Sim 6.1

A Livox Mid-360 lidar for NVIDIA Isaac Sim's RTX sensor pipeline. It plays the real sensor's
**non-repeating** scan pattern, measured from our own recording, on **Isaac Sim 6.1**, which
can't do that by itself.

![One streamed 0.1 s frame of all four lasers in a closed test room](docs/images/pointcloud_room.png)

## Why this exists

The Mid-360 doesn't scan in fixed rows like a spinning lidar. Its four lasers trace a rosette
that **never repeats**, so its coverage of the field of view builds up over about a second. That
matters for anything that consumes the points: SLAM, mapping, obstacle detection.

Isaac Sim's RTX lidar stores a scan pattern as **emitter states**, one state per 0.1 s frame.
Isaac Sim 6.1 plays **only the first state** (`s001`) of a solid-state lidar, forever. We
checked every setting that might make it advance (`tickRate`, `stateResolutionStep`, scan rates,
ROTARY mode). ROTARY does cycle states, but it restarts every scan, so on 6.1 no profile loops
longer than 0.1 s. A Mid-360 twin on 6.1 therefore keeps re-scanning the same small part of the
field of view:

![FOV coverage over time: streamed vs Isaac Sim 6.1 native](docs/images/coverage.png)

Isaac Sim **6.3** fixes this natively (see NVIDIA's
[Livox Mid-360 tutorial](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/sensors/isaacsim_sensors_rtx_lidar_livox_mid360.html)).
This repo is for anyone on **6.1**.

## The workaround: stream the pattern through `s001`

The renderer picks up changes to `s001`'s arrays while it runs. `EmitterStateStreamer` keeps
every frame of the measured pattern in memory and writes the next frame into `s001` once per
0.1 s, **exactly one simulation tick before the sensor's frame boundary**. If the write is
later, the renderer loses the ticks it already processed. If it's earlier, nothing goes wrong.
The result on Isaac Sim 6.1:

![Every captured frame matched to the pattern frame it came from](docs/images/frame_order.png)

- **Every frame is the intended pattern frame:** 0 points from the wrong frame and 0 unmatched,
  across every streamed run.
- **98.9–99.0% of emitters return per frame,** the same as a fixed state, which is ~19,800
  points per 0.1 s across the four lasers (the real Mid-360 does 200,000 points/s).
- **The 4 laser prims stay in step:** all four play the same frame in every 0.1 s.
- **No 5 MiB budget:** only one state sits on the prim, so the loop can be any length (here 4 s;
  the whole 30 s recording also works).
- **Cheap:** one `Set()` of 4 arrays × 5,000 values per laser per frame.

How we got from 2% of points to 99%:

![Yield through the investigation](docs/images/yield.png)

The full set of experiments, including the dead ends and the controls, is in
**[docs/isaacsim61_findings.md](docs/isaacsim61_findings.md)**.

## Quick start (Isaac Sim 6.1)

```python
from mid360_streamer import EmitterStateStreamer, load_pattern

# after referencing assets/Mid360.usdc under /World/Mount/Mid360 (variant "lasers4_states40"):
paths = [f"/World/Mount/Mid360/laser_{k}" for k in range(4)]
streamer = EmitterStateStreamer(stage, paths, load_pattern("assets/mid360_pattern_own.npz"))

app_utils.play()
for _ in range(10):
    simulation_app.update()
streamer.start()                 # aligns to the sensor's clock (the timeline)
while running:
    streamer.before_update()     # right before EVERY update
    simulation_app.update()
streamer.stop()
```

A complete script, with render products and annotators, is
[`examples/stream_mid360.py`](examples/stream_mid360.py). Run it with more open files, which four
lidars need:

```bash
bash -c 'ulimit -n 65536 && /isaac-sim/python.sh examples/stream_mid360.py'
```

Options: `single_prim=True` drives the `single_states16` variant (one prim, all four lasers
interleaved, 20,000 emitters per frame). `clock="updates"` counts updates instead of reading the
timeline; both gave identical captures.

## What's in the asset

![The housing, from Livox's 3D model](docs/images/housing.png)

`assets/Mid360.usdc`:

```
/Mid360                  Xform (component, defaultPrim)   <- put your mount pose here
    housing              reference to Mid360_housing.usdc, visible
    variant set "build":
      lasers4_states40   laser_0..laser_3: 4 OmniLidar prims, 40 states x 5,000 emitters (3.05 MiB each)
      single_states16    laser_all: 1 OmniLidar prim, 16 states x 20,000 emitters (4.88 MiB)
```

- **Lasers at the optical centre,** 47.0 mm above the mounting face (Livox user manual), in
  Livox's point-cloud frame: +X points away from the connector, Z up. The IMU offset from the
  manual, (11.0, 23.29, −44.12) mm, is stored as `customData`.
- **Optics copied from NVIDIA's `Example_Solid_State`** (`focusDistM`, `peakPowerW`,
  `pulseTimeNs`, `rangeCount`, `rangeResolutionM`). With the default values only ~2% of beams
  return.
- **Azimuth authored as −azimuth,** because RTX azimuth increases toward −Y. Captured points
  therefore come out in Livox's convention.
- **The housing stays active and visible.** On 6.1 a lidar doesn't register a closed mesh around
  itself: housing on and off gave bit-identical captures.
- **Ideal geometry:** angle noise 0, range accuracy 2 cm (datasheet). Add noise to suit your use.

Without the streamer (on 6.1), the asset plays frame 0 only. On 6.3 the authored 40 states
should cycle by themselves; that's untested here.

## Where the pattern comes from

![The measured pattern: one frame, and coverage over time](docs/images/pattern.png)

It comes from our own **30 s recording** of a Mid-360 (mounted on a Unitree Go2,
`livox_ros_driver2` CustomMsg). [`tools/bag_to_pattern.py`](tools/bag_to_pattern.py) measures
the firing model instead of assuming it:
- 200,000 points/s
- the four lasers fire **in turn** (laser = point index mod 4 for every point), 4,947 ns apart
  within a packet and 5,000 ns on average
- each laser moves ~1.27° per firing

Arrival order is the true firing order; sorting by timestamp scrambles it. About 14% of firings
return no echo, so their directions are lost. They're filled from the laser's own track with a
local cubic, and kept only where a holdout test on gaps of known length stays within the
datasheet's 0.15° accuracy. 0% of the shipped frames are unreliable. The result is
`assets/mid360_pattern_own.npz`: `(4 lasers, 40 frames, 5,000 firings)` of azimuth, elevation,
fire time and channel id.

## Reproduce everything

| Step | Command | Needs |
|---|---|---|
| Pattern from a bag | `python tools/bag_to_pattern.py my.mcap` | ROS 2 with `rosbag2_py`, `livox_ros_driver2` messages |
| Housing from the CAD | `freecadcmd tools/step_to_usd.py` | FreeCAD, and Livox's `mid-360-asm.stp` in `downloads/` |
| Build and validate the asset | `python tools/build_mid360_asset.py` | OpenUSD (`pxr`), numpy |
| Run an experiment | `/isaac-sim/python.sh probe/mid360_probe.py --exp s4` | Isaac Sim 6.1 (copy the probe, asset, streamer and npz side by side) |
| Check captures | `python analysis/check_mid360.py data/captures/*.npz` | numpy |
| Figures | `python analysis/make_figures.py` | matplotlib |

`build_mid360_asset.py` validates what it wrote by reopening the file: schemas, array types and
lengths, fire times, channel ids, values against the pattern, optics, and the per-prim budget.
The probe's header lists every pitfall we hit, each as a rule.

## Repository layout

```
mid360_streamer.py         EmitterStateStreamer + load_pattern (the 6.1 workaround)
assets/                    Mid360.usdc, Mid360_housing.usdc, mid360_pattern_own.npz
tools/                     bag_to_pattern.py, step_to_usd.py, build_mid360_asset.py
probe/mid360_probe.py      one experiment per run in a closed test room (Isaac Sim 6.1)
analysis/                  check_mid360.py (frame matching), make_figures.py
evidence/                  summary.json (per run, per frame), sample_frame.npz
examples/stream_mid360.py  minimal end-to-end use
docs/                      isaacsim61_findings.md, images/
```

## Limitations

- **Tested in a static scene only.** The sensor wasn't moving. Isaac Sim warns that motion
  effects need MotionBVH, which is off by default.
- **The loop length equals the pattern length** (4 s shipped). The real sensor never repeats;
  cut more frames from a longer bag to push the repeat out.
- **No intensity model:** a closed room with default materials, so intensities are not
  meaningful.
- **Only Isaac Sim 6.1 is tested.** On 6.3 use the native multi-state path; the authored states
  here should work there but haven't been tested.

## Data and licences

The pattern (`mid360_pattern_own.npz`) and everything derived from it come from our own
recording. The housing mesh is converted from Livox's publicly downloadable Mid-360 3D model.
Check Livox's terms before redistributing it. "Livox" and "Mid-360" are Livox Technology's
names; this project isn't affiliated with Livox or NVIDIA.
