# Check captures from probe/mid360_probe.py against the pattern that was played, and reduce each
# one to a small JSON summary (evidence/summary.json) that the figures and the README are made from.
#
# Run (laptop, numpy only):
#   python analysis/check_mid360.py data/captures/*.npz
#   python analysis/check_mid360.py data/captures/s4.npz --sample-frame 10   # + evidence/sample_frame.npz
#
# How a frame is identified (no timestamps trusted): with zero angle noise every returned direction
# is one of the pattern's directions EXACTLY. Each point is matched to the pattern frame whose
# direction for that emitterId is nearest; a frame "is" pattern frame f when its points match f.
#   - wrong:     points matching a different pattern frame than the frame's majority
#   - unmatched: points farther than 0.01 deg from every pattern frame (rotated, foreign, noise)
# The azimuth sign is detected per capture: an asset authored without the RTX sign flip comes back
# mirrored (captured = -pattern); the streamer and the current builder come back in Livox's sign.

import argparse
import json
import os

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PATTERN = os.path.join(ROOT, "assets", "mid360_pattern_own.npz")
SUMMARY = os.path.join(ROOT, "evidence", "summary.json")
FRAME_S = 0.1
MATCH_DEG = 0.01
CELL_DEG = 1.0                     # coverage grid: 1 deg x 1 deg cells over the Mid-360 FOV
EL_MIN, EL_MAX = -7.0, 52.0        # datasheet FOV


def wrap(x):
    return (x + 180.0) % 360.0 - 180.0


def references(pattern, lasers):
    """Per kept prim, its (frames, emitters) reference directions: laser k, or all interleaved."""
    az, el = pattern["azimuthDeg"], pattern["elevationDeg"]
    if not all(n == "laser_all" or (n.startswith("laser_") and n[6:].isdigit()) for n in lasers):
        return None                       # a foreign profile (e.g. NVIDIA's Example): no reference
    if list(lasers) == ["laser_all"]:
        n = az.shape[1]
        return [(az.transpose(1, 2, 0).reshape(n, -1), el.transpose(1, 2, 0).reshape(n, -1))]
    return [(az[int(name.split("_")[1])], el[int(name.split("_")[1])]) for name in lasers]


def coverage_curve(az, el, t, seconds):
    """Fraction of FOV cells hit at least once, every 0.1 s."""
    n_az, n_el = int(360 / CELL_DEG), int((EL_MAX - EL_MIN) / CELL_DEG)
    i = np.clip((np.mod(az, 360) / CELL_DEG).astype(int), 0, n_az - 1)
    j = np.clip(((el - EL_MIN) / CELL_DEG).astype(int), 0, n_el - 1)
    inside = (el >= EL_MIN) & (el < EL_MAX)
    hit = np.zeros((n_el, n_az), bool)
    order = np.argsort(t)
    i, j, t, inside = i[order], j[order], t[order], inside[order]
    curve, k = [], 0
    for step in range(1, int(round(seconds / FRAME_S)) + 1):
        end = np.searchsorted(t, step * FRAME_S)
        hit[j[k:end][inside[k:end]], i[k:end][inside[k:end]]] = True
        k = end
        curve.append(round(float(hit.mean()), 4))
    return curve


def check(path, pattern):
    c = np.load(path)
    exp = str(c["exp"])
    lasers = [str(x) for x in c["lasers"]]
    out = {"exp": exp, "lasers": lasers, "housing": bool(c["housing"]),
           "asset_file": str(c["asset_file"]) if "asset_file" in c.files else "", "frames": []}
    if "azimuth" not in c.files:
        out["points"] = 0
        return out, None
    az, el = c["azimuth"].astype(np.float64), c["elevation"].astype(np.float64)
    e = c["emitterId"].astype(int)
    laser = c["laser"].astype(int)
    t = c["time_s"].astype(np.float64)
    frame = np.floor(t / FRAME_S + 1e-6).astype(int)
    refs = references(pattern, lasers)
    if refs is None:                      # yield only, against the emitter ids actually seen
        n_emit = int(np.unique(e).size)
        per = np.bincount(frame)
        out.update(points=int(len(az)), emitters_per_prim=n_emit,
                   yield_median=round(float(np.median(per[1:-1]) / n_emit), 4), note="foreign profile")
        return out, None
    n_emit = refs[0][0].shape[1]

    # Azimuth sign: try both on the first full frame of laser 0
    m0 = (laser == 0) & (frame == np.bincount(frame[laser == 0]).argmax())
    A, E = refs[0]
    errs = {s: min(np.median(np.hypot(wrap(s * az[m0] - A[f, e[m0]]), el[m0] - E[f, e[m0]]))
                   for f in range(A.shape[0])) for s in (1, -1)}
    sign = 1 if errs[1] <= errs[-1] else -1
    out["azimuth_convention"] = "livox (+Y)" if sign == 1 else "mirrored (RTX, -Y)"

    for f in np.unique(frame):
        row = {"t": round(f * FRAME_S, 3), "lasers": []}
        for k, (A, E) in enumerate(refs):
            m = (frame == f) & (laser == k)
            if not m.any():
                row["lasers"].append(None)
                continue
            ek = e[m]
            d = np.stack([np.hypot(wrap(sign * az[m] - A[s, ek]), el[m] - E[s, ek]) for s in range(A.shape[0])])
            best, ok = d.argmin(0), d.min(0) < MATCH_DEG
            vals, cnt = np.unique(best[ok], return_counts=True)
            major = int(vals[cnt.argmax()]) if ok.any() else -1
            row["lasers"].append({"points": int(m.sum()), "pattern_frame": major,
                                  "wrong": int(ok.sum() - (cnt.max() if ok.any() else 0)),
                                  "unmatched": int((~ok).sum())})
        out["frames"].append(row)

    full = [r["lasers"][k]["points"] for r in out["frames"][1:-1] for k in range(len(refs)) if r["lasers"][k]]
    out.update(points=int(len(az)), emitters_per_prim=int(n_emit),
               yield_median=round(float(np.median(full) / n_emit), 4) if full else 0.0,
               wrong_total=sum(r["lasers"][k]["wrong"] for r in out["frames"] for k in range(len(refs)) if r["lasers"][k]),
               unmatched_total=sum(r["lasers"][k]["unmatched"] for r in out["frames"] for k in range(len(refs)) if r["lasers"][k]),
               coverage=coverage_curve(sign * az, el, t, min(4.0, float(t.max()))))
    seq = [r["lasers"][0]["pattern_frame"] for r in out["frames"] if r["lasers"][0]]
    out["pattern_frames_laser0"] = seq
    out["in_step"] = all(len({l["pattern_frame"] for l in r["lasers"] if l}) == 1 for r in out["frames"])
    sample = dict(x=None)
    if "sensor_pos" in c.files:
        sample = dict(az=sign * az, el=el, dist=c["distance"].astype(np.float64), laser=laser, frame=frame,
                      sensor_pos=c["sensor_pos"], room=c["room"])
    return out, sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="+")
    ap.add_argument("--pattern", default=PATTERN)
    ap.add_argument("--summary", default=SUMMARY)
    ap.add_argument("--sample-frame", type=int, default=None,
                    help="also write evidence/sample_frame.npz: that frame's points (first capture only)")
    args = ap.parse_args()
    pattern = np.load(args.pattern)
    summary = json.load(open(args.summary)) if os.path.isfile(args.summary) else {}
    for path in args.captures:
        out, sample = check(path, pattern)
        summary[out["exp"]] = out
        print(f"{out['exp']:22s} points {out.get('points', 0):8d}  yield {out.get('yield_median', 0):.1%}  "
              f"wrong {out.get('wrong_total', '-')}  unmatched {out.get('unmatched_total', '-')}  "
              f"in step {out.get('in_step', '-')}  frames {out.get('pattern_frames_laser0', [])[:8]}")
        if args.sample_frame is not None and sample and sample.get("az") is not None:
            m = sample["frame"] == args.sample_frame
            os.makedirs(os.path.dirname(args.summary), exist_ok=True)
            np.savez_compressed(os.path.join(os.path.dirname(args.summary), "sample_frame.npz"),
                                az=sample["az"][m], el=sample["el"][m], dist=sample["dist"][m],
                                laser=sample["laser"][m], sensor_pos=sample["sensor_pos"], room=sample["room"],
                                exp=out["exp"], frame=args.sample_frame)
            args.sample_frame = None
    os.makedirs(os.path.dirname(args.summary), exist_ok=True)
    json.dump(summary, open(args.summary, "w"), indent=1)
    print(f"wrote {args.summary}")


if __name__ == "__main__":
    main()
