#!/usr/bin/env python3
"""Reproducible RGB-D association + ground-truth interpolation for a TUM RGB-D sequence.

Association (same rule as the official TUM associate.py, made explicit):
  * all candidate (rgb, depth) pairs with |t_rgb - t_depth| <= max_dt are ranked by |dt|;
  * pairs are accepted greedily from the closest, and a frame used once is never reused
    (one-to-one); ties are broken by (t_rgb, t_depth) so the result is deterministic;
  * accepted pairs are sorted by t_rgb.
Ground truth at t_rgb (the camera pose time used for evaluation):
  * TUM groundtruth.txt lines are "t tx ty tz qx qy qz qw" = pose of the camera (optical frame) in the
    world, i.e. T_wc (camera -> world);
  * position: linear interpolation between the two bracketing GT samples;
  * rotation: quaternion SLERP (shortest arc) between the same two samples;
  * GT is valid only if both bracketing samples exist and their gap is <= max_gt_gap (no extrapolation);
    every associated pair is still written to frames.csv (the odometry processes it), with NaN ground truth
    when GT is not valid; evaluation skips those frames and reports them.
Outputs (dataset files are only read):
  associations.txt   : t_rgb rgb_path t_depth depth_path        (TUM associate.py format)
  groundtruth_interp.txt : t_rgb tx ty tz qx qy qz qw           (TUM trajectory format, T_wc)
  frames.csv         : the production pipeline's --tum-frames input format (all associated pairs;
                       the pipeline reads GT only to anchor frame 0 and for post-hoc diagnostics)
  association_stats.txt / association_stats.json
"""

import argparse
import json
from pathlib import Path

import numpy as np


def read_list(path):
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        f = line.split()
        out.append((float(f[0]), f[1:]))
    return out


def associate(a, b, max_dt):
    cands = []
    for i, (ta, _) in enumerate(a):
        for j, (tb, _) in enumerate(b):
            d = abs(ta - tb)
            if d <= max_dt:
                cands.append((d, ta, tb, i, j))
    cands.sort()
    used_a, used_b, pairs = set(), set(), []
    for d, ta, tb, i, j in cands:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j))
    pairs.sort(key=lambda p: a[p[0]][0])
    return pairs


def slerp(q0, q1, u):
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:  # shortest arc
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(np.clip(dot, -1.0, 1.0))
    return (np.sin((1 - u) * th) * q0 + np.sin(u * th) * q1) / np.sin(th)


def interp_gt(gt_t, gt_p, gt_q, t, max_gap):
    k = int(np.searchsorted(gt_t, t))
    if k < len(gt_t) and gt_t[k] == t:
        return gt_p[k], gt_q[k], 0.0
    if k == 0 or k >= len(gt_t):
        return None
    t0, t1 = gt_t[k - 1], gt_t[k]
    if t1 - t0 > max_gap:
        return None
    u = (t - t0) / (t1 - t0)
    return gt_p[k - 1] + u * (gt_p[k] - gt_p[k - 1]), slerp(gt_q[k - 1], gt_q[k], u), t1 - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-dt", type=float, default=0.02)
    ap.add_argument("--max-gt-gap", type=float, default=0.05)
    a = ap.parse_args()
    seq, out = Path(a.sequence), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rgb, depth = read_list(seq / "rgb.txt"), read_list(seq / "depth.txt")
    gt = read_list(seq / "groundtruth.txt")
    gt_t = np.array([g[0] for g in gt])
    assert np.all(np.diff(gt_t) > 0), "groundtruth not strictly increasing"
    gt_p = np.array([[float(x) for x in g[1][0:3]] for g in gt])
    gt_q = np.array([[float(x) for x in g[1][3:7]] for g in gt])  # qx qy qz qw

    pairs = associate(rgb, depth, a.max_dt)
    missing = [p for i, j in pairs for p in (rgb[i][1][0], depth[j][1][0]) if not (seq / p).is_file()]
    assert not missing, f"missing images: {missing[:5]}"

    rows, no_gt, dts, gaps = [], [], [], []
    nan3, nan4 = np.full(3, np.nan), np.full(4, np.nan)
    for i, j in pairs:  # every associated pair is kept; a pair without valid GT gets NaN ground truth
        tr, td = rgb[i][0], depth[j][0]
        g = interp_gt(gt_t, gt_p, gt_q, tr, a.max_gt_gap)
        if g is None:
            no_gt.append(tr)
            p, q = nan3, nan4
        else:
            p, q, gap = g
            gaps.append(gap)
        rows.append((tr, rgb[i][1][0], td, depth[j][1][0], p, q))
        dts.append((td - tr) * 1000.0)

    with open(out / "associations.txt", "w") as f:
        f.write(f"# t_rgb rgb t_depth depth  (one-to-one closest match, |dt| <= {a.max_dt * 1000:.0f} ms)\n")
        for tr, rp, td, dp, _, _ in rows:
            f.write(f"{tr:.6f} {rp} {td:.6f} {dp}\n")
    with open(out / "groundtruth_interp.txt", "w") as f:
        f.write("# t_rgb tx ty tz qx qy qz qw  (TUM GT T_wc at t_rgb; linear position, SLERP rotation)\n")
        for tr, _, _, _, p, q in rows:
            if np.isnan(p[0]):
                continue
            f.write(f"{tr:.6f} " + " ".join(f"{v:.9f}" for v in (*p, *q)) + "\n")
    with open(out / "frames.csv", "w") as f:
        f.write("frame,t_rgb,t_depth,dt_ms,rgb,depth,gt_x,gt_y,gt_z,gt_qx,gt_qy,gt_qz,gt_qw\n")
        for k, (tr, rp, td, dp, p, q) in enumerate(rows):
            f.write(f"{k},{tr:.6f},{td:.6f},{(td - tr) * 1000:.3f},{rp},{dp},"
                    + ",".join(f"{v:.9f}" for v in (*p, *q)) + "\n")

    adt = np.abs(dts)
    stats = {
        "sequence": str(seq), "max_dt_s": a.max_dt, "max_gt_gap_s": a.max_gt_gap,
        "rgb_frames": len(rgb), "depth_frames": len(depth), "groundtruth_poses": len(gt),
        "associated_pairs": len(pairs),
        "unmatched_rgb": len(rgb) - len(pairs), "unmatched_depth": len(depth) - len(pairs),
        "pairs_without_valid_gt": len(no_gt), "pairs_without_valid_gt_t_rgb": no_gt,
        "frames_out": len(rows), "frames_with_valid_gt": len(rows) - len(no_gt),
        "abs_dt_ms": {"mean": float(adt.mean()), "median": float(np.median(adt)), "max": float(adt.max())},
        "signed_dt_ms_mean": float(np.mean(dts)),
        "gt_bracket_gap_ms": {"mean": float(np.mean(gaps)) * 1000, "max": float(np.max(gaps)) * 1000},
        "all_referenced_images_exist": True,
        "first_t_rgb": rows[0][0], "last_t_rgb": rows[-1][0],
        "gt_time_range": [float(gt_t[0]), float(gt_t[-1])],
    }
    (out / "association_stats.json").write_text(json.dumps(stats, indent=1))
    lines = [f"{k}: {v}" for k, v in stats.items() if k != "pairs_without_valid_gt_t_rgb"]
    lines.append("pairs_without_valid_gt_t_rgb: " + " ".join(f"{t:.6f}" for t in no_gt))
    (out / "association_stats.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
