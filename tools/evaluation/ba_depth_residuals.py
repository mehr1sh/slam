#!/usr/bin/env python3
"""Depth-residual statistics of a SLAM run (BA depth-noise calibration, audit priority 1).

For every observation in <run>/observations.csv the predicted camera-frame depth of its landmark,
z_pred = (T_cw X_w).z with the run's own keyframe poses and landmarks, is compared with the measured
keypoint depth z_meas. Uses only estimator outputs and the depth images: no ground truth.

The residual r = z_pred - z_meas is binned by depth, local depth gradient, distance from the principal
point and |t_rgb - t_depth| (TUM fr1 RGB and depth are not synchronised). Robust spread per bin is
1.4826 * MAD. Writes <out>/depth_residuals.csv (per observation) and <out>/depth_residual_bins.json.

usage: ba_depth_residuals.py --run DIR --frames frames.csv --sequence DIR --out DIR [--cx 318.6 --cy 255.3]
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image


def quat_to_R(qx, qy, qz, qw):
    x, y, z, w = qx, qy, qz, qw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def robust_sigma(r):
    return 1.4826 * float(np.median(np.abs(r - np.median(r)))) if len(r) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cx", type=float, default=318.6)
    ap.add_argument("--cy", type=float, default=255.3)
    ap.add_argument("--depth-scale", type=float, default=5000.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    frames = {int(r["frame"]): r for r in csv.DictReader(open(a.frames))}
    Tcw = {}
    for r in csv.DictReader(open(os.path.join(a.run, "cameras.csv"))):
        R = quat_to_R(*(float(r[k]) for k in ("qx", "qy", "qz", "qw")))
        t = np.array([float(r[k]) for k in ("tx", "ty", "tz")])
        Tcw[int(r["keyframe_id"])] = (R.T, -R.T @ t)
    X = {}
    with open(os.path.join(a.run, "sparse_landmarks.ply")) as f:
        for line in f:
            if line.strip() == "end_header":
                break
        for line in f:
            p = line.split()
            X[int(p[6])] = np.array([float(v) for v in p[:3]])

    depth_cache = {}

    def depth_img(fi):
        if fi not in depth_cache:
            if len(depth_cache) > 8:
                depth_cache.clear()
            depth_cache[fi] = np.asarray(Image.open(os.path.join(a.sequence, frames[fi]["depth"])), dtype=np.float64)
        return depth_cache[fi]

    rows = []
    obs = sorted(csv.DictReader(open(os.path.join(a.run, "observations.csv"))), key=lambda r: int(r["frame_index"]))
    for r in obs:
        L, k, fi = int(r["landmark_id"]), int(r["keyframe_id"]), int(r["frame_index"])
        zm = float(r["depth_m"])
        if zm <= 0 or L not in X or k not in Tcw:
            continue
        R, t = Tcw[k]
        Xc = R @ X[L] + t
        u, v = float(r["u_undist"]), float(r["v_undist"])
        D = depth_img(fi)
        x, y = int(u), int(v)
        g = float("nan")
        if 1 <= x < D.shape[1] - 1 and 1 <= y < D.shape[0] - 1:
            zl, zr, zu, zd = D[y, x - 1], D[y, x + 1], D[y - 1, x], D[y + 1, x]
            if min(zl, zr, zu, zd) > 0:
                g = 0.5 * np.hypot(zr - zl, zd - zu) / a.depth_scale
        rows.append((L, k, fi, zm, Xc[2], Xc[2] - zm, g, np.hypot(u - a.cx, v - a.cy),
                     abs(float(frames[fi]["dt_ms"]))))
    A = np.array(rows)
    with open(os.path.join(a.out, "depth_residuals.csv"), "w") as f:
        f.write("landmark_id,keyframe_id,frame_index,z_meas,z_pred,r,grad_m_per_px,radius_px,abs_dt_ms\n")
        for row in A:
            f.write(",".join(f"{v:.6g}" for v in row) + "\n")

    z, res, g, rad, dt = A[:, 3], A[:, 5], A[:, 6], A[:, 7], A[:, 8]
    out = {"run": a.run, "n": int(len(A)), "median_r_m": float(np.median(res)), "robust_sigma_m": robust_sigma(res),
           "bins": {}}

    def binned(name, val, edges):
        b = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (val >= lo) & (val < hi) & np.isfinite(val)
            if m.sum() < 30:
                continue
            b.append({"lo": lo, "hi": hi, "n": int(m.sum()), "median_z": float(np.median(z[m])),
                      "median_r": float(np.median(res[m])), "robust_sigma": robust_sigma(res[m]),
                      "sigma_over_z2": robust_sigma(res[m]) / float(np.median(z[m])) ** 2})
        out["bins"][name] = b

    binned("depth_m", z, [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0])
    binned("grad_m_per_px", g, [0, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 1.0])
    binned("radius_px", rad, [0, 100, 200, 300, 400])
    binned("abs_dt_ms", dt, [0, 4, 8, 12, 18])
    json.dump(out, open(os.path.join(a.out, "depth_residual_bins.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n", "median_r_m", "robust_sigma_m")}))
    for name, b in out["bins"].items():
        print(name)
        for e in b:
            print(f"  [{e['lo']:g},{e['hi']:g}) n={e['n']:6d} z~{e['median_z']:.3f} med_r={e['median_r'] * 1e3:+.2f}mm "
                  f"sigma={e['robust_sigma'] * 1e3:.2f}mm sigma/z^2={e['sigma_over_z2']:.4f}")


if __name__ == "__main__":
    main()
