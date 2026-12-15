#!/usr/bin/env python3
"""Compute the cloud->GT-world transforms from TRAJECTORY files (never from geometry).
SLAM / odometry: SE(3) Umeyama of the trajectory positions to GT (same as the trajectory evaluation,
association tolerance 0.02 s). COLMAP: Sim(3) Umeyama, (a) all registered frames with GT (standard),
(b) excluding the gross outlier frame(s) listed in colmap/diagnostics.json (DIAGNOSTIC).
GT reference clouds: identity. Writes evaluation/alignment/<name>.txt (4x4, row-major) + alignments.json."""
import json, os, sys
import numpy as np
from common import BENCH, tm, read_tum, associate, write_transform

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation", "alignment")
os.makedirs(OUT, exist_ok=True)
TUM = os.path.join(BENCH, "tum_freiburg1_xyz")
SLAM = os.path.join(BENCH, "tum_freiburg1_xyz_slam", "runs")
REPO = os.path.abspath(os.path.join(BENCH, "..", ".."))
GT = {"tum": os.path.join(TUM, "dataset", "groundtruth_interp.txt"),
      "bunny": os.path.join(REPO, "data", "synthetic_bunny", "groundtruth.txt")}
jobs = [
    ("tum", "slam", os.path.join(SLAM, "tum_fr1_xyz", "slam_default", "trajectory.txt"), "se3", []),
    ("tum", "odometry", os.path.join(TUM, "rgbd_odometry", "trajectory.txt"), "se3", []),
    ("tum", "colmap_sim3_all", os.path.join(TUM, "colmap", "trajectory.txt"), "sim3", []),
    ("tum", "colmap_sim3_excl758_diagnostic", os.path.join(TUM, "colmap", "trajectory.txt"), "sim3", ["758"]),
    ("bunny", "slam", os.path.join(SLAM, "bunny", "slam_default", "trajectory.txt"), "se3", []),
    ("bunny", "odometry", os.path.join(SLAM, "bunny", "odometry", "trajectory.txt"), "se3", []),
]
diag = json.load(open(os.path.join(TUM, "colmap", "diagnostics.json")))
outlier_imgs = {str(o["frame"]): o["image"] for o in diag["gross_outliers_gt_1m"]}
res = {"convention": "X_gt = s R X_est + t; trajectories are T_wc; Umeyama from traj_metrics.py (unmodified)",
       "association_tol_s": 0.02, "transforms": {}}
for scene, name, traj, mode, excl in jobs:
    te, pe, Re = read_tum(traj)
    tg, pg, Rg = read_tum(GT[scene])
    ie, ig = associate(te, tg, 0.02)
    if excl:
        bad = {float(outlier_imgs[f][:-4]) for f in excl}
        keep = [n for n, k in enumerate(ie) if min(abs(te[k] - b) for b in bad) > 1e-4]
        assert len(keep) == len(ie) - len(excl), (len(keep), len(ie))
        ie, ig = [ie[n] for n in keep], [ig[n] for n in keep]
    st, _, (s, R, t), _ = tm.ate(pe[ie], pg[ig], mode)
    # ATE of ALL associated frames under this transform (for the excluded fit this includes frame 758)
    ia, iga = associate(te, tg, 0.02)
    err_all = np.linalg.norm((s * (R @ pe[ia].T)).T + t - pg[iga], axis=1)
    key = f"{scene}_{name}"
    write_transform(os.path.join(OUT, key + ".txt"), s, R, t,
                    f"{key}: {mode} Umeyama of {os.path.relpath(traj, REPO)} -> GT; X_gt = sR X + t")
    res["transforms"][key] = {"trajectory": os.path.relpath(traj, REPO), "gt": os.path.relpath(GT[scene], REPO),
                              "mode": mode, "excluded_frames": excl, "n_fit": len(ie), "scale": s,
                              "R": R.tolist(), "t": t.tolist(), "ate_fit_frames_m": st,
                              "ate_all_frames_m": tm.stats(err_all),
                              "label": "diagnostic" if excl else "standard"}
    print(f"{key:<40} n={len(ie):4d} s={s:.5f} ATE_rmse(fit)={st['rmse']*1000:8.2f} mm  all={np.sqrt(np.mean(err_all**2))*1000:8.2f} mm")
for scene in ("tum", "bunny"):
    key = f"{scene}_gt_reference"
    write_transform(os.path.join(OUT, key + ".txt"), 1.0, np.eye(3), np.zeros(3), key + ": identity (GT poses)")
    res["transforms"][key] = {"mode": "identity", "label": "evaluation reference"}
json.dump(res, open(os.path.join(OUT, "alignments.json"), "w"), indent=1)
