#!/usr/bin/env python3
"""Presentation figures from the EXISTING evaluation (runs/eval/full/{metrics,series}.json); nothing is re-run.
Alignment exactly as eval_trajectories.py: SE(3) Umeyama for metric RGB-D methods, Sim(3) for monocular."""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
EV = "runs/eval/full"; OUT = "presentation"
M = {m["key"]: m for m in json.load(open(f"{EV}/metrics.json"))["methods"] if m.get("status") == "evaluated"}
S = json.load(open(f"{EV}/series.json"))
need = ["ours_T0", "orb_rgbd", "orb_mono"]
missing = [k for k in need if k not in M]
if missing: print("MISSING:", missing)
COL = {"gt": "k", "ours_T0": "#1b6ca8", "orb_rgbd": "#c0392b", "orb_mono": "#e67e22"}
LAB = {"ours_T0": "Ours T0 (RGB-D), SE(3)-aligned", "orb_rgbd": "ORB-SLAM3 RGB-D, SE(3)-aligned",
       "orb_mono": "ORB-SLAM3 monocular RGB, Sim(3)-aligned (scale %.3f)" % M["orb_mono"]["ate_sim3"]["scale"]}
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": .3, "savefig.dpi": 300})
gt = np.array(S["orb_rgbd"]["gt"]); t0 = S["orb_rgbd"]["t"][0]
P = lambda k: np.array(S[k][M[k]["primary_alignment"] + "_pos"])
def lims(keys):
    A = np.vstack([gt] + [P(k) for k in keys]); c = (A.max(0) + A.min(0)) / 2; r = (A.max(0) - A.min(0)).max() / 2 * 1.08
    return c, r
def fig3d(keys, fn, title):
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    ax.plot(*gt.T, color="k", lw=2.4, label="Ground truth (mocap)")
    for k in keys: ax.plot(*P(k).T, color=COL[k], lw=1.2, label=LAB[k])
    c, r = lims(keys)
    for f, i in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)): f(c[i] - r, c[i] + r)
    ax.set_box_aspect((1, 1, 1)); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title(title); ax.legend(loc="upper left", fontsize=9); fig.tight_layout(); fig.savefig(f"{OUT}/{fn}"); plt.close(fig)
def figxy(keys, fn, title):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(gt[:, 0], gt[:, 1], color="k", lw=2.4, label="Ground truth (mocap)")
    for k in keys: p = P(k); ax.plot(p[:, 0], p[:, 1], color=COL[k], lw=1.2, label=LAB[k])
    c, r = lims(keys); ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_aspect("equal")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title(title); ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{OUT}/{fn}"); plt.close(fig)
main = ["ours_T0", "orb_rgbd"]; rgb = ["orb_mono", "orb_rgbd"]
fig3d(main, "01_traj3d_gt_ours_orbrgbd.png", "TUM fr1_xyz (788 frames): 3D trajectories")
figxy(main, "02_trajxy_gt_ours_orbrgbd.png", "TUM fr1_xyz: top-down (XY) trajectories")
fig3d(rgb, "03a_traj3d_rgb_vs_rgbd_orbslam3.png", "ORB-SLAM3: RGB (monocular) vs RGB-D, 3D")
figxy(rgb, "03b_trajxy_rgb_vs_rgbd_orbslam3.png", "ORB-SLAM3: RGB (monocular) vs RGB-D, top-down (XY)")
fig, ax = plt.subplots(figsize=(12, 4.5))
for k in ["ours_T0", "orb_rgbd", "orb_mono"]:
    ax.plot(np.array(S[k]["t"]) - t0, np.array(S[k][M[k]["primary_alignment"] + "_err"]) * 100, color=COL[k], lw=1.1, label=LAB[k])
ax.set_xlabel("time since first frame [s]"); ax.set_ylabel("position error [cm]"); ax.legend(fontsize=9)
ax.set_title("Per-frame position error after alignment (TUM fr1_xyz)"); fig.tight_layout(); fig.savefig(f"{OUT}/04_position_error_over_time.png"); plt.close(fig)
with open(f"{OUT}/metrics.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "input", "alignment", "poses_associated_of_788", "untracked_frames", "ATE_RMSE_cm", "ATE_max_cm",
                "sim3_scale", "anchored_final_error_cm", "RPE_1s_trans_cm", "RPE_1s_rot_deg", "RPE_1frame_trans_mm",
                "wall_clock_s", "ms_per_frame", "tracking_only_ms_per_frame"])
    for k in ["ours_T0", "orb_rgbd", "orb_mono"]:
        m = M[k]; p = m["primary_alignment"]; a = m.get("ate_anchored", {})
        w.writerow([m["label"], m["input"], "SE(3)" if p == "se3" else "Sim(3)", m["associated"], m.get("untracked_frames"),
                    round(100 * m[f"ate_{p}"]["rmse_m"], 2), round(100 * m[f"ate_{p}"]["max_m"], 2), round(m["ate_sim3"]["scale"], 3),
                    round(100 * a["final_m"], 2) if a else "n/a (scale-free)", round(100 * m["rpe_1s"]["trans_rmse_m"], 2),
                    round(m["rpe_1s"]["rot_rmse_deg"], 2), round(1000 * m["rpe_1frame"]["trans_rmse_m"], 2),
                    m["runtime_s"], round(1000 * m["runtime_s"] / 788, 1), m.get("tracking_ms_mean") or ""])
print(open(f"{OUT}/metrics.csv").read())
for k in need: print(k, M[k]["file"], "assoc", M[k]["associated"])
