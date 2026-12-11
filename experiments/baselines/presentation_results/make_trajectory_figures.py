#!/usr/bin/env python3
"""Trajectory figures for the presentation, from the EXISTING evaluation runs/eval/full/{metrics,series}.json
(produced by scripts/eval_trajectories.py; nothing is re-run). Alignment as in that script: one Umeyama fit,
SE(3) for metric RGB-D methods, Sim(3) for the scale-free monocular method. Ground truth = TUM mocap."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

EV, OUT = "runs/eval/full", "presentation_results/figures"
M = {m["key"]: m for m in json.load(open(f"{EV}/metrics.json"))["methods"] if m.get("status") == "evaluated"}
S = json.load(open(f"{EV}/series.json"))
for k in ("ours_T0", "orb_rgbd", "orb_mono"):
    assert k in M, f"missing trajectory {k}"
STY = {"gt": dict(color="black", ls="--", lw=2.0, label="Ground truth (motion capture)", zorder=5),
       "ours_T0": dict(color="#1f6fb4", lw=1.3, label="Ours T0, RGB-D (SE(3)-aligned)"),
       "orb_rgbd": dict(color="#d1362f", lw=1.3, label="ORB-SLAM3, RGB-D (SE(3)-aligned)"),
       "orb_mono": dict(color="#ef8a17", lw=1.3,
                        label="ORB-SLAM3, monocular RGB (Sim(3)-aligned, scale %.3f)" % M["orb_mono"]["ate_sim3"]["scale"])}
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": .3, "savefig.dpi": 250, "savefig.bbox": "tight"})
gt = np.array(S["orb_rgbd"]["gt"]); t0 = S["orb_rgbd"]["t"][0]
P = lambda k: np.array(S[k][M[k]["primary_alignment"] + "_pos"])

def cube(keys):
    A = np.vstack([gt] + [P(k) for k in keys]); c = (A.max(0) + A.min(0)) / 2
    return c, (A.max(0) - A.min(0)).max() / 2 * 1.06

def traj3d(keys, fn, title):
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    for k in keys: ax.plot(*P(k).T, **STY[k])
    ax.plot(*gt.T, **STY["gt"])
    c, r = cube(keys)
    ax.set_xlim(c[0]-r, c[0]+r); ax.set_ylim(c[1]-r, c[1]+r); ax.set_zlim(c[2]-r, c[2]+r); ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]"); ax.set_title(title)
    ax.legend(loc="upper left", fontsize=10); fig.savefig(f"{OUT}/{fn}"); plt.close(fig)

def proj(keys, planes, fn, title):
    fig, axs = plt.subplots(1, len(planes), figsize=(7.2 * len(planes), 7))
    axs = np.atleast_1d(axs); c, r = cube(keys)
    for ax, (a, b) in zip(axs, planes):
        for k in keys: p = P(k); ax.plot(p[:, a], p[:, b], **STY[k])
        ax.plot(gt[:, a], gt[:, b], **STY["gt"])
        ax.set_xlim(c[a]-r, c[a]+r); ax.set_ylim(c[b]-r, c[b]+r); ax.set_aspect("equal")
        ax.set_xlabel("xyz"[a] + " [m]"); ax.set_ylabel("xyz"[b] + " [m]"); ax.set_title("xyz"[a].upper() + "xyz"[b].upper() + " projection")
    axs[0].legend(loc="upper left", fontsize=10); fig.suptitle(title); fig.savefig(f"{OUT}/{fn}"); plt.close(fig)

def err(keys, field, unit_scale, ylabel, fn, title):
    fig, ax = plt.subplots(figsize=(13, 4.8))
    for k in keys:
        ax.plot(np.array(S[k]["t"]) - t0, np.array(S[k][M[k]["primary_alignment"] + field]) * unit_scale,
                color=STY[k]["color"], lw=1.1, label=STY[k]["label"])
    ax.set_xlabel("time since first frame [s]"); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=10)
    ax.set_xlim(0, None); ax.set_ylim(0, None); fig.savefig(f"{OUT}/{fn}"); plt.close(fig)

main, modal, allk = ["ours_T0", "orb_rgbd"], ["orb_mono", "orb_rgbd"], ["ours_T0", "orb_rgbd", "orb_mono"]
traj3d(main, "A1_traj3d_gt_ours_orbrgbd.png", "TUM fr1_xyz: 3D camera trajectories")
proj(main, [(0, 1)], "A2_traj_xy_gt_ours_orbrgbd.png", "TUM fr1_xyz: top-down (XY)")
proj(main, [(0, 2), (1, 2)], "A3_traj_xz_yz_gt_ours_orbrgbd.png", "TUM fr1_xyz: side projections (XZ, YZ)")
traj3d(modal, "A4a_traj3d_orbslam3_rgb_vs_rgbd.png", "ORB-SLAM3: RGB-only (monocular) vs RGB-D")
proj(modal, [(0, 1), (0, 2), (1, 2)], "A4b_traj_proj_orbslam3_rgb_vs_rgbd.png", "ORB-SLAM3: RGB-only vs RGB-D (XY, XZ, YZ)")
err(allk, "_err", 100, "position error [cm]", "A5_position_error_over_time.png", "Per-frame position error after alignment")
err(allk, "_rot_err", 1, "orientation error [deg]", "A6_orientation_error_over_time.png", "Per-frame orientation error after alignment")
print("trajectory figures done")
