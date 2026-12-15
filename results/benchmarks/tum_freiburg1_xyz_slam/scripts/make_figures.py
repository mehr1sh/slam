#!/usr/bin/env python3
"""Figures for the odometry vs SLAM benchmark (from evaluation outputs; ground truth used for evaluation only).

usage: make_figures.py --bench DIR
Reads DIR/evaluation/{tum_fr1_xyz,bunny}.json (evaluate_slam.py) and the trajectories they reference; writes
DIR/figures/*.png. Each estimate is drawn after its own SE(3) Umeyama alignment to ground truth.
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate_slam import associate, read_tum  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "..", "tum_freiburg1_xyz", "scripts"))
import traj_metrics as tm  # noqa: E402

STYLE = {"odometry": ("#888888", "frame-to-frame odometry"), "slam_default": ("#1f6fb4", "SLAM (BA + loop closure)"),
         "slam_no_ba": ("#2ca02c", "SLAM without BA"), "slam_no_loop": ("#d62728", "SLAM without loop closure"),
         "slam_no_ba_no_loop": ("#9467bd", "keyframe tracking only"),
         "slam_distortion": ("#ff7f0e", "SLAM + fr1 distortion model")}


def aligned(traj, gt, tol=0.02):
    te, pe, _ = read_tum(traj)
    tg, pg, _ = read_tum(gt)
    ie, ig = associate(te, tg, tol)
    P, G = pe[ie], pg[ig]
    _, err, (s, R, t), _ = tm.ate(P, G, "se3")
    A = (s * (R @ P.T)).T + t
    return te[ie] - te[ie][0], A, G, np.asarray(err)


def plot_set(ev_path, out_prefix, title, names, unit_scale=1.0, unit="m"):
    with open(ev_path) as f:
        ev = json.load(f)
    gt = ev["ground_truth"]
    runs = {n: r for n, r in ev["runs"].items() if n in names}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    first = True
    for n in names:
        if n not in runs:
            continue
        r = runs[n]
        traj = r.get("trajectory") or os.path.join(r["run_dir"], "trajectory.txt")
        t, A, G, err = aligned(traj, gt)
        c, lab = STYLE[n]
        rm = r["metrics"]["ate_se3_m"]["rmse"]
        if first:
            axes[0].plot(G[:, 0] * unit_scale, G[:, 1] * unit_scale, "k-", lw=2.2, alpha=0.35, label="ground truth")
            first = False
        axes[0].plot(A[:, 0] * unit_scale, A[:, 1] * unit_scale, "-", color=c, lw=1.1,
                     label=f"{lab} (ATE {1000*rm:.1f} mm)")
        axes[1].plot(t, err * 1000, "-", color=c, lw=1.0, label=lab)
    axes[0].set_xlabel(f"x [{unit}]"), axes[0].set_ylabel(f"y [{unit}]"), axes[0].axis("equal")
    axes[0].set_title("Trajectories after SE(3) alignment (top view, x-y)")
    axes[0].legend(fontsize=8, loc="best")
    axes[1].set_xlabel("time [s]" if "tum" in out_prefix else "frame"), axes[1].set_ylabel("position error [mm]")
    axes[1].set_title("Absolute trajectory error over time")
    axes[1].grid(alpha=0.3)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_prefix + "_trajectories_ate.png", dpi=150)
    plt.close(fig)

    # bar chart: ATE / RPE per configuration
    labels, ate, rpe1, rpes = [], [], [], []
    for n in names:
        if n not in runs:
            continue
        m = runs[n]["metrics"]
        labels.append(STYLE[n][1].replace(" (", "\n("))
        ate.append(1000 * m["ate_se3_m"]["rmse"])
        rpe1.append(1000 * m["rpe_1frame"]["trans_m"]["rmse"])
        rpes.append(1000 * m["rpe_1s"]["trans_m"]["rmse"])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for k, (v, lab) in enumerate(((ate, "ATE RMSE (SE(3))"), (rpes, "RPE 1 s translation RMSE"),
                                  (rpe1, "RPE 1 frame translation RMSE"))):
        b = ax.bar(x + (k - 1) * 0.27, v, 0.27, label=lab)
        ax.bar_label(b, fmt="%.1f", fontsize=7)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("mm")
    ax.set_title(title + ": ablation (single runs)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_prefix + "_ablation.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    a = ap.parse_args()
    fig_dir = os.path.join(a.bench, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    ev = os.path.join(a.bench, "evaluation")
    plot_set(os.path.join(ev, "tum_fr1_xyz.json"), os.path.join(fig_dir, "tum_fr1_xyz"),
             "TUM fr1_xyz (real data, 792 frames)",
             ["odometry", "slam_default", "slam_no_ba", "slam_no_loop", "slam_no_ba_no_loop", "slam_distortion"])
    plot_set(os.path.join(ev, "bunny.json"), os.path.join(fig_dir, "bunny"),
             "Synthetic Bunny (36 frames, closed orbit)",
             ["odometry", "slam_default", "slam_no_ba", "slam_no_loop", "slam_no_ba_no_loop"])
    print("\n".join(sorted(os.listdir(fig_dir))))


if __name__ == "__main__":
    main()
