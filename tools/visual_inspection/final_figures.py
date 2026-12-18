#!/usr/bin/env python3
"""Final comparison figures (16:9, presentation resolution) from saved runs.

Usage: final_figures.py CONFIG.json
CONFIG: out_dir, vo_run, slam_runs {name: dir}, seeds {name: [traj paths]}, colmap {A: images.txt, B: images.txt|null},
        fair_eval_json (scripts/fair_eval.py output on the same 788 frames), trace_full (trace dir of the full run).
Every figure states dataset, frame range, configuration, alignment, input modality and single-run vs multi-run.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import draw  # noqa: E402
from render_tum import align, colmap_by_frame, gt_poses, traj_by_frame  # noqa: E402

W16, H9, DPI = 13.33, 7.5, 150
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e7eb"})
COL = dict(C.METHOD_COLOURS, colmapA="#7c3aed", colmapB="#c026d3")
LAB = dict(C.METHOD_LABELS, colmapA="COLMAP A (RGB only; calibration fixed)",
           colmapB="COLMAP B (RGB only; self-calibration failed)", full="our full SLAM (RGB-D)",
           vo="our frame-to-frame odometry (RGB-D)")
FOOT = "TUM RGB-D fr1_xyz, 788 frames with ground truth (of 792 used frames). "


def foot(fig, text):
    fig.text(0.01, 0.01, text, fontsize=9.5, color="#4b5563", ha="left", va="bottom", wrap=True)


def save(fig, out, name):
    p = os.path.join(out, name)
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return p


def errors(est, gt):
    ks = sorted(set(est) & set(gt))
    return ks, 1e3 * np.array([np.linalg.norm(est[k][1] - gt[k][1]) for k in ks])


def fig_odometry_drift(cfg, out, frames, gt):
    vo = traj_by_frame(os.path.join(cfg["vo_run"], "trajectory.txt"), frames)
    full = traj_by_frame(os.path.join(cfg["slam_runs"]["full"], "trajectory.txt"), frames)
    a_vo, _ = align(vo, gt, False); a_full, _ = align(full, gt, False)
    fig = plt.figure(figsize=(W16, H9))
    ax = fig.add_axes([0.05, 0.13, 0.42, 0.76]); bx = fig.add_axes([0.55, 0.13, 0.42, 0.76])
    G = np.array([gt[k][1] for k in sorted(gt)])
    ax.plot(G[:, 0], G[:, 1], color="#111", lw=2.4, label="ground truth (motion capture)")
    V = np.array([a_vo[k][1] for k in sorted(a_vo)])
    ax.plot(V[:, 0], V[:, 1], color=COL["vo"], lw=1.6, label=LAB["vo"])
    ax.set_aspect("equal", "datalim"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Top-down camera path", loc="left"); ax.legend(loc="upper left", frameon=False)
    t0 = frames[min(frames)]["t"]
    for n, est, lw in (("vo", a_vo, 1.8), ("full", a_full, 1.8)):
        ks, e = errors(est, gt)
        bx.plot([frames[k]["t"] - t0 for k in ks], e, color=COL[n], lw=lw,
                label=f"{LAB[n]}: RMSE {np.sqrt(np.mean(e ** 2)):.1f} mm")
    bx.set_xlabel("time [s]"); bx.set_ylabel("position error [mm]")
    bx.set_title("Odometry error stays 30-100 mm; full SLAM mostly under 30 mm", loc="left"); bx.legend(loc="upper left", frameon=False)
    fig.suptitle("Frame-to-frame odometry drifts away from ground truth", x=0.05, ha="left", fontsize=16, weight="bold")
    foot(fig, FOOT + "Single runs. SE(3) Umeyama alignment of each whole trajectory to ground truth (metric, no scale). "
                     "Both use RGB-D. Ground truth used only for alignment and scoring.")
    return save(fig, out, "odometry_drift_vs_ground_truth.png")


def box(ax, x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc, ec="#374151", lw=1.1))
    ax.text(x + 0.01, y + h - 0.012, title, fontsize=12, weight="bold", va="top")
    ax.text(x + 0.01, y + h - 0.052, body, fontsize=9.6, va="top", color="#1f2937", linespacing=1.35)


def arrow(ax, a, b, text=None):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#374151"))
    if text:
        ax.text((a[0] + b[0]) / 2 + 0.005, (a[1] + b[1]) / 2 + 0.008, text, fontsize=8.8, color="#4b5563")


def fig_architecture(out):
    """Diagram of the implemented pipeline (names = functions/files in this repository)."""
    fig = plt.figure(figsize=(W16, H9)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.02, 0.965, "Our RGB-D SLAM pipeline as implemented (C++17 / Eigen, no OpenCV in production)",
            fontsize=16, weight="bold", va="top")
    F, T, M, L = "#dbeafe", "#dcfce7", "#fef3c7", "#fce7f3"
    box(ax, 0.02, 0.62, 0.17, 0.25, "RGB + depth", "TUM / Bunny frame\n16-bit depth (÷5000 → m)\nintrinsics; optional lens\ndistortion (undistorted\nkeypoints)", F)
    box(ax, 0.215, 0.62, 0.2, 0.25, "Features", "PrepareSlamFrame\nFAST (t=10) + Harris rank\n1400 kp, 8-level ×1.2 pyramid\noriented BRIEF-256\nbilinear depth per keypoint", F)
    box(ax, 0.44, 0.62, 0.17, 0.25, "Matching", "MatchFrames\nHamming, mutual + ratio\nvs reference keyframe\ndepth-edge gate 12 mm", F)
    box(ax, 0.635, 0.62, 0.17, 0.25, "Pose", "EstimatePosePnP\nRANSAC 6-pt DLT (650 it, 3 px)\nLM refine (Huber 2 px)\niterated re-selection\npose-σ gate (2 cm, 1°)", T)
    box(ax, 0.83, 0.62, 0.15, 0.25, "Keyframes", "ShouldPromoteKeyframe\nmotion / tracked fraction\nquality gate\nretroactive promotion", T)
    box(ax, 0.64, 0.30, 0.34, 0.25, "Map + local bundle adjustment", "landmarks back-projected from depth\nLocalBundleAdjustment: newest 8 keyframes\nreprojection + Kinect depth residual (Huber)\nSchur complement, LM, ≤15 iterations\nχ² outlier removal (5.99 px², 6.63 depth)", M)
    box(ax, 0.215, 0.30, 0.39, 0.25, "Loop detection and verification", "PlaceRecognition: BoW on BRIEF, top-3 candidates\nVerifyCandidate: forward PnP (≥30 inliers, ratio 0.5)\n  + 3-D check with current depth (median ≤ 3 cm)\n  + reverse PnP agreement (≤ 2°, 3 cm)\ntemporal exclusion: 5 keyframes / 3 s", L)
    box(ax, 0.02, 0.30, 0.17, 0.25, "Loop correction", "OptimizePoseGraph\n(SE(3), LM, sparse LDLT)\nFuseLoopLandmarks\nlocal BA around both ends", L)
    box(ax, 0.02, 0.05, 0.96, 0.17, "After the last frame", "final global BA over all keyframes  →  outputs: trajectory.txt (every frame = keyframe pose ∘ relative pose),\n"
        "landmark map, loop / BA / pose-graph logs.\nGround truth is never read by the estimator; it is used only by the evaluation scripts.", "#f3f4f6")
    arrow(ax, (0.19, 0.745), (0.215, 0.745)); arrow(ax, (0.415, 0.745), (0.44, 0.745))
    arrow(ax, (0.61, 0.745), (0.635, 0.745)); arrow(ax, (0.805, 0.745), (0.83, 0.745))
    arrow(ax, (0.905, 0.62), (0.905, 0.55), "new keyframe")
    arrow(ax, (0.64, 0.33), (0.605, 0.33))
    arrow(ax, (0.215, 0.33), (0.19, 0.33))
    ax.text(0.03, 0.27, "← accepted loop", fontsize=8.8, color="#4b5563"); ax.text(0.53, 0.27, "← new keyframe", fontsize=8.8, color="#4b5563")
    arrow(ax, (0.81, 0.30), (0.81, 0.22)); arrow(ax, (0.105, 0.30), (0.105, 0.22))
    ax.text(0.02, 0.585, "front end (per frame)", fontsize=10, color="#1d4ed8"); ax.text(0.64, 0.585, "tracking", fontsize=10, color="#15803d")
    return save(fig, out, "pipeline_architecture_as_implemented.png")


def fig_trajectories(cfg, out, frames, gt):
    runs = {"vo": traj_by_frame(os.path.join(cfg["vo_run"], "trajectory.txt"), frames),
            "full": traj_by_frame(os.path.join(cfg["slam_runs"]["full"], "trajectory.txt"), frames)}
    for k, p in cfg["colmap"].items():
        if p:
            runs["colmap" + k], _, _ = colmap_by_frame(p, frames)
    common = set(gt)
    for v in runs.values():
        common &= set(v)
    common = sorted(common)
    gtc = {k: gt[k] for k in common}
    made = []
    # (1) every method Sim(3)-aligned: the only alignment valid for all of them (COLMAP is scale-free)
    for tag, methods, scale, title, note in (
            ("sim3_all_methods", list(runs), True, "Same frames, same alignment: ground truth vs COLMAP vs our SLAM and odometry",
             "Sim(3) Umeyama alignment (rotation, translation AND scale) for every method - the only alignment valid for RGB-only COLMAP."),
            ("se3_metric_methods", [m for m in runs if not m.startswith("colmap")], False,
             "Metric scale: our RGB-D methods without any scale correction",
             "SE(3) Umeyama alignment (no scale). COLMAP omitted: RGB-only reconstructions have no metric scale.")):
        fig = plt.figure(figsize=(W16, H9))
        ax = fig.add_axes([0.05, 0.12, 0.5, 0.78]); bx = fig.add_axes([0.62, 0.12, 0.35, 0.78])
        G = np.array([gtc[k][1] for k in common])
        ax.plot(G[:, 0], G[:, 1], color="#111", lw=2.6, label="ground truth", zorder=5)
        rows = []
        for m in methods:
            a, (s, _, _) = align({k: runs[m][k] for k in common}, gtc, scale)
            P = np.array([a[k][1] for k in common])
            ax.plot(P[:, 0], P[:, 1], color=COL[m], lw=1.4, label=LAB[m], alpha=0.95)
            e = 1e3 * np.linalg.norm(P - G, axis=1)
            rows.append((m, np.sqrt(np.mean(e ** 2)), s))
        ax.set_aspect("equal", "datalim"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=9.5)
        ax.set_title("top-down", loc="left")
        rows.sort(key=lambda r: r[1])
        bx.barh([LAB[m].split(" (")[0] for m, _, _ in rows], [r for _, r, _ in rows], color=[COL[m] for m, _, _ in rows])
        for i, (m, r, s) in enumerate(rows):
            bx.text(r, i, f" {r:.1f} mm" + (f"  (scale {s:.3f})" if scale else ""), va="center", fontsize=10.5)
        bx.invert_yaxis(); bx.set_xlabel("ATE RMSE [mm]"); bx.grid(axis="y", visible=False)
        bx.set_title(f"ATE ({'Sim(3)' if scale else 'SE(3)'}), single runs", loc="left")
        bx.set_xlim(0, max(r for _, r, _ in rows) * 1.45)
        fig.suptitle(title, x=0.05, ha="left", fontsize=15, weight="bold")
        foot(fig, FOOT + f"{len(common)} frames common to all shown methods. " + note +
             " COLMAP: RGB only, offline; ours: RGB-D, causal. Single runs.")
        made.append(save(fig, out, f"trajectories_{tag}.png"))
    return made


def fig_metric_bars(cfg, out):
    """ATE / rotation / RPE from fair_eval.py (identical frames and conventions) with block-bootstrap CI."""
    fe = json.load(open(cfg["fair_eval_json"]))
    order = [k for k in ("colmapA", "colmapB", "full", "vo") if k in fe]
    fig, axs = plt.subplots(1, 3, figsize=(W16, H9 * 0.92))
    fig.subplots_adjust(left=0.22, right=0.98, top=0.74, bottom=0.15, wspace=0.12)
    for ax, (key, lab) in zip(axs, (("ate_sim3_mm", "ATE, Sim(3) [mm]"), ("rot_rmse_deg", "rotation RMSE [deg]"),
                                     ("rpe1s_t_mm", "RPE over 1 s, translation [mm]"))):
        vals = [fe[k][key] for k in order]
        ax.barh(range(len(order)), vals, color=[COL[k] for k in order])
        for i, (k, v) in enumerate(zip(order, vals)):
            ci = fe[k].get("vs_colmapA_rmse_diff_ci95_mm") if key == "ate_sim3_mm" and k != "vo" else None
            ax.text(v, i, f" {v:.2f}" + (f"\n Δ vs A: [{ci[0]:+.1f}, {ci[1]:+.1f}]" if ci else ""), va="center", fontsize=10)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([LAB[k].replace(" (", "\n(") for k in order] if ax is axs[0] else [])
        ax.invert_yaxis(); ax.set_title(lab, loc="left"); ax.grid(axis="y", visible=False); ax.set_xlim(0, max(vals) * 1.9)
    fig.suptitle("With the calibration held fixed, COLMAP is more accurate than our SLAM on fr1_xyz",
                 x=0.02, ha="left", fontsize=15, weight="bold")
    fig.text(0.02, 0.83, "Purple = COLMAP (RGB only, offline, global BA). Blue / teal = ours (RGB-D, causal). "
                         "Δ = paired block-bootstrap 95% CI of Sim(3) ATE difference vs A.\nB refined focal + distortion itself and converged to a wrong calibration (fx 259, fy 385 px; true about 517).", fontsize=11, color="#374151")
    foot(fig, FOOT + "Identical 788 frames and evaluator for every method; Sim(3) alignment for ATE and scale-corrected RPE. "
                     "Single runs (our SLAM's full config varies 14.36-14.51 mm SE(3) over 3 RANSAC seeds).")
    return save(fig, out, "colmap_vs_ours_metrics.png")


def fig_ablation(cfg, out, frames, gt):
    """What changes with BA, loop closure and its parts: actual paths, SE(3) error colour, plus seed ranges."""
    names = ["vo", "slam_noba_noloop", "slam_noloop", "loop_pgo_only", "loop_fusion_only", "full"]
    short = {"vo": "odometry", "slam_noba_noloop": "+ keyframe map (no BA, no loop)", "slam_noloop": "+ local BA (no loop closure)",
             "loop_pgo_only": "+ loop: pose graph only", "loop_fusion_only": "+ loop: landmark fusion only",
             "full": "full SLAM (BA + PGO + fusion + loop BA)"}
    fig, axs = plt.subplots(2, 3, figsize=(W16, H9))
    fig.subplots_adjust(left=0.03, right=0.9, top=0.78, bottom=0.08, wspace=0.08, hspace=0.42)
    G = np.array([gt[k][1] for k in sorted(gt)])
    seeds = cfg.get("seed_ate", {})
    for ax, n in zip(axs.flat, names):
        path = cfg["vo_run"] if n == "vo" else cfg["slam_runs"][n]
        est, _ = align(traj_by_frame(os.path.join(path, "trajectory.txt"), frames), gt, False)
        ks, e = errors(est, gt)
        P = np.array([est[k][1] for k in ks])
        ax.plot(G[:, 0], G[:, 1], color="#111", lw=1.2)
        sc = ax.scatter(P[:, 0], P[:, 1], c=np.clip(e, 0, 60), cmap="inferno_r", vmin=0, vmax=60, s=4)
        sd = seeds.get(n)
        extra = f"\n3 seeds: {min(sd):.1f}-{max(sd):.1f} mm" if sd else ""
        ax.set_title(f"{short[n]}\nATE {np.sqrt(np.mean(e ** 2)):.1f} mm{extra}", fontsize=11, loc="left")
        ax.set_aspect("equal", "datalim"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    cax = fig.add_axes([0.92, 0.2, 0.015, 0.55]); fig.colorbar(sc, cax=cax, label="position error [mm]")
    fig.suptitle("Loop closure removes most of the drift - and landmark fusion, not the pose graph, does the work",
                 x=0.03, ha="left", fontsize=15, weight="bold")
    foot(fig, FOOT + "Black = ground truth. SE(3) alignment, RGB-D, seed 1 single runs (seed ranges where measured). "
                     "'pose graph only' / 'fusion only' runs also disable loop-triggered BA. Without loops, BA vs no-BA is within seed variance.")
    return save(fig, out, "ablation_paths_ba_loop_fusion_pgo.png")


def fig_frontend(cfg, out, frames, frame):
    """Our keypoints and PnP RANSAC decision on real TUM images (one figure), from the full-run trace."""
    tr = C.Trace(cfg["trace_full"]); kps = tr.keypoints(); corr = tr.correspondences()[frame]
    t = tr.tracking[frame]; ref = int(t["ref_frame"])
    cls = draw.classify(kps[frame], corr)
    left = draw.draw_keypoints(draw.load_rgb(frames[frame]["rgb"], 0.85), kps[frame], cls, r=3)
    left = draw.legend(left, draw.LEGEND, title=f"frame {frame}: {len(kps[frame])} keypoints, classified by the tracker")
    pa, pb, cols = [], [], []
    for row in corr:
        if int(row[4]) == 0:
            continue
        pa.append(kps[ref][int(row[2]), 1:3]); pb.append(kps[frame][int(row[3]), 1:3])
        cols.append((22, 163, 74) if int(row[5]) else (220, 38, 38))
    right = draw.pair_lines(draw.load_rgb(frames[ref]["rgb"]), draw.load_rgb(frames[frame]["rgb"]), pa, pb, cols, width=1)
    nin = sum(1 for c in cols if c[0] == 22)
    right = draw.legend(right, [((22, 163, 74), f"PnP RANSAC inlier ({nin})"), ((220, 38, 38), f"rejected outlier ({len(cols) - nin})")],
                        title=f"keyframe {ref} (left) -> frame {frame} (right): {len(cols)} 2-D/3-D matches")
    cap = f"TUM fr1_xyz, full SLAM (RGB-D, single run), frame {frame} (t={frames[frame]['t']:.6f}); the algorithm's own saved decisions"
    p1 = os.path.join(out, f"frontend_keypoint_classes_frame{frame:04d}.png")
    draw.caption(left.resize((left.width * 2, left.height * 2)), cap, h=30).save(p1)
    p2 = os.path.join(out, f"frontend_pnp_ransac_matches_kf{ref:04d}_to_frame{frame:04d}.png")
    draw.caption(right, cap, h=30).save(p2)
    return [p1, p2]


def main(cfg_path):
    cfg = json.load(open(cfg_path))
    out = cfg["out_dir"]; os.makedirs(out, exist_ok=True)
    frames = C.tum_frames(); gt = gt_poses()
    made = [fig_odometry_drift(cfg, out, frames, gt), fig_architecture(out)]
    made += fig_trajectories(cfg, out, frames, gt)
    made.append(fig_metric_bars(cfg, out))
    made.append(fig_ablation(cfg, out, frames, gt))
    made += fig_frontend(cfg, out, frames, cfg.get("frontend_frame", 423))
    print("\n".join(made))


if __name__ == "__main__":
    main(sys.argv[1])
