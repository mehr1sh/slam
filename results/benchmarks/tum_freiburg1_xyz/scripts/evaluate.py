#!/usr/bin/env python3
"""Evaluate the TUM fr1_xyz benchmark: RGB-D odometry runs (run_benchmark.py) and, optionally, the COLMAP baseline.

Inputs
  --runs-dir    run_benchmark.py output: runs.json, <run>/{trajectory.csv,pairs.csv,timing.csv,
                timing_accumulate.txt,summary.txt}, <run>_stdout.txt, <run>_gpu.csv
  --frames-csv  the association frames.csv the pipeline was run on (t_rgb + interpolated GT; NaN = no GT)
  --colmap-dir  colmap_baseline.py output (trajectory.txt, colmap_meta.json), optional
  --out         benchmark root (results/benchmarks/tum_freiburg1_xyz)
Outputs (under --out)
  rgbd_odometry/trajectory.txt        TUM format, T_wc, real RGB timestamps (run1)
  rgbd_odometry/frame_metrics.csv     per frame: tracking statistics, pose source, ATE error, frame time
  rgbd_odometry/stage_timings.csv     raw per-frame stage times of every measured run (ms)
  rgbd_odometry/stage_timing_summary.csv
  rgbd_odometry/evaluation.json       accuracy, tracking, timing, resources, determinism
  rgbd_odometry/run_logs/             stdout, summary.txt, pairs.csv, GPU samples, runs.json of every run
  colmap/evaluation.json              Sim(3) ATE / RPE of the COLMAP trajectory (if --colmap-dir)
  plots/{trajectories,ate_comparison,frame_timing,tracking_statistics}.png
Conventions: all poses T_wc (camera -> world), positions = camera centres. RGB-D odometry: rigid SE(3)
alignment (no scale). COLMAP: Sim(3) alignment (monocular scale is arbitrary). Timestamp correspondence:
both trajectories are keyed by the RGB image timestamp t_rgb, which is also the GT interpolation time.
"""

import argparse
import csv
import filecmp
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import traj_metrics as tm

STAGES = ["decode_ms", "preprocess_ms", "extract_ms", "match_ms", "depth_assoc_ms", "essential_diag_ms",
          "pnp_ransac_ms", "refine_ms", "gate_ms", "keypoint_io_ms"]
LABELS = {"decode_ms": "Image loading (PNG decode RGB + depth)", "preprocess_ms": "Preprocess (grayscale + pyramid)",
          "extract_ms": "Feature extraction (FAST, Harris, BRIEF)", "match_ms": "Feature matching (search + ratio/mutual filtering)",
          "depth_assoc_ms": "Depth association / 3D lift", "essential_diag_ms": "Two-view diagnostics (fundamental 8-pt + essential RANSAC; every pair, not used for the pose)",
          "pnp_ransac_ms": "PnP + RANSAC", "refine_ms": "SE(3) LM refinement + re-selection",
          "gate_ms": "Validity gate (evaluated, not enforced)", "keypoint_io_ms": "Keypoint CSV export (I/O)",
          "trajectory_update_ms": "Trajectory update (accumulation)"}
C_RGBD, C_COLMAP, C_GT = "#1f77b4", "#d62728", "#222222"


def pct(v, q):
    return float(np.percentile(v, q))


def dist(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)), "p95": pct(v, 95),
            "min": float(v.min()), "max": float(v.max()), "std": float(v.std())}


def load_frames(path):
    rows = tm.read_csv(path)
    t = np.array([float(r["t_rgb"]) for r in rows])
    gt_p = np.array([[float(r[k]) for k in ("gt_x", "gt_y", "gt_z")] for r in rows])
    valid = ~np.isnan(gt_p).any(1)
    gt_R = np.array([tm.quat_to_R(*(float(r[k]) for k in ("gt_qx", "gt_qy", "gt_qz", "gt_qw"))) if v
                     else np.full((3, 3), np.nan) for r, v in zip(rows, valid)])
    return rows, t, gt_R, gt_p, valid


def load_estimate(run_dir):
    rows = tm.read_csv(run_dir / "trajectory.csv")
    p = np.array([[float(r[k]) for k in ("tx", "ty", "tz")] for r in rows])
    R = np.array([[[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)] for r in rows])
    return p, R, [r["pose_source"] for r in rows], tm.read_csv(run_dir / "pairs.csv")


def gpu_stats(path):
    util, mem = [], []
    if path.exists():
        for line in path.read_text().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) == 3 and p[1].isdigit() and p[2].isdigit():
                util.append(int(p[1]))
                mem.append(int(p[2]))
    return {"samples": len(util), "util_pct_max": max(util, default=None),
            "util_pct_mean": float(np.mean(util)) if util else None, "mem_used_mib_max": max(mem, default=None),
            "mem_used_mib_min": min(mem, default=None),
            "note": "whole-GPU nvidia-smi readings (desktop + other processes); the RGB-D pipeline has no GPU code"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--frames-csv", required=True)
    ap.add_argument("--colmap-dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rdir, out = Path(a.runs_dir), Path(a.out)
    od, pd = out / "rgbd_odometry", out / "plots"
    (od / "run_logs").mkdir(parents=True, exist_ok=True)
    pd.mkdir(parents=True, exist_ok=True)
    runs_all = json.loads((rdir / "runs.json").read_text())
    runs = [r for r in runs_all if r["run"] != "warmup"]
    assert runs and all(r["exit_code"] == 0 for r in runs_all), "a benchmark run failed; see runs.json"
    frows, t, gt_R, gt_p, valid = load_frames(a.frames_csv)
    n = len(t)

    # ---- raw logs into the results tree (full run dirs with keypoint dumps stay in --runs-dir) ----
    shutil.copy(rdir / "runs.json", od / "run_logs" / "runs.json")
    for r in runs_all:
        name = r["run"]
        for src, dst in ((rdir / f"{name}_stdout.txt", f"{name}_stdout.txt"), (rdir / f"{name}_gpu.csv", f"{name}_gpu.csv"),
                         (rdir / name / "summary.txt", f"{name}_summary.txt"), (rdir / name / "pairs.csv", f"{name}_pairs.csv"),
                         (rdir / name / "trajectory.csv", f"{name}_trajectory.csv"),
                         (rdir / name / "command.txt", f"{name}_command.txt")):
            if src.exists():
                shutil.copy(src, od / "run_logs" / dst)

    # ---- determinism across all runs (warm-up included) ----
    ref = rdir / runs[0]["run"]
    identical = all(filecmp.cmp(ref / f, rdir / r["run"] / f, shallow=False)
                    for r in runs_all if r["run"] != runs[0]["run"] for f in ("trajectory.csv", "pairs.csv"))

    est_p, est_R, src, pairs = load_estimate(ref)
    assert len(est_p) == n and len(pairs) == n - 1, (len(est_p), len(pairs), n)
    pair_ok = [int(p["pnp_ok"]) == 1 for p in pairs]  # pairs.csv pnp_ok column = pose_accepted
    held = np.array([s.startswith("held") for s in src])

    with open(od / "trajectory.txt", "w") as f:
        f.write(f"# t tx ty tz qx qy qz qw  T_wc (camera->world), scratch_pipeline production defaults, {runs[0]['run']}; "
                "t = RGB timestamp; frame 0 anchored to the ground-truth pose; failed pairs hold the previous pose\n")
        for k in range(n):
            f.write(f"{t[k]:.6f} " + " ".join(f"{v:.9f}" for v in (*est_p[k], *tm.R_to_quat(est_R[k]))) + "\n")

    # ---- accuracy (frames with valid GT only; failures included as held poses) ----
    vi = np.where(valid)[0]
    acc = {"frames_total": n, "frames_with_gt": int(valid.sum()), "frames_without_gt": int((~valid).sum()),
           "frames_without_gt_t_rgb": [float(x) for x in t[~valid]]}
    s_raw, err_raw, _, _ = tm.ate(est_p[vi], gt_p[vi], "raw")
    s_se3, err_se3, (_, R_se3, t_se3), al_se3 = tm.ate(est_p[vi], gt_p[vi], "se3")
    s_sim, _, (sc_sim, _, _), _ = tm.ate(est_p[vi], gt_p[vi], "sim3")
    acc["ate_se3_m"] = s_se3
    acc["se3_alignment"] = {"rotation_deg": tm.rot_angle_deg(R_se3), "translation_m": float(np.linalg.norm(t_se3))}
    acc["ate_unaligned_m"] = s_raw
    acc["ate_sim3_m_diagnostic_only"] = {**s_sim, "scale": sc_sim,
                                         "note": "NOT the headline metric; shows how much a scale fit would hide"}
    rot_err = np.array([tm.rot_angle_deg(R_se3 @ est_R[k] @ gt_R[k].T) for k in vi])
    acc["absolute_rotation_error_after_se3_deg"] = tm.stats(rot_err)
    ok_frames = np.array([k == 0 or not held[k] for k in vi])
    acc["ate_se3_m_tracked_frames_only_diagnostic"] = tm.stats(err_se3[ok_frames])
    acc["rpe_1frame_tracked_windows"] = tm.rpe(t, est_R, est_p, gt_R, gt_p, pair_ok, delta_frames=1, gt_valid=valid)
    acc["rpe_1s_tracked_windows"] = tm.rpe(t, est_R, est_p, gt_R, gt_p, pair_ok, delta_s=1.0, gt_valid=valid)
    all_ok = [True] * (n - 1)
    acc["rpe_1frame_all_windows"] = tm.rpe(t, est_R, est_p, gt_R, gt_p, all_ok, delta_frames=1, gt_valid=valid)
    acc["rpe_1s_all_windows"] = tm.rpe(t, est_R, est_p, gt_R, gt_p, all_ok, delta_s=1.0, gt_valid=valid)
    acc["final_frame_error"] = {"position_m": float(np.linalg.norm(est_p[-1] - gt_p[-1])),
                                "rotation_deg": tm.rot_angle_deg(est_R[-1] @ gt_R[-1].T), "note": "unaligned"}

    # ---- tracking statistics ----
    def col(name):
        return np.array([float(p[name]) for p in pairs])
    corr, inl = col("correspondences_3d2d"), col("pnp_inliers")
    ratio = np.where(corr > 0, inl / np.maximum(corr, 1), 0.0)
    okm = np.array(pair_ok)
    tracked = int(okm.sum())
    kp0 = int(pairs[0]["keypoints_i"])
    track = {
        "frames_processed": n, "pairs_attempted": n - 1, "pairs_tracked": tracked, "pairs_failed": n - 1 - tracked,
        "tracking_success_rate": tracked / (n - 1),
        "frames_with_estimated_pose": 1 + tracked, "frames_with_held_pose": int(held.sum()),
        "pnp_returned_but_rejected": int(sum(1 for p, ok in zip(pairs, pair_ok) if not ok and
                                             src[int(p["frame_j"])] == "held_previous_pose_pair_rejected")),
        "resets_or_relocalisation": "not implemented in the production pipeline (a failed pair holds the previous "
                                    "pose; the next pair is tracked against the new frame)",
        "keypoints_per_frame": dist(np.concatenate([[kp0], col("keypoints_j")])),
        "raw_matches": dist(col("raw_matches")), "filtered_matches": dist(col("filtered_matches")),
        "correspondences_3d2d": dist(corr), "pnp_inliers_all_pairs": dist(inl),
        "pnp_inliers_tracked_pairs": dist(inl[okm]), "inlier_ratio_all_pairs": dist(ratio),
        "inlier_ratio_tracked_pairs": dist(ratio[okm]),
        "pair_rotation_error_deg_tracked": dist([float(p["rot_err_deg"]) for p, ok in zip(pairs, pair_ok)
                                                 if ok and p["rot_err_deg"] not in ("", "nan")]),
        "pair_translation_error_m_tracked": dist([float(p["trans_err_m"]) for p, ok in zip(pairs, pair_ok)
                                                  if ok and p["trans_err_m"] not in ("", "nan")]),
        "failed_pairs": [{"pair": int(p["pair"]), "frames": f"{p['frame_i']}->{p['frame_j']}", "t_j": float(t[k + 1]),
                          "correspondences_3d2d": int(p["correspondences_3d2d"]), "pnp_inliers": int(p["pnp_inliers"]),
                          "pose_source": src[k + 1]}
                         for k, (p, ok) in enumerate(zip(pairs, pair_ok)) if not ok],
    }

    # ---- timing ----
    trows = []
    for r in runs:
        for row in tm.read_csv(rdir / r["run"] / "timing.csv"):
            trows.append({"run": r["run"], **row})
    acc_ms = {r["run"]: float((rdir / r["run"] / "timing_accumulate.txt").read_text().split()[1]) for r in runs}
    with open(od / "stage_timings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trows[0].keys()))
        w.writeheader()
        w.writerows(trows)
    per_pair = [x for x in trows if x["match_ms"] != ""]
    stage_sum = {}
    for st in STAGES + ["process_pair_ms", "frame_total_ms"]:
        stage_sum[st] = dist([float(x[st]) for x in per_pair])
    with open(od / "stage_timing_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "description", "median_ms", "mean_ms", "p95_ms", "max_ms", "share_of_mean_frame_pct"])
        mean_frame = stage_sum["frame_total_ms"]["mean"]
        for st, v in stage_sum.items():
            w.writerow([st, LABELS.get(st, st), f"{v.get('median', float('nan')):.3f}", f"{v['mean']:.4f}",
                        f"{v.get('p95', float('nan')):.3f}", f"{v.get('max', float('nan')):.3f}",
                        f"{100 * v['mean'] / mean_frame:.1f}" if st in STAGES else ""])
        for r in runs:
            w.writerow([f"trajectory_update_total_{r['run']}", "Trajectory accumulation, one pass after the frame loop "
                        "(total for the run, not per frame)", "", f"{acc_ms[r['run']]:.4f}", "", "", ""])
    per_run = []
    for r in runs:
        rows = [x for x in trows if x["run"] == r["run"]]
        ft_all = np.array([float(x["frame_total_ms"]) for x in rows])
        ft = np.array([float(x["frame_total_ms"]) for x in rows if x["match_ms"] != ""])
        per_run.append({
            "run": r["run"], "exit_code": r["exit_code"], "total_runtime_wall_s": r["wall_s"],
            "end_to_end_fps": n / r["wall_s"], "frame_loop_s": float(ft_all.sum()) / 1000,
            "frame_loop_fps": n / (float(ft_all.sum()) / 1000),
            "frame_time_ms": {"mean": float(ft.mean()), "median": float(np.median(ft)), "p95": pct(ft, 95),
                              "max": float(ft.max())},
            "startup_and_output_s": r["wall_s"] - float(ft_all.sum()) / 1000,
            "trajectory_accumulation_ms_total": acc_ms[r["run"]],
            "peak_rss_mb": r["peak_rss_mb"], "user_cpu_s": r["user_cpu_s"], "sys_cpu_s": r["sys_cpu_s"],
            "cpu_utilisation_pct_of_one_core": 100 * (r["user_cpu_s"] + r["sys_cpu_s"]) / r["wall_s"],
            "gpu_during_run": gpu_stats(rdir / f"{r['run']}_gpu.csv")})
    agg = {k: dist([p[k] for p in per_run]) for k in ("total_runtime_wall_s", "end_to_end_fps", "frame_loop_fps",
                                                       "peak_rss_mb", "cpu_utilisation_pct_of_one_core")}
    for k in ("mean", "median", "p95", "max"):
        agg[f"frame_time_ms_{k}"] = dist([p["frame_time_ms"][k] for p in per_run])
    timing = {"definition": {
        "frame_time": "per frame 1..N-1: PNG decode + feature extraction + keypoint CSV export + ProcessPair "
                      "(match, depth association, essential diagnostic, PnP/RANSAC, refinement, gate); "
                      "std::chrono::steady_clock inside the binary",
        "total_runtime_wall_s": "process start to exit, measured by the runner (includes start-up and output files)",
        "end_to_end_fps": "frames / total_runtime_wall_s", "frame_loop_fps": "frames / sum of all frame times"},
        "stage_ms_over_pairs_all_runs": stage_sum,
        "trajectory_update": {"ms_total_per_run": acc_ms, "note": "AccumulateTrajectory runs once after the frame loop; "
                              "it is not a per-frame stage. Untimed residual per frame (copies, bookkeeping) ~0.05 ms."}, "runs": per_run, "aggregate_over_runs": agg,
        "warmup": next((r for r in runs_all if r["run"] == "warmup"), None)}
    if timing["warmup"]:
        timing["warmup"] = {k: timing["warmup"][k] for k in ("exit_code", "wall_s", "peak_rss_mb")}

    # ---- per-frame metrics ----
    ft_run1 = {int(x["frame"]): x for x in trows if x["run"] == runs[0]["run"]}
    ate_frame = np.full(n, np.nan)
    ate_frame[vi] = err_se3
    with open(od / "frame_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_rgb", "has_gt", "pose_source", "pair_tracked", "keypoints", "raw_matches",
                    "filtered_matches", "correspondences_3d2d", "pnp_inliers", "inlier_ratio", "pair_rot_err_deg",
                    "pair_trans_err_m", "ate_se3_err_m", "frame_time_ms_run1"])
        for k in range(n):
            p = pairs[k - 1] if k else None
            w.writerow([k, f"{t[k]:.6f}", int(valid[k]), src[k], "" if k == 0 else int(pair_ok[k - 1]),
                        pairs[0]["keypoints_i"] if k == 0 else p["keypoints_j"],
                        *(["", "", "", "", ""] if k == 0 else [p["raw_matches"], p["filtered_matches"],
                                                               p["correspondences_3d2d"], p["pnp_inliers"],
                                                               f"{ratio[k - 1]:.4f}"]),
                        "" if k == 0 else p["rot_err_deg"], "" if k == 0 else p["trans_err_m"],
                        "" if np.isnan(ate_frame[k]) else f"{ate_frame[k]:.6f}", ft_run1[k]["frame_total_ms"]])

    evaluation = {"system": "scratch_pipeline (production RGB-D visual odometry, CPU, single thread)",
                  "alignment": "rigid SE(3) (Umeyama, no scale), over frames with valid ground truth",
                  "accuracy": acc, "tracking": track, "timing": timing,
                  "determinism": {"all_runs_identical_trajectory_and_pairs": identical,
                                  "runs_compared": [r["run"] for r in runs_all]}}
    (od / "evaluation.json").write_text(json.dumps(evaluation, indent=1))

    # ---- COLMAP ----
    colmap = None
    if a.colmap_dir:
        cdir = Path(a.colmap_dir)
        meta = json.loads((cdir / "colmap_meta.json").read_text())
        cm = np.loadtxt(cdir / "trajectory.txt", comments="#", ndmin=2)
        idx = np.array([int(np.argmin(np.abs(t - ts))) for ts in cm[:, 0]])
        assert np.allclose(t[idx], cm[:, 0], atol=1e-5), "COLMAP timestamps do not match frames.csv t_rgb"
        keep = valid[idx]
        cidx, cp = idx[keep], cm[keep, 1:4]
        cR = np.array([tm.quat_to_R(*q) for q in cm[keep, 4:8]])
        cs, cerr, (csc, cRa, cta), caligned = tm.ate(cp, gt_p[cidx], "sim3")
        # rotation error after alignment, RPE (scale-corrected) between consecutive registered frames
        crot = np.array([tm.rot_angle_deg(cRa @ cR[i] @ gt_R[k].T) for i, k in enumerate(cidx)])
        cp_scaled = cp * csc
        reg_ok = [True] * (len(cidx) - 1)
        crpe1 = tm.rpe(t[cidx], cR, cp_scaled, gt_R[cidx], gt_p[cidx], reg_ok, delta_frames=1)
        crpe1s = tm.rpe(t[cidx], cR, cp_scaled, gt_R[cidx], gt_p[cidx], reg_ok, delta_s=1.0)
        # RGB-D on the same frames for a like-for-like subset comparison
        sub = np.isin(vi, cidx)
        rgbd_sub_se3 = tm.ate(est_p[vi][sub], gt_p[vi][sub], "se3")[0]
        rgbd_sub_sim = tm.ate(est_p[vi][sub], gt_p[vi][sub], "sim3")[0]
        best = next(m for m in meta["models"] if m["model"] == meta["selected_model"])
        colmap = {"system": "COLMAP 4.2.0 incremental sparse SfM, RGB only (depth not used)",
                  "alignment": "Sim(3) (Umeyama with scale): monocular reconstruction has arbitrary scale",
                  "input_images": meta["input_images"], "registered_images": meta["registered_images"],
                  "registration_rate": meta["registered_images"] / meta["input_images"],
                  "registered_with_gt": int(keep.sum()), "models": meta["models"],
                  "selected_model": meta["selected_model"], "points3D": best["points3D"],
                  "observations": best["observations"], "mean_track_length": best["mean_track_length"],
                  "mean_reprojection_error_px": best["mean_reprojection_error_px"],
                  "runtime_s": {k: v["wall_s"] for k, v in meta["steps"].items()} | {"total": meta["total_wall_s"]},
                  "gpu": {k: v["gpu"] for k, v in meta["steps"].items()},
                  "ate_sim3_m": cs, "sim3_scale": csc, "rotation_error_after_sim3_deg": tm.stats(crot),
                  "rpe_consecutive_registered_scale_corrected": crpe1, "rpe_1s_scale_corrected": crpe1s,
                  "rgbd_on_same_frames": {"ate_se3_m": rgbd_sub_se3, "ate_sim3_m_diagnostic": rgbd_sub_sim},
                  "unregistered_t_rgb": [float(x) for x in sorted(set(t) - set(cm[:, 0]))],
                  "colmap_version": meta["colmap_version"], "commands": meta["commands"]}
        (cdir / "evaluation.json").write_text(json.dumps(colmap, indent=1))

    # ---- plots ----
    tt = t - t[0]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.3))
    for i, (a0, a1) in enumerate([(0, 1), (0, 2), (1, 2)]):
        ax[i].plot(gt_p[vi, a0], gt_p[vi, a1], "-", color=C_GT, lw=1.6, label="Ground truth (TUM mocap)")
        ax[i].plot(al_se3[:, a0], al_se3[:, a1], "-", color=C_RGBD, lw=1, label="RGB-D odometry, SE(3)-aligned")
        if colmap:
            vis = cerr <= 1.0  # frames > 1 m off (gross mis-registrations) stay in the metric but are not drawn
            ax[i].plot(caligned[vis, a0], caligned[vis, a1], ".", color=C_COLMAP, ms=2.2,
                       label="COLMAP RGB-only SfM, Sim(3)-aligned" + (f" ({(~vis).sum()} frame >1 m off not drawn)"
                                                                       if (~vis).any() else ""))
        ax[i].set_xlabel("xyz"[a0] + " (m)"), ax[i].set_ylabel("xyz"[a1] + " (m)")
        ax[i].set_title(f"{'xyz'[a0]}-{'xyz'[a1]} projection"), ax[i].axis("equal"), ax[i].grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="best")
    fig.suptitle(f"TUM fr1_xyz camera trajectories ({int(valid.sum())} frames with ground truth)")
    fig.tight_layout()
    fig.savefig(pd / "trajectories.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    ax[0].plot(tt[vi], err_se3 * 100, color=C_RGBD, lw=1, label=f"RGB-D odometry, SE(3) (RMSE {s_se3['rmse'] * 100:.2f} cm)")
    if colmap:
        ax[0].plot(tt[cidx], cerr * 100, ".", color=C_COLMAP, ms=2,
                   label=f"COLMAP RGB-only, Sim(3) (RMSE {cs['rmse'] * 100:.2f} cm)")
    for k, ok in enumerate(pair_ok):
        if not ok:
            ax[0].axvline(tt[k + 1], color="#ff7f0e", alpha=0.5, lw=0.8)
    if (~valid).any():
        ax[0].axvspan(tt[~valid].min(), tt[~valid].max(), color="0.85", label="no ground truth")
    ax[0].set_xlabel("time since first frame (s)"), ax[0].set_ylabel("position error after alignment (cm)")
    ax[0].set_title("Absolute trajectory error per frame (orange lines: failed RGB-D pairs)"), ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    labels, vals = ["RMSE", "mean", "median", "max"], []
    x = np.arange(4)
    ax[1].bar(x - 0.2, [s_se3[k] * 100 for k in ("rmse", "mean", "median", "max")], 0.4, color=C_RGBD,
              label="RGB-D odometry\n(SE(3), all GT frames)")
    if colmap:
        ax[1].bar(x + 0.2, [cs[k] * 100 for k in ("rmse", "mean", "median", "max")], 0.4, color=C_COLMAP,
                  label=f"COLMAP RGB-only\n(Sim(3), {int(keep.sum())} registered)")
    ax[1].set_xticks(x, labels), ax[1].set_ylabel("ATE (cm)"), ax[1].grid(axis="y", alpha=0.3)
    ax[1].legend(fontsize=8), ax[1].set_title("ATE summary (different alignments: see labels)")
    fig.tight_layout()
    fig.savefig(pd / "ate_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [1.4, 1]})
    for r, c in zip(runs, ["#1f77b4", "#2ca02c", "#9467bd", "#8c564b"]):
        rows = [x for x in per_pair if x["run"] == r["run"]]
        ax[0].plot([tt[int(x["frame"])] for x in rows], [float(x["frame_total_ms"]) for x in rows], lw=0.7,
                   color=c, alpha=0.8, label=r["run"])
    med = stage_sum["frame_total_ms"]
    ax[0].axhline(med["median"], color="k", ls="--", lw=0.8, label=f"median {med['median']:.0f} ms")
    ax[0].axhline(med["p95"], color="k", ls=":", lw=0.8, label=f"p95 {med['p95']:.0f} ms")
    ax[0].set_xlabel("time since first frame (s)"), ax[0].set_ylabel("frame time (ms)")
    ax[0].set_title("Per-frame processing time, every measured run"), ax[0].grid(alpha=0.3), ax[0].legend(fontsize=8)
    order = STAGES
    ys = np.arange(len(order))
    ax[1].barh(ys, [stage_sum[s]["median"] for s in order], color=C_RGBD, label="median")
    ax[1].errorbar([stage_sum[s]["median"] for s in order], ys,
                   xerr=[[0] * len(order), [stage_sum[s]["p95"] - stage_sum[s]["median"] for s in order]],
                   fmt="none", ecolor="k", capsize=3, label="to p95")
    ax[1].set_yticks(ys, [LABELS[s] for s in order], fontsize=8), ax[1].invert_yaxis()
    ax[1].set_xlabel("ms per frame"), ax[1].grid(axis="x", alpha=0.3), ax[1].legend(fontsize=8)
    ax[1].set_title(f"Stage times ({len(per_pair)} frames x stages, {len(runs)} runs)")
    fig.tight_layout()
    fig.savefig(pd / "frame_timing.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    tj = tt[1:]
    ax[0].plot(tj, col("raw_matches"), lw=2.5, alpha=0.5, label="raw matches (one per keypoint)")
    ax[0].plot(tj, col("keypoints_j"), lw=1, ls="--", color="k", label="keypoints (frame j)")
    ax[0].plot(tj, col("filtered_matches"), lw=0.8, label="filtered matches")
    ax[0].plot(tj, corr, lw=0.8, label="3D-2D correspondences")
    ax[0].plot(tj, inl, lw=0.8, label="PnP inliers")
    ax[0].set_ylabel("count per pair"), ax[0].grid(alpha=0.3), ax[0].legend(fontsize=8, ncol=5)
    ax[0].set_title(f"Tracking statistics per frame pair ({tracked}/{n - 1} pairs tracked)")
    ax[1].plot(tj, ratio, lw=0.8, color="#2ca02c", label="inlier ratio (PnP inliers / 3D-2D correspondences)")
    for k, ok in enumerate(pair_ok):
        if not ok:
            ax[1].axvline(tj[k], color="#d62728", alpha=0.6, lw=0.8)
    ax[1].set_ylim(0, 1.02), ax[1].set_ylabel("inlier ratio"), ax[1].set_xlabel("time since first frame (s)")
    ax[1].grid(alpha=0.3), ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(pd / "tracking_statistics.png", dpi=150)
    plt.close(fig)

    summary = {"rgbd_ate_se3_rmse_m": s_se3["rmse"], "rgbd_success_rate": track["tracking_success_rate"],
               "rgbd_frame_time_median_ms": stage_sum["frame_total_ms"]["median"], "identical_runs": identical}
    if colmap:
        summary |= {"colmap_registered": colmap["registered_images"], "colmap_ate_sim3_rmse_m": cs["rmse"]}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
