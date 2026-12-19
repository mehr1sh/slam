#!/usr/bin/env python3
"""Evaluate every finished run of the multi-dataset matrix (offline evaluation only; GT is used only here).

Conventions are those of results/optimisation_audit/scripts/fair_eval.py (traj_metrics.py from the TUM benchmark):
  * frames: frames.csv rows with finite ground truth (camera frame; TorWIC: LiDAR GT converted by the C++ adapter);
  * ATE SE(3): rigid Umeyama alignment of positions; ATE Sim(3): with scale; RMSE in mm;
  * rotation RMSE: per-frame angle of gt_R^T * R_align * est_R after the SE(3) alignment;
  * RPE 1 s: relative motion over pairs 1 s apart (+-0.1 s), Sim(3) scale applied, RMSE of translation / rotation.
Every GT frame is evaluated, INCLUDING frames the estimator lost (whatever pose it wrote: SLAM's held or
relocalised pose, odometry's held previous pose), so losing frames is never rewarded. "_tracked" metrics use only
frames reported as tracked, and coverage says how many those are.

Usage: evaluate_matrix.py --config config/sequences.json --runs-root DIR --out summary/
Writes summary/run_metrics.csv (one row per run) and, outside Git, DIR/per_frame/<seq>/<config>_s<seed>.npz.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "results/benchmarks/tum_freiburg1_xyz/scripts"))
import traj_metrics as tm  # noqa: E402

BA_MAX_ITERATIONS = 15  # SlamParams default (bundle_adjustment.hpp max_iterations)


def read_traj(path):
    t, p, R = [], [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        v = [float(x) for x in line.split()]
        t.append(v[0]), p.append(v[1:4]), R.append(tm.quat_to_R(*v[4:8]))
    return np.array(t), np.array(p), R


def rebuild_odometry(run_dir):
    """T_wc[k+1] = T_wc[k] * T_{k+1<-k}^-1 if pnp_ok else held (accumulate.hpp, pose gate off), T_wc[0] = I."""
    R, t = [np.eye(3)], [np.zeros(3)]
    for r in csv.DictReader(open(os.path.join(run_dir, "pairs.csv"))):
        if r["pnp_ok"] == "1":
            Rs = np.array([[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
            ts = np.array([float(r[c]) for c in ("tx", "ty", "tz")])
            t.append(t[-1] + R[-1] @ (-Rs.T @ ts))
            R.append(R[-1] @ Rs.T)
        else:
            R.append(R[-1])
            t.append(t[-1])
    return np.array(t), R


def tracked_mask(run_dir, config, n_frames):
    """Per input frame: True if the estimator reported the pose as tracked."""
    if config == "odometry":
        ok = np.zeros(n_frames, bool)
        ok[0] = True  # frame 0 is the anchor
        for r in csv.DictReader(open(os.path.join(run_dir, "pairs.csv"))):
            ok[int(r["frame_j"])] = r["pnp_ok"] == "1"
        return ok
    st = [r["state"] for r in csv.DictReader(open(os.path.join(run_dir, "trajectory_states.csv")))]
    return np.array([s in ("init", "ok", "relocalised") for s in st])


def metrics(times, p, R, gp, gR, sel):
    times, p, gp = times[sel], p[sel], gp[sel]
    R = [R[i] for i in np.nonzero(sel)[0]]
    gR = [gR[i] for i in np.nonzero(sel)[0]]
    if len(p) < 3:
        return None, None
    se3, _, (_, Ra, _), _ = tm.ate(p, gp, "se3")
    sim3, err, (s, _, _), _ = tm.ate(p, gp, "sim3")
    rot = np.array([tm.rot_angle_deg(gR[i].T @ Ra @ R[i]) for i in range(len(p))])
    tr, rr = [], []
    j = 0
    for i in range(len(p)):
        while j < len(p) - 1 and times[j] < times[i] + 1.0:
            j += 1
        if abs(times[j] - times[i] - 1.0) > 0.1:
            continue
        dE = np.linalg.inv(tm._T(R[i], s * p[i])) @ tm._T(R[j], s * p[j])
        dG = np.linalg.inv(tm._T(gR[i], gp[i])) @ tm._T(gR[j], gp[j])
        D = np.linalg.inv(dG) @ dE
        tr.append(np.linalg.norm(D[:3, 3])), rr.append(tm.rot_angle_deg(D[:3, :3]))
    m = {"ate_se3_mm": 1e3 * se3["rmse"], "ate_sim3_mm": 1e3 * sim3["rmse"], "sim3_scale": float(s),
         "rot_rmse_deg": float(np.sqrt(np.mean(rot ** 2))),
         "rpe1s_t_mm": 1e3 * float(np.sqrt(np.mean(np.square(tr)))) if tr else float("nan"),
         "rpe1s_r_deg": float(np.sqrt(np.mean(np.square(rr)))) if rr else float("nan"), "rpe1s_pairs": len(tr)}
    return m, (err, rot)


def slam_stats(run_dir):
    out = {}
    sj = os.path.join(run_dir, "slam_summary.json")
    if not os.path.exists(sj):
        return out
    s = json.load(open(sj))
    out.update({k: s.get(k) for k in ("keyframes", "landmarks", "lost", "relocalised", "ba_runs", "ba_iterations",
                                       "loop_candidates", "loops_accepted", "pose_graph_runs", "landmarks_fused")})
    loops = list(csv.DictReader(open(os.path.join(run_dir, "loops.csv")))) if os.path.exists(
        os.path.join(run_dir, "loops.csv")) else []
    # verified = candidates that reached geometric verification (a PnP inlier count was computed)
    out["loops_geometrically_verified"] = sum(1 for r in loops if r.get("inliers") not in (None, "", "0"))
    ba = [r for r in csv.DictReader(open(os.path.join(run_dir, "ba_log.csv")))] if os.path.exists(
        os.path.join(run_dir, "ba_log.csv")) else []
    ba = [r for r in ba if r["ran"] == "1"]
    it = np.array([int(r["iterations"]) for r in ba]) if ba else np.array([])
    out["ba_calls_ran"] = len(ba)
    out["ba_iter_median"] = float(np.median(it)) if len(it) else float("nan")
    out["ba_iter_cap_fraction"] = float(np.mean(it >= BA_MAX_ITERATIONS)) if len(it) else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for s in cfg["sequences"]:
        fcsv = os.path.expanduser(s["frames_csv"])
        if not os.path.exists(fcsv):
            continue
        fr = list(csv.DictReader(open(fcsv)))
        n = len(fr)
        ft = np.array([float(r["t_rgb"]) for r in fr])
        gt_ok = np.array([r["gt_x"] not in ("", "nan") and np.isfinite(float(r["gt_x"])) for r in fr])
        gp = np.array([[float(r[c]) if g else np.nan for c in ("gt_x", "gt_y", "gt_z")] for r, g in zip(fr, gt_ok)])
        gR = [tm.quat_to_R(*[float(r[c]) for c in ("gt_qx", "gt_qy", "gt_qz", "gt_qw")]) if g else None
              for r, g in zip(fr, gt_ok)]
        for meta_path in sorted(glob.glob(os.path.join(a.runs_root, "runs", s["name"], "*", "s*", "run_meta.json"))):
            meta = json.load(open(meta_path))
            run_dir = os.path.dirname(meta_path)
            row = {"sequence": s["name"], "dataset": s["dataset"], "role": s["role"], "config": meta["config"],
                   "seed": meta["seed"], "returncode": meta["returncode"], "frames": n,
                   "frames_with_gt": int(gt_ok.sum()), "wall_s": meta["wall_s"],
                   "cpu_s": meta["cpu_user_s"] + meta["cpu_sys_s"], "peak_rss_mb": meta["peak_rss_mb"],
                   "fps_wall": n / meta["wall_s"], "concurrent_jobs_at_start": meta["concurrent_jobs_at_start"]}
            tp = os.path.join(run_dir, "trajectory.txt")
            if meta["returncode"] != 0 or not os.path.exists(tp):
                rows.append(row)
                continue
            et, ep, eR = read_traj(tp)
            if meta["config"] == "odometry":
                # odometry mode writes the frame index as the timestamp (0, 1, 2, ...): map it to the frame's t_rgb
                if not (len(et) <= n and np.array_equal(et, np.arange(len(et), dtype=float))):
                    raise RuntimeError(f"{tp}: odometry timestamps are not frame indices")
                et = ft[: len(et)].copy()
                row["trajectory_source"] = "trajectory.txt"
                if not np.all(np.isfinite(ep)):
                    # Known defect of odometry mode (frozen binary): it anchors T_wc[0] at frame 0's ground truth,
                    # so a sequence whose frame 0 has no GT (fr3_long_office_household) gets an all-NaN trajectory.
                    # The relative estimates in pairs.csv are GT-free; rebuild with accumulate.hpp's rule from an
                    # identity anchor (the gauge is removed by the alignment). Checked against trajectory.txt on
                    # the 12 runs with a finite anchor: max difference 2.8e-6 m, 0.012 deg (print rounding).
                    ep, eR = rebuild_odometry(run_dir)
                    row["trajectory_source"] = "rebuilt_from_pairs_csv"
            # match estimate rows to frames by timestamp (outputs keep at least 6 decimals)
            idx = np.searchsorted(et, ft)
            idx = np.clip(idx, 0, len(et) - 1)
            prev = np.clip(idx - 1, 0, len(et) - 1)
            idx = np.where(np.abs(et[prev] - ft) < np.abs(et[idx] - ft), prev, idx)
            has_est = np.abs(et[idx] - ft) < 1e-5
            trk = tracked_mask(run_dir, meta["config"], n) & has_est
            p = np.where(has_est[:, None], ep[idx], np.nan)
            R = [eR[idx[i]] if has_est[i] else None for i in range(n)]
            row["frames_with_estimate"] = int(has_est.sum())
            row["frames_tracked"] = int(trk.sum())
            row["tracking_coverage"] = float(trk[gt_ok].mean()) if gt_ok.any() else float("nan")
            row["failed_frames"] = int((~trk).sum())
            sel_all = gt_ok & has_est
            m_all, per = metrics(ft, p, R, gp, gR, sel_all)
            m_trk, _ = metrics(ft, p, R, gp, gR, gt_ok & trk)
            if m_all:
                row.update(m_all)
                row["ate_frames"] = int(sel_all.sum())
                pf = os.path.join(a.runs_root, "per_frame", s["name"])
                os.makedirs(pf, exist_ok=True)
                np.savez(os.path.join(pf, f"{meta['config']}_s{meta['seed']}.npz"), t=ft[sel_all],
                         sim3_err_m=per[0], rot_err_deg=per[1], tracked=trk[sel_all])
            if m_trk:
                row.update({k + "_tracked": v for k, v in m_trk.items() if k != "rpe1s_pairs"})
            row.update(slam_stats(run_dir))
            rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(a.out, "run_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs -> {os.path.join(a.out, 'run_metrics.csv')}")


if __name__ == "__main__":
    main()
