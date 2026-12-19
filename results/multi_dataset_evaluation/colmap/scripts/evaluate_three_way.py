#!/usr/bin/env python3
"""Three-way evaluation: our RGB-D odometry, our full RGB-D SLAM, COLMAP sparse SfM (offline evaluation only).

Metrics are computed by evaluate_matrix.metrics() (identical code for every system): ATE SE(3) / Sim(3) RMSE,
rotation RMSE after SE(3) alignment, RPE over 1 s pairs (+-0.1 s, Sim(3) scale applied).

Frame subsets, reported separately and named in every row:
  * own_all      : every frame with GT. Ours only (the estimator writes a pose for every frame; lost frames keep a
                   held pose, so losing frames is penalised). Not defined for COLMAP (no pose for unregistered).
  * own_valid    : frames with GT AND a valid pose from THAT system (ours: tracked; COLMAP: registered in the
                   largest model). Different subsets per system -> never compare these ATEs without coverage.
  * common       : frames with GT AND COLMAP-registered AND tracked by our SLAM in EVERY seed AND (for odometry)
                   PnP-ok in every seed. The same frame set for all three systems -> the like-for-like comparison.
COLMAP has no metric scale: its SE(3) ATE is not meaningful and is reported as NaN; compare with Sim(3).
Our systems: 3 seeds, mean and std reported. COLMAP: one run (deterministic up to GPU SIFT/RANSAC; not repeated).

Usage: evaluate_three_way.py [SEQUENCE ...]   (default: every sequence with a finished COLMAP run)
Writes colmap/summary/three_way_metrics.csv and colmap/summary/per_frame/<seq>.npz.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(EVAL_DIR, "scripts"))
import evaluate_matrix as em  # noqa: E402

ROOT = os.path.expanduser("~/slam_benchmarks/multi_dataset")
SEEDS = ["12345", "2", "3"]


def load_frames(s):
    fr = list(csv.DictReader(open(os.path.expanduser(s["frames_csv"]))))
    ft = np.array([float(r["t_rgb"]) for r in fr])
    ok = np.array([r["gt_x"] not in ("", "nan") and np.isfinite(float(r["gt_x"])) for r in fr])
    gp = np.array([[float(r[c]) if g else np.nan for c in ("gt_x", "gt_y", "gt_z")] for r, g in zip(fr, ok)])
    gR = [em.tm.quat_to_R(*[float(r[c]) for c in ("gt_qx", "gt_qy", "gt_qz", "gt_qw")]) if g else None
          for r, g in zip(fr, ok)]
    return fr, ft, ok, gp, gR


def match(et, ft):
    idx = np.clip(np.searchsorted(et, ft), 0, len(et) - 1)
    prev = np.clip(idx - 1, 0, len(et) - 1)
    idx = np.where(np.abs(et[prev] - ft) < np.abs(et[idx] - ft), prev, idx)
    return idx, np.abs(et[idx] - ft) < 1e-5


def ours(run_dir, config, ft):
    """Per-frame poses (NaN where none) and tracked mask, exactly as evaluate_matrix reads them."""
    n = len(ft)
    et, ep, eR = em.read_traj(os.path.join(run_dir, "trajectory.txt"))
    if config == "odometry":
        et = ft[: len(et)].copy()
        if not np.all(np.isfinite(ep)):
            ep, eR = em.rebuild_odometry(run_dir)
    idx, has = match(et, ft)
    p = np.where(has[:, None], ep[idx], np.nan)
    R = [eR[idx[i]] if has[i] else None for i in range(n)]
    trk = em.tracked_mask(run_dir, config, n) & has
    return p, R, trk


def colmap(seq, ft):
    d = os.path.join(ROOT, "colmap", seq)
    info = json.load(open(os.path.join(d, "colmap_run.json")))
    n = len(ft)
    p = np.full((n, 3), np.nan)
    R = [None] * n
    reg = np.zeros(n, bool)
    rows = [l.split() for l in open(os.path.join(d, "trajectory_tum.txt")) if not l.startswith("#") and l.strip()]
    if rows:
        v = np.array([[float(x) for x in r] for r in rows])
        idx, has = match(ft, v[:, 0])  # each COLMAP row -> its frame (exact t_rgb from frames.csv)
        if not has.all():
            raise RuntimeError(f"{seq}: COLMAP timestamps not found in frames.csv")
        for k, i in enumerate(idx):
            p[i] = v[k, 1:4]
            R[i] = em.tm.quat_to_R(*v[k, 4:8])
            reg[i] = True
    return p, R, reg, info


def main():
    cfg = json.load(open(os.path.join(EVAL_DIR, "config", "sequences.json")))
    seqs = [s for s in cfg["sequences"] if os.path.exists(os.path.join(ROOT, "colmap", s["name"], "colmap_run.json"))]
    if len(sys.argv) > 1:
        seqs = [s for s in seqs if s["name"] in sys.argv[1:]]
    out_dir = os.path.join(EVAL_DIR, "colmap", "summary")
    os.makedirs(os.path.join(ROOT, "colmap", "per_frame"), exist_ok=True)
    path = os.path.join(out_dir, "three_way_metrics.csv")
    old = [r for r in csv.DictReader(open(path))] if os.path.exists(path) else []
    rows = [r for r in old if r["sequence"] not in {s["name"] for s in seqs}]
    for s in seqs:
        fr, ft, gt_ok, gp, gR = load_frames(s)
        n = len(ft)
        cp, cR, creg, info = colmap(s["name"], ft)
        runs = {}
        for c in ("odometry", "slam_full"):
            for sd in SEEDS:
                rd = os.path.join(ROOT, "runs", s["name"], c, f"s{sd}")
                meta = os.path.join(rd, "run_meta.json")
                if os.path.exists(meta) and json.load(open(meta))["returncode"] == 0:
                    runs[(c, sd)] = ours(rd, c, ft) + (json.load(open(meta)),)
        common = gt_ok & creg
        for (c, sd), (p, R, trk, meta) in runs.items():
            common &= trk & np.all(np.isfinite(p), 1)
        base = {"sequence": s["name"], "frames": n, "frames_with_gt": int(gt_ok.sum()),
                "common_frames": int(common.sum()), "common_fraction_of_gt": float(common.sum() / gt_ok.sum())}
        npz = {"t": ft, "gt_ok": gt_ok, "colmap_registered": creg, "common": common}

        def add(system, seed, subset, sel, p, R, extra):
            m, per = em.metrics(ft, p, R, gp, gR, sel)
            r = dict(base, system=system, seed=seed, subset=subset, frames_evaluated=int(sel.sum()))
            r.update(extra)
            if m:
                r.update(m)
            if system == "colmap":
                r["ate_se3_mm"] = float("nan")  # no metric scale
            rows.append(r)
            return per

        ex = {"coverage_registered_or_tracked": float(creg[gt_ok].mean()), "failed_or_unregistered": int((~creg).sum()),
              "points3D": info["points3D_largest"], "models": len(info["models"]),
              "registered_any_model": info["registered_any_model"], "wall_s": info["wall_s_total"],
              "peak_rss_mb": info["peak_rss_mb_max"]}
        add("colmap", "-", "own_valid", gt_ok & creg, cp, cR, ex)
        per = add("colmap", "-", "common", common, cp, cR, ex)
        if per:
            npz["colmap_common_sim3_err_m"] = per[0]
        for (c, sd), (p, R, trk, meta) in runs.items():
            sys_name = "odometry" if c == "odometry" else "slam_full"
            ex = {"coverage_registered_or_tracked": float(trk[gt_ok].mean()), "failed_or_unregistered": int((~trk).sum()),
                  "wall_s": meta["wall_s"], "peak_rss_mb": meta["peak_rss_mb"]}
            sj = os.path.join(ROOT, "runs", s["name"], c, f"s{sd}", "slam_summary.json")
            if os.path.exists(sj):
                ex["points3D"] = json.load(open(sj))["landmarks"]
            valid = gt_ok & np.all(np.isfinite(p), 1)
            add(sys_name, sd, "own_all", valid, p, R, ex)
            add(sys_name, sd, "own_valid", valid & trk, p, R, ex)
            per = add(sys_name, sd, "common", common, p, R, ex)
            if per:
                npz[f"{sys_name}_s{sd}_common_sim3_err_m"] = per[0]
            npz[f"{sys_name}_s{sd}_tracked"] = trk
        np.savez(os.path.join(ROOT, "colmap", "per_frame", f"{s['name']}.npz"), **npz)
        print(f"{s['name']}: colmap registered {int(creg.sum())}/{n}, common frames {int(common.sum())}")
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
