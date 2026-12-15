#!/usr/bin/env python3
"""Evaluate odometry and SLAM runs against ground truth (evaluation only; the estimators never see it).

usage: evaluate_slam.py --gt GT_TUM --runs NAME=RUN_DIR [NAME=RUN_DIR ...] --out OUT_JSON [--odometry NAME=TRAJ_TUM]
                        [--rpe-seconds 1.0] [--tol 0.02]

For each SLAM run directory (scratch_pipeline --mode slam): trajectory.txt, trajectory_states.csv,
slam_summary.json, run_meta.json (run_slam.py). For an odometry baseline only a TUM trajectory is needed.

Metrics (same code as results/benchmarks/tum_freiburg1_xyz/scripts/traj_metrics.py):
  ATE after SE(3) Umeyama alignment (no scale) over every frame with ground truth (lost frames included, they
  hold their last pose) and over tracked frames only; rotation error after the same alignment; Sim(3) ATE as a
  diagnostic; RPE over 1 frame and over --rpe-seconds (Sturm et al. 2012).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tum_freiburg1_xyz", "scripts"))
import traj_metrics as tm  # noqa: E402


def read_tum(path):
    t, p, R = [], [], []
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            v = [float(x) for x in line.split()]
            t.append(v[0]), p.append(v[1:4]), R.append(tm.quat_to_R(*v[4:8]))
    return np.array(t), np.array(p), R


def associate(te, tg, tol):
    ie, ig = [], []
    for k, t in enumerate(te):
        j = int(np.argmin(np.abs(tg - t)))
        if abs(tg[j] - t) <= tol:
            ie.append(k), ig.append(j)
    return ie, ig


def evaluate(traj, gt, states_csv, tol, rpe_s):
    te, pe, Re = read_tum(traj)
    tg, pg, Rg = read_tum(gt)
    ie, ig = associate(te, tg, tol)
    P, G = pe[ie], pg[ig]
    out = {"frames_estimated": len(te), "frames_with_gt": len(ie)}
    st, _, (s, R, t), _ = tm.ate(P, G, "se3")
    out["ate_se3_m"] = st
    out["rotation_error_after_se3_deg"] = tm.stats([tm.rot_angle_deg(Rg[j].T @ (R @ Re[k])) for k, j in zip(ie, ig)])
    st3, _, (s3, _, _), _ = tm.ate(P, G, "sim3")
    out["ate_sim3_m_diagnostic"] = dict(st3, scale=float(s3))
    lost = set()
    if states_csv and os.path.exists(states_csv):
        for r in tm.read_csv(states_csv):
            if r["state"] == "lost":
                lost.add(int(r["frame"]))
    out["lost_frames_with_gt"] = sum(1 for k in ie if k in lost)
    keep = [i for i, k in enumerate(ie) if k not in lost]
    if len(keep) >= 3 and lost:
        out["ate_se3_tracked_only_m"] = tm.ate(P[keep], G[keep], "se3")[0]
    times = [te[k] for k in ie]
    ok = [ie[i] not in lost and ie[i + 1] not in lost for i in range(len(ie) - 1)] + [True]
    eR, gR = [Re[k] for k in ie], [Rg[j] for j in ig]
    out["rpe_1frame"] = tm.rpe(times, eR, P, gR, G, ok, delta_frames=1)
    if rpe_s:
        out["rpe_%gs" % rpe_s] = tm.rpe(times, eR, P, gR, G, ok, delta_s=rpe_s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--odometry", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--rpe-seconds", type=float, default=1.0)
    a = ap.parse_args()
    res = {"ground_truth": os.path.abspath(a.gt), "alignment": "SE(3) Umeyama, no scale (Sim(3) diagnostic only)",
           "note": "Ground truth is read only here, after estimation.", "runs": {}}
    for spec in a.odometry:
        name, traj = spec.split("=", 1)
        res["runs"][name] = {"kind": "odometry", "trajectory": os.path.abspath(traj),
                             "metrics": evaluate(traj, a.gt, None, a.tol, a.rpe_seconds)}
    for spec in a.runs:
        name, d = spec.split("=", 1)
        r = {"kind": "slam", "run_dir": os.path.abspath(d),
             "metrics": evaluate(os.path.join(d, "trajectory.txt"), a.gt, os.path.join(d, "trajectory_states.csv"),
                                 a.tol, a.rpe_seconds)}
        for fn, key in (("slam_summary.json", "slam_stats"), ("run_meta.json", "run_meta")):
            p = os.path.join(d, fn)
            if os.path.exists(p):
                with open(p) as f:
                    r[key] = json.load(f)
        res["runs"][name] = r
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{'run':<26}{'ATE rmse':>10}{'median':>9}{'max':>9}{'RPE1f t':>9}{'RPE1s t':>9}{'RPE1s r':>9}"
          f"{'kf':>5}{'lm':>7}{'loops a/c':>10}{'lost':>5}{'wall s':>8}{'RSS MB':>8}")
    for n, r in res["runs"].items():
        m, s, rm = r["metrics"], r.get("slam_stats", {}), r.get("run_meta", {})
        k1 = "rpe_%gs" % a.rpe_seconds
        print(f"{n:<26}{1000*m['ate_se3_m']['rmse']:>8.2f}mm{1000*m['ate_se3_m']['median']:>7.2f}mm"
              f"{1000*m['ate_se3_m']['max']:>7.1f}mm{1000*m['rpe_1frame']['trans_m']['rmse']:>7.2f}mm"
              f"{1000*m[k1]['trans_m']['rmse']:>7.1f}mm{m[k1]['rot_deg']['rmse']:>8.2f}d"
              f"{s.get('keyframes', '-'):>5}{s.get('landmarks', '-'):>7}"
              f"{str(s.get('loops_accepted', '-')) + '/' + str(s.get('loop_candidates', '-')):>10}"
              f"{s.get('lost', '-'):>5}{rm.get('wall_s', float('nan')):>8.1f}{rm.get('peak_rss_mb', float('nan')):>8.0f}")


if __name__ == "__main__":
    main()
