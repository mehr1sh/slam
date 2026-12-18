#!/usr/bin/env python3
"""Common-frame evaluator for TUM fr1_xyz (SLAM and COLMAP on identical frames).

Usage: fair_eval.py [--ref NAME] NAME=PATH ...   PATH = TUM trajectory (t x y z qx qy qz qw, T_wc) or a COLMAP
images.txt (converted to T_wc). Frames: frames.csv rows with ground truth (gt_* non-empty) present in every input.
Reports SE3 / Sim3 ATE, rotation RMSE (after SE3 alignment), RPE over 1 s (Sim3 scale applied) and, with --ref, a
paired block-bootstrap 95% CI of the per-frame Sim3 ATE difference (30-frame blocks, 2000 resamples, seed 0).
Ground truth is used only here, after estimation.
"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "results/benchmarks/tum_freiburg1_xyz/scripts"))
import traj_metrics as tm  # noqa: E402

FRAMES = os.path.join(REPO, "results/benchmarks/tum_freiburg1_xyz/dataset/frames.csv")


def load(path):
    out = {}
    if path.endswith("images.txt"):
        lines = [l for l in open(path) if not l.startswith("#")]
        for l in lines[::2]:
            p = l.split()
            qw, qx, qy, qz = map(float, p[1:5]); t = np.array(list(map(float, p[5:8])))
            Rcw = tm.quat_to_R(qx, qy, qz, qw)
            key = "%.6f" % float(os.path.basename(p[9])[:-4])
            out[key] = (Rcw.T, -Rcw.T @ t)
    else:
        for l in open(path):
            if l.startswith("#") or not l.strip():
                continue
            p = list(map(float, l.split()))
            out["%.6f" % p[0]] = (tm.quat_to_R(*p[4:8]), np.array(p[1:4]))
    return out


def main(argv):
    ref = None
    if argv[:1] == ["--ref"]:
        ref, argv = argv[1], argv[2:]
    runs = dict(a.split("=", 1) for a in argv)
    est = {k: load(v) for k, v in runs.items()}
    rows = [r for r in csv.DictReader(open(FRAMES)) if r["gt_x"] and np.isfinite(float(r["gt_x"]))]
    rows = [r for r in rows if all("%.6f" % float(r["t_rgb"]) in e for e in est.values())]
    keys = ["%.6f" % float(r["t_rgb"]) for r in rows]
    times = np.array([float(r["t_rgb"]) for r in rows])
    gp = np.array([[float(r[c]) for c in ("gt_x", "gt_y", "gt_z")] for r in rows])
    gR = [tm.quat_to_R(*[float(r[c]) for c in ("gt_qx", "gt_qy", "gt_qz", "gt_qw")]) for r in rows]
    res, per = {}, {}
    for name, e in est.items():
        R = [e[k][0] for k in keys]; p = np.array([e[k][1] for k in keys])
        se3, _, (_, Ra, _), _ = tm.ate(p, gp, "se3")
        sim3, err, (s, _, _), _ = tm.ate(p, gp, "sim3")
        rot = np.array([tm.rot_angle_deg(gR[i].T @ Ra @ R[i]) for i in range(len(keys))])
        tr, rr = [], []
        j = 0
        for i in range(len(keys)):
            while j < len(keys) - 1 and times[j] < times[i] + 1.0:
                j += 1
            if abs(times[j] - times[i] - 1.0) > 0.1:
                continue
            dE = np.linalg.inv(tm._T(R[i], s * p[i])) @ tm._T(R[j], s * p[j])
            dG = np.linalg.inv(tm._T(gR[i], gp[i])) @ tm._T(gR[j], gp[j])
            D = np.linalg.inv(dG) @ dE
            tr.append(np.linalg.norm(D[:3, 3])); rr.append(tm.rot_angle_deg(D[:3, :3]))
        per[name] = err
        res[name] = {"frames": len(keys), "ate_se3_mm": 1e3 * se3["rmse"], "ate_sim3_mm": 1e3 * sim3["rmse"],
                     "sim3_scale": float(s), "rot_rmse_deg": float(np.sqrt(np.mean(rot ** 2))),
                     "rpe1s_t_mm": 1e3 * float(np.sqrt(np.mean(np.square(tr)))),
                     "rpe1s_r_deg": float(np.sqrt(np.mean(np.square(rr))))}
    if ref:
        rng = np.random.default_rng(0)
        n, B = len(keys), 30
        starts = np.arange(0, n - B + 1)
        for name in res:
            if name == ref:
                continue
            d = 1e3 * (per[name] - per[ref])
            bs = []
            for _ in range(2000):
                idx = np.concatenate([np.arange(s0, s0 + B) for s0 in rng.choice(starts, n // B + 1)])[:n]
                bs.append(np.sqrt(np.mean((1e3 * per[name][idx]) ** 2)) - np.sqrt(np.mean((1e3 * per[ref][idx]) ** 2)))
            res[name]["vs_" + ref + "_rmse_diff_ci95_mm"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res[name]["vs_" + ref + "_mean_abs_diff_mm"] = float(d.mean())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
