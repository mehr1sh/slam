#!/usr/bin/env python3
"""Diagnostics of the COLMAP trajectory beyond the headline Sim(3) ATE (colmap/evaluation.json).

All numbers are computed from colmap/trajectory.txt, colmap/sparse_txt/<model>/images.txt and the association
frames.csv (interpolated GT). The headline metric stays the standard Sim(3) ATE over all registered frames with GT;
everything here is labelled diagnostic:
  * per-frame registration support (keypoints with a 3D point) to explain gross outliers;
  * Sim(3) ATE excluding gross outliers (> 1 m after the standard alignment);
  * robust (trimmed, iterative) Sim(3) alignment and its inlier set;
  * windowed Sim(3) scale (120-frame windows, step 60) = scale drift of the monocular reconstruction;
  * alignment-free relative rotation error between consecutive registered frames (tests pose conventions).
Writes colmap/diagnostics.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import traj_metrics as tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    a = ap.parse_args()
    B = Path(a.bench)
    meta = json.loads((B / "colmap" / "colmap_meta.json").read_text())
    fr = tm.read_csv(B / "dataset" / "frames.csv")
    names = [Path(r["rgb"]).name for r in fr]
    t = np.array([float(r["t_rgb"]) for r in fr])
    gp = np.array([[float(r[k]) for k in ("gt_x", "gt_y", "gt_z")] for r in fr])
    valid = ~np.isnan(gp).any(1)
    gR = [tm.quat_to_R(*(float(r[k]) for k in ("gt_qx", "gt_qy", "gt_qz", "gt_qw"))) if ok else None
          for r, ok in zip(fr, valid)]
    c = np.loadtxt(B / "colmap" / "trajectory.txt", comments="#", ndmin=2)
    idx = np.array([int(np.argmin(np.abs(t - x))) for x in c[:, 0]])
    m = valid[idx]
    ci, cp = idx[m], c[m, 1:4]
    cR = [tm.quat_to_R(*q) for q in c[m, 4:8]]

    lines = [l for l in (B / "colmap" / "sparse_txt" / meta["selected_model"] / "images.txt").read_text().splitlines()
             if not l.startswith("#")]
    support = {}
    for head, pts in zip(lines[0::2], lines[1::2]):
        f, p = head.split(), pts.split()
        support[f[9]] = {"keypoints": len(p) // 3, "with_3d": sum(1 for k in range(2, len(p), 3) if p[k] != "-1")}
    with3d = np.array([support[names[k]]["with_3d"] for k in ci])

    s_all, e_all, (sc_all, R_all, _), _ = tm.ate(cp, gp[ci], "sim3")
    gross = e_all > 1.0
    s_ng, e_ng, (sc_ng, R_ng, _), _ = tm.ate(cp[~gross], gp[ci][~gross], "sim3")
    keep = ~gross
    for _ in range(10):
        s2, R2, t2 = tm.umeyama(cp[keep], gp[ci][keep], True)
        e2 = np.linalg.norm((s2 * (R2 @ cp.T)).T + t2 - gp[ci], axis=1)
        new = e2 < max(3 * np.median(e2), 0.05)
        if (new == keep).all():
            break
        keep = new
    rot_std = np.array([tm.rot_angle_deg(R_all @ cR[i] @ gR[k].T) for i, k in enumerate(ci)])
    rot_rob = np.array([tm.rot_angle_deg(R2 @ cR[i] @ gR[k].T) for i, k in enumerate(ci)])
    rel = np.array([tm.rot_angle_deg((cR[i].T @ cR[i + 1]) @ (gR[ci[i]].T @ gR[ci[i + 1]]).T)
                    for i in range(len(ci) - 1)])
    windows = []
    for s0 in range(0, len(t) - 120 + 1, 60):
        w = [i for i, k in enumerate(ci) if s0 <= k < s0 + 120 and not gross[i]]
        if len(w) >= 30:
            s, _, _ = tm.umeyama(cp[w], gp[ci][w], True)
            windows.append({"frames": [s0, s0 + 119], "t_s": [float(t[s0] - t[0]), float(t[min(s0 + 119, len(t) - 1)] - t[0])],
                            "scale_m_per_unit": s})
    sc = np.array([w["scale_m_per_unit"] for w in windows])
    out = {
        "note": "Diagnostics only. Headline COLMAP metric = standard Sim(3) ATE over all registered frames with GT "
                "(colmap/evaluation.json).",
        "registration_support_with_3d": {"median": float(np.median(with3d)), "min": int(with3d.min()),
                                         "lowest_frames": [{"frame": int(ci[i]), "t_s": float(t[ci[i]] - t[0]),
                                                            "image": names[ci[i]], "with_3d": int(with3d[i]),
                                                            "ate_std_sim3_m": float(e_all[i])}
                                                           for i in np.argsort(with3d)[:5]]},
        "gross_outliers_gt_1m": [{"frame": int(ci[i]), "image": names[ci[i]], "error_m": float(e_all[i]),
                                  "with_3d": int(with3d[i])} for i in np.where(gross)[0]],
        "ate_sim3_all_m": s_all, "sim3_scale_all": sc_all,
        "ate_sim3_excluding_gross_m": s_ng, "sim3_scale_excluding_gross": sc_ng,
        "robust_trimmed_sim3": {"rule": "iterate: inliers = error < max(3 x median, 5 cm)", "inliers": int(keep.sum()),
                                "of": int(len(keep)), "ate_inliers_m": tm.stats(e2[keep]),
                                "ate_all_frames_under_this_alignment_m": tm.stats(e2), "scale": s2},
        "rotation_error_after_alignment_deg": {"standard_sim3": tm.stats(rot_std), "robust_sim3": tm.stats(rot_rob)},
        "alignment_free_consecutive_relative_rotation_error_deg": tm.stats(rel),
        "windowed_sim3_scale": {"windows": windows, "min": float(sc.min()), "max": float(sc.max()),
                                "max_over_min": float(sc.max() / sc.min())},
        "frames_err_gt_10cm_std_alignment": int((e_all > 0.1).sum()),
        "frames_err_gt_20cm_std_alignment": int((e_all > 0.2).sum()),
    }
    tt = t[ci]
    ok = [True] * (len(ci) - 1)
    gRc = [gR[k] for k in ci]
    out["rpe_with_scale_excluding_gross"] = {
        "note": "translational RPE depends on the Sim(3) scale; the all-frame scale is distorted by the gross "
                "outlier(s), so this uses the scale fitted without them. Rotational RPE is scale-free.",
        "scale": sc_ng,
        "consecutive": tm.rpe(tt, cR, cp * sc_ng, gRc, gp[ci], ok, delta_frames=1),
        "one_second": tm.rpe(tt, cR, cp * sc_ng, gRc, gp[ci], ok, delta_s=1.0)}
    (B / "colmap" / "diagnostics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("gross_outliers_gt_1m", "sim3_scale_all", "sim3_scale_excluding_gross")},
                     indent=1))
    print("excl gross rmse", s_ng["rmse"], "robust inliers", keep.sum(), "rmse", out["robust_trimmed_sim3"]["ate_inliers_m"]["rmse"],
          "scale drift", sc.min(), sc.max())


if __name__ == "__main__":
    main()
