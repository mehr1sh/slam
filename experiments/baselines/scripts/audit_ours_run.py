#!/usr/bin/env python3
"""Correctness audit of one scratch_pipeline TUM run (read-only on the run; writes <run>/trajectory_tum.txt and
<run>/audit.json).  Usage: audit_ours_run.py <run_dir> <tum_groundtruth.txt>

Checks (each reported with its numeric evidence):
 A1 export consistency   trajectory.txt == trajectory.csv (positions, quaternions vs rotation matrices)
 A2 recomposition        T_wc[0] = GT[0]; T_wc[k+1] = T_wc[k] * T_{k+1<-k}^-1 rebuilt from pairs.csv (tx..r22,
                         pnp_ok) reproduces trajectory.csv; failed pairs hold the previous pose
 A3 convention           pairs.csv rot_err_deg / trans_err_m reproduced with GT relative T_{j<-i} = T_gt,j^-1 T_gt,i
                         (and the opposite convention gives clearly larger errors)
 A4 association          frames.csv GT (at t_rgb) vs the original groundtruth.txt: nearest-sample time gap and
                         pose difference; |t_rgb - t_depth| distribution
 A5 timestamps           trajectory.txt stores the frame INDEX as its timestamp; the TUM file written here maps
                         row k -> frames.csv t_rgb (frame k)
"""
import csv, json, os, sys
import numpy as np

run, gt_path = sys.argv[1], sys.argv[2]

def quat_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def ang(R):  # atan2 form: well-conditioned near 0 (arccos of (tr-1)/2 has a ~1e-3 deg floor)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return float(np.degrees(np.arctan2(np.linalg.norm(w) / 2, (np.trace(R) - 1) / 2)))
def T(R, t):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t; return M
def rows(p):
    return [r for r in csv.DictReader(l for l in open(p) if not l.startswith("#"))]

fr, pr, tr = rows(f"{run}/frames.csv"), rows(f"{run}/pairs.csv"), rows(f"{run}/trajectory.csv")
txt = np.array([[float(x) for x in l.split()] for l in open(f"{run}/trajectory.txt") if l[0] != "#"])
N = len(tr)
rep = {"run": run, "frames": N, "pairs": len(pr)}
Twc = np.array([T(np.array([float(r[f"r{a}{b}"]) for a in range(3) for b in range(3)]).reshape(3, 3),
                  [float(r[c]) for c in ("tx", "ty", "tz")]) for r in tr])
Tgt = np.array([T(quat_to_R(np.array([float(r[f"gt_q{c}"]) for c in "xyzw"])), [float(r[f"gt_{c}"]) for c in "xyz"]) for r in fr])

# A1
dp = np.abs(txt[:, 1:4] - Twc[:, :3, 3]).max()
dq = max(ang(quat_to_R(txt[k, 4:8]).T @ Twc[k, :3, :3]) for k in range(N))
orth = max(np.abs(Twc[k, :3, :3].T @ Twc[k, :3, :3] - np.eye(3)).max() for k in range(N))
rep["A1_export"] = {"max_pos_diff_m": float(dp), "max_rot_diff_deg": dq, "max_orthonormality_err": float(orth),
                    "txt_timestamps_are_indices": bool(np.allclose(txt[:, 0], np.arange(N))), "pass": bool(dp < 2e-6 and dq < 1e-3)}
# A2
acc = [Tgt[0]]; held = 0
for r in pr:
    Trel = T(np.array([float(r[f"r{a}{b}"]) for a in range(3) for b in range(3)]).reshape(3, 3), [float(r[c]) for c in ("tx", "ty", "tz")])
    if r["pnp_ok"] in ("1", "true"):
        acc.append(acc[-1] @ np.linalg.inv(Trel))
    else:
        acc.append(acc[-1].copy()); held += 1
acc = np.array(acc)
e_pos = np.abs(acc[:, :3, 3] - Twc[:, :3, 3]).max()
e_rot = max(ang(acc[k, :3, :3].T @ Twc[k, :3, :3]) for k in range(N))
rep["A2_recomposition"] = {"anchor_pos_diff_m": float(np.abs(Twc[0, :3, 3] - Tgt[0, :3, 3]).max()),
                           "anchor_rot_diff_deg": ang(Twc[0, :3, :3].T @ Tgt[0, :3, :3]),
                           "max_pos_diff_m": float(e_pos), "max_rot_diff_deg": e_rot, "held_pairs": held,
                           "pass": bool(e_pos < 1e-4 and e_rot < 1e-3)}
# A3
d_ok, d_alt, d_t = [], [], []
for k, r in enumerate(pr):
    if r["pnp_ok"] not in ("1", "true") or r["rot_err_deg"] in ("", "nan"):
        continue
    Trel = T(np.array([float(r[f"r{a}{b}"]) for a in range(3) for b in range(3)]).reshape(3, 3), [float(r[c]) for c in ("tx", "ty", "tz")])
    G = np.linalg.inv(Tgt[k + 1]) @ Tgt[k]            # T_{k+1<-k}
    Galt = np.linalg.inv(Tgt[k]) @ Tgt[k + 1]         # opposite convention
    d_ok.append(abs(ang(G[:3, :3].T @ Trel[:3, :3]) - float(r["rot_err_deg"])))
    d_t.append(abs(np.linalg.norm(G[:3, 3] - Trel[:3, 3]) - float(r["trans_err_m"])))
    d_alt.append(np.linalg.norm(Galt[:3, 3] - Trel[:3, 3]))
rep["A3_convention"] = {"max_abs_diff_rot_err_deg": float(max(d_ok)), "max_abs_diff_trans_err_m": float(max(d_t)),
                        "median_trans_err_correct_convention_m": float(np.median([float(r["trans_err_m"]) for r in pr if r["pnp_ok"] in ("1", "true")])),
                        "median_trans_err_opposite_convention_m": float(np.median(d_alt)),
                        "pass": bool(max(d_ok) < 1e-3 and max(d_t) < 1e-6)}
# A4
g = np.array([[float(x) for x in l.split()] for l in open(gt_path) if l[0] != "#"])
t_rgb = np.array([float(r["t_rgb"]) for r in fr]); t_d = np.array([float(r["t_depth"]) for r in fr])
idx = np.clip(np.searchsorted(g[:, 0], t_rgb), 1, len(g) - 1)
idx = np.where(np.abs(g[idx - 1, 0] - t_rgb) < np.abs(g[idx, 0] - t_rgb), idx - 1, idx)
gap = np.abs(g[idx, 0] - t_rgb)
dpos = np.linalg.norm(g[idx, 1:4] - Tgt[:, :3, 3], axis=1)
rep["A4_association"] = {"rgb_depth_dt_ms_max": float(np.abs(t_rgb - t_d).max() * 1000),
                         "rgb_depth_dt_ms_median": float(np.median(np.abs(t_rgb - t_d)) * 1000),
                         "gt_nearest_gap_ms_max": float(gap.max() * 1000),
                         "framescsv_gt_vs_nearest_raw_gt_pos_max_m": float(dpos.max()),
                         "framescsv_gt_vs_nearest_raw_gt_pos_median_m": float(np.median(dpos)),
                         "frame_column_is_row_index": bool(all(int(r["frame"]) == k for k, r in enumerate(fr)))}
# A5: write TUM file with real timestamps
with open(f"{run}/trajectory_tum.txt", "w") as f:
    f.write("# scratch_pipeline T_wc, row k of trajectory.txt with timestamp = frames.csv t_rgb[k] (audit_ours_run.py)\n")
    for k in range(N):
        f.write(f"{fr[k]['t_rgb']} " + " ".join(f"{v:.9f}" for v in txt[k, 1:8]) + "\n")
rep["A5_timestamps"] = {"written": f"{run}/trajectory_tum.txt", "rows": N}
json.dump(rep, open(f"{run}/audit.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
