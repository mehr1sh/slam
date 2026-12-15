#!/usr/bin/env python3
"""Unified trajectory evaluation for fr1_xyz (TUM RGB-D benchmark conventions).

Usage: eval_trajectories.py <methods.json> <groundtruth.txt> <out_dir>
methods.json: [{"key","label","file","kind":"metric"|"scale_free","input","system","runtime_s"?, "frames_in"?}]
  every file is TUM format "t tx ty tz qx qy qz qw" with T_wc (camera -> world).

Definitions (all written into metrics.json):
  association  : each estimated pose is matched to the nearest ground-truth sample, |dt| <= 0.02 s
                 (as TUM's associate.py / evaluate_ate.py), one-to-one in time order.
  ATE (aligned): RMSE of position differences after ONE least-squares alignment of the estimated
                 positions onto ground truth (Umeyama 1991): SE(3) for "metric" methods (no scale),
                 Sim(3) for "scale_free" methods (monocular / SfM). Sim(3) is also reported for metric
                 methods as a diagnostic.
  ATE (anchored, metric methods only): first associated pose set equal to its ground truth, no other
                 alignment -- the drift a user of the raw trajectory would see.
  RPE          : relative-pose error E = (Q_i^-1 Q_j)^-1 (P_i^-1 P_j) over pairs (i, j) with
                 t_j - t_i ~ delta (delta = 1 s: nearest pose to t_i + 1 s within 0.1 s;
                 delta = 1 frame: consecutive associated poses). Translational RMSE (m) and rotational
                 RMSE (deg). For scale_free methods P is scaled by the Sim(3) scale first.
  coverage     : associated poses / frames given to the system. With the optional 4th argument (the input
                 frame list), untracked input frames are listed as lost intervals [t_start, t_end, n_frames];
                 gaps already present in the input list (frames excluded by the association) are reported
                 once as input_gaps_s, not as tracking losses.
"""
import json, os, sys
import numpy as np

def quat_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def load_tum(path):
    rows = []
    for line in open(path):
        s = line.strip()
        if not s or s[0] == "#":
            continue
        v = [float(x) for x in s.replace(",", " ").split()[:8]]
        rows.append(v)
    a = np.array(rows)
    a = a[np.argsort(a[:, 0])]
    T = np.zeros((len(a), 4, 4))
    T[:, 3, 3] = 1
    for k, r in enumerate(a):
        T[k, :3, :3] = quat_to_R(r[4:8])
        T[k, :3, 3] = r[1:4]
    return a[:, 0], T

def associate(t_est, t_gt, max_dt=0.02):
    pairs, j = [], 0
    for i, t in enumerate(t_est):
        k = np.searchsorted(t_gt, t)
        cand = [c for c in (k - 1, k) if 0 <= c < len(t_gt)]
        c = min(cand, key=lambda c: abs(t_gt[c] - t))
        if abs(t_gt[c] - t) <= max_dt and (not pairs or c > pairs[-1][1]):
            pairs.append((i, c))
    return np.array(pairs, dtype=int)

def umeyama(src, dst, with_scale):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    S = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(S)
    W = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        W[2, 2] = -1
    R = U @ W @ Vt
    s = np.trace(np.diag(D) @ W) / (xs ** 2).sum(1).mean() if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t

def rot_deg(R):  # atan2 form, well-conditioned near 0
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return np.degrees(np.arctan2(np.linalg.norm(w) / 2, (np.trace(R) - 1) / 2))

def rpe(t, P, Q, delta_s=None):
    errs_t, errs_r, n = [], [], len(t)
    for i in range(n):
        if delta_s is None:
            j = i + 1
            if j >= n:
                break
        else:
            j = np.searchsorted(t, t[i] + delta_s)
            cand = [c for c in (j - 1, j) if i < c < n]
            if not cand:
                continue
            j = min(cand, key=lambda c: abs(t[c] - t[i] - delta_s))
            if abs(t[j] - t[i] - delta_s) > 0.1:
                continue
        E = np.linalg.inv(np.linalg.inv(Q[i]) @ Q[j]) @ (np.linalg.inv(P[i]) @ P[j])
        errs_t.append(np.linalg.norm(E[:3, 3]))
        errs_r.append(rot_deg(E[:3, :3]))
    et, er = np.array(errs_t), np.array(errs_r)
    return {"pairs": int(len(et)), "trans_rmse_m": float(np.sqrt((et ** 2).mean())) if len(et) else None,
            "rot_rmse_deg": float(np.sqrt((er ** 2).mean())) if len(er) else None,
            "trans_median_m": float(np.median(et)) if len(et) else None}

def apply_sim3(T, s, R, t):
    out = T.copy()
    out[:, :3, :3] = R @ T[:, :3, :3]
    out[:, :3, 3] = (s * (R @ T[:, :3, 3].T)).T + t
    return out

def evaluate(m, t_gt, T_gt):
    t_e, T_e = load_tum(m["file"])
    pr = associate(t_e, t_gt)
    te, Pe, Qg = t_e[pr[:, 0]], T_e[pr[:, 0]], T_gt[pr[:, 1]]
    pe, pg = Pe[:, :3, 3], Qg[:, :3, 3]
    res = {"key": m["key"], "label": m["label"], "system": m["system"], "input": m["input"], "kind": m["kind"],
           "file": m["file"], "poses_in_file": int(len(t_e)), "associated": int(len(pr)),
           "frames_in": m.get("frames_in"), "runtime_s": m.get("runtime_s"),
           "group": m.get("group"), "tracking_ms_mean": m.get("tracking_ms_mean")}
    if m.get("frames_in"):
        res["coverage"] = len(pr) / m["frames_in"]
    if INPUT_T is not None:  # input frames with no estimated pose (|dt| > 1 ms) = untracked frames
        k = np.clip(np.searchsorted(t_e, INPUT_T), 1, len(t_e) - 1)
        near = np.minimum(np.abs(t_e[k - 1] - INPUT_T), np.abs(t_e[k] - INPUT_T))
        miss = near > 1e-3
        res["untracked_frames"] = int(miss.sum())
        iv, start = [], None
        for i, mflag in enumerate(miss):
            if mflag and start is None:
                start = i
            if (not mflag or i == len(miss) - 1) and start is not None:
                end = i if mflag else i - 1
                iv.append([float(INPUT_T[start]), float(INPUT_T[end]), int(end - start + 1)])
                start = None
        res["lost_intervals"] = iv
    else:
        gaps = np.diff(t_e)
        res["lost_intervals"] = [[float(t_e[k]), float(t_e[k + 1]), None] for k in np.where(gaps > 0.1)[0]]
    res["first_t"], res["last_t"] = float(t_e[0]), float(t_e[-1])
    series = {"t": te.tolist(), "gt": pg.tolist()}
    for name, scale in (("se3", False), ("sim3", True)):
        s, R, t = umeyama(pe, pg, scale)
        A = apply_sim3(Pe, s, R, t)
        e = np.linalg.norm(A[:, :3, 3] - pg, axis=1)
        er = np.array([rot_deg(Qg[k, :3, :3].T @ A[k, :3, :3]) for k in range(len(A))])
        res[f"ate_{name}"] = {"rmse_m": float(np.sqrt((e ** 2).mean())), "mean_m": float(e.mean()),
                              "median_m": float(np.median(e)), "max_m": float(e.max()), "scale": float(s),
                              "rot_rmse_deg": float(np.sqrt((er ** 2).mean()))}
        series[f"{name}_pos"] = A[:, :3, 3].tolist()
        series[f"{name}_err"] = e.tolist()
        series[f"{name}_rot_err"] = er.tolist()
    if m["kind"] == "metric":
        D = Qg[0] @ np.linalg.inv(Pe[0])
        A = D @ Pe
        e = np.linalg.norm(A[:, :3, 3] - pg, axis=1)
        er = np.array([rot_deg(Qg[k, :3, :3].T @ A[k, :3, :3]) for k in range(len(A))])
        res["ate_anchored"] = {"rmse_m": float(np.sqrt((e ** 2).mean())), "final_m": float(e[-1]),
                               "rot_rmse_deg": float(np.sqrt((er ** 2).mean()))}
        series["anchored_pos"], series["anchored_err"], series["anchored_rot_err"] = A[:, :3, 3].tolist(), e.tolist(), er.tolist()
    primary = "se3" if m["kind"] == "metric" else "sim3"
    res["primary_alignment"] = primary
    s = res[f"ate_{primary}"]["scale"]
    P = Pe.copy()
    P[:, :3, 3] *= s
    res["rpe_1s"] = rpe(te, P, Qg, 1.0)
    res["rpe_1frame"] = rpe(te, P, Qg, None)
    return res, series

INPUT_T = None

def main():
    global INPUT_T
    methods = json.load(open(sys.argv[1]))
    if len(sys.argv) > 4:  # optional: the frame list given to every system (TUM list "t path")
        INPUT_T = np.array(sorted(float(l.split()[0]) for l in open(sys.argv[4]) if l.strip() and l[0] != "#"))
        d = np.diff(INPUT_T)
        INPUT_GAPS = [[float(INPUT_T[k]), float(INPUT_T[k + 1])] for k in np.where(d > 0.1)[0]]
    t_gt, T_gt = load_tum(sys.argv[2])
    out = sys.argv[3]
    os.makedirs(out, exist_ok=True)
    allres, allser = [], {}
    for m in methods:
        if not os.path.exists(m["file"]):
            allres.append({"key": m["key"], "label": m["label"], "system": m["system"], "input": m["input"],
                           "status": "missing trajectory file", "file": m["file"]})
            continue
        r, s = evaluate(m, t_gt, T_gt)
        r["status"] = "evaluated"
        allres.append(r)
        allser[m["key"]] = s
    json.dump({"dataset": "TUM RGB-D fr1_xyz", "groundtruth": sys.argv[2],
               "input_frames": None if INPUT_T is None else int(len(INPUT_T)),
               "input_gaps_s": None if INPUT_T is None else INPUT_GAPS, "methods": allres},
              open(os.path.join(out, "metrics.json"), "w"), indent=1)
    json.dump(allser, open(os.path.join(out, "series.json"), "w"))
    for r in allres:
        if r.get("status") != "evaluated":
            print(f"{r['key']:22s} {r['status']}")
            continue
        p = r["primary_alignment"]
        print(f"{r['key']:22s} assoc {r['associated']:4d}  ATE[{p}] {r['ate_' + p]['rmse_m']:.4f} m  "
              f"scale {r['ate_' + p]['scale']:.3f}  RPE1s t {r['rpe_1s']['trans_rmse_m']:.4f} m "
              f"r {r['rpe_1s']['rot_rmse_deg']:.3f} deg  lost {len(r['lost_intervals'])}")

if __name__ == "__main__":
    main()
