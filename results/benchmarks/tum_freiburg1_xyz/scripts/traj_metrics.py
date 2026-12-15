"""Trajectory accuracy metrics for the TUM fr1_xyz benchmark (NumPy only).

Conventions
- Every pose is T_wc (camera -> world): X_world = R X_cam + t. The position is the camera centre t.
- ATE  (Sturm et al. 2012): position error after aligning the estimated positions onto ground truth with one
  global transform found by least squares (Umeyama 1991).
    SE(3)  rotation + translation, scale fixed to 1 (metric RGB-D trajectory: no scale is fitted, so a scale
           error is not hidden).
    Sim(3) rotation + translation + scale (only for monocular COLMAP, whose scale is arbitrary).
  "raw" = no alignment at all (the RGB-D trajectory is anchored at the ground-truth frame-0 pose).
- RPE: E_k = (Q_k^-1 Q_{k+d})^-1 (P_k^-1 P_{k+d}), Q ground truth, P estimate; translation |t(E_k)| (m) and
  rotation angle(R(E_k)) (deg). Computed for d = 1 frame and for a 1.0 s interval (pairs (k, j) with
  t_j - t_k closest to 1.0 s, tolerance 0.1 s). Windows that contain a failed pair (pose held, not estimated) are
  excluded and counted (they are not an estimate of the tracker's motion); so are windows whose end frames
  have no valid ground truth. Failures are reported separately and are fully included in ATE (held pose kept).
"""

import csv
import math

import numpy as np


def quat_to_R(qx, qy, qz, qw):
    q = np.array([qw, qx, qy, qz], dtype=float)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    """(qx, qy, qz, qw), qw >= 0."""
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q if w >= 0 else -q


def rot_angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def umeyama(src, dst, with_scale):
    """Least-squares (s, R, t) minimising sum |dst - (s R src + t)|^2 (Umeyama 1991). src, dst: (N, 3)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / (xs ** 2).sum(1).mean()) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def stats(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "rmse": float(np.sqrt(np.mean(v ** 2))), "mean": float(v.mean()),
            "median": float(np.median(v)), "std": float(v.std()), "min": float(v.min()), "max": float(v.max())}


def ate(est_p, gt_p, mode):
    """mode: 'raw' | 'se3' | 'sim3'. Returns (stats, per-frame errors, (s, R, t), aligned positions)."""
    if mode == "raw":
        s, R, t = 1.0, np.eye(3), np.zeros(3)
    else:
        s, R, t = umeyama(est_p, gt_p, with_scale=(mode == "sim3"))
    aligned = (s * (R @ np.asarray(est_p).T)).T + t
    err = np.linalg.norm(aligned - gt_p, axis=1)
    return stats(err), err, (s, R, t), aligned


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def rpe(times, est_R, est_p, gt_R, gt_p, pair_ok, delta_frames=None, delta_s=None, tol_s=0.1, gt_valid=None):
    """pair_ok[k]: pair (k, k+1) produced an accepted estimate. gt_valid[k]: frame k has ground truth (windows
    whose end frames lack ground truth are excluded and counted). Returns translation / rotation stats."""
    n = len(times)
    if gt_valid is None:
        gt_valid = [True] * n
    windows = []
    if delta_frames is not None:
        windows = [(k, k + delta_frames) for k in range(n - delta_frames)]
    else:
        j = 0
        for k in range(n):
            target = times[k] + delta_s
            while j < n - 1 and times[j] < target:
                j += 1
            best = min((jj for jj in (j - 1, j) if k < jj < n), key=lambda jj: abs(times[jj] - target), default=None)
            if best is not None and abs(times[best] - target) <= tol_s:
                windows.append((k, best))
    te, re_, excluded, no_gt = [], [], 0, 0
    for k, j in windows:
        if not (gt_valid[k] and gt_valid[j]):
            no_gt += 1
            continue
        if not all(pair_ok[k:j]):
            excluded += 1
            continue
        Q = np.linalg.inv(_T(gt_R[k], gt_p[k])) @ _T(gt_R[j], gt_p[j])
        P = np.linalg.inv(_T(est_R[k], est_p[k])) @ _T(est_R[j], est_p[j])
        E = np.linalg.inv(Q) @ P
        te.append(np.linalg.norm(E[:3, 3]))
        re_.append(rot_angle_deg(E[:3, :3]))
    return {"delta_frames": delta_frames, "delta_s": delta_s, "windows_total": len(windows),
            "windows_used": len(te), "windows_excluded_failed": excluded, "windows_excluded_no_gt": no_gt,
            "trans_m": stats(te), "rot_deg": stats(re_)}


def read_csv(path, comment="#"):
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith(comment)))
