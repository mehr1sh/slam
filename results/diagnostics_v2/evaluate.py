#!/usr/bin/env python3
"""Offline trajectory evaluation for the TUM RGB-D sequences (never used by the estimator).

Protocol (identical to results/tum_final and results/tum_final_after_fix):
  * Input frames: RGB-depth associations built from rgb.txt and depth.txt only (TUM associate.py rule:
    greedy one-to-one closest timestamps, |dt| <= 20 ms). Ground truth is not used for this.
  * Estimate <-> ground truth: for each estimated pose (time order) the closest ground-truth stamp,
    |dt| <= 20 ms, each ground-truth stamp used at most once.
  * ATE: one global rigid SE(3) alignment (Horn/Umeyama, no scale), RMSE of translation residuals in mm.
  * RPE (1 s): for every associated pose i, the associated pose j whose timestamp is closest to t_i + 1 s
    (accepted if within 50 ms of 1 s); error E = (G_i^-1 G_j)^-1 (P_i^-1 P_j); RMSE of |t(E)| in mm and of
    angle(R(E)) in degrees. RPE needs no alignment.

Usage:
  evaluate.py summary <results_dir> [out.csv]      all five sequences of a results directory
  evaluate.py single <trajectory> <sequence>       one trajectory (sequence = fr1_room, ...)
  evaluate.py common <trajA> <trajB> <sequence>    ATE of A and B on their common timestamps
  evaluate.py perframe <trajectory> <sequence> <out.csv>   per-frame errors after global alignment
"""
import os
import sys

import numpy as np

DATA = os.path.expanduser('~/datasets/tum')
SEQUENCES = {
    'fr1_xyz': 'rgbd_dataset_freiburg1_xyz',
    'fr1_desk': 'rgbd_dataset_freiburg1_desk',
    'fr1_room': 'rgbd_dataset_freiburg1_room',
    'fr2_xyz': 'rgbd_dataset_freiburg2_xyz',
    'fr3_long_office_household': 'rgbd_dataset_freiburg3_long_office_household',
}
MAX_DT = 0.02


def quat_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


def read_poses(path):
    """timestamp -> 4x4 pose (TUM format: t tx ty tz qx qy qz qw)."""
    poses = {}
    for line in open(path):
        if line.startswith('#') or not line.strip():
            continue
        v = [float(x) for x in line.split()]
        T = np.eye(4)
        T[:3, :3] = quat_to_R(np.array(v[4:8]))
        T[:3, 3] = v[1:4]
        poses[v[0]] = T
    return poses


def input_frames(sequence):
    """Number of RGB-depth associations (TUM associate.py rule on rgb.txt / depth.txt)."""
    def stamps(name):
        return [float(l.split()[0]) for l in open(os.path.join(DATA, SEQUENCES[sequence], name))
                if l.strip() and not l.startswith('#')]
    rgb, depth = stamps('rgb.txt'), np.array(sorted(stamps('depth.txt')))
    candidates = []
    for a in rgb:
        lo, hi = np.searchsorted(depth, a - MAX_DT), np.searchsorted(depth, a + MAX_DT, 'right')
        candidates += [(abs(a - b), a, b) for b in depth[lo:hi]]
    used_rgb, used_depth, n = set(), set(), 0
    for _, a, b in sorted(candidates):
        if a in used_rgb or b in used_depth:
            continue
        used_rgb.add(a), used_depth.add(b)
        n += 1
    return n


def associate(est, gt):
    """[(t_est, t_gt)]: closest gt stamp within MAX_DT, one-to-one, in estimate time order."""
    gts = np.array(sorted(gt))
    pairs, used = [], set()
    for t in sorted(est):
        i = np.searchsorted(gts, t)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(gts) and (best is None or abs(gts[j] - t) < abs(gts[best] - t)):
                best = j
        if best is not None and abs(gts[best] - t) <= MAX_DT and best not in used:
            used.add(best)
            pairs.append((t, gts[best]))
    return pairs


def align_se3(P, Q):
    """Rigid R, t minimising |R P + t - Q| (columns are points); no scale."""
    mp, mq = P.mean(1, keepdims=True), Q.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd((Q - mq) @ (P - mp).T)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, mq - R @ mp


def ate(est, gt, stamps=None):
    """ATE RMSE (mm) over the associated poses (optionally only estimate stamps in `stamps`)."""
    pairs = [p for p in associate(est, gt) if stamps is None or p[0] in stamps]
    P = np.array([est[a][:3, 3] for a, _ in pairs]).T
    Q = np.array([gt[b][:3, 3] for _, b in pairs]).T
    R, t = align_se3(P, Q)
    err = np.linalg.norm(R @ P + t - Q, axis=0)
    return 1000 * np.sqrt(np.mean(err ** 2)), len(pairs), pairs, R, t


def rpe(est, gt, delta=1.0, tolerance=0.05):
    pairs = associate(est, gt)
    times = np.array([a for a, _ in pairs])
    et, er = [], []
    for i, (a, b) in enumerate(pairs):
        j = int(np.argmin(abs(times - (a + delta))))
        if abs(times[j] - a - delta) > tolerance:
            continue
        c, d = pairs[j]
        E = np.linalg.inv(np.linalg.inv(gt[b]) @ gt[d]) @ (np.linalg.inv(est[a]) @ est[c])
        et.append(np.linalg.norm(E[:3, 3]))
        er.append(angle_deg(E[:3, :3]))
    et, er = np.array(et), np.array(er)
    return 1000 * np.sqrt(np.mean(et ** 2)), np.sqrt(np.mean(er ** 2)), len(et)


def gt_of(sequence):
    return read_poses(os.path.join(DATA, SEQUENCES[sequence], 'groundtruth.txt'))


def evaluate(trajectory, sequence):
    est, gt = read_poses(trajectory), gt_of(sequence)
    assert all(np.all(np.isfinite(T)) for T in est.values()), trajectory + ': non-finite pose'
    n_in = input_frames(sequence)
    ate_mm, n_gt, *_ = ate(est, gt)
    rpe_t, rpe_r, n_rpe = rpe(est, gt)
    return dict(sequence=sequence, input_frames=n_in, poses=len(est), coverage_pct=100 * len(est) / n_in,
                gt_associated=n_gt, ate_mm=ate_mm, rpe1s_trans_mm=rpe_t, rpe1s_rot_deg=rpe_r, rpe_pairs=n_rpe)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ''
    if cmd == 'summary':
        rows = [evaluate(os.path.join(argv[2], 'trajectories', s + '.txt'), s) for s in SEQUENCES
                if os.path.exists(os.path.join(argv[2], 'trajectories', s + '.txt'))]
        keys = list(rows[0])
        lines = [','.join(keys)] + [','.join(f'{r[k]:.2f}' if isinstance(r[k], float) else str(r[k]) for k in keys)
                                    for r in rows]
        print('\n'.join(lines))
        if len(argv) > 3:
            open(argv[3], 'w').write('\n'.join(lines) + '\n')
    elif cmd == 'single':
        r = evaluate(argv[2], argv[3])
        print(' '.join(f'{k}={v:.2f}' if isinstance(v, float) else f'{k}={v}' for k, v in r.items()))
    elif cmd == 'common':
        A, B, gt = read_poses(argv[2]), read_poses(argv[3]), gt_of(argv[4])
        common = set(A) & set(B)
        a, na, *_ = ate(A, gt, common)
        b, nb, *_ = ate(B, gt, common)
        n_in = input_frames(argv[4])
        print(f'common_stamps={len(common)} ({100 * len(common) / n_in:.1f}% of {n_in}) '
              f'A: coverage={100 * len(A) / n_in:.1f}% common_ate_mm={a:.1f} (n={na})  '
              f'B: coverage={100 * len(B) / n_in:.1f}% common_ate_mm={b:.1f} (n={nb})')
    elif cmd == 'perframe':
        est, gt = read_poses(argv[2]), gt_of(argv[3])
        _, _, pairs, R, t = ate(est, gt)
        order = {s: k for k, s in enumerate(sorted(est))}
        with open(argv[4], 'w') as f:
            f.write('frame,timestamp,pos_err_mm,rot_err_deg\n')
            for a, b in pairs:
                p = R @ est[a][:3, 3] + t.ravel()
                Ra = R @ est[a][:3, :3]
                f.write(f'{order[a]},{a:.6f},{1000 * np.linalg.norm(p - gt[b][:3, 3]):.2f},'
                        f'{angle_deg(Ra.T @ gt[b][:3, :3]):.3f}\n')
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
