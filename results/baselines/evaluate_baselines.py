#!/usr/bin/env python3
"""Offline evaluation of TorWIC runs and of baseline trajectories (never used by any estimator).

Reuses results/diagnostics_v2/evaluate.py (same association, SE(3) ATE and 1 s RPE) and adds:
  * TorWIC ground truth: traj_gt.txt is the pose of the OS128 LiDAR (sensor-rack origin) in the world,
    T_world_os. The right camera's ground truth is T_world_cam = T_world_os * E, where E is the camera pose
    in the OS frame built from the T_cam2_os.* entries of calibrations.txt (px py pz, qx qy qz qw). This
    direction was verified: the camera y axis (image down) maps to world -z (down) on all four runs.
  * TorWIC input frames: the number of lines in frame_times.txt (RGB and depth share each stamp; they are
    paired by frame index, so the 20 ms association tolerance is trivially met, |dt| = 0).
  * Sim(3) ATE for monocular methods (COLMAP): Umeyama alignment with scale. The 1 s RPE of a Sim(3)
    method is computed after multiplying the estimate's translations by that scale (scale-corrected RPE).

Usage:
  evaluate_baselines.py torwic <trajectory> <run> [se3|sim3]     run = Aisle_CCW_Run_1, ...
  evaluate_baselines.py tum <trajectory> <sequence> [se3|sim3]    sequence = fr1_xyz, ...
Prints one CSV line: sequence,alignment,input_frames,poses,coverage_pct,gt_associated,ate_mm,scale,
rpe1s_trans_mm,rpe1s_rot_deg,rpe_pairs
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'diagnostics_v2'))
import evaluate as ev  # noqa: E402

TORWIC = os.path.expanduser('~/datasets/torwic_slam')


def torwic_extrinsic():
    vals = {}
    for line in open(os.path.join(TORWIC, 'calibrations.txt')):
        if line.startswith('T_cam2_os.'):
            key, value = line.split(':')
            vals[key.split('.')[1].strip()] = float(value)
    E = np.eye(4)
    E[:3, :3] = ev.quat_to_R(np.array([vals['qx'], vals['qy'], vals['qz'], vals['qw']]))
    E[:3, 3] = [vals['px'], vals['py'], vals['pz']]
    return E


def torwic_gt(run):
    E = torwic_extrinsic()
    return {t: T @ E for t, T in ev.read_poses(os.path.join(TORWIC, 'Jun23', run, 'traj_gt.txt')).items()}


def torwic_frames(run):
    return sum(1 for l in open(os.path.join(TORWIC, 'Jun23', run, 'frame_times.txt')) if l.strip())


def align_sim3(P, Q):
    """Umeyama: s, R, t minimising |s R P + t - Q|."""
    mp, mq = P.mean(1, keepdims=True), Q.mean(1, keepdims=True)
    Pc, Qc = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(Qc @ Pc.T / P.shape[1])
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (np.sum(Pc ** 2) / P.shape[1])
    return s, R, mq - s * R @ mp


def run_eval(est, gt, n_in, name, alignment):
    pairs = ev.associate(est, gt)
    if len(pairs) < 3:
        return dict(sequence=name, alignment=alignment, input_frames=n_in, poses=len(est),
                    coverage_pct=100 * len(est) / n_in, gt_associated=len(pairs), ate_mm=float('nan'),
                    scale=float('nan'), rpe1s_trans_mm=float('nan'), rpe1s_rot_deg=float('nan'), rpe_pairs=0)
    P = np.array([est[a][:3, 3] for a, _ in pairs]).T
    Q = np.array([gt[b][:3, 3] for _, b in pairs]).T
    if alignment == 'sim3':
        s, R, t = align_sim3(P, Q)
    else:
        (R, t), s = ev.align_se3(P, Q), 1.0
    err = np.linalg.norm(s * R @ P + t - Q, axis=0)
    scaled = {}
    for k, T in est.items():
        T2 = T.copy()
        T2[:3, 3] *= s
        scaled[k] = T2
    rpe_t, rpe_r, n_rpe = ev.rpe(scaled, gt)
    return dict(sequence=name, alignment=alignment.upper(), input_frames=n_in, poses=len(est),
                coverage_pct=100 * len(est) / n_in, gt_associated=len(pairs),
                ate_mm=1000 * np.sqrt(np.mean(err ** 2)), scale=s, rpe1s_trans_mm=rpe_t, rpe1s_rot_deg=rpe_r,
                rpe_pairs=n_rpe)


def main(argv):
    kind, traj, seq = argv[1], argv[2], argv[3]
    alignment = argv[4] if len(argv) > 4 else 'se3'
    est = ev.read_poses(traj) if os.path.getsize(traj) else {}
    assert all(np.all(np.isfinite(T)) for T in est.values()), traj + ': non-finite pose'
    if kind == 'torwic':
        r = run_eval(est, torwic_gt(seq), torwic_frames(seq), seq, alignment)
    else:
        r = run_eval(est, ev.gt_of(seq), ev.input_frames(seq), seq, alignment)
    print(','.join(f'{v:.4f}' if isinstance(v, float) else str(v) for v in r.values()))


if __name__ == '__main__':
    main(sys.argv)
