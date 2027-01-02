#!/usr/bin/env python3
"""Offline evaluation of harness 'pairs' output against TorWIC ground truth (never used by any estimator)."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines'))
import evaluate_baselines as b

run, path = sys.argv[1], sys.argv[2]
gt = b.torwic_gt(run); ts = sorted(gt); G = [gt[t] for t in ts]
rows = [l.split() for l in open(path)]
rows = {int(r[0]): r for r in rows}
N = len(ts)
def T_of(r):
    T = np.eye(4); T[:3, :3] = np.array([float(x) for x in r[5:14]]).reshape(3, 3); T[:3, 3] = [float(x) for x in r[14:17]]
    return T
matches = np.array([int(rows[t][1]) for t in range(N - 1)]); inl = np.array([int(rows[t][2]) for t in range(N - 1)])
mode = [rows[t][3] for t in range(N - 1)]
gt_rot = np.array([b.ev.angle_deg((np.linalg.inv(G[t]) @ G[t + 1])[:3, :3]) for t in range(N - 1)])
gt_tr = np.array([np.linalg.norm((np.linalg.inv(G[t]) @ G[t + 1])[:3, 3]) for t in range(N - 1)])
def stats(v): return f'min {v.min()} p10 {int(np.percentile(v,10))} median {int(np.median(v))}'
print(f'{run}: {N-1} pairs | modes: ' + ', '.join(f'{m} {mode.count(m)}' for m in sorted(set(mode))))
print('  2D-2D matches  all:', stats(matches), '| E inliers all:', stats(inl))
for a, c in [(30, 45), (48, 60)]:
    print(f'  frames {a}-{c}: matches {stats(matches[a:c+1])}, inliers {stats(inl[a:c+1])}')
turn = gt_rot > 1.5
print(f'  turning pairs (GT > 1.5 deg/frame, n={turn.sum()}): matches {stats(matches[turn])}, inliers {stats(inl[turn])}')
rerr, terr, derr = [], [], []
for t in range(N - 1):
    Rel = np.linalg.inv(G[t]) @ G[t + 1]
    E = np.linalg.inv(T_of(rows[t]))  # estimate: camera t+1 in camera t
    rerr.append(b.ev.angle_deg(Rel[:3, :3].T @ E[:3, :3]))
    if mode[t] == 'essential':
        terr.append(1000 * np.linalg.norm(E[:3, 3] - Rel[:3, 3]))
    if mode[t] in ('essential', 'noscale') and gt_tr[t] > 0.02:
        u = E[:3, 3] / np.linalg.norm(E[:3, 3]); g = Rel[:3, 3] / gt_tr[t]
        derr.append(np.degrees(np.arccos(np.clip(u @ g, -1, 1))))
rerr, terr, derr = map(np.array, (rerr, terr, derr))
print(f'  pair rotation error deg: median {np.median(rerr):.3f} p90 {np.percentile(rerr,90):.3f} max {rerr.max():.2f} (turning pairs median {np.median(rerr[turn]):.3f})')
print(f'  pair translation error mm (metric pairs n={len(terr)}): median {np.median(terr):.1f} p90 {np.percentile(terr,90):.1f} | GT step median {1000*np.median(gt_tr):.1f} mm')
print(f'  translation direction error deg (moving pairs n={len(derr)}): median {np.median(derr):.2f} p90 {np.percentile(derr,90):.2f}')
# Open-loop integration; a 'noscale' pair reuses the last metric step length along its own direction.
Twc = [np.eye(4)]; last = 0.0; metric = 0
for t in range(N - 1):
    E = np.linalg.inv(T_of(rows[t]))
    if mode[t] == 'essential': last = np.linalg.norm(E[:3, 3]); metric += 1
    elif mode[t] == 'rotation': metric += 1
    elif mode[t] == 'noscale': E[:3, 3] = E[:3, 3] / max(np.linalg.norm(E[:3, 3]), 1e-12) * last
    Twc.append(Twc[-1] @ E)
est = {ts[i]: Twc[i] for i in range(N)}
r3 = b.run_eval(est, gt, N, run, 'se3'); s3 = b.run_eval(est, gt, N, run, 'sim3')
path_len = sum(np.linalg.norm(Twc[i+1][:3,3]-Twc[i][:3,3]) for i in range(N-1)); gt_len = sum(gt_tr)
print(f'  open loop: pose every frame (no tracking loss); pairs with metric motion {metric}/{N-1} ({100*metric/(N-1):.1f}%)')
print(f'  open loop ATE SE(3) {r3["ate_mm"]/1000:.2f} m | Sim(3) {s3["ate_mm"]/1000:.2f} m (scale {s3["scale"]:.3f}) | 1 s RPE {r3["rpe1s_trans_mm"]:.0f} mm / {r3["rpe1s_rot_deg"]:.2f} deg | path {path_len:.1f} m vs GT {gt_len:.1f} m')
gR = [np.linalg.inv(G[0]) @ g for g in G]
yaw_est = np.degrees(np.arccos(np.clip((np.trace(Twc[-1][:3,:3])-1)/2,-1,1))); yaw_gt = np.degrees(np.arccos(np.clip((np.trace(gR[-1][:3,:3])-1)/2,-1,1)))
print(f'  final heading error: {b.ev.angle_deg(gR[-1][:3,:3].T @ Twc[-1][:3,:3]):.1f} deg; total GT rotation {gt_rot.sum():.0f} deg')
