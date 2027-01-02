#!/usr/bin/env python3
"""Offline evaluation of harness 'wide' output (raw vs refined essential) and 'bootstrap' output against TorWIC
ground truth. Ground truth is used here only."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines'))
import evaluate_baselines as b
run = 'Aisle_CCW_Run_1'
gt = b.torwic_gt(run); ts = sorted(gt); G = [gt[t] for t in ts]
def pose(vals):
    T = np.eye(4); T[:3, :3] = np.array(vals[:9], float).reshape(3, 3); T[:3, 3] = np.array(vals[9:12], float); return T
for path in sys.argv[1:]:
    rows = [l.split() for l in open(path)]
    print(os.path.basename(path), f'{len(rows)} pairs')
    for name, off in (('raw', 5), ('refined', 19)):
        rerr, derr, terr, turn_r, nscale = [], [], [], [], 0
        for r in rows:
            t, dt = int(r[0]), int(r[1])
            if r[off] != '1': continue
            Rel = np.linalg.inv(G[t]) @ G[t + dt]          # camera t+dt in camera t
            T = pose(r[off + 1:off + 13])                    # X_{t+dt} = R X_t + t_hat
            Einv = np.linalg.inv(T)
            e = b.ev.angle_deg(Rel[:3, :3].T @ Einv[:3, :3]); rerr.append(e)
            if b.ev.angle_deg(Rel[:3, :3]) > 5: turn_r.append(e)
            g = Rel[:3, 3]
            if np.linalg.norm(g) > 0.05:
                u = Einv[:3, 3] / np.linalg.norm(Einv[:3, 3])
                derr.append(np.degrees(np.arccos(np.clip(u @ g / np.linalg.norm(g), -1, 1))))
            s = float(r[off + 13])
            if s > 0:
                nscale += 1; terr.append(1000 * np.linalg.norm(Einv[:3, 3] * s - g))
        rerr, derr, terr = map(np.array, (rerr, derr, terr))
        print(f'  {name:8s} rot err deg median {np.median(rerr):.3f} p90 {np.percentile(rerr,90):.3f} | turning (>5 deg) n={len(turn_r)} median {np.median(turn_r):.3f}'
              f' | t-dir err deg median {np.median(derr):.2f} p90 {np.percentile(derr,90):.2f} | metric t err mm median {np.median(terr):.0f} (scale on {nscale}/{len(rerr)})')
