#!/usr/bin/env python3
"""Offline evaluation of the v5 runs (never used by the estimator).

TUM: evaluate.py protocol (20 ms one-to-one association, global SE(3) ATE, 1 s RPE, coverage), loops and the
final-BA reprojection RMS read from run.log, and the common-timestamp ATE of tum_final / after_fix / v2 / v5 on the
stamps all four estimated. TorWIC: evaluate_baselines.py (SE(3) and Sim(3) ATE, 1 s RPE, coverage), estimated vs
ground-truth path length over the associated frames, keyframes / triangulated points / loops from run.log.
Usage: evaluate_v5.py   (writes diagnostics_v5/tum_v5.csv, tum_common.csv, torwic_v5.csv and prints them)
"""
import os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(RES, 'diagnostics_v2')); sys.path.insert(0, os.path.join(RES, 'baselines'))
import evaluate as ev  # noqa: E402
import evaluate_baselines as eb  # noqa: E402

TUM = ['fr1_xyz', 'fr1_desk', 'fr1_room', 'fr2_xyz', 'fr3_long_office_household']
TORWIC = ['Aisle_CCW_Run_1', 'Aisle_CCW_Run_2', 'Aisle_CW_Run_1', 'Aisle_CW_Run_2']
TRAJ = {'tum_final': lambda s: f'{RES}/tum_final/trajectories/{s}.txt',
        'after_fix': lambda s: f'{RES}/tum_final_after_fix/trajectories/{s}.txt',
        'v2': lambda s: f'{RES}/tum_final_v2/{s}/trajectory.txt',
        'v5': lambda s: f'{RES}/tum_final_v5/{s}/trajectory.txt'}


def log_info(path):
    text = open(path).read()
    rms = re.search(r'reprojection RMS ([\d.]+) -> ([\d.]+) px', text)
    loops = re.search(r'(\d+) keyframes, \d+ map points, (\d+) loops', text)
    tri = re.search(r'(\d+) points triangulated', text)
    joint = re.search(r'joint fallback (\d+) frames', text)
    rc = re.search(r'exit=(\d+)', text)
    return dict(pre_ba_rms=float(rms.group(1)) if rms else float('nan'), keyframes=int(loops.group(1)) if loops else -1,
                loops=int(loops.group(2)) if loops else -1, triangulated=int(tri.group(1)) if tri else 0,
                joint_frames=int(joint.group(1)) if joint else 0, exit=int(rc.group(1)) if rc else -1)


def finite(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith('#')]
    return all(np.isfinite(float(x)) for r in rows for x in r)


def path_length(est, gt):
    pairs = ev.associate(est, gt)
    pe = np.array([est[a][:3, 3] for a, _ in pairs]); pg = np.array([gt[b][:3, 3] for _, b in pairs])
    return np.linalg.norm(np.diff(pe, axis=0), axis=1).sum(), np.linalg.norm(np.diff(pg, axis=0), axis=1).sum()


def main():
    out = []
    rows = ['sequence,coverage_pct,poses,ate_mm,rpe1s_trans_mm,rpe1s_rot_deg,loops,keyframes,pre_final_ba_rms_px,joint_frames,triangulated,exit,finite,v2_ate_mm,v2_coverage_pct,v2_loops,v2_pre_final_ba_rms_px']
    common_rows = ['sequence,common_stamps,tum_final_mm,after_fix_mm,v2_mm,v5_mm']
    for s in TUM:
        r = ev.evaluate(TRAJ['v5'](s), s); i = log_info(f'{RES}/tum_final_v5/{s}/run.log')
        r2 = ev.evaluate(TRAJ['v2'](s), s); i2 = log_info(f'{RES}/tum_final_v2/{s}/run.log')
        rows.append(f"{s},{r['coverage_pct']:.2f},{r['poses']},{r['ate_mm']:.2f},{r['rpe1s_trans_mm']:.2f},{r['rpe1s_rot_deg']:.3f},"
                    f"{i['loops']},{i['keyframes']},{i['pre_ba_rms']:.3f},{i['joint_frames']},{i['triangulated']},{i['exit']},"
                    f"{finite(TRAJ['v5'](s))},{r2['ate_mm']:.2f},{r2['coverage_pct']:.2f},{i2['loops']},{i2['pre_ba_rms']:.3f}")
        gt = ev.gt_of(s); est = {k: ev.read_poses(f(s)) for k, f in TRAJ.items()}
        common = set.intersection(*[set(e) for e in est.values()])
        vals = [ev.ate(est[k], gt, common)[0] for k in TRAJ]
        common_rows.append(f"{s},{len(common)}," + ','.join(f'{v:.2f}' for v in vals))
    trows = ['sequence,alignment,input_frames,poses,coverage_pct,ate_mm,scale,rpe1s_trans_mm,rpe1s_rot_deg,est_path_m,gt_path_m,keyframes,triangulated,joint_frames,loops,exit,finite']
    for s in TORWIC:
        p = f'{RES}/torwic_final_v5/{s}/trajectory.txt'; est = ev.read_poses(p); gt = eb.torwic_gt(s)
        i = log_info(f'{RES}/torwic_final_v5/{s}/run.log'); le, lg = path_length(est, gt)
        for al in ('se3', 'sim3'):
            r = eb.run_eval(est, gt, eb.torwic_frames(s), s, al)
            trows.append(f"{s},{r['alignment']},{r['input_frames']},{r['poses']},{r['coverage_pct']:.2f},{r['ate_mm']:.1f},{r['scale']:.4f},"
                         f"{r['rpe1s_trans_mm']:.1f},{r['rpe1s_rot_deg']:.3f},{le:.2f},{lg:.2f},{i['keyframes']},{i['triangulated']},"
                         f"{i['joint_frames']},{i['loops']},{i['exit']},{finite(p)}")
    for name, lines in (('tum_v5.csv', rows), ('tum_common.csv', common_rows), ('torwic_v5.csv', trows)):
        open(os.path.join(HERE, name), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines)); print()


if __name__ == '__main__':
    main()
