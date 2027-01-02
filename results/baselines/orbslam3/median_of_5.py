#!/usr/bin/env python3
"""Median-of-5 summary of the local ORB-SLAM3 RGB-D baseline (offline; ground truth is used only here).

Every trial <dataset>/<seq>/run_<k>/ (k = 1..5, produced by ../orbslam3_build/run_trials.sh) is evaluated with the
same evaluator as every other method (../evaluate_baselines.py: 20 ms one-to-one timestamp association, SE(3)
Umeyama alignment, ATE RMSE, 1 s RPE). TUM uses CameraTrajectory.txt; TorWIC uses CameraTrajectory_largest_map.txt,
the frames of the largest Atlas map (stock SaveTrajectoryEuRoC). Coverage = poses / input frames. The Atlas map
count of a trial is the number of map initialisations ("New Map created") in its run.log, the count used for the
earlier single run.

For each sequence: the median of the 5 trials of each metric (computed independently), its min-max range, and
median_run_id, the trial whose ATE is the median, used as the representative trajectory in figures. The earlier
single run (files directly under <dataset>/<seq>/) is evaluated the same way and kept for comparison.

Writes median_of_5_trials.csv (45 rows), median_of_5_summary.csv and median_of_5_summary.json next to this file.
"""
import csv
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import evaluate_baselines as eb  # noqa: E402

TUM = ['fr1_xyz', 'fr1_desk', 'fr1_room', 'fr2_xyz', 'fr3_long_office_household']
TORWIC = ['Aisle_CCW_Run_1', 'Aisle_CCW_Run_2', 'Aisle_CW_Run_1', 'Aisle_CW_Run_2']
RUNS = range(1, 6)
METRICS = ['ate_mm', 'rpe1s_trans_mm', 'rpe1s_rot_deg', 'coverage_pct', 'maps']


def evaluate(seq, d):
    tum = seq in TUM
    traj = os.path.join(d, 'CameraTrajectory.txt' if tum else 'CameraTrajectory_largest_map.txt')
    log = open(os.path.join(d, 'run.log')).read() if os.path.exists(os.path.join(d, 'run.log')) else ''
    maps = len(re.findall(r'New Map created', log))
    if not os.path.exists(traj) or os.path.getsize(traj) == 0:
        return dict(ate_mm=float('nan'), rpe1s_trans_mm=float('nan'), rpe1s_rot_deg=float('nan'),
                    coverage_pct=0.0, poses=0, maps=maps)
    est = eb.ev.read_poses(traj)
    if tum:
        r = eb.run_eval(est, eb.ev.gt_of(seq), eb.ev.input_frames(seq), seq, 'se3')
    else:
        r = eb.run_eval(est, eb.torwic_gt(seq), eb.torwic_frames(seq), seq, 'se3')
    return dict(ate_mm=float(r['ate_mm']), rpe1s_trans_mm=float(r['rpe1s_trans_mm']),
                rpe1s_rot_deg=float(r['rpe1s_rot_deg']), coverage_pct=float(r['coverage_pct']),
                poses=int(r['poses']), maps=maps)


def main():
    trials, summary = [], {}
    for seq in TUM + TORWIC:
        ds = 'tum' if seq in TUM else 'torwic'
        base = os.path.join(HERE, ds, seq)
        rows = []
        for k in RUNS:
            d = os.path.join(base, f'run_{k}')
            if not os.path.isdir(d):
                sys.exit(f'missing trial {d}')
            r = dict(dataset=ds, sequence=seq, run=k, **evaluate(seq, d))
            rows.append(r)
            trials.append(r)
        ok = [r for r in rows if r['ate_mm'] == r['ate_mm']]  # not NaN
        s = dict(dataset=ds, sequence=seq, trials=len(rows), failed_trials=len(rows) - len(ok))
        for m in METRICS:
            v = [r[m] for r in ok] if m != 'maps' and m != 'coverage_pct' else [r[m] for r in rows]
            s[f'{m}_median'] = statistics.median(v) if v else float('nan')
            s[f'{m}_min'] = min(v) if v else float('nan')
            s[f'{m}_max'] = max(v) if v else float('nan')
        # the representative trial: the one whose ATE is the median (5 trials -> the 3rd smallest)
        ranked = sorted(ok, key=lambda r: r['ate_mm'])
        s['median_run_id'] = ranked[(len(ranked) - 1) // 2]['run'] if ranked else None
        s['initial_single_run'] = evaluate(seq, base)
        summary[seq] = s
        print(f"{seq:28s} ATE med {s['ate_mm_median']:9.2f} [{s['ate_mm_min']:.2f}-{s['ate_mm_max']:.2f}] mm  "
              f"cov med {s['coverage_pct_median']:5.1f}%  maps {s['maps_min']}-{s['maps_max']}  "
              f"median run {s['median_run_id']}  (single run: {s['initial_single_run']['ate_mm']:.2f} mm, "
              f"{s['initial_single_run']['coverage_pct']:.1f}%, {s['initial_single_run']['maps']} maps)")
    with open(os.path.join(HERE, 'median_of_5_trials.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(trials[0].keys()))
        w.writeheader()
        w.writerows(trials)
    flat = [{k: v for k, v in s.items() if k != 'initial_single_run'} for s in summary.values()]
    with open(os.path.join(HERE, 'median_of_5_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    json.dump(dict(description=__doc__.strip().split('\n')[0], units=dict(ate_mm='mm (SE(3), largest map on TorWIC)',
                   rpe1s_trans_mm='mm', rpe1s_rot_deg='deg', coverage_pct='% of input frames'),
                   sequences=summary), open(os.path.join(HERE, 'median_of_5_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
