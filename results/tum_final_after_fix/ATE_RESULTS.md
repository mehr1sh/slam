# TUM RGB-D: ATE after the diagnosis fixes (2026-12-27)

One run per sequence of `build/rgbd_slam` (Release) with the default `Config`, the same for all five sequences. No
seeds, sweeps or per-sequence settings. The fixes are described in `DIAGNOSIS.md`. The before-fix baseline is kept
unchanged in `results/tum_final/`.

## Method (identical to the baseline)

- **Associations** from `rgb.txt` and `depth.txt` only (TUM `associate.py` rule, one-to-one, |dt| ≤ 20 ms); same
  frame counts as the baseline. Ground truth never enters the estimator.
- **Calibration** (`calibration/`): official TUM RGB intrinsics, now with the official lens distortion
  `k1 k2 p1 p2 k3` for Freiburg 1 (0.2624 −0.9531 −0.0054 0.0026 1.1633) and Freiburg 2
  (0.2312 −0.7849 −0.0033 −0.0001 0.9172). Freiburg 3 images are already undistorted (zero distortion). Depth
  scale 5000. This is camera calibration, not per-sequence tuning.
- **ATE (offline)**: the same script as the baseline (it reproduces every baseline number). Closest ground-truth
  timestamp within 20 ms, one-to-one; rigid SE(3) alignment (Horn/Umeyama, **no scale**); RMSE of translation in mm.
- **Coverage** = poses written to `trajectory.txt` / associated input frames. Lost frames would be omitted, but
  there were none.

## Results

| Sequence | Input | Tracked | Coverage | Lost | GT-associated poses | ATE RMSE (mm) | Loop corrections | Keyframes | Run time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fr1_xyz | 792 | 792 | 100.0 % | 0 | 790 | 15.0 | 46 | 71 | 318 |
| fr1_desk | 573 | 573 | 100.0 % | 0 | 573 | 25.5 | 13 | 98 | 278 |
| fr1_room | 1352 | 1352 | 100.0 % | 0 | 1352 | 64.6 | 21 | 214 | 622 |
| fr2_xyz | 3615 | 3615 | 100.0 % | 0 | 3615 | 9.5 | 55 | 123 | 1391 |
| fr3_long_office_household | 2488 | 2488 | 100.0 % | 0 | 2486 | 19.5 | 16 | 217 | 1019 |

- All five runs exited with code 0. Every pose is finite. No relocalisations were needed, and there are no
  tracking-loss intervals.
- **Loop corrections** count accepted loop constraints. Each one passed geometric verification, was added to the
  pose graph, was optimised and was fused into the map; at most one is accepted per new keyframe.
- **Offline plausibility check against ground truth:** in all 151 accepted loops, the two keyframes are at most
  0.91 m apart and their viewing directions differ by at most 35°, so no loop links two different places.

## Comparison with the baseline

| Sequence | Baseline coverage | New coverage | Baseline ATE (mm) | New ATE (mm) | Loop corrections (before → after) |
|---|---:|---:|---:|---:|---:|
| fr1_xyz | 100.0 % | 100.0 % | 46.8 | 15.0 | 57 → 46 |
| fr1_desk | 76.6 % | 100.0 % | 33.9 (tracked frames only) | 25.5 | 17 → 13 |
| fr1_room | 40.7 % | 100.0 % | 35.0 (tracked frames only) | 64.6 | 22 → 21 |
| fr2_xyz | 100.0 % | 100.0 % | 12.0 | 9.5 | 89 → 55 |
| fr3_long_office_household | 100.0 % | 100.0 % | 51.2 | 19.5 | 33 → 16 |

Baseline loss intervals (from `results/tum_final/logs`): fr1_desk lost 160–297 (apart from short recoveries at
162, 164, 295 and 296), and fr1_room lost 189–990.

**fr1_room is not an improvement in ATE terms.** The baseline 35.0 mm covered only the first 189 frames and the
last 361 frames. The new 64.6 mm covers the whole room traversal. Over frames 110–991 only one loop closes, so
drift builds up across the room (mean error 50–92 mm per 150-frame block) until the closures from frame 992 on.
The two numbers cannot be compared directly.

## Files

- `trajectories/<sequence>.txt`: TUM format, camera to world.
- `summary.csv`: the table above, plus loss intervals (none).
- `logs/<sequence>.log`: the first and last 3 lines of each run, plus every LOST, relocalisation and loop-closure
  line.
- `DIAGNOSIS.md`: the issues found and the fix for each.
