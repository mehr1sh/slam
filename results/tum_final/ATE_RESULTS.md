# TUM RGB-D: ATE of the simplified RGB-D SLAM (2026-12-27)

One run per sequence of `build/rgbd_slam` (Release) with the default `Config`. All sequences used the same
parameters. There were no seeds to vary, no tuning and no source changes.

## Method

- **Input.** RGB and depth images from the original TUM sequences in `~/datasets/tum/`. Associations were made from
  `rgb.txt` and `depth.txt` only, with the TUM `associate.py` rule (one-to-one closest timestamps, |dt| ≤ 20 ms).
  Ground truth was not read for this, and it never enters the estimator. The association counts equal those of the
  existing files in `~/datasets/tum/processed/`.
- **Calibration** (`calibration/`), fx fy cx cy with depth scale 5000:
  - fr1: 517.3 516.5 318.6 255.3
  - fr2: 520.9 521.0 325.1 249.7
  - fr3: 535.4 539.2 320.1 247.6

  Lens distortion is not modelled.
- **ATE (offline).** Each pose in `trajectory.txt` is matched to the closest ground-truth timestamp (|dt| ≤ 20 ms,
  one-to-one). The trajectory is aligned with a rigid SE(3) transform (Horn/Umeyama, **no scale**), and the result is
  the RMSE of the translation residuals in mm. All finite poses in the file are used; no frames are trimmed.
- **Tracked frames.** Every frame written to `trajectory.txt`: states initial, tracked and relocalised. Lost frames are
  not written, so the ATE covers only the tracked frames. Coverage = tracked / associated input frames.

## Results

| Sequence | Input frames | Tracked | Coverage | Lost | GT-associated poses | ATE RMSE (mm) | Run time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fr1_xyz | 792 | 792 | 100.0 % | 0 | 790 | 46.8 | 310 |
| fr1_desk | 573 | 439 | 76.6 % | 134 | 439 | 33.9 | 337 |
| fr1_room | 1352 | 550 | 40.7 % | 802 | 550 | 35.0 | 1061 |
| fr2_xyz | 3615 | 3615 | 100.0 % | 0 | 3615 | 12.0 | 1364 |
| fr3_long_office_household | 2488 | 2488 | 100.0 % | 0 | 2486 | 51.2 | 988 |

All five runs exited with code 0, and every written pose is finite.

## Tracking failures

- **fr1_desk.** Tracking was lost at frame 160 and briefly relocalised at frame 162. Apart from frames 164, 295 and 296, it stayed
  lost through frame 297 (PnP: "no model with 6 inliers" or "poorly constrained pose"). After that it tracked
  against the reference keyframe again.
- **fr1_room.** Tracking was lost at frame 189 ("poorly constrained pose") and stayed lost until frame 991, when it
  relocalised against keyframe 4.
- **ATE on the partial runs is not comparable** with the full-coverage sequences. For fr1_desk and fr1_room it
  covers only the 77 % and 41 % of frames that were tracked; the lost frames are excluded, not penalised.

## Files

- `trajectories/<sequence>.txt`: estimated trajectories in TUM format (camera to world; lost frames omitted).
- `summary.csv`: the table above, plus keyframe and loop counts.
- `logs/<sequence>.log`: the first and last lines of each run, plus every LOST, relocalisation and loop-closure line.
