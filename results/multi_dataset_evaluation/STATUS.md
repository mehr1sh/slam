# Status (2026-12-19)

## TUM matrices: paused
- The frozen binary path is a stub that exits with code 75; the real binary is `scratch_pipeline.real` (sha bb257597…c17e).
- No `scratch_pipeline.real` process is running, and no completed run has been modified.

| Sequence | Done (rc 0) | Deferred placeholders (rc 75) | Not started |
|---|---|---|---|
| fr1_xyz | 27/27 | 0 | 0 |
| fr1_room | 27/27 | 0 | 0 |
| fr1_desk | 16/27 | 4 | 7 |
| fr2_xyz | 20/27 | 0 | 7 |
| fr3_long_office_household | 0/27 | 0 | 27 |

- To resume, follow `RESUME.md`: restore the binary, then rerun `run_matrix.py`. Runs with rc 0 are skipped, and rc 75 placeholders are rerun in place.

## TorWIC (Jun23, right camera)
- Aisle_CCW_Run_1: 1066 RGB and 1066 depth images, all decoded; 1066 GT poses exactly at the frame times; 22003 IMU samples; about 1.4 GB. The adapter output was checked independently.
- Aisle_CCW_Run_2: 1156 RGB and 1156 depth images downloaded; validation pending.
- Aisle_CW_Run_1 and Aisle_CW_Run_2: downloads in progress.
- 60-frame smoke test on Aisle_CCW_Run_1: 59 of 60 frames lost.
  - Cause: depth is valid only up to about 4 m, mostly on the floor, while 94% of keypoints are on distant shelving with no depth.
  - Nothing was tuned.
- IMU vs GT check: yaw-rate correlation is 0.91 at zero offset and 0.94 at a best offset of −0.06 s. The IMU is used as a reference only.

## Restructured plan (latest request)
- **fr1_xyz (development):** the ablation matrix is complete, 9 configs × 3 seeds (27 runs). No new runs are needed.
- **Baseline (`odometry`) and full SLAM (`slam_full`) on desk, room, fr2_xyz and fr3:** 3 seeds each.
  - Everything is done except fr3 `slam_full`.
  - The initial batch, seed 12345, is running; seeds 2 and 3 follow if it checks out.
- **Existing extra ablations on desk, room and fr2_xyz:** these runs are valid and kept. They are reported as already-run results, not as targeted ablations.
- The remaining deferred placeholders are not needed under this plan and are left untouched:
  - fr3: 7 configs × 3 seeds;
  - fr1_desk: `full_distortion` × 3 and `full_no_ba_after_loop` s3.
- **Defect found in the odometry binary:** it anchors `T_wc[0]` on frame 0's ground-truth pose.
  - On fr3, frame 0 has no ground truth, so the whole trajectory is NaN.
  - No C++ change was made. The evaluator rebuilds that trajectory from the ground-truth-free relative poses in `pairs.csv`, validated to 2.8e-6 m on 12 runs.
  - On the other sequences the anchor is only a gauge, which alignment removes.
- **Evaluator fix:** odometry `trajectory.txt` uses frame indices as timestamps, so these runs are now matched by frame index.
- **Finding:** on fr1_desk and fr1_room, `slam_full` is worse than `odometry`.
  - SLAM-mode tracking loss: desk frames 162–303; room frames 191–987, recovered by a single relocalisation.
  - Cause: the PnP pose-uncertainty check rejects poses during fast motion, and no keyframe is created while tracking is lost.
  - The same happens with BA and loop closure disabled.

## TorWIC full runs (24/24 finished, rc 0)
None of the four sequences can be evaluated reliably with the frozen estimator.
- **slam_full:** tracks 0 frames after initialisation on every sequence and seed. There is a single keyframe and no relocalisation, so the pose stays at frame 0.
  - SE(3) ATE of 11.2–11.8 m is the error of a stationary pose.
  - Sim(3) is undefined, because a constant pose has nothing to align.
- **odometry:** PnP succeeds on only 34–38% of frame pairs.
  - SE(3) ATE is 7.9–11.1 m on loops of about 80 m (extent about 30 × 15 m, about 110 s).
  - The Sim(3) scale varies from 0.64 to 1.54 between seeds.
  - These errors are as large as the scene and the scale is not reproducible, so it is not a usable trajectory.
- **Cause, consistent with the smoke test:** in warehouse aisles the registered depth is valid only up to about 4 m, so very few keypoints have depth. Nothing was tuned.

## Complete (restructured plan)
- **Runs:** all planned runs are finished: 134 complete, 0 failed, 22 deferred placeholders intentionally not run.
- **Binary:** the frozen binary has been restored at `scratch_pipeline` (sha bb257597…). The stub is kept as `scratch_pipeline.pause_stub`.
- **Report:** `MULTI_DATASET_EVALUATION.md`.
- **Data files:** `summary/run_metrics.csv`, `summary/run_manifest.csv` and `summary/tables.md`.
