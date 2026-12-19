# Multi-sequence evaluation: TUM RGB-D (5 sequences) and TorWIC-SLAM (4 Aisle sequences)

Estimator: frozen build of `71b1126` (`scratch_pipeline`, sha256 `bb257597…c17e`). TorWIC uses the same source plus only the `--depth-scale` CLI flag (sha256 `ea2916e8…`, required for millimetre depth). No estimator code or default was changed for this evaluation. Ground truth is read only by the offline evaluator (see "Ground truth inside the odometry binary" below for the one exception found).

Machine-readable results: `summary/run_metrics.csv` (one row per run), `summary/per_sequence.csv`, `summary/paired_vs_full.csv`, full tables `summary/tables.md`, run manifest `summary/run_manifest.csv` (sequence, config, seed, status, binary sha, run directory, log, exact command). Run outputs and logs live outside Git under `~/slam_benchmarks/multi_dataset/`.

## 1. Experimental plan

| Sequence | Role | Configurations | Seeds |
|---|---|---|---|
| fr1_xyz | development: full ablation | all 9 below | 3 |
| fr1_desk, fr1_room, fr2_xyz, fr3_long_office_household | generalisation | `odometry` (baseline), `slam_full` | 3 |
| TorWIC Aisle CCW 1/2, CW 1/2 | out-of-domain | `odometry`, `slam_full` | 3 |

Targeted ablations on validation sequences are only for unexpected behaviour. The extra ablations on desk, room and fr2_xyz were run before the plan was restructured. They are valid and kept, and they turned out to answer the desk/room question (Section 5). Twenty-two deferred placeholders were never run: fr3 × 7 configs × 3 seeds, and fr1_desk `full_distortion` × 3 plus `full_no_ba_after_loop` s3. These are not needed under this plan, and they appear in the manifest as `deferred_not_run`. Totals: 134 completed runs, 0 failed.

Evaluation follows the same methodology on every sequence (`scripts/evaluate_matrix.py`):
- ATE uses SE(3) and Sim(3) Umeyama alignment.
- Rotation RMSE is measured after SE(3) alignment.
- RPE is computed over pairs 1 s apart (±0.1 s), translation and rotation.
- Every frame with ground truth is evaluated, including lost ones, which carry their held pose, so losing frames is never rewarded. `_tracked` variants and coverage are reported separately.

TUM association: |Δt| ≤ 20 ms, one-to-one, with GT interpolation over gaps ≤ 50 ms (C++ `scratch_tum_associate`, byte-identical to the reference Python).

## 2. Configurations (exact CLI arguments)

| Name | Arguments |
|---|---|
| odometry (baseline) | *(default mode: frame-to-frame PnP, no map)* |
| slam_noba_noloop | `--mode slam --no-ba --no-loop-closure` |
| slam_ba_noloop | `--mode slam --no-loop-closure` |
| slam_loop_noba | `--mode slam --no-ba` |
| **slam_full** (selected) | `--mode slam` (BA, loop closure, landmark fusion, pose graph, BA after loop) |
| full_no_fusion | `--mode slam --slam-loop-no-fusion` |
| full_no_pose_graph | `--mode slam --slam-loop-no-pose-graph` |
| full_no_ba_after_loop | `--mode slam --slam-loop-no-ba-after` |
| full_distortion | `--mode slam --distortion <dataset coefficients>` |

All runs also get `--tum-frames --tum-sequence --intrinsics --seed --out`, and TorWIC runs additionally get `--depth-scale 1000`.

## 3. fr1_xyz ablation (development sequence, 3 seeds, mean ± std)

| Config | ATE Sim(3) mm | ATE SE(3) mm | Rot ° | RPE 1 s mm / ° | Loops accepted | BA cap % |
|---|---|---|---|---|---|---|
| odometry | 55.2 ± 2.0 | 55.6 ± 2.1 | 4.80 | 43.5 / 2.21 | — | — |
| slam_noba_noloop | 40.1 ± 9.0 | 40.2 ± 9.1 | 4.95 | 24.7 / 1.52 | 0 | — |
| slam_ba_noloop | 46.8 ± 5.5 | 46.8 ± 5.5 | 7.62 | 29.6 / 1.60 | 0 | 80 |
| slam_loop_noba | 14.8 ± 0.8 | 16.8 ± 0.6 | 1.93 | 21.9 / 1.59 | 31 | — |
| **slam_full** | **13.7 ± 0.1** | **14.4 ± 0.1** | 1.97 | 21.5 / 1.33 | 46 | 81 |
| full_no_fusion | 34.5 ± 7.4 | 34.6 ± 7.4 | 5.37 | 26.5 / 1.53 | 57 | 49 |
| full_no_pose_graph | 14.5 ± 0.2 | 15.0 ± 0.3 | 2.57 | 23.6 / 1.32 | 40 | 76 |
| full_no_ba_after_loop | 14.3 ± 0.3 | 14.9 ± 0.5 | 2.13 | 22.7 / 1.33 | 44 | 92 |
| full_distortion | 11.9 ± 0.1 | 12.0 ± 0.2 | 1.54 | 18.9 / 0.97 | 47 | 75 |

The paired same-seed difference against `slam_full` has the same sign in all 3 seeds for every row (`summary/paired_vs_full.csv`).

**What matters on fr1_xyz:**
- **Loop closure with landmark fusion** is the dominant component: about −26 mm against SLAM without it. Fusion is essential: switching it off while keeping loop closure costs +20.8 mm and makes the result seed-dependent (std 7.4 mm). Loop closure without BA gets almost all the gain (+1.1 mm against full).
- **Local BA alone does not help** on this sequence. `slam_ba_noloop` is worse than `slam_noba_noloop` and has worse rotation. It contributes about 1 mm on top of loop closure.
- **Pose graph and BA-after-loop** give small but consistent gains: +0.8 and +0.6 mm when disabled, same sign in every seed. They are not essential on fr1_xyz.
- **BA hits its 15-iteration cap** in 75–92% of calls. Local BA costs about 1 ms/frame, so the cap limits accuracy per call, not runtime.

**Selected configuration: `slam_full` (the frozen default).** It is the best configuration that changes no calibration input. Every component either helps or is neutral within seed noise, and it was fixed before the validation sequences were looked at. `full_distortion` is better on fr1_xyz (−1.8 mm) and fr2_xyz (−0.6 mm). However, it is a calibration input (applying the published lens model), not an estimator component, so it is reported as a finding. Adopting it after seeing validation results would be selection on the evaluation data. fr3 images are already undistorted, so it does not apply there.

## 4. Baseline vs full SLAM on all five TUM sequences (3 seeds each)

| Sequence | Frames | Config | ATE Sim(3) mm | ATE SE(3) mm | Rot ° | RPE 1 s mm / ° | Coverage | KF / landmarks | Loops acc. / fused lm | BA cap % | ms/frame | Peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fr1_xyz (dev) | 792 | odometry | 55.2 ± 2.0 | 55.6 ± 2.1 | 4.80 | 43.5 / 2.21 | 100% | — | — | — | — | 121 |
| | | slam_full | 13.7 ± 0.1 | 14.4 ± 0.1 | 1.97 | 21.5 / 1.33 | 100% | 75 / 7214 | 46 / 802 | 81 | 730 | 102 |
| fr1_desk | 573 | odometry | 97.8 ± 31.2 | 109.2 ± 22.0 | 7.94 | 58.1 / 3.98 | 99.9% | — | — | — | — | 87 |
| | | slam_full | 193.9 ± 4.7 | 221.0 ± 7.7 | 29.50 | 233.4 / 17.90 | **75.0%** | 75 / 7410 | 8 / 94 | 71 | 1281 | 101 |
| fr1_room | 1352 | odometry | 413.7 ± 7.6 | 415.4 ± 7.4 | 15.43 | 71.8 / 3.04 | 100% | — | — | — | — | 187 |
| | | slam_full | 796.5 ± 4.7 | 796.5 ± 4.8 | 79.94 | 366.9 / 27.18 | **40.8%** | 103 / 9549 | 12 / 104 | 54 | 1792 | 137 |
| fr2_xyz | 3615 | odometry | 39.8 ± 1.9 | 40.5 ± 1.9 | 2.26 | 8.5 / 0.43 | 100% | — | — | — | — | 534 |
| | | slam_full | 7.1 ± 0.6 | 11.5 ± 0.1 | 2.07 | 4.7 / 0.33 | 100% | 123 / 17163 | 48 / 1506 | 22 | 801 | 178 |
| fr3_long_office | 2488 | odometry | 321.4 ± 3.0 | 331.8 ± 3.2 | 9.25 | 25.3 / 0.75 | 100% | — | — | — | — | 363 |
| | | slam_full | 15.0 ± 1.6 | 17.5 ± 1.4 | 0.98 | 11.5 / 0.55 | 100% | 216 / 26919 | 13 / 248 | 59 | 658 | 312 |

Notes on this table:
- "Coverage" is SLAM-reported tracking (states `init/ok/relocalised`). For odometry it is the fraction of frame pairs whose PnP succeeded.
- ATE restricted to tracked frames, for `slam_full`: desk 21.9 ± 1.0 mm, room 35.2 ± 4.3 mm, all others equal to the full figure.
- `ms/frame` is the binary's own `seconds_total / frames`, averaged over seeds. Per-stage totals are in `slam_summary.json`; tracking dominates at 460–600 ms/frame, local BA about 1 ms/frame. The binary does not record a per-frame time distribution.
- Wall times were measured with 1–22 jobs sharing a 24-core machine. The runs are single-threaded (CPU time ≈ wall time), but contention inflates them, so they are not clean throughput figures.

## 5. Targeted investigation: fr1_desk and fr1_room (full SLAM worse than baseline)

**Observation.** On both sequences `slam_full` has about twice the baseline's ATE, which is the opposite of fr1_xyz, fr2_xyz and fr3.

**Mechanism.** Established from `trajectory_states.csv`, the per-frame loss reasons in the logs, and the diagnostic runs below.
1. SLAM tracking matches each frame against the reference keyframe's local map. During the fast camera motion of fr1_desk and fr1_room, the number of map matches collapses.
2. While tracking is lost, no keyframe is inserted, so the map does not follow the camera. Recovery is only possible by relocalising against an existing keyframe.
3. fr1_desk: lost frames 162–303 (143 frames, 0–1 relocalisations).
4. fr1_room: lost frames 191–987 (797 frames), then one relocalisation.
5. Loss reasons, seed 2:
   - fr1_desk: 139 of 143 frames are "PnP: no model with ≥ 6 inliers (best 2)", 3 are pose-uncertainty rejections, 1 is a low inlier ratio.
   - fr1_room: 535 of 797 are "too few 2D–3D correspondences", 242 are "no PnP model", and only 20 are pose-uncertainty rejections. The uncertainty rejections start the loss on room (frame 191: predicted sigma 40 mm > 20 mm gate), but they are not what keeps it lost.
6. Lost frames carry the held pose, so they dominate ATE and RPE. On tracked frames alone, SLAM is accurate (desk 22 mm, room 35 mm).

**Diagnostic runs (fr1_desk, 3 seeds each, existing flags only; defaults not changed).**

| Config | Change vs default | Coverage | Lost frames | ATE Sim(3) mm (all frames) | ATE Sim(3) mm (tracked) |
|---|---|---|---|---|---|
| slam_full (default) | — (gate 0.02 m / 1.0°, kf fraction 0.6) | 75.0% | 142–144 | 193.9 ± 4.7 | 21.6 |
| diag_gate_relaxed | `--slam-pnp-max-std-t 0.05 --slam-pnp-max-std-r-deg 2.5` | 75.1% | 141–143 | 191.5 ± 9.2 | 22.0 |
| diag_gate_off | both set to 0 (gate disabled) | 75.2% | 139–143 | 194.1 ± 12.5 | 34.5 |
| diag_kf_dense | `--slam-kf-min-tracked-fraction 0.8` | 75.9% | 135–139 | 186.2 ± 3.0 | 24.0 |
| diag_gate_relaxed_kf_dense | both changes | 76.1% | 133–139 | 184.0 ± 5.6 | 24.1 |

None of the four configurations fixes the tracking loss.
- **Gate:** disabling the pose-uncertainty gate changes coverage by +0.2 percentage points. The gate is not the cause.
- **Denser keyframes:** about 3 more keyframes recover 4–9 frames, which is within the run-to-run spread of the ATE.
- **fr1_xyz check:** because no configuration improves tracking, the "check fr1_xyz is not damaged" step and the COLMAP comparison of a diagnostic configuration did not apply, and none was run.
- **Conclusion:** the loss is a map-matching failure under fast motion, not a threshold effect. No existing flag addresses it. The default configuration is unchanged.

**Ruling out BA, loop closure, fusion and pose graph.** The ablations that already existed answer this. Coverage is identical (75.0–75.2% on desk, 40.6–40.8% on room) in all eight SLAM configurations, including `slam_noba_noloop`, and so is the first lost frame (desk 158, room 189–191). The failure happens in SLAM-mode tracking and keyframe policy, before any back-end component acts. None of the paired ablation differences on desk or room exceeds the seed spread enough to matter (all ≤ 13 mm against a 190–800 mm error).

**Why the baseline does not suffer.** Odometry chains frame-to-frame PnP and accepts any pair whose RANSAC succeeds (99.9–100% of pairs). It never stops tracking; it drifts instead. In this regime drift is cheaper than holding a stale pose for hundreds of frames.


## 6. TorWIC-SLAM Jun23, right camera (4 Aisle sequences, 3 seeds each)

Integrity and conventions are in `torwic/TORWIC_CALIBRATION_AND_FRAMES.md` and `summary/dataset_validation.md`:
- All 4318 RGB-depth pairs decode and pair by index, with one ground-truth pose at each frame time exactly.
- Frame chain: `T_world_cam = T_world_os · T_os_cam`, verified from the data and by an independent NumPy check (< 1e-9 m).
- The IMU was parsed and checked only as a reference, never fused.

| Sequence | Path / duration | slam_full coverage | odometry PnP success | odometry ATE SE(3), 3 seeds | odometry Sim(3) scale |
|---|---|---|---|---|---|
| Aisle_CCW_Run_1 | 80.9 m / 106 s | 0% | 37% | 10.0–10.8 m | 0.93–1.37 |
| Aisle_CCW_Run_2 | 80.7 m / 115 s | 0% | 38% | 10.0–10.2 m | 0.80–0.99 |
| Aisle_CW_Run_1 | 79.8 m / 104 s | 0% | 36% | 10.0–10.5 m | 1.05–1.21 |
| Aisle_CW_Run_2 | 79.1 m / 106 s | 0% | 34% | 7.9–11.1 m | 0.64–1.54 |

**None of the four TorWIC sequences can be evaluated reliably with this estimator.**
- `slam_full` never tracks after initialisation (1 keyframe, 0 relocalisations). Its 11–12 m ATE is that of a stationary pose, and Sim(3) is undefined.
- Odometry fails on about two thirds of frame pairs, its ATE is comparable to the scene size (about 30 × 15 m), and its scale is not reproducible across seeds.
- Cause: registered depth is valid only up to about 4 m, mostly on the floor, and 50% of pixels have no depth. About 94% of detected keypoints lie on distant shelving with no depth, so only a handful of 3D–2D correspondences exist per frame.
- This is a real limitation of an RGB-D front end that needs depth at every keypoint. No parameter was tuned against it.

## 7. Ground truth inside the odometry binary (defect found and reported; not changed)

Odometry mode anchors the trajectory as `T_wc[0] = T_gt[0]` (`apps/pipeline_main.cpp`, `AccumulateTrajectory(Twc_gt[0], …)`).
- **Effect on results:** every relative pose is estimated without ground truth, and the anchor is a gauge that SE(3)/Sim(3) alignment removes. ATE and RPE are therefore unaffected wherever frame 0 has ground truth.
- **Sequences without frame-0 ground truth:** on fr3, frame 0 has no ground truth, so the binary wrote an all-NaN odometry trajectory.
- **Workaround in the evaluator (no C++ change):** it rebuilds that trajectory from the ground-truth-free relative poses in `pairs.csv` with the binary's own accumulation rule and an identity anchor. Checked against the binary on the 12 TUM runs with a finite anchor, the maximum difference is 2.8e-6 m and 0.012° (print rounding). Rebuilt rows are flagged `trajectory_source = rebuilt_from_pairs_csv`.
- **Timestamps:** odometry `trajectory.txt` writes frame indices as timestamps, so the evaluator maps them to `t_rgb` by index.
- **Suggested fix (not applied):** anchor at identity and write `t_rgb`.

## 8. Limitations

- **Number of seeds:** three seeds per cell. The std values describe RANSAC and seed variability, not a confidence interval over scenes.
- **fr1_xyz is not held out:** it informed the defaults. Generalisation claims rest on desk, room, fr2_xyz and fr3 only.
- **Timing:** measured under machine contention (see Section 4).
- **BA iteration cap:** BA reaches its cap in 22–81% of calls. Whether a larger cap helps was not investigated, so as not to tune.
- **Lens distortion:** not applied in the default configuration (TUM fr1/fr2, TorWIC raw images). The `full_distortion` rows quantify the effect on TUM.
- **TorWIC ground truth:** it comes from LiDAR scan alignment, not motion capture. That is irrelevant here, because no estimate was accurate enough to be limited by it.

## 9. Conclusion on generalisation

- **Where tracking holds,** full SLAM generalises: it beats the odometry baseline by 4× on fr1_xyz and 5.6× on fr2_xyz (Sim(3) ATE) and by about 20× on fr3_long_office_household (15 mm vs 321 mm Sim(3)), with 100% coverage and seed std ≤ 1.6 mm.
- **On fast-motion sequences (fr1_desk, fr1_room)** SLAM-mode tracking loses the map and stays lost for 143 and 797 frames, so full SLAM is about 2× worse than the drifting baseline. No back-end component changes this.
- **On the TorWIC warehouse sequences** the depth-limited front end cannot track at all.
- The system's accuracy is therefore bounded by tracking robustness, not by the optimisation back end. The open items are map matching and recovery during fast motion (the uncertainty gate and the keyframe threshold were ruled out by the diagnostic runs), plus a fallback for keypoints without depth.
