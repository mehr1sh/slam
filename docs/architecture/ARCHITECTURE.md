# Architecture

This is the authoritative description of what the repository implements and how the parts fit together. It is
written from the code and the CMake files. Where it disagrees with the code, the code is the authority.

- Build and run commands: [`COMMANDS.md`](../../COMMANDS.md).
- Benchmarks and their status: [`docs/BENCHMARKS.md`](../BENCHMARKS.md).

The detailed references below go deeper than this document and are not repeated here:

| Document | Depth |
|---|---|
| [`DATA_FLOW.md`](DATA_FLOW.md) | one frame pair through the odometry front end, step by step, with line references |
| [`COORDINATE_CONVENTIONS.md`](COORDINATE_CONVENTIONS.md) | every symbol, axis, pixel and file-format convention; §13 covers the SLAM back end |
| [`MODULE_REFERENCE.md`](MODULE_REFERENCE.md) | per-target headers, functions, tests and the full CMake dependency graph |
| [`LEARNING_PATH.md`](LEARNING_PATH.md) | a reading order for new contributors |
| [`../components/pipeline.md`](../components/pipeline.md) | why the production front end is configured as it is (T0), depth edges, descriptor bias |

---

## 1. What is implemented

| Capability | Entry point | Library | Status |
|---|---|---|---|
| **RGB-D visual odometry** (frame to frame) | `scratch_pipeline` (default `--mode odometry`) | `scratch_core`, `feature_core` | production; regression-locked |
| **Keyframe RGB-D SLAM** (map, local BA, place recognition, loop closure, pose graph) | `scratch_pipeline --mode slam` | `scratch_slam` | working and tested; BA does not yet help on real data (§11) |
| **Dense reconstruction** from a finished trajectory | `scratch_reconstruct` | `scratch_recon` | working; never estimates poses |
| **Cloud comparison** (accuracy/completeness, capped Chamfer) | `scratch_cloud_compare` | `scratch_cloud_eval` | evaluation only |
| Regression and multi-seed experiment harness | `scratch_baseline`, `scratch_experiments` | `scratch_baseline_lib`, `scratch_experiment_lib` | evaluation |
| OpenCV/g2o reference pipeline, ICP experiments, ORB benchmarks | `reference/`, `experiments/` | OpenCV, g2o, Sophus | not production; built only with `SLAM_WITH_OPENCV=ON` |
| Analysis, figures, dashboard, Blender scenes | `tools/`, `visualization/` | Python, Blender | read C++ outputs; never estimate geometry |

All production code (`include/slam/`, `src/`, `apps/`) is C++17 on Eigen and the standard library. It decodes PNG
itself and contains no OpenCV call.

**Not implemented:**
- Sim(3) or monocular operation.
- An IMU.
- A real-time or online camera interface; programs run offline over image files.
- Dense tracking (ICP) in production.
- Map save/load.
- Multi-session maps.

## 2. Source layout

```text
include/slam/
  features/     FAST, orientation, rotated BRIEF, matchers, pyramid, multiscale        (feature_core)
  geometry/     fundamental.hpp (header only)
  pipeline/     PNG, front end, projection + lens distortion, PnP, essential, RANSAC,
                LM refinement, pose-validity gate, per-pair ProcessPair                 (scratch_core)
  slam/         SE(3), map, tracking, bundle adjustment, pose graph, place
                recognition, loop closure, SLAM driver, output writers                  (scratch_slam)
  recon/        dense voxel fusion, cloud comparison                                    (scratch_recon, scratch_cloud_eval)
  evaluation/   regression/experiment harness                                           (scratch_*_lib)
src/            the same modules, one .cpp per header
apps/           pipeline_main.cpp (scratch_pipeline), reconstruct_main.cpp, cloud_compare_main.cpp,
                baseline_main.cpp, experiments_main.cpp, feature_audit.cpp, milestones/
tests/          unit/ (features), pipeline/ (front end, PnP, RANSAC, harness), slam/, recon/, fixtures/ (frozen)
```

Headers are included from the `include/` root (`#include "slam/slam/map.hpp"`). Two exceptions:
- `scratch_core` also exports `include/slam/pipeline`, so pipeline headers are included by bare name (`"projection.hpp"`).
- `feature_core` exports `include/slam` (`"features/fast.hpp"`, `"geometry/fundamental.hpp"`).

Every C++ symbol is in namespace `scratch` (features: `scratch::features`).

## 3. Data flow

```mermaid
graph LR
  IMG["RGB + depth PNGs<br/>(Bunny dir or TUM frames.csv)"] --> FE["front end<br/>FAST/Harris, rotated BRIEF,<br/>mutual+ratio matching"]
  FE --> ODO["odometry: ProcessPair<br/>PnP-RANSAC + LM per pair"]
  ODO --> ACC["AccumulateTrajectory<br/>(chained T_wc)"]
  FE --> TRK["SLAM tracking<br/>frame vs reference keyframe + map"]
  TRK --> KF["keyframe decision<br/>→ new landmarks"]
  KF --> BA["local BA<br/>(window 8)"]
  KF --> PR["place recognition<br/>(LSH bag of binary words)"]
  PR --> LC["loop verification<br/>PnP + 3D-3D + reverse PnP"]
  LC --> PG["SE(3) pose graph<br/>→ keyframe + landmark correction"]
  PG --> BA
  ACC --> OUT1["trajectory.txt / .csv, pairs.csv"]
  BA --> OUT2["trajectory.txt, keyframes.txt,<br/>landmarks.ply, loops.csv, logs"]
  OUT1 --> REC["scratch_reconstruct<br/>(dense fusion)"]
  OUT2 --> REC
  OUT1 --> EVAL["evaluation<br/>(after estimation; GT only here)"]
  OUT2 --> EVAL
```

**Odometry** (`apps/pipeline_main.cpp`, `src/pipeline/pipeline.cpp:ProcessPair`) works on each consecutive pair i → i+1:
1. Extract features in both frames.
2. Match them.
3. Back-project frame i's keypoints with its depth.
4. Estimate T_{i+1←i} by RANSAC over 6-point DLT PnP.
5. Refine with Levenberg–Marquardt on SE(3) (Huber loss).
6. Re-select inliers and refine again.
7. Chain the poses: T_wc[k+1] = T_wc[k] · T_{k+1←k}⁻¹. A pair that fails holds the previous pose.

[`DATA_FLOW.md`](DATA_FLOW.md) walks through this step by step.

**SLAM** (`src/slam/slam_system.cpp:RunSlam`) works on each frame:
1. Track it against its reference keyframe (§7.2).
2. Possibly promote it to a keyframe, which creates landmarks.
3. On a new keyframe, run local BA, then query place recognition and verify loop candidates.
4. For each accepted loop, add an edge, optimise the pose graph, correct keyframes and landmarks, fuse landmarks and run a local BA.

After the last frame, an optional final BA runs over all keyframes. Every frame's output pose is
`Twc_kf(ref) · T_ref_c`, so non-keyframes follow every keyframe correction.

**Reconstruction** runs after estimation (§8). **Evaluation** runs after both and is the only stage that reads ground
truth (§9).

## 4. Coordinate conventions (summary)

- A `Pose{R, t}` maps frame a to frame b: X_b = R·X_a + t (`include/slam/slam/se3.hpp`).
- **`Twc`** is camera to world, and **`Tcw = Twc⁻¹`**. Camera axes: x right, y down, z forward.
- **Pixels:** origin at the centre of the top-left pixel, u to the right, v down.
- **Projection:** u = fx·X/Z + cx.
- **Odometry pair estimates** are T_{i+1←i}. The trajectory is T_wc, with frame 0 at the first ground-truth pose (a display
  anchor only; aligned metrics are unaffected).
- **SLAM:**
  - Keyframe 0 is the identity. No ground truth is read.
  - `FrameRecord::T_ref_c` maps the current camera into its reference keyframe, and `FrameTwc = Twc_ref · T_ref_c`.
  - PnP returns T_{cur←ref}. A new keyframe gets Twc = Twc_ref · T_{cur←ref}⁻¹.
  - Landmarks are world points. Tracking moves them into the camera with Tcw.
- **Pose-graph edges** store T_ij = Twc_i⁻¹·Twc_j, with residual Log(T_ij⁻¹·Twc_i⁻¹·Twc_j) and right perturbation Twc·Exp(δ).
  - For loop edges, i is the candidate and j the query, and the measurement is T_{cand←query}.
- **BA** optimises Tcw with a left update, Exp(δ)·Tcw, and writes back Twc.
- **Trajectory files:** TUM format `ts tx ty tz qx qy qz qw` of Twc (quaternion scalar last).

The SLAM conventions above were checked numerically during the 2026-12 audit: composition, inverse, exp/log, PnP
direction and quaternion order agree to about 1e-15. The details are in [`COORDINATE_CONVENTIONS.md`](COORDINATE_CONVENTIONS.md).

## 5. Camera model and calibration

- **Intrinsics** are pinhole fx, fy, cx, cy:
  - **Bunny:** read from `data/synthetic_bunny/intrinsics.txt`.
  - **TUM:** must be passed with `--intrinsics`. Every recorded TUM run uses the fr1 calibration
    `517.3,516.5,318.6,255.3`.
- **Depth:**
  - Scale: raw / 5000 metres (`include/slam/pipeline/frontend.hpp`); raw 0 means invalid.
  - TUM depth is registered to the RGB camera, so depth is looked up at the RGB keypoint's pixel.
  - The 1.035 fr1 depth correction mentioned in `apps/pipeline_main.cpp` is **not** applied.
- **Lens distortion** is opt-in: `--distortion k1,k2,p1,p2,k3`, in OpenCV/ROS order, using the Brown–Conrady model
  (`src/pipeline/lens_distortion.cpp`). fr1 values: `0.2624,-0.9531,-0.0054,0.0026,1.1633`.
  - Keypoints are undistorted once. Projection, RANSAC, LM and BA then all work in undistorted pinhole coordinates.
  - Depth is still read at the raw (distorted) pixel, which matches the registered depth raster.
  - With zero coefficients the path is bit-identical to the pinhole model.
  - By default distortion is off: the production results ignore it. On fr1_xyz, turning it on changes the median reprojection error by about 0.04 px.
- **Depth-edge rejection:** a keypoint is rejected when the max − min of its 3×3 depth window exceeds 12 mm (T0), or when the window contains an invalid pixel.

## 6. Odometry: the production configuration (T0)

`scratch_pipeline` applies `ApplyImprovedDefaults` (`src/pipeline/pipeline.cpp`) on top of `PipelineParams{}`:

| Setting | T0 (default) | `PipelineParams{}` (`--legacy`, L0) |
|---|---|---|
| Detection | FAST threshold 10, Harris ranking, 1400 features over 8 levels × 1.2 | FAST 20, 500 per level |
| Matching | mutual nearest neighbour + ratio 0.87 | NN + `max(2 d_min, 30)` |
| Depth edges | rejected above 12 mm | off |
| PnP RANSAC | 650 iterations, 3 px, seed 12345 | 300 iterations, 8 px |
| Refinement | LM, Huber 2 px, then inlier re-selection and a second refinement | least squares, no re-selection |
| Pose-validity gate | off (`--pose-gate` enables it) | off |

Alternatives kept in the code:
- `--stage2-frontend` (M0).
- `--ranked-matcher` (`MatchRanked`).
- The FAST per-cell fallback.
- A switch for each T0 component, for ablations.

The catalogue of named configurations used by `scratch_experiments` is `ApplyIntegrationConfig` (`src/evaluation/experiment.cpp`).
The regression lock `scratch_baseline` runs main's Stage-2 configuration with the gate on, not T0.

## 7. SLAM back end (`scratch_slam`, `src/slam/`)

### 7.1 Map and landmarks (`map.hpp`)

- **`Map`** holds keyframes, landmarks, per-frame records, odometry edges and loop edges.
- **A keyframe** stores:
  - its `Twc`;
  - undistorted keypoints, descriptors and per-keypoint depth (bilinear);
  - the observation index keypoint → landmark;
  - its place-recognition vector.
- **A landmark** is a world point `Xw` with its observations (keyframe, keypoint), a descriptor and a reference keyframe.
  - A keypoint can be bound to at most one landmark (`AddObservation` rejects a duplicate binding).
- **Landmark creation:** when a keyframe is created, each keypoint with valid depth and no existing landmark is back-projected into a new landmark.
- **Loop closure** fuses duplicate landmarks (`FuseLoopLandmarks`), except when both are seen by a common keyframe.
- **`ApplyKeyframeCorrections`** moves each landmark rigidly with its reference keyframe's correction.

### 7.2 Tracking and keyframe selection (`tracking.cpp`, `slam_system.cpp`)

Each frame goes through the same front end as odometry (`SlamParams::pipeline`, which defaults to T0). It is then matched
against its reference keyframe.

- **2D–3D correspondences** use the landmark's world point, moved into the reference camera, where one exists. Otherwise they use the keyframe's own back-projected depth.
- **Pose:** PnP-RANSAC + LM gives T_{cur←ref}.
- **Tracking succeeds** with ≥ 20 inliers and an inlier ratio ≥ 0.3.
- **On failure**, relocalisation tries place-recognition candidates (`--no-relocalise` disables this).
- **A frame becomes a keyframe** when both conditions hold:
  - **quality:** ≥ 60 inliers and a ratio ≥ 0.5;
  - **need**, any one of:
    - motion > 0.10 m or 10° from the reference;
    - inliers < 0.6 × the reference keyframe's;
    - 30 frames since the last keyframe.

  When tracking against the reference becomes weak, the last frame that passed the quality test is promoted to a
  keyframe retroactively, and the current frame is tracked again against it.
- **Odometry edges** connect consecutive keyframes. They are re-measured from current poses before each pose-graph solve.

### 7.3 Local bundle adjustment (`bundle_adjustment.cpp`)

- **When:** after each new keyframe, after each accepted loop, and once over all keyframes at the end.
- **Variables:**
  - the newest 8 keyframes (`--slam-ba-window`) and every landmark they see;
  - keyframes that see those landmarks but are outside the window are fixed.
- **Gauge:** keyframe 0 is fixed when it is in the problem. Otherwise the lowest keyframe of each connected component is fixed.
- **Residuals:**
  - reprojection, σ = 1 px, Huber 2;
  - depth residual on the landmark's depth in each observing keyframe, σ_z² = (0.0012·z²)² + (σ_px·|∇Z|)², Huber 2σ.
- **Solver:**
  - Levenberg–Marquardt with a Schur complement on the poses (6×6 blocks) and diagonal damping;
  - a step is accepted only if it lowers the cost;
  - at most 15 iterations;
  - observations with whitened χ² > 5.991 are removed after a solve;
  - results are written back only if the cost did not increase.
- **Known issue:** the depth noise model is about 10× too optimistic on fr1_xyz. See §11.

### 7.4 Place recognition (`place_recognition.cpp`)

- **Image representation:**
  - each 256-bit descriptor is hashed into 4 tables × 12 random bits (seed 2024), giving 4 × 4096 "words";
  - the vector is a tf-idf histogram with L1-normalised tf and smoothed idf, log(1 + N/n_w);
  - similarity is the sum of element-wise minimums.
- **Exclusions:** ±5 keyframe ids or ±3 s, the query's covisible keyframes, and the newest keyframe.
- **Ranking:** the top 3 remaining candidates are verified.
- Fully deterministic.

### 7.5 Loop verification and correction (`loop_closure.cpp`, `pose_graph.cpp`)

- **Verification:** for each candidate, match descriptors, then build 2D–3D pairs from the candidate's landmarks and run PnP-RANSAC + LM. Acceptance requires all of:
  - ≥ 40 matches, ≥ 30 inliers, inlier ratio ≥ 0.5, RMS ≤ 2 px;
  - independent check 1: the median 3D–3D residual of the inliers, using the query's current depth, is ≤ 3 cm;
  - independent check 2: a reverse PnP agrees within 2° / 3 cm.
- **Correction:**
  - the accepted loop becomes an SE(3) edge, σ = 2 cm / 1°;
  - LM on the pose graph (Huber 1 on loop edges, at most 30 iterations) moves all keyframes;
  - landmarks are corrected with their reference keyframes;
  - duplicates are fused;
  - a local BA runs over the query, the candidate and their covisible keyframes.

SE(3), not Sim(3), is used because depth makes scale observable.

### 7.6 Outputs (`slam_output.cpp`)

`trajectory.txt` (every frame, TUM format), `trajectory_states.csv`, `keyframes.txt`, `landmarks.ply`, `loops.csv` (every
candidate and why it was accepted or rejected), `ba_log.csv`, `pose_graph_log.csv`, `slam_summary.json`, `command.txt`.
Writing into `results/benchmarks/` is refused.

## 8. Reconstruction (`scratch_recon`, `scratch_cloud_eval`)

- **`scratch_reconstruct`** fuses depth into a voxel point cloud using an existing TUM-format trajectory:
  - voxel 1 cm, depth 0.3–3 m, depth-edge rejection 2 cm;
  - each voxel must be seen in ≥ 2 frames;
  - frames are associated by timestamp, ≤ 1e-4 s;
  - `--pose-source` is mandatory and recorded in the output. `gt` produces a clearly named evaluation reference, never a result.
- **`scratch_cloud_compare`** reports accuracy and completeness (nearest-neighbour distances), threshold precision/recall/F-score,
  and a capped Chamfer distance: the sum of the two mean distances, each distance capped at `--max-dist`.
- **Sparse landmark export:** the SLAM `landmarks.ply`.

## 9. Evaluation and ground-truth isolation

- **SLAM mode never reads ground truth.**
  - `RunSlamMain` parses only the `frame`, `t_rgb`, `rgb` and `depth` columns of `frames.csv`.
  - `SlamInputFrame` has no pose field.
  - Keyframe 0 is the identity.
  - (Audited 2026-12; a test that corrupts the `gt_*` columns is still missing, see §11.)
- **Odometry mode** reads ground truth for:
  - the display anchor of frame 0;
  - the per-pair errors written after estimation.
  No estimation step takes a pose input.
- **The C++ harness** (`include/slam/evaluation/baseline.hpp`) separates `MeasureFixture`, which gets no ground truth, from `ScoreMeasurement`.
- **Trajectory metrics** live in the benchmark scripts (`results/benchmarks/*/scripts/`) and `tools/evaluation/tum_metrics.py`:
  - ATE uses Umeyama alignment: SE(3) for RGB-D, Sim(3) only for monocular baselines;
  - RPE follows Sturm et al. (1 frame and 1 s);
  - ground truth is interpolated at RGB timestamps, and frames in ground-truth gaps over 50 ms are dropped and listed.
  - An independent re-implementation (2026-12 audit) reproduced every stored metric.

## 10. Build configurations

| Configuration | Command | Builds |
|---|---|---|
| Production (default) | `cmake --preset release && cmake --build --preset release` (or `cmake -S . -B build`) | `feature_core`, `scratch_core`, `scratch_slam`, `scratch_recon`, `scratch_cloud_eval`, the evaluation libraries, every app above, `depth_edge_experiment`, and all 36 CTest tests. Needs Eigen3 and Threads only. |
| With OpenCV | `cmake --preset opencv` or `pixi run build` | additionally `experiments/rgbd_icp`, `reference/opencv_slambook2`, `reference/icp_main_variant`, `orb_benchmark`. Needs OpenCV, g2o, Sophus. |
| Standalone ICP | `pixi run icp-build` (`experiments/rgbd_icp/icp_cpp`) | ICP library, `icp_sequence`, `orb_benchmark`, Blender data-bridge test |
| ORB extractor snapshot | `cmake -S experiments/orb_extractor_benchmark -B <dir>` | a self-contained, vendored copy of the feature code (historical; intentionally independent) |

Executables land directly in the build directory. Tests and programs locate the repository root by walking up to
`data/synthetic_bunny/intrinsics.txt`, so run them from inside the repository.

Default output locations (full table: [`MODULE_REFERENCE.md`](MODULE_REFERENCE.md) §15):
- `results/runs/<program>/`, which is ignored and disposable.
- Tracked evidence lives in `results/benchmarks/`, `results/reports/`, `results/archive/` and `tests/fixtures/` (see
  [`docs/DATA_AND_ARCHIVE.md`](../DATA_AND_ARCHIVE.md)).

The two reference ICP implementations, teammate's (`reference/opencv_slambook2/src/tracking/icp.cpp`) and main's
(`reference/icp_main_variant/`), define the same symbols and are never linked together (compared in
[`MODULE_REFERENCE.md`](MODULE_REFERENCE.md) §8.1). The experimental dense
ICP with its own loop search and pose graph is `experiments/rgbd_icp/` ([`../components/rgbd_icp.md`](../components/rgbd_icp.md)).
None is part of production.

## 11. Known limitations and open issues

From the 2026-12 forensic audit. Each number below comes from a single run on fr1_xyz.

1. **BA depth noise is about 10× too optimistic** (`BundleAdjustmentOptions::depth_sigma_coeff = 0.0012`).
   - The whitened depth χ² is about 100 per residual, and 116 of 117 BA calls stop at the iteration cap.
   - Without loop closure, BA *raises* ATE:

     | Configuration (no loop closure) | ATE |
     |---|---|
     | no BA | 31.9 mm |
     | BA, default depth noise | 49.8 mm |
     | BA, depth noise × 10 (`--slam-ba-depth-sigma 0.012`) | 32.5 mm |

   - The full system's accuracy (17.3 mm SE(3)) comes from keyframe tracking and loop re-observation, not from BA.
   - On the synthetic Bunny, whose depth is noise-free, BA does help: 9.9 mm without it, 3.4 mm with it.
2. **Metric scale bias:** the Sim(3) scale is 1.028 for SLAM and 0.959 for odometry, consistent with uncorrected fr1 depth scale.
3. **Planar degeneracy is not detected by PnP-RANSAC.** On a noise-free plane it returns success with a wrong pose. `nullspace_ratio` is computed but not used as a gate.
4. **Two depth samples for one keypoint:** tracking uses the truncated-pixel depth, BA the bilinear one.
5. **Loop edges are measured against drifted landmarks** (`VerifyCandidate` uses the candidate's world landmarks). Edge errors against ground truth are 3–37 mm.
6. **Evaluation is on a single real sequence** (fr1_xyz, no large loop), one run per configuration. The T0 front end was selected using fr1_xyz results.
7. **Inherited build and layering inconsistencies** (for example, the reference library links an experiment, and
   `SLAM_WITH_OPENCV=OFF` also builds `depth_edge_experiment`) are listed, with citations, in
   [`MODULE_REFERENCE.md`](MODULE_REFERENCE.md) §14. Two more:
   - `--stage2-frontend` / `--legacy` reset every parameter, so flag order matters.
   - The full-sequence benchmark frame lists come from `results/benchmarks/tum_freiburg1_xyz/scripts/associate.py`,
     not from the OpenCV tool `tum_trajectory_eval` that the `--tum-frames` help text names. Both write the same columns.
   - `visualization/README.md` labels the production PnP trajectory the "legacy comparison" and the experimental ICP
     the "corrected" trajectory, which does not match the production decision (§6).
8. **Recorded 2026-11-06, not re-checked since:**
   - The tracked reference trajectories in `data/synthetic_bunny/` (`pnp_trajectory.txt`, `icp_trajectory.txt`,
     `slam_trajectory.csv`) are not reproduced by the current reference build: 35 of 36 rows of each differ. As a
     result, `tools/pipeline_analysis/export_correspondences.sh` aborts and the byte checks of `run_diagnostics.py` fail.
   - T0 is exercised end to end only by the milestone-3 smoke test, and no test checks the 12 mm depth-edge rejection.
     The SLAM tests run T0 as their front end but do not lock its output.
