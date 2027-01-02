# EOD summary: RGB-D SLAM (v2, frozen), TUM + TorWIC evaluation and baseline comparison

Date: 2027-01-01. Branch `fix/slam-audit-phase1`, nothing committed.

Final binary: `build/rgbd_slam`, SHA-256 `bd484b35977b068da81d1c547bbbdfab26a9ded73f61bfa5c6c5ff1b2d6f7968`.
- The hash was checked before and after every run in this report.
- The binary reproduces `results/tum_final_v2/fr1_desk/trajectory.txt` byte for byte.
- It was not modified or recompiled for TorWIC. The only TorWIC-specific input is its camera calibration file, `calibration/torwic_right.txt`.
- Ground truth is used only by the offline evaluators, never by the estimator or the associations.
- ORB-SLAM3 v1.0 was built and run locally today (§4) on all 5 TUM and all 4 TorWIC sequences, with the same evaluators.

Units: ATE is RMSE in mm. RPE is RMSE over 1 s pairs, in mm / deg. Coverage = estimated poses / input frames.

---

## 1. Diagnosis and final fix summary

**Request D ("Diagnose and Correct").** Three defects were found and fixed:

| Defect | Fix |
|---|---|
| Lens distortion ignored | Calibration now takes `k1 k2 p1 p2 k3`. Depth is sampled at the raw pixel, then the keypoint is undistorted. |
| Fixed depth-edge threshold too strict at range | Range test uses max(12 mm, 5σ(z)), with the Kinect axial noise model σ = 0.0012 + 0.0019 (z − 0.4)². |
| No map-point fusion after loop closure | Duplicated landmarks are merged after each correction (`Map::ReplaceMapPoint`). |

Results are in `results/tum_final_after_fix/`; 100% coverage on all five sequences.

**fr1_room drift (MASTER PROMPT 6A), root cause:**
- Data association used a single reference keyframe, so landmark tracks stayed short.
- 81% of map points had only 2 observations, and only 18% of PnP inliers were on existing map points.
- Loop closure and the final BA were doing all the correction: ATE was 232 mm without loops and 92 mm without the final BA.

**v2 fix (final), about 120 estimator lines plus 62 test lines:**
- **`TrackLocalMap`** (after ORB-SLAM), runs after successful reference tracking:
  - Projects the map points of the local keyframes into the current frame. The local keyframes are the reference plus its covisible keyframes, up to two hops.
  - Matches only under viewing-angle ≤ 60° and pyramid-scale distance gates, inside a 2 × 3 px × 1.2^level window.
  - Accepts a match only within the 0.87 ratio test and a Hamming bound equal to the worst reference-inlier distance.
  - Refines the pose with the existing robust PnP from the tracked pose (`RefinePosePnP`).
- New keyframes record these matches as observations.
- The local BA window = covisible keyframes of the new keyframe ∪ the newest 8.
- 20/20 unit checks pass.

**v2b (rejected).** A follow-up surgical pass (≥15-shared-point BA window, robust Hamming bound, 2.45 px match gate) lost about half the fr1_room gain: 57.8 vs 51.6 mm. It was reverted under the pre-agreed rule, and v2 is frozen. Its numbers are kept in `results/tum_final_v2b/` for reference only.

---

## 2. TUM RGB-D: tum_final → after_fix → v2 (final)

All rows use the same evaluator (`results/diagnostics_v2/evaluate.py`):
- Associations: `rgb.txt`/`depth.txt`, one-to-one within 20 ms.
- ATE: global SE(3) alignment (Horn/Umeyama, no scale).
- 1 s RPE: pair accepted within 50 ms of 1 s.

| Sequence | tum_final ATE (cov.) | after_fix ATE (cov.) | **v2 ATE (cov.)** | tum_final RPE 1 s | after_fix RPE 1 s | **v2 RPE 1 s** | loops f / a / v2 |
|---|---|---|---|---|---|---|---|
| fr1_xyz | 46.8 (100%) | 15.0 (100%) | **13.3 (100%)** | 29.8 / 1.64 | 23.9 / 1.12 | **22.7 / 1.03** | 57 / 46 / 2 |
| fr1_desk | 33.9 (76.6%) | 25.5 (100%) | **24.8 (99.7%)** | 35.4 / 2.03 | 32.4 / 1.70 | **31.0 / 1.72** | 17 / 13 / 0 |
| fr1_room | 35.0 (40.7%) | 64.6 (100%) | **51.6 (100%)** | 37.1 / 2.36 | 40.2 / 1.94 | **42.2 / 2.02** | 22 / 21 / 6 |
| fr2_xyz | 12.0 (100%) | 9.5 (100%) | **10.2 (100%)** | 5.5 / 0.35 | 4.6 / 0.33 | **4.5 / 0.33** | 89 / 55 / 0 |
| fr3_long_office_household | 51.2 (100%) | 19.5 (100%) | **21.2 (100%)** | 12.7 / 0.61 | 13.2 / 0.51 | **11.8 / 0.50** | 33 / 16 / 1 |

In the "loops" column, f / a / v2 = tum_final / after_fix / v2. In v2 fr1_desk, frames 158 and 166 are lost.

**Common-timestamp ATE (SE(3), mm).** Each trajectory is re-aligned on only the stamps that all three runs estimated:

| Sequence | common stamps | tum_final | after_fix | v2 |
|---|---|---|---|---|
| fr1_xyz | 790 | 46.8 | 15.0 | 13.3 |
| fr1_desk | 438 | 33.9 | 21.5 | 23.0 |
| fr1_room | 550 | 35.0 | 31.2 | **27.7** |
| fr2_xyz | 3615 | 12.0 | 9.5 | 10.2 |
| fr3_long_office_household | 2486 | 51.2 | 19.5 | 21.2 |

tum_final's full-table fr1_desk and fr1_room numbers only look competitive because it tracked only 76.6% and 40.7% of those sequences. On the common stamps, v2 beats it on every sequence.

---

## 3. TorWIC (warehouse, right Azure Kinect camera)

### 3.1 Data and protocol

- **Data:** `~/datasets/torwic_slam/Jun23/{Aisle_CCW_Run_1, Aisle_CCW_Run_2, Aisle_CW_Run_1, Aisle_CW_Run_2}`.
  - Only these right-camera streams were used: `image_right`, `depth_right`, `frame_times.txt`, `traj_gt.txt` and the Camera2 entries of `calibrations.txt`.
  - No left-camera data, LiDAR scans or other streams were read. The IMU was not used (no IMU fusion).
- **Sensor:** the right camera is an **Azure Kinect** (not a RealSense D435i, as the task brief assumed).
  - RGB is 1280×720, 8-bit. Depth is 1280×720, 16-bit, registered to RGB, depth scale 1000 (mm).
- **Calibration** `calibration/torwic_right.txt`: fx, fy, cx, cy = 613.10 613.90 638.09 378.31, plus Camera2's 5 Brown-Conrady coefficients. This is the only TorWIC-specific input.
- **Frame rate:** 10.00 Hz. Runs are 103.6–115.5 s long, and the ground-truth path is 79.1–80.9 m.
- **RGB–depth association:** by frame index; both share the same `frame_times.txt` stamp, |dt| = 0. The 20 ms tolerance is therefore trivially met and never binds.
- **Estimate–ground-truth association:** the same 20 ms one-to-one rule as TUM. `traj_gt.txt` has exactly the `frame_times` stamps, one pose per frame.
- **Ground-truth frame:** `traj_gt.txt` is T_world_os, the OS128 LiDAR / rack origin. The camera ground truth is T_world_cam = T_world_os · E, where E is built from `T_cam2_os.{p,q}`.
  - Direction check: with E, the camera y axis (image down) aligns with world down, dot = 0.998 on all four runs. With E⁻¹ the dot is only 0.42.
  - Cross-check: the recomputed camera ground truth matches the earlier `processed/.../groundtruth_camera_right.txt` to 1.7e-9 on all 4 runs.
- **Metrics:** SE(3) ATE and 1 s RPE, via `results/baselines/evaluate_baselines.py` (a thin adapter over the TUM evaluator).

### 3.2 Results: complete tracking failure on all four runs

| Run | input frames | poses | coverage | keyframes | map points | loops | ATE / RPE | runtime |
|---|---|---|---|---|---|---|---|---|
| Aisle_CCW_Run_1 | 1066 | 1 | 0.09% | 1 | 0 | 0 | not computable | 777 s |
| Aisle_CCW_Run_2 | 1156 | 1 | 0.09% | 1 | 0 | 0 | not computable | 841 s |
| Aisle_CW_Run_1 | 1037 | 1 | 0.10% | 1 | 0 | 0 | not computable | 753 s |
| Aisle_CW_Run_2 | 1059 | 1 | 0.09% | 1 | 0 | 0 | not computable | 768 s |

- Every run exits cleanly (exit 0), but every frame after frame 0 is LOST, so the only pose written is the frame-0 origin.
- Outputs are in `results/torwic_final/<run>/`: `trajectory.txt`, `keyframes.txt`, `map_points.ply`, and `run.log` (header plus every LOST line). Metrics are in `results/torwic_final/metrics.csv`.

### 3.3 Why it fails (offline diagnosis; estimator unchanged)

The diagnostics are small C++ programs linked against the frozen `build/libslam.a`. Sources and outputs are in `results/torwic_final/diagnostics/`.

1. **Almost no ORB keypoint has sensor depth.** The camera is mounted just above the floor, as frame 0 shows. The near field is textureless concrete floor, and the texture (shelving) is several metres away and beyond.
   - Over 90% of the 1,400 keypoints lie in the upper half of the image.
   - Frame 0, CCW_Run_1: 9 keypoints have any raw depth, and 7 pass the depth-edge test.
   - Sampled every 10th frame (104 frames per run), keypoints with valid depth:

     | Run | min | p25 | median | p75 | max | frames with < 6 |
     |---|---|---|---|---|---|---|
     | CCW_Run_1 | 0 | 9 | 38 | 94 | 671 | 17 of 104 |
     | CW_Run_1 | 0 | 8 | 29 | 100 | 560 | 18 of 104 |

   - The binding limit is missing sensor depth, not the depth-edge test. On a dense grid, raw depth is present on only 33–53% of pixels, with a mean valid depth of 1.0–1.4 m (the near field).
2. **Frame 0 becomes a keyframe that cannot support tracking.** It has 7 depth points and 0 map points.
   - Frame 1 vs frame 0 gives 7 PnP correspondences. The pose is rejected as "poorly constrained": its 1σ uncertainty exceeds the 2 cm / 1° limits.
   - Later frames have fewer than 6 correspondences.
3. **The system has no re-initialisation path.** A LOST frame only retries against existing keyframes, and here the only keyframe is the depth-starved frame 0.
   - So the run never recovers, even though some later frames would track well on their own. For example, pair 100 → 101 gives 293 correspondences and 289 inliers at 1.05 px RMS.

TorWIC does not show an accuracy problem. It shows a structural robustness gap (no re-initialisation while lost) exposed by a depth-poor, long-range scene.
- Per the brief, no estimator change was made to work around it.
- No partial-trajectory ATE is reported, because none exists.

### 3.4 Controlled TorWIC ablations (negative results: v3, v4, offline v5)

Each ablation was a single pre-gated change on top of v2, judged by a TUM + TorWIC gate. Both C++ attempts failed the gate and were reverted. `src/`, `include/` and `tests/` are back to frozen v2 (`git diff` empty; SHA-256 above). Their outputs are kept for reference in `results/{tum,torwic}_final_v3/` and `results/{tum,torwic}_final_v4/`.

| Variant | Change | TorWIC Aisle_CCW_Run_1 | TUM effect | Verdict |
|---|---|---|---|---|
| **v3** | 10×6 spatial keypoint bucketing + init guard (no keyframe from a frame with < 30 depth points) | 35 poses = **3.3%** coverage (SE(3) ATE 10.8 mm on those 35, then lost for good) | **fr1_desk coverage 100% → 75.6%**; others: fr1_xyz 12.6, fr1_room 50.0, fr2_xyz 10.6, fr3 18.0 mm | FAIL, reverted |
| **v4** | Bucketing reverted, init guard kept, DLT two-view triangulation of depth-less keypoints at keyframe creation | 1 pose = **0.09%** (keyframe 0 at frame 49, then lost) | fr1_desk 25.9 mm (100%); **fr1_room 51.6 → 82.0 mm** | FAIL, reverted |
| **v5 (offline only)** | Harness in `results/diagnostics_torwic_2d2d/` (linked to frozen `libslam.a`): wide-baseline essential matrix + LM refinement, then two-view bootstrap + frozen `EstimatePosePnP` | Bootstrap yields at most 14 far-field landmarks; PnP tracks at most 1 consecutive frame through the frame-33 turn | — | NO-GO; not implemented |

**v5 harness details (Aisle_CCW_Run_1, vs `traj_gt.txt`, offline):**

| Pairs | Rotation error median / p90 (deg) | Rotation error on turning pairs, median (deg) | Translation-direction error median (deg) | Pairs with metric scale from depth |
|---|---|---|---|---|
| dt = 5, raw 8-point | 0.45 / 1.92 | 1.62 | 5.0 | 43 / 116 |
| dt = 5, + LM refinement | 0.38 / 1.32 | 1.33 | 4.1 | 43 / 116 |
| dt = 10, + LM refinement | 0.45 / 2.20 | 1.02 | 2.6 | 30 / 109 |

- In the bootstrap pairs (30 → 33, 30 → 40, 40 → 50, 50 → 60), the two-view rotation error is 1.14°, 2.26°, 2.91° and 0.40°.
- Metric scale was unavailable for three of the four pairs.
- The triangulation gates (epipolar ≤ 1.5 px, parallax ≥ 3°, 0.2–40 m, reprojection ≤ 2 px) rejected almost every far-field match.

**Conclusion.** A minimal monocular add-on to the depth-based v2 cannot carry the sparse-depth, forward-moving, sharply turning TorWIC camera. What works is a full feature-based RGB-D SLAM system with re-initialisation and multiple maps. ORB-SLAM3's behaviour in §4.2 confirms this: it resets or starts new maps 2–9 times per run, and then tracks at close and far range.

---

## 4. Comparison: Ours v2 vs ORB-SLAM3 [Local Run] vs ORB-SLAM2 [Published] vs COLMAP [Local Archived Run]

**Alignment.**
- RGB-D methods (metric scale): SE(3) ATE is the primary number. ORB-SLAM3 is also listed under Sim(3) for comparison with COLMAP.
- Monocular COLMAP (arbitrary scale): Sim(3) ATE (Umeyama with scale). Its 1 s RPE is computed after applying that scale.

**Provenance tags.**

| Tag | Meaning |
|---|---|
| `[Local Run]` | Produced today on this machine: our frozen v2 binary, or ORB-SLAM3 (see §4.1). |
| `[Local Archived Run]` | A COLMAP 4.2.0 run already on disk in `~/slam_benchmarks/multi_dataset/colmap/<seq>/`, re-evaluated today with our evaluator. |
| `[Published]` | Mur-Artal & Tardós, "ORB-SLAM2: an Open-Source SLAM System for Monocular, Stereo and RGB-D Cameras", IEEE T-RO 33(5), 2017, **Table III** (TUM RGB-D translation RMSE). Checked against arXiv:1610.06475v2. These are the authors' own runs and evaluation. |
| `[Not Available]` | No trajectory, binary or published number exists. Nothing is filled in. |

### 4.1 ORB-SLAM3 local runs: protocol

- **Build.** ORB-SLAM3 v1.0, commit `0df83dd` (the same commit as the earlier archived fr1_xyz baseline).
  - Built from the archived `experiments/baselines/orbslam3/Dockerfile` (git `39f506d`), copied to `results/baselines/orbslam3_build/Dockerfile`.
  - Built with **rootless Podman**, because the Docker daemon was inactive and this user is not in the `docker` group.
  - Headless: the viewer is disabled at build time. The Dockerfile's patches (OpenCV 4.2, C++14, viewer off) do not change the algorithm.
- **Inputs.**
  - Only the listed dataset sub-folders, the association file and the settings file are mounted, all read-only. The container runs with `--network=none`.
  - TUM: `rgb/`, `depth/`. TorWIC: `image_right/`, `depth_right/` only.
  - Associations: the exact files our v2 runs used (TUM `rgb.txt`/`depth.txt`, 20 ms, no ground truth; TorWIC by frame index). Copies are in `results/baselines/orbslam3/associations/`.
- **Settings.**
  - TUM uses the stock `Examples/RGB-D/TUM1/2/3.yaml`, unmodified (copies in `results/baselines/orbslam3/yaml/`). Note that the stock `TUM2.yaml` uses `DepthMapFactor 5208`, the fr2 depth correction; TUM1 and TUM3 use 5000.
  - TorWIC uses `results/baselines/orbslam3/torwic_right.yaml`, which is stock `TUM1.yaml` with only these changes:
    - Camera2 intrinsics `fx, fy, cx, cy = 613.1006 613.9037 638.0868 378.3147`.
    - Distortion `k1, k2, p1, p2, k3 = 0.08734 −0.06692 0.004951 0.000779 0.02219` (OpenCV order, as in `calibrations.txt`).
    - `1280×720`, `fps 10`, `DepthMapFactor 1000`.
    - `Camera.RGB 0`: `rgbd_tum` loads images with `cv::imread`, which gives BGR for these 3-channel PNGs. The stock TUM files keep their official `RGB: 1`.
    - ORB and depth settings are the stock defaults: `nFeatures 1000`, scale 1.2, 8 levels, FAST 20/7, `ThDepth 40` × `b 0.07732` = 3.09 m close/far split.
- **Trajectory output.**
  - The stock `rgbd_tum` calls only `SaveTrajectoryTUM`. That function uses the *current* map's keyframes, so on a multi-map run it writes frames from earlier Atlas maps in an inconsistent frame.
  - On TUM every run built exactly one map, so this is exact.
  - For TorWIC, the throw-away container also calls the stock `SaveTrajectoryEuRoC`, which keeps only frames in the **largest map**. This is an output-only change, analogous to COLMAP's largest model.
  - The mixed-map stock output is kept and evaluated, but flagged **INVALID**. For example, it gives 11.0 m ATE on Aisle_CW_Run_2 vs 0.25 m for the largest map.
  - Both savers also emit about 30 duplicate copies of the last pose while tracking is RECENTLY_LOST (ORB-SLAM3 copies the previous pose *and* timestamp). The evaluator keys poses by timestamp, so these collapse to a single pose.
- **Runs and evaluation.**
  - Each sequence was run once. ORB-SLAM3 is multi-threaded and not deterministic.
  - Aisle_CCW_Run_1 was run twice: first with the stock saver only (1910 mm SE(3), kept in `torwic/_attempt1_stock_saver/`), then with the largest-map saver (reported). The two agree to within 25 mm.
  - Evaluated with `results/diagnostics_v2/evaluate.py` (via `results/baselines/evaluate_baselines.py tum`) and `evaluate_baselines.py torwic`.
  - Metrics are in `results/baselines/orbslam3/{tum,torwic}/metrics.csv`.
- **Mono bonus check not run.** It was conditional on `rgbd_tum` failing on Aisle_CCW_Run_1, which it did not (90.9% coverage).

### 4.2 TUM RGB-D (5 sequences)

| Sequence | Method | Input | Alignment | ATE (mm) | Coverage | RPE 1 s (mm / deg) | Provenance |
|---|---|---|---|---|---|---|---|
| fr1_xyz | **Ours v2** | RGB-D | SE(3) | **13.3** | 100% | 22.7 / 1.03 | [Local Run] |
| fr1_xyz | ORB-SLAM3 RGB-D | RGB-D | SE(3) / Sim(3) | 10.1 / 10.0 | 100% | 17.1 / 1.12 | [Local Run] |
| fr1_xyz | ORB-SLAM2 RGB-D | RGB-D | (paper) | not listed | — | — | [Published] |
| fr1_xyz | COLMAP | RGB | Sim(3) | 9.1 | 100% | 15.2 / 0.97 | [Local Archived Run] |
| fr1_desk | **Ours v2** | RGB-D | SE(3) | **24.8** | 99.7% | 31.0 / 1.72 | [Local Run] |
| fr1_desk | ORB-SLAM3 RGB-D | RGB-D | SE(3) / Sim(3) | 17.7 / 17.6 | 100% | 25.0 / 1.57 | [Local Run] |
| fr1_desk | ORB-SLAM2 RGB-D | RGB-D | (paper) | 16 | — | — | [Published] |
| fr1_desk | COLMAP | RGB | Sim(3) | 14.4 | 100% | 20.4 / 1.35 | [Local Archived Run] |
| fr1_room | **Ours v2** | RGB-D | SE(3) | **51.6** | 100% | 42.2 / 2.02 | [Local Run] |
| fr1_room | ORB-SLAM3 RGB-D | RGB-D | SE(3) / Sim(3) | 64.5 / 58.3 | 100% | 49.2 / 1.96 | [Local Run] |
| fr1_room | ORB-SLAM2 RGB-D | RGB-D | (paper) | 47 | — | — | [Published] |
| fr1_room | COLMAP (largest model) | RGB | Sim(3) | 17.8 | 35.1% | 28.2 / 1.62 | [Local Archived Run] |
| fr2_xyz | **Ours v2** | RGB-D | SE(3) | **10.2** | 100% | 4.5 / 0.33 | [Local Run] |
| fr2_xyz | ORB-SLAM3 RGB-D | RGB-D | SE(3) / Sim(3) | 4.1 / 3.6 | 100% | 3.6 / 0.32 | [Local Run] |
| fr2_xyz | ORB-SLAM2 RGB-D | RGB-D | (paper) | 4 | — | — | [Published] |
| fr2_xyz | COLMAP | RGB | Sim(3) | 2.7 | 100% | 3.0 / 0.30 | [Local Archived Run] |
| fr3_long_office_household | **Ours v2** | RGB-D | SE(3) | **21.2** | 100% | 11.8 / 0.50 | [Local Run] |
| fr3_long_office_household | ORB-SLAM3 RGB-D | RGB-D | SE(3) / Sim(3) | 10.0 / 9.5 | 100% | 8.4 / 0.46 | [Local Run] |
| fr3_long_office_household | ORB-SLAM2 RGB-D ("fr3/office") | RGB-D | (paper) | 10 | — | — | [Published] |
| fr3_long_office_household | COLMAP | RGB | Sim(3) | 30.4 | 100% | 9.2 / 0.46 | [Local Archived Run] |

ORB-SLAM3 TUM run details:
- One map per sequence; loop closures: 1 on fr1_room and 1 on fr3, none elsewhere.
- Wall time: fr1_xyz 37 s, fr1_desk 29 s, fr1_room 61 s, fr2_xyz about 163 s, fr3 about 114 s.
  - The fr2 and fr3 times come from output-file timestamps, because their `run.log` has no `wall_seconds` line.
  - Five sequences plus one TorWIC run shared 24 cores.

### 4.3 TorWIC (4 runs, right camera only)

| Run | Method | Input | Alignment | ATE (mm) | Coverage | RPE 1 s (mm / deg) | Provenance |
|---|---|---|---|---|---|---|---|
| Aisle_CCW_Run_1 | **Ours v2** | RGB-D | SE(3) | not computable (1 pose) | 0.09% | — | [Local Run] |
| Aisle_CCW_Run_1 | ORB-SLAM3 RGB-D (largest of 3 maps) | RGB-D | SE(3) / Sim(3) | 1935.6 / 1931.5 (s 0.989) | 90.9% | 47.5 / 0.72 | [Local Run] |
| Aisle_CCW_Run_1 | COLMAP | RGB | Sim(3) | 657.7 (s 3.25) | 100% | 38.6 / 0.62 | [Local Archived Run] |
| Aisle_CCW_Run_2 | **Ours v2** | RGB-D | SE(3) | not computable (1 pose) | 0.09% | — | [Local Run] |
| Aisle_CCW_Run_2 | ORB-SLAM3 RGB-D (largest of 4 maps) | RGB-D | SE(3) / Sim(3) | 1217.7 / 1214.7 (s 0.992) | 86.0% | 44.6 / 0.66 | [Local Run] |
| Aisle_CCW_Run_2 | COLMAP | RGB | — | — | — | — | [Not Available] |
| Aisle_CW_Run_1 | **Ours v2** | RGB-D | SE(3) | not computable (1 pose) | 0.10% | — | [Local Run] |
| Aisle_CW_Run_1 | ORB-SLAM3 RGB-D (largest of 6 maps) | RGB-D | SE(3) / Sim(3) | 855.0 / 794.0 (s 0.971) | 86.1% | 51.6 / 0.61 | [Local Run] |
| Aisle_CW_Run_1 | COLMAP | RGB | — | — | — | — | [Not Available] |
| Aisle_CW_Run_2 | **Ours v2** | RGB-D | SE(3) | not computable (1 pose) | 0.09% | — | [Local Run] |
| Aisle_CW_Run_2 | ORB-SLAM3 RGB-D (largest of 10 maps) | RGB-D | SE(3) / Sim(3) | 252.1 / 96.2 (s 0.977) | **43.9%** | 45.3 / 0.48 | [Local Run] |
| Aisle_CW_Run_2 | COLMAP | RGB | — | — | — | — | [Not Available] |
| all 4 | ORB-SLAM2 | — | — | — | — | — | [Not Available] (no published TorWIC number) |

ORB-SLAM3 TorWIC run details:
- No loop closures or map merges in any run. Wall time is 137–154 s per run.
- On Aisle_CCW_Run_1 ORB-SLAM3 also fails at the start. It resets its map twice (63 and then 95 frames discarded), and only its third map, initialised at t = 9.7 s (frame 97), tracks to the end.
- The largest maps start at 9.7–10.9 s on three runs, and at 53.5 s on Aisle_CW_Run_2.
- Without loop closure, its SE(3) ATE is 0.86–1.94 m on an approximately 80 m path, i.e. drift.
- The Sim(3) scale is 0.97–0.99, so ORB-SLAM3's depth-based scale is right. Only on CW_Run_2, where the trajectory is short (43.9%), is the ATE small.
- The COLMAP and ORB-SLAM3 numbers are not directly comparable. COLMAP's 657.7 mm on CCW_Run_1 uses Sim(3) with a 3.25 scale correction, full coverage and offline global BA.

### 4.4 Notes on comparability and summary

- **Ours under Sim(3)**, for reference: fr1_xyz 13.2, fr1_desk 24.5, fr1_room 51.6, fr2_xyz 7.6, fr3 19.7 mm. The scale stays within 1.8% of 1.
- **COLMAP fr1_room** covers only 35% of the sequence (the largest of 6 models). On exactly those 474 stamps, ours is 29.3 mm SE(3) / 28.5 mm Sim(3).
- **COLMAP is offline global SfM** (12 min to 7 h per sequence). Ours and ORB-SLAM3 are online systems.
- **ORB-SLAM2 numbers are published**, not re-measured. The local ORB-SLAM3 runs replace the earlier git-history ORB-SLAM3 fr1_xyz values: 10.3 mm SE(3) then vs 10.1 mm today.
- **All numbers are single runs.** ORB-SLAM3 varies from run to run. On CCW_Run_1 the two runs differed by 25 mm (1.3%). Our v2 is deterministic.

**Summary: Ours v2 vs ORB-SLAM3 [Local Run], SE(3) ATE.**

| Sequence | Ours v2 | ORB-SLAM3 | Ours − ORB-SLAM3 |
|---|---|---|---|
| fr1_xyz | 13.3 | 10.1 | +3.2 mm |
| fr1_desk | 24.8 | 17.7 | +7.1 mm |
| fr1_room | **51.6** | 64.5 | **−12.9 mm (ours better)** |
| fr2_xyz | 10.2 | 4.1 | +6.1 mm |
| fr3 | 21.2 | 10.0 | +11.2 mm |

- ORB-SLAM3's single fr1_room run, with one loop closure, is also worse than ORB-SLAM2's published 47 mm.
- **On TorWIC, v2 fails outright** (≤ 0.10% coverage) on all 4 runs. ORB-SLAM3 RGB-D tracks 44–91% of each run with 0.25–1.94 m drift.
- The difference is structural, not a matter of tuning:
  - ORB-SLAM3 re-initialises and starts new maps after tracking loss.
  - Besides near-floor depth points, it keeps far points (the "ThDepth" split) and creates points by triangulation across keyframes.
  - v2 has no re-initialisation path and uses only depth-backed points (§3.3, §3.4).

---

## 5. Regressions, caveats and next steps

**Regressions (after_fix → v2, SE(3) ATE; full table unless noted):**

| Sequence | after_fix | v2 | change | common-stamp check |
|---|---|---|---|---|
| fr2_xyz | 9.5 | 10.2 | +0.7 mm | — |
| fr3 | 19.5 | 21.2 | +1.7 mm | — |
| fr1_desk | 21.5 | 23.0 | +1.5 mm | common stamps only; the full table improves (25.5 → 24.8), and v2 loses frames 158 and 166 (99.7% coverage) |

- 1 s RPE improved or stayed flat on all of these (table in §2).
- Loop closures dropped from 13–55 to 0–6 per sequence. Fewer duplicate landmarks now trigger loops, and accuracy held or improved without them. This is expected, but it means v2 relies less on loop correction.
- fr1_room pre-final-BA reprojection RMS rose from 1.44 px to 2.09 px, even though ATE improved (64.6 → 51.6 mm). The added local-map observations are noisier than reference-keyframe inliers.

**Caveats:**
- **TorWIC has no accuracy number for our system.** The frozen estimator cannot initialise on this data (§3.3).
- **The depth noise model is Kinect v1** (structured light). TorWIC uses an Azure Kinect (time of flight). The default config was kept as the brief required. This did not cause the TorWIC failure, which is raw depth absence.
- **ORB-SLAM3 was built and run locally** (MASTER PROMPT 10, §4.1), with rootless Podman rather than Docker, and a single run per sequence. ORB-SLAM2 values remain published-only.
- **All numbers are single runs.** The system is deterministic (fixed RANSAC seed), so a rerun reproduces them; this is not a robustness estimate.
- **COLMAP runs were not redone today.** The archived runs were re-evaluated with the current evaluator. The fr1_xyz git-history COLMAP value (9.9 mm, 788 poses) and today's on-disk re-evaluation (9.1 mm, 790 poses) come from different runs and are both reported.

**Next steps (none applied; each needs a new gate):**
1. **Re-initialisation while lost / multi-map** (the TorWIC blocker). The init guard alone (v3, v4) was not enough, because new keyframes stay depth-starved:
   - When LOST for N frames and the current frame has enough depth-valid keypoints, start a new map, or a new keyframe anchored by the last good pose.
   - Also refuse to make a keyframe from a frame with too few depth points (frame 0 on TorWIC).
   - This is a general robustness rule, not TorWIC tuning.
2. **Use depth-less keypoints.** Far-field features (TorWIC shelves) could become map points by triangulation across keyframes. A minimal two-view version (v4, offline v5) failed (§3.4). It would need ORB-SLAM-style multi-keyframe triangulation with local BA, as ORB-SLAM3 does.
3. **A sensor-specific noise model** (Azure Kinect ToF), passed through calibration/config rather than hard-coded.
4. **Close the TUM gap to ORB-SLAM2:**
   - Inspect fr3 and fr2_xyz, where v2 regressed slightly.
   - Recheck how local-map matches are weighted in BA, given the fr1_room RMS increase.
5. ~~Build ORB-SLAM3 locally~~: done (§4). Remaining: repeat ORB-SLAM3 runs (e.g. 5 seeds/runs) to report its run-to-run spread.

**Files produced today:**

| Path | Contents |
|---|---|
| `results/torwic_final/<run>/` | `trajectory.txt`, `keyframes.txt`, `map_points.ply`, `run.log` |
| `results/torwic_final/metrics.csv` | TorWIC metrics |
| `results/torwic_final/diagnostics/` | `diag.cpp`, `kpdiag.cpp`, `depthdiag.cpp`, `kp_Aisle_CCW_Run_1.txt`, `kp_Aisle_CW_Run_1.txt` |
| `results/baselines/evaluate_baselines.py` | Evaluation adapter |
| `results/baselines/colmap_archived_metrics.csv` | COLMAP re-evaluation |
| `calibration/torwic_right.txt` | TorWIC right-camera calibration |
| `results/baselines/orbslam3_build/` | `Dockerfile` (archived, git `39f506d`), `build.log`, `run_orbslam3.sh`, `run_all.sh`, `run_orbslam3_archived.sh` |
| `results/baselines/orbslam3/` | `torwic_right.yaml`, `yaml/` (stock TUM configs), `associations/`, `tum/<seq>/` and `torwic/<run>/` (trajectories, `run.log`, `command.txt`, `settings.yaml`), `{tum,torwic}/metrics.csv` |
| `results/diagnostics_torwic_2d2d/` | Offline v5 harness (`harness.cpp`, `evaluate_pairs.py`, `evaluate_wide.py`) and outputs |
| `results/EOD_SUMMARY.md` | This report |
