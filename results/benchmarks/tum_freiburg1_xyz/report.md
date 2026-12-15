# TUM RGB-D freiburg1_xyz: production RGB-D odometry benchmark, with COLMAP as an RGB-only baseline

> **Correction (2026-12 audits).** The COLMAP results in this report (Sim(3) ATE 14.32 cm and everything derived from it) come from a misconfigured run: an OPENCV camera model without the TUM fr1 k3 term, with intrinsics refinement disabled (`colmap/colmap_config.json`, `scripts/colmap_baseline.py`). They are kept unchanged as a historical record but are **not a valid COLMAP result**. A correctly configured COLMAP model on the same frames reaches 1.87 cm Sim(3) ATE (`../reconstruction/report.md` section 10). The RGB-D odometry results in this report are unaffected; they were independently reproduced (`docs/BENCHMARKS.md`).

Every number here comes from files in this directory. Labels used throughout:

- **RGB-D** marks the production odometry pipeline, aligned with rigid **SE(3)** (no scale).
- **RGB-only** marks COLMAP, aligned with **Sim(3)** (scale fitted, because a monocular reconstruction has arbitrary scale).
- Numbers marked *diagnostic* help interpret a result. They are not headline results.

## 1. Objective and scope

**Goals:**
- Measure runtime, tracking robustness and trajectory accuracy of the existing production pipeline `scratch_pipeline` on the full fr1_xyz sequence. That pipeline is frame-to-frame RGB-D visual odometry, written from scratch.
- Compare it with COLMAP 4.2.0, run as an offline sparse structure-from-motion (SfM) baseline on the same RGB images.

**Out of scope:**
- No algorithm was changed.
- COLMAP was not run in dense mode.
- No loop closure, bundle adjustment or distortion model exists in the production pipeline (see §10).

## 2. Environment
Full record: `config/benchmark_config.json`.

| | |
|---|---|
| CPU / RAM | AMD Ryzen AI 9 HX 370 (24 logical CPUs) / 30 GiB |
| GPU | NVIDIA RTX 4060 Laptop, 8 GiB, driver 615.78.08. CUDA toolkit 13.5; COLMAP links `libcudart.so.13`. |
| OS | Arch Linux, kernel 7.2.11-arch1-1 |
| RGB-D build | conda-forge gcc 15.3.0, CMake Release, `-O3 -DNDEBUG -std=gnu++17`, Ninja |
| RGB-D source | commit `5ad0e3b` with stage timers added (`instrumentation/stage_timing.patch`). The timers don't change outputs: byte-identical to the unmodified build on Bunny and on fr1_xyz. |
| COLMAP | `COLMAP 4.2.0 (Commit be5e29168 on 2026-08-31 with CUDA)`, the installed `/usr/bin/colmap` |
| Evaluation | Python 3.12, NumPy and Matplotlib (pixi `results` env). Own Umeyama, ATE and RPE implementation in `scripts/traj_metrics.py`; no `evo`. |

## 3. Dataset and association
- **Sequence:** `~/datasets/tum/rgbd_dataset_freiburg1_xyz`, used read-only. 798 RGB frames, 798 depth frames, 3,000 ground-truth poses.
- **Association** (`scripts/associate.py`):
  - One-to-one, closest-first greedy matching with |Δt| ≤ 20 ms. It doesn't assume RGB and depth frames line up by line number.
  - Results: **792 pairs**, 6 RGB and 6 depth frames unmatched. |Δt| mean 6.30 ms, median 7.32 ms, max 17.23 ms. Every referenced image exists.
  - An independent re-implementation of the official TUM `associate.py` gives identical output.
- **Ground truth:** interpolated at each RGB timestamp, with linear interpolation for position and SLERP (shortest arc) for rotation. A pose is only interpolated between two samples at most 50 ms apart; nothing is extrapolated.
  - 4 frames (t = 1305031108.843–108.943 s) fall in a 110 ms gap in the ground truth and get no GT.
  - The odometry still processes all 792 frames; those 4 are only left out of the metrics.
- **Files:** `dataset/associations.txt`, `dataset/frames.csv` (pipeline input), `dataset/groundtruth_interp.txt`, `dataset/association_stats.{txt,json}`.

## 4. The production pipeline
Single-threaded CPU code using only Eigen; no GPU code.

**Per frame pair (i, j):**
1. **Load:** PNG decode with an own decoder; depth in units of 1/5000 m.
2. **Preprocess:** grayscale conversion, then an 8-level pyramid at ×1.2.
3. **Extract features:** FAST threshold 10, Harris ranking, 1,400 features per frame, oriented BRIEF descriptors.
4. **Match:** brute-force Hamming matching with a mutual ratio test (0.87).
5. **Depth association:** lift frame-i keypoints to 3D, rejecting points at depth edges (> 0.012 m).
6. **PnP + RANSAC:** 650 iterations, 3 px threshold, seed 12345, with the refit guard.
7. **Refine:** LM refinement on SE(3) with a Huber loss (2 px), inlier re-selection, then a second refine.
8. **Trajectory update:** frame-to-frame accumulation `T_wc[k+1] = T_wc[k] ∘ T_{k+1←k}⁻¹`.

**Also in the per-pair path:**
- A two-view diagnostic (fundamental 8-point plus essential RANSAC, 2000 iterations / 2 px) runs on **every pair** but doesn't feed the pose.
- A validity gate is evaluated but not enforced.

**Failure handling:** a failed pair holds the previous pose. There is no relocalisation, no keyframes, no map, no bundle adjustment and no loop closure.

**How the trajectory is anchored:** frame 0 is set to the ground-truth pose. This is existing production behaviour; ground truth is used nowhere else.

**Camera model:** pinhole only, with the fr1 RGB intrinsics 517.3, 516.5, 318.6, 255.3 and no distortion.

## 5. Method
- **RGB-D runs:**
  - One warm-up plus **3 measured runs** of the same binary with fixed parameters, run one after another. Nothing else heavy ran at the same time.
  - Peak RSS and CPU time come from `wait4` rusage. Whole-GPU usage was sampled with `nvidia-smi` every 200 ms.
  - Stage times use `std::chrono::steady_clock` inside the binary.
- **COLMAP**, run after the RGB-D runs (`scripts/colmap_baseline.py`; commands in `colmap/colmap_config.json`):
  - Inputs are the same 792 RGB images (depth not used), with one shared OPENCV camera fixed to the official fr1 RGB calibration including its distortion. COLMAP's OPENCV model has 4 distortion coefficients, so k3 = 1.1633 couldn't be passed.
  - Feature extraction: SIFT on the GPU.
  - Matching: sequential matcher on the GPU (overlap 10, quadratic overlap), no loop detection.
  - Mapping: incremental mapper with the intrinsics held fixed.
- **Metrics:**
  - ATE uses Umeyama alignment: SE(3) for RGB-D, Sim(3) for COLMAP.
  - RPE follows Sturm et al. (2012): E = (Q_k⁻¹Q_j)⁻¹(P_k⁻¹P_j), for consecutive frames and for 1 s windows.
  - Every trajectory is camera-to-world (T_wc), keyed by `t_rgb`. COLMAP's world-to-camera poses are inverted to camera centres: `c = −Rᵀt`.
  - An independent reviewer reproduced ATE, RPE and the timing statistics exactly.

## 6. RGB-D odometry results (SE(3), all 788 frames with GT)

| Metric | Value |
|---|---|
| Frames processed / pairs tracked / failed | 792 / **791 of 791 (100 %)** / 0. No held poses, no resets. |
| **ATE RMSE / mean / median / max** | **5.79 / 5.39 / 5.32 / 10.70 cm** |
| ATE without alignment (frame-0 GT anchor) | 11.26 cm RMSE |
| Absolute rotation error after alignment | 4.89° RMSE (median 4.53°) |
| RPE, consecutive frames (786 windows): RMSE / median | 5.4 mm / 4.0 mm; 0.356° / 0.267° |
| RPE, 1 s (756 windows): RMSE / median | 3.84 cm / 2.58 cm; 2.22° / 1.58° |
| Final-frame drift (unaligned) | 15.4 cm, 4.42° |
| *Diagnostic:* Sim(3) ATE | 5.74 cm at scale 0.9587: the estimate is about 4 % too large. Not explained yet; see §10. |
| Keypoints / filtered matches / 3D-2D correspondences / PnP inliers per pair (median) | 1,400 / 791 / 484 / 468 |
| Inlier ratio (inliers ÷ 3D-2D correspondences) | mean 0.956, min 0.701 |
| Runs identical (warm-up + 3) | yes, byte-identical `trajectory.csv` and `pairs.csv` |

**Runtime** (3 runs; individual runs in `rgbd_odometry/evaluation.json`):

| | run1 | run2 | run3 |
|---|---|---|---|
| Total wall time (s) | 382.6 | 381.8 | 381.0 |
| End-to-end FPS | 2.070 | 2.075 | 2.078 |
| Frame time: mean / median / p95 / max (ms) | 482.6 / 484.3 / 503.1 / 526.4 | 481.6 / 483.3 / 502.3 / 546.8 | 480.7 / 483.3 / 499.6 / 565.1 |
| Peak RSS | 121.3 MB | 121.3 MB | 120.8 MB |
| CPU use | 99.8 % of one core | 99.8 % | 99.8 % |
| GPU | not used. Whole-GPU readings stayed at the idle 51 MiB (desktop). | | |

**Stage times** (median ms per frame, pooled over 2,373 frames; full table in `rgbd_odometry/stage_timing_summary.csv`):

| Stage | Median time |
|---|---|
| Matching and filtering | **361.8 ms (75.2 %)** |
| Feature extraction | 62.8 ms (13.0 %) |
| Two-view diagnostics | 21.6 ms (4.4 %) |
| PnP + RANSAC | 15.0 ms (3.1 %) |
| PNG decode | 14.8 ms (3.0 %) |
| Grayscale and pyramid | 3.9 ms |
| Keypoint CSV export | 1.7 ms |
| SE(3) refinement | 0.23 ms |
| Validity gate | 0.14 ms |
| Depth association | 0.07 ms |
| Trajectory update | 0.12 ms per run in total (it runs once after the loop) |

![RGB-D trajectory XY](rgbd_odometry/figures/rgbd_trajectory_xy.png)
![RGB-D trajectory XZ](rgbd_odometry/figures/rgbd_trajectory_xz.png)
![RGB-D trajectory 3D](rgbd_odometry/figures/rgbd_trajectory_3d.png)
![RGB-D ATE over time](rgbd_odometry/figures/rgbd_ate_over_time.png)
![RGB-D RPE](rgbd_odometry/figures/rgbd_rpe.png)
![RGB-D runtime breakdown](rgbd_odometry/figures/rgbd_runtime_breakdown.png)
![RGB-D frame time](rgbd_odometry/figures/rgbd_frame_time.png)
![Tracking statistics](plots/tracking_statistics.png)

## 7. COLMAP RGB-only baseline (sparse SfM, Sim(3))

| Item | Value |
|---|---|
| Registered images | **792 of 792, in 1 model** |
| Sparse points / observations / mean track length | 38,043 / 911,657 / 23.96 |
| Mean reprojection error | 1.143 px |
| Runtime | feature extraction 6.6 s, matching 18.1 s, mapper **3,995.7 s**; total 4,020 s (67 min) |
| GPU | extraction max 80 % and 447 MiB; matching max 77 %, 211 MiB; mapper max 100 % but mean 12 % (mostly CPU bundle adjustment) |
| **ATE RMSE / mean / median / max**, all 788 GT frames | **14.32 / 10.77 / 9.72 / 220.85 cm** (Sim(3) scale 0.0221) |
| Rotation error after alignment | 16.66° RMSE |
| RPE, consecutive registered frames: rotation (scale-free) | RMSE 6.62°, **median 0.329°** |
| RPE, 1 s: rotation | RMSE 10.02°, **median 3.24°** |

There are **no unregistered images.** The figure of 547 registered and 241 unregistered images seen earlier came from a trial run that I stopped part-way. It was a partial model and is not part of these results.

**What drives the COLMAP error** (`colmap/diagnostics.json`, from `scripts/colmap_diagnostics.py`):

1. **One grossly mis-registered image.** Frame 758 (`1305031127.647358.png`, t = 25.47 s) was registered with only **133** keypoints tied to 3D points, against a median of 1,112 for the other images. Its camera sits 2.21 m away from where it should be.
   - Because Sim(3) alignment is least-squares, that one frame halves the fitted scale (0.0221, against 0.0409 without it) and inflates every other error.
   - **Without frame 758** (*diagnostic*): ATE RMSE **9.43 cm**, median 5.21 cm, max 30.2 cm.
2. **Scale drift.** Fitting Sim(3) on 120-frame windows gives scales from 0.0390 to 0.0488 m per COLMAP unit, a spread of **1.25×** along the sequence. No single global similarity transform fits the whole trajectory, which also explains the large rotation error after alignment.
3. **Locally the poses are accurate.** Relative rotation between consecutive images, which needs no alignment, has a median error of 0.329°; the RGB-D median is 0.267°. A trimmed Sim(3) fit (*diagnostic*) explains 616 of 788 frames with 2.57 cm RMSE.
4. **Translational RPE needs a scale.** With the scale fitted without frame 758 (*diagnostic*): 5.3 mm median between consecutive frames, and 5.24 cm median over 1 s.

![COLMAP sparse overview](colmap/figures/colmap_sparse_overview.png)
![COLMAP sparse views](colmap/figures/colmap_sparse_multiview.png)
![COLMAP model statistics](colmap/figures/colmap_model_statistics.png)
![COLMAP vs GT, Sim(3)](colmap/figures/colmap_trajectory_vs_gt.png)
![COLMAP vs GT without the gross outlier, diagnostic](colmap/figures/colmap_trajectory_vs_gt_excluding_gross_outliers.png)

More views: `colmap/figures/colmap_sparse_{front,top,side,oblique}.png`.

In the figures:
- the sparse cloud is coloured from the images;
- points outside the 2–98th percentile box are hidden;
- frame 758's camera is not drawn.

The PLY files keep everything.

## 8. Trajectory overlays and error plots

![RGB-D vs COLMAP, separate panels](plots/figures/rgbd_vs_colmap_trajectories.png)
![ATE over time](plots/figures/ate_over_time_rgbd_vs_colmap.png)
![Overlay, all systems](plots/trajectories.png)

## 9. Comparison

The two systems do different jobs, so this compares them metric by metric and declares no overall winner.

| | RGB-D odometry (this repo) | COLMAP |
|---|---|---|
| Input | RGB + registered depth | RGB only |
| Objective | causal, frame-to-frame metric motion, one pass, no memory | offline, global reconstruction: incremental registration plus repeated global bundle adjustment over all images |
| Output | a metric trajectory only; no map is stored | camera poses plus a sparse 3D point cloud (38k points), at arbitrary scale |
| Alignment for ATE | SE(3), no scale | Sim(3), scale fitted |

**Per metric:**
- **ATE (all GT frames).** RGB-D is lower: **5.79 cm** RMSE against 14.32 cm, median 5.32 against 9.72 cm, max 10.7 cm against 2.21 m.
  - Even without frame 758 (*diagnostic*), COLMAP is 9.43 cm RMSE with a lower median (5.21 cm), so it is about level with RGB-D on the median.
  - Note that the comparison favours COLMAP in principle, because a Sim(3) fit adds a free scale parameter that RGB-D doesn't get.
- **Frame-to-frame RPE.** Similar. Rotation medians are 0.267° (RGB-D) and 0.329° (COLMAP); translation medians are 4.0 mm and 5.3 mm (*diagnostic* scale for COLMAP). COLMAP's RMSE values are dominated by frame 758.
- **1 s RPE.** RGB-D is lower: rotation median 1.58° against 3.24°, translation median 2.58 cm against 5.24 cm (*diagnostic* scale).
- **Coverage and robustness.** Both cover every frame, but they count different things:
  - RGB-D tracked 791 of 791 consecutive pairs.
  - COLMAP registered 792 of 792 images into one model, one of them grossly wrong.
  - "Pairs tracked" and "images registered" are not the same quantity.
- **Runtime.** RGB-D: 382 s (2.07 FPS) on one CPU core, no GPU, 121 MB peak memory. COLMAP: 4,020 s using the GPU for SIFT and multiple CPU threads for mapping (peak RAM not recorded).
  - COLMAP's mapper runs repeated global optimisations that the odometry doesn't do at all, so the 10.5× difference is not a like-for-like efficiency comparison.
  - The odometry's main cost is brute-force matching, 75 % of its time.
- **Reconstruction output.** Only COLMAP produces a 3D model (`colmap/sparse_points.ply`). The odometry outputs only a trajectory: it builds a 3D point set from depth for each pair, then discards it.

## 10. Limitations and failed or abandoned experiments
- **Stopped trial run.** An earlier COLMAP trial ran at the same time as the RGB-D identity check, then I stopped it to protect the benchmark timings. Its partial model (547 images) was only used to test the figure script.
- **COLMAP timing may be slightly inflated.** While the final mapper ran (67 min), short single-core jobs also ran: evaluation scripts, figure tests and read-only code reviews.
- **The odometry and COLMAP use different camera models.** The odometry is pinhole only on images that still have fr1 lens distortion. COLMAP used the official distortion apart from k3.
- **Unexplained 4 % scale.** The RGB-D Sim(3) diagnostic scale of 0.9587 hasn't been explained. Candidates include the missing distortion model and the fr1 depth scale.
- **The odometry is not GT-free at frame 0.** It anchors frame 0 to ground truth. SE(3) alignment removes the effect on ATE, but the unaligned numbers depend on it.
- **fr1_xyz has no real loop,** so it can't show what loop closure would add.
- **Single runs.** Each COLMAP step ran once.
- **GPU readings cover the whole GPU,** not individual processes.

## 11. Reproduction

```bash
R=<repo root>; B=$R/results/benchmarks/tum_freiburg1_xyz; PY=$R/.pixi/envs/results/bin/python
SEQ=~/datasets/tum/rgbd_dataset_freiburg1_xyz
# 1. association + interpolated ground truth
$PY $B/scripts/associate.py --sequence $SEQ --out $B/dataset
# 2. instrumented Release build (separate worktree at 5ad0e3b)
git -C $R worktree add --detach /tmp/bench_wt 5ad0e3b && git -C /tmp/bench_wt apply $B/instrumentation/stage_timing.patch
cmake -S /tmp/bench_wt -B /tmp/bench_wt/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/bench_wt/build --target scratch_pipeline
# 3. warm-up + 3 timed runs (about 26 min; run alone)
$PY $B/scripts/run_benchmark.py --binary /tmp/bench_wt/build/scratch_pipeline --repo $R --frames-csv $B/dataset/frames.csv \
    --sequence $SEQ --out ~/slam_benchmarks/tum_freiburg1_xyz/rgbd_runs --runs 3
# 4. COLMAP baseline (about 67 min; run alone; refuses to overwrite an existing non-empty colmap/)
$PY $B/scripts/colmap_baseline.py --colmap /usr/bin/colmap --sequence $SEQ --frames-csv $B/dataset/frames.csv \
    --images-dir ~/slam_benchmarks/tum_freiburg1_xyz/colmap_images --out $B/colmap
# 5. evaluation, diagnostics, figures, environment record
$PY $B/scripts/evaluate.py --runs-dir ~/slam_benchmarks/tum_freiburg1_xyz/rgbd_runs --frames-csv $B/dataset/frames.csv --colmap-dir $B/colmap --out $B
$PY $B/scripts/colmap_diagnostics.py --bench $B
$PY $B/scripts/make_figures.py --bench $B
$PY $B/scripts/record_environment.py --bench $B --repo $R --build-dir /tmp/bench_wt/build --runs-dir ~/slam_benchmarks/tum_freiburg1_xyz/rgbd_runs
```

The full RGB-D run folders, including per-frame keypoint and correspondence dumps of about 175 MB per run, are kept outside the repository in `~/slam_benchmarks/tum_freiburg1_xyz/rgbd_runs/`. Their logs, pair files and trajectories are copied into `rgbd_odometry/run_logs/`.
