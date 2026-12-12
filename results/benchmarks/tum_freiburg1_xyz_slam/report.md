# RGB-D SLAM mode vs frame-to-frame odometry: TUM fr1_xyz and the synthetic Bunny

This is a benchmark of the new `scratch_pipeline --mode slam`, which adds:
- keyframes and a persistent landmark map;
- local bundle adjustment (BA);
- appearance-based loop closure with geometric verification;
- an SE(3) pose graph.

It is compared with the unchanged default odometry mode on the same inputs. All numbers come from the files in this directory. Ground truth is read only by `scripts/evaluate_slam.py`, after estimation has finished.

## 1. What was run

| | |
|---|---|
| Binary | `scratch_pipeline`, Release build of the working tree on `fix/ransac-refit-guard` (base `b0bb31a`, uncommitted SLAM changes), sha256 `1d3a96fd…14d1` |
| TUM input | The 792 associated frames of `../tum_freiburg1_xyz/dataset/frames.csv`, the same association as the odometry benchmark. SLAM mode reads only the `frame`, `t_rgb`, `rgb` and `depth` columns. |
| TUM intrinsics | fr1 RGB 517.3, 516.5, 318.6, 255.3. The `slam_distortion` run also passes `--distortion 0.2624,-0.9531,-0.0054,0.0026,1.1633`. |
| Bunny input | `data/synthetic_bunny`, 36 frames (a closed orbit) |
| Odometry baseline, TUM | `../tum_freiburg1_xyz/rgbd_odometry/trajectory.txt` (benchmark run1). Re-running the new binary in default mode reproduces it byte for byte (§6). |
| Odometry baseline, Bunny | `runs/bunny/odometry`, made by the new binary. It is byte-identical to the output of the code before the change (§6). |
| Evaluation | ATE after SE(3) Umeyama alignment (no scale) over every frame with ground truth: 788 TUM frames, 36 Bunny frames. RPE per Sturm et al. over 1 frame and 1 s. The code is the same `traj_metrics.py` as the odometry benchmark. |
| Timing | Each run is timed with `scripts/run_slam.py` (wall time, CPU and peak RSS via `wait4`). `slam_default` on TUM ran alone. The other five TUM runs ran **concurrently**: 5 single-threaded processes on 24 logical CPUs. Their wall times are therefore indicative only, about 5–18 % above the solo run. |

The SLAM trajectory starts at the identity pose. The odometry trajectory is anchored to the ground-truth pose at frame 0. SE(3) alignment removes this difference.

## 2. Results: TUM fr1_xyz (real data)

| Configuration | ATE RMSE | median | max | rotation RMSE after alignment | RPE 1 frame, translation RMSE | RPE 1 s, translation / rotation RMSE | keyframes | landmarks | loops accepted / candidates | lost | wall time | peak RSS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Odometry (production default) | 57.86 mm | 53.24 | 107.0 | 4.89° | **5.39 mm** | 38.6 mm / 2.22° | – | – | – | 0 failed pairs | 381.8 s | 121 MB |
| **SLAM, default** (BA + loop closure) | **17.31 mm** | 12.64 | 72.8 | 3.69° | 8.88 mm | 29.6 mm / 1.42° | 80 | 8,837 | 37 / 189 | 0 | 570.3 s (solo) | 109 MB |
| SLAM, without BA | 17.40 mm | 11.98 | 55.2 | 2.21° | 7.76 mm | 26.0 mm / 1.70° | 76 | 8,436 | 27 / 172 | 0 | 667.9 s* | 97 MB |
| SLAM, without loop closure | 49.75 mm | 42.54 | 99.3 | 6.44° | 9.35 mm | 35.1 mm / 1.64° | 76 | 9,155 | 0 / 0 | 0 | 600.0 s* | 101 MB |
| Keyframe tracking only (no BA, no loop closure) | 31.86 mm | 30.32 | 61.8 | 4.40° | 8.39 mm | 26.4 mm / 1.64° | 75 | 9,734 | 0 / 0 | 0 | 597.8 s* | 95 MB |
| SLAM + fr1 distortion model | **16.13 mm** | 11.20 | 47.6 | 2.66° | 7.91 mm | 27.2 mm / 1.15° | 77 | 8,218 | 31 / 176 | 0 | 679.8 s* | 104 MB |
| SLAM, default, repeated | identical to the default run (every output file byte-identical) | | | | | | | | | | 672.4 s* | 109 MB |

\* These runs were concurrent, so their timings are indicative only. The odometry runtime is the mean of the odometry benchmark's three solo runs.

Activity of the default SLAM run (`runs/tum_fr1_xyz/slam_default/slam_summary.json`):
- 117 local BA runs (1,752 LM iterations); 2,193 outlier observations removed.
- 37 pose-graph optimisations; 773 landmarks fused.
- 0 relocalisations.
- Stage times: tracking 370.5 s, loop closure 90.0 s, features 84.7 s, loading 22.6 s, local BA 1.4 s, final BA 0.5 s.

Outcomes of the 189 loop candidates (`loops.csv`):

| Outcome | Count |
|---|---|
| Accepted | 37 |
| PnP failed | 37 |
| Independent 3D-3D depth check failed | 30 |
| Verified, but another candidate of the same query was selected | 25 |
| Too few PnP inliers | 24 |
| Too few 2D-3D correspondences | 13 |
| Inlier ratio too low | 10 |
| Too few descriptor matches | 7 |

![TUM trajectories and ATE](figures/tum_fr1_xyz_trajectories_ate.png)
![TUM ablation](figures/tum_fr1_xyz_ablation.png)

## 3. Results: synthetic Bunny

| Configuration | ATE RMSE | median | max | RPE 1 frame, translation / rotation RMSE | keyframes | landmarks | loops accepted / candidates | wall time | peak RSS |
|---|---|---|---|---|---|---|---|---|---|
| Odometry (production default) | 15.36 mm | 11.28 | 26.8 | 4.95 mm / 0.56° | – | – | – | – | – |
| **SLAM, default** | **3.42 mm** | 2.70 | 6.1 | 2.62 mm / 0.34° | 31 | 3,424 | 1 / 66 | 22.9 s | 45 MB |
| SLAM, without BA | 9.87 mm | 9.28 | 19.1 | 6.01 mm / 0.67° | 30 | 3,215 | 1 / 63 | 24.4 s | 44 MB |
| SLAM, without loop closure | 6.78 mm | 4.24 | 18.4 | 2.21 mm / 0.29° | 32 | 3,547 | 0 / 0 | 14.3 s | 45 MB |
| Keyframe tracking only | 11.50 mm | 9.25 | 20.3 | 5.98 mm / 0.67° | 30 | 3,243 | 0 / 0 | 13.1 s | 45 MB |
| SLAM, default, repeated | identical (byte-identical outputs) | | | | | | | 24.5 s | 45 MB |

The Bunny runs were made one after another while the TUM runs were also executing, so their timings are indicative only.

![Bunny trajectories and ATE](figures/bunny_trajectories_ate.png)
![Bunny ablation](figures/bunny_ablation.png)

## 4. What the measurements support, and what they do not

**What the measurements support:**
- **SLAM vs odometry.** Global accuracy improves substantially on both sequences: ATE drops from 57.9 to 17.3 mm on TUM and from 15.4 to 3.4 mm on the Bunny. On TUM, frame-to-frame RPE gets worse (8.9 against 5.4 mm). Keyframe-based tracking and map corrections trade local smoothness for less global drift.
- **Keyframe tracking.** Tracking against a keyframe and the map, rather than the previous frame, already cuts TUM ATE from 57.9 to 31.9 mm with no BA and no loop closure.
- **Loop closure** is the main contributor on TUM: 49.8 mm without it against 17.3 mm with it. fr1_xyz has no true loop, but the camera returns to the same viewpoints repeatedly. On the Bunny, its one accepted closure (orbit end to start) lowers ATE from 6.8 to 3.4 mm.

**What they do not support:**
- **BA on real data.** On the Bunny, BA clearly helps: 9.9 to 3.4 mm with loop closure, 11.5 to 6.8 mm without. On TUM it does **not**:
  - With loop closure, ATE is unchanged (17.31 against 17.40 mm), while the maximum error (72.8 against 55.2 mm) and rotation error (3.69° against 2.21°) get worse.
  - Without loop closure, BA makes ATE worse (49.8 against 31.9 mm).
  - **We therefore do not claim that BA improves accuracy on real data.** Likely causes, none of them verified:
    - The depth noise model is too optimistic for the Kinect.
    - The RGB and depth images are captured up to 17 ms apart (|Δt| mean 6.3 ms), which matters under fr1's fast motion.
    - Rolling shutter and motion blur.
    - Lens distortion is not modelled in the default run.
- **The distortion model** improves TUM ATE slightly (16.13 against 17.31 mm) and the maximum error clearly (47.6 against 72.8 mm). This is a single run, and any parameter change perturbs keyframe and loop decisions. Treat it as indicative, not established.
- **The 72.8 mm maximum** of the default TUM run is a single-frame spike at about t = 21.7 s (see the ATE plot), not a sustained failure.

## 5. Changes made during validation

The first implementation's BA made the Bunny ATE *worse*: 16.15 mm with BA against 9.87 mm without.

**Diagnosis.** The cost was dominated by the depth residuals. Their standard deviation (σ_z = 0.0012·z², about 0.3 mm at 0.5 m) ignores that depth is read at a keypoint which is itself uncertain by about a pixel. On a slanted surface that adds about |∇Z| per pixel of error.

**Fix.** BA now uses σ_z² = (c·z²)² + (σ_px·|∇Z|)². Here |∇Z| is computed per keypoint from the frame's own depth image (central differences), and σ_px is the existing 1 px reprojection sigma. No ground truth is involved and no new tuned value was introduced. The old behaviour stays available with `--slam-ba-no-depth-gradient-noise`, which reproduces 16.15 mm.

**Results on the Bunny with the fix:**

| Configuration | ATE |
|---|---|
| Default SLAM | 3.42 mm |
| Without BA | 9.87 mm |
| Without loop closure | 6.78 mm |
| Neither | 11.50 mm |

**Unit test.** `tests/slam/test_slam_system.cpp` [0] checks the gradient on a synthetic slanted plane.

**Ruled out.** The Bunny renderer samples pixel centres at x + 0.5 (`reference/opencv_slambook2/src/render/rasterizer.cpp:77`). Correcting the principal point by half a pixel changed ATE by less than 0.1 mm, so this was not the cause.

## 6. Regression and determinism checks

- **Odometry mode is unchanged:**
  - The default `scratch_pipeline` output on the Bunny is byte-identical to the build before the change: `diff -r` over every output, including the keypoint and correspondence dumps.
  - Default odometry on the full fr1_xyz (792 frames) with the new binary is byte-identical to the odometry benchmark's run1: `trajectory.csv`, `trajectory.txt`, `pairs.csv`, `summary.txt` and every keypoint and correspondence file (`~/slam_benchmarks/tum_freiburg1_xyz_slam/odometry_regression`).
- **Determinism:** two SLAM runs with the same configuration produce byte-identical `trajectory.txt`, `keyframes.txt`, `landmarks.ply`, `loops.csv`, `trajectory_states.csv`, `ba_log.csv` and `pose_graph_log.csv`, on TUM (792 frames) and on the Bunny.
- **Ground-truth independence:** `test_slam_system` runs SLAM in two settings:
  - on a Bunny copy without `groundtruth.txt`, and on one with a corrupted `groundtruth.txt`;
  - with a frames.csv whose gt columns are removed, and with one whose gt columns are corrupted.

  All of these produce trajectories identical to the original.
- **Test suite:** 33/33 ctest pass with `SLAM_TUM_ROOT` set, so the locked TUM baseline test runs instead of skipping. There are 8 new SLAM tests:
  - distortion, SE(3), map;
  - BA (synthetic recovery, gauge, disconnected components, outliers, degenerate cases, cost monotonicity);
  - pose graph (Jacobians, loop correction, wrong-loop robustness, disconnected graph);
  - place recognition, loop verification (true revisit accepted, wrong candidates rejected), end-to-end system.

## 7. Limitations

- One real sequence, with no true loop closure. A real-world loop test needs another sequence; none was downloaded.
- Relocalisation is implemented, but no frame was ever lost in these runs, so it is untested end to end.
- Accepted loops are not checked individually against ground truth. Their effect shows only through ATE.
- The SLAM thresholds are the design defaults. They were not tuned on fr1_xyz, and the Bunny was used only for the diagnosis in §5.
- SLAM runtime is about 1.5× odometry: tracking against keyframes still uses brute-force matching, and place recognition plus verification adds about 90 s.
- Timings other than the solo `slam_default` run on TUM were measured under concurrent load.

## 8. Reproduce

```bash
R=<repo>; PY=$R/.pixi/envs/results/bin/python; B=$R/results/benchmarks/tum_freiburg1_xyz_slam
cmake -S $R -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
BASE=(--repo $R --mode slam --tum-frames $R/results/benchmarks/tum_freiburg1_xyz/dataset/frames.csv
      --tum-sequence ~/datasets/tum/rgbd_dataset_freiburg1_xyz --intrinsics 517.3,516.5,318.6,255.3)
W=~/slam_benchmarks/tum_freiburg1_xyz_slam      # scratch_pipeline refuses to write SLAM output inside results/benchmarks
$PY $B/scripts/run_slam.py --name slam_default --out-root $W -- build/scratch_pipeline "${BASE[@]}"
$PY $B/scripts/run_slam.py --name slam_no_ba   --out-root $W -- build/scratch_pipeline "${BASE[@]}" --no-ba
$PY $B/scripts/run_slam.py --name slam_no_loop --out-root $W -- build/scratch_pipeline "${BASE[@]}" --no-loop-closure
$PY $B/scripts/run_slam.py --name slam_distortion --out-root $W -- build/scratch_pipeline "${BASE[@]}" \
    --distortion 0.2624,-0.9531,-0.0054,0.0026,1.1633
# Bunny: build/scratch_pipeline --repo $R --mode slam --out <dir>   (odometry: omit --mode slam)
# copy runs into $B/runs/..., then:
$PY $B/scripts/evaluate_slam.py --gt $R/results/benchmarks/tum_freiburg1_xyz/dataset/groundtruth_interp.txt \
    --odometry odometry=$R/results/benchmarks/tum_freiburg1_xyz/rgbd_odometry/trajectory.txt \
    --runs slam_default=$B/runs/tum_fr1_xyz/slam_default ... --out $B/evaluation/tum_fr1_xyz.json
$PY $B/scripts/make_figures.py --bench $B
```
