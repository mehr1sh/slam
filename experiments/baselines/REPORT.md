# External baselines, correctness audit and website: technical report (2026-11-14)

Scope: TUM RGB-D `freiburg1_xyz`, worktree `integration-teammate` (HEAD b636999, branch `website/academic-layout`).
Nothing was committed, pushed or deployed. `implementation/` was not touched. Labels: **[measured]**,
**[code]** (verified in source), **[hypothesis]**.

## 1. What was run

| Run | System / config | Input | Frames | Output dir (under `experiments/baselines/runs/`) |
|---|---|---|---|---|
| ours T0 | `scratch_pipeline` (our code; binary built 09:38 from HEAD) defaults | RGB-D | 788 | `ours/T0_full` |
| ours T0C | + `--pnp-iterations 300 --pnp-threshold 8 --feature-budget 0` | RGB-D | 788 | `ours/T0C_full` |
| ours noise / dropout / noise-noedge | T0 on derived depth; last one adds `--depth-edge-m 0` | RGB-D | 788 | `ours/T0_depth_*` |
| ORB-SLAM3 RGB-D / mono | v1.0 (0df83dd), official TUM1.yaml, Docker | RGB-D / RGB | 788 | `orbslam3/rgbd_full`, `orbslam3/mono_full` |
| ORB-SLAM3 RGB-D noise / dropout | same, derived depth | RGB-D | 788 | `orbslam3/rgbd_depth_*` |
| COLMAP 4.2.1 (CUDA, conda-forge) | SIFT, sequential matcher (overlap 20, quadratic), incremental mapper, intrinsics fixed | RGB | 788 | `colmap/fr1_xyz` (db, failed mappers), `colmap/diag_pinhole` (reported model) |
| COLMAP dense | undistorter → PatchMatch (geom. consistency) → fusion | RGB | 788 | `colmap/diag_pinhole/dense` (**still running at report time**) |
| RGB-D fusion | Open3D uniform TSDF, 1.25 cm, same depth, poses from each method vs GT | depth + poses | 788 | `fusion/` |

The frame list for every system is the project's tracked association
`tests/fixtures/stage1_ate_runs/scratch/rgbd_dataset_freiburg1_xyz/full/frames.csv` (798 RGB → 788 frames,
|t_rgb − t_depth| ≤ 20 ms). It has one 0.16 s gap (t = 1305031108.81–108.98), which is common to all methods.

## 2. Results [measured]

| Method | Align. | ATE [cm] | Sim(3) scale | Anchored final [cm] | RPE 1 s t [cm] / r [°] | RPE 1 frame [mm] | Untracked |
|---|---|---|---|---|---|---|---|
| Ours T0 | SE(3) | 5.52 | 0.970 | 14.8 | 3.84 / 2.23 | 5.6 | 0 |
| Ours T0C | SE(3) | 5.13 | 0.970 | 14.5 | 2.95 / 1.83 | 5.4 | 0 |
| ORB-SLAM3 RGB-D | SE(3) | 1.03 | 1.007 | 2.0 | 1.70 / 1.10 | 6.1 | 0 |
| ORB-SLAM3 mono | Sim(3) | 0.94 | 1.355 | — | 1.50 / 0.96 | 6.4 | 4 (initialisation) |
| COLMAP | Sim(3) | 0.99 | 0.046 | — | 1.68 / 1.19 | 5.3 | 0 |

Degraded depth (σ = 0.01·z² noise / 50% block dropout):
- **Ours:** 84.96 cm with noise (643 of 787 pairs failed; median 2 usable 3D points per pair, versus 485 with clean depth); 6.18 cm with noise and the depth-edge filter off; 5.46 cm with dropout.
- **ORB-SLAM3 RGB-D:** 1.04 cm with noise, 1.10 cm with dropout.

RGB-only vs RGB-D inside our pipeline (same 787 pairs): essential-matrix rotation 0.41° median (PnP 0.27°), essential-matrix translation direction 61° median (p95 134°).

RGB-D fusion against the GT-pose fusion:

| Poses | Accuracy (mean) | Completeness @2 cm | Points > 5 cm off |
|---|---|---|---|
| Ours T0 | 5.9 cm | 18% | 50% |
| ORB-SLAM3 RGB-D | 2.5 cm | 42% | 8% |
| COLMAP (GT Sim(3)) | 2.6 cm | 41% | 8% |
| ORB-SLAM3 mono (GT Sim(3)) | 1.9 cm | 56% | 1% |

COLMAP sparse model: 788/788 registered, 36,370 points, 1,082,660 observations (mean track 29.8), 0.86 px mean reprojection error. Time: 7 s features, 27 s matching, 55.4 min mapping.
ORB-SLAM3: one map, no resets. 65 keyframes (RGB-D) and 50 (mono); about 16 ms mean tracking per frame.
Wall-clock: ours T0 437 s, T0C 2,670 s; ORB-SLAM3 about 38–41 s including Docker start-up.

## 3. What was learned

1. **The gap to ORB-SLAM3 is accumulation, not per-pair accuracy.** Over 1 frame our RPE is at least as good (5.6 vs 6.1 mm). Over 1 s it is about 2× worse, and the anchored drift reaches 15 cm. Frame-to-frame composition never corrects errors; ORB-SLAM3 tracks against a local map with local BA. [measured + interpretation]
2. **Systematic ~3% scale bias in our translations** (Sim(3) scale 0.970 for T0 and T0C, 0.98 with dropout). ORB-SLAM3 on the same depth maps gives 1.007. Leading hypothesis: unmodelled fr1 lens distortion. Untested.
3. **Small baselines make RGB-only two-view translation unobservable.** This explains our 61° direction error, COLMAP's failed default initialisation (4,515/6,567 pairs planar/panoramic) and why monocular SLAM initialises over keyframes.
4. **With scale supplied, RGB-only trajectories are as good as RGB-D on this sequence** (ORB-SLAM3 mono 0.94 cm and COLMAP 0.99 cm, both Sim(3)). Depth's contribution here is metric scale and frame-to-frame observability, not extra accuracy.
5. **Our depth-edge filter is the fragile component under noise.** Dropout is harmless.
6. **Pose drift becomes duplicated geometry** in fusion (our cloud has 93k points against 78k in the reference). Holes are shared depth-sensor gaps, not pose errors.

## 4. Correctness audit of our trajectory and evaluation chain

Tools:
- `scripts/audit_ours_run.py`, run on all 5 of our runs; output in `ours/*/audit.json`.
- `tests/test_trajectory_conventions.cpp`: 12/12 pass, built against `git show HEAD:src/pipeline/pnp.cpp`.
- `tests/test_eval_trajectories.py`: all pass.

| # | Question | Verdict | Evidence |
|---|---|---|---|
| 1 | PnP and ICP conventions | **Correct, consistent.** PnP returns T_{j←i}, with X_j = R X_i + t (`projection.cpp:projectPoint`, `pnp.cpp:solvePnPDLT`). ICP returns the transform taking frame-(i+1) points into frame i (`rgbd_icp.cpp:registerFramesWithFeatures`), composed as `poses.back()*step` (`icp_sequence.cpp:136`). | Synthetic test: PnP matches T_{j←i} to 0.013°; the inverse is ≥10× worse. |
| 2 | Inversion | **Correct** (`accumulate.hpp:Inverse`). | A·A⁻¹ = I and (AB)⁻¹ = B⁻¹A⁻¹ to 1e-12. |
| 3 | Composition order | **Correct.** T_wc,k+1 = T_wc,k · T_{k+1←k}⁻¹ (`accumulate.hpp:AccumulateTrajectory`). | Known synthetic trajectory recovered to 1.3 mm. Real runs recomposed from `pairs.csv` to 1.4e-8 m. |
| 4 | c→w vs w→c | **Consistent.** Ground truth and exports are T_wc. COLMAP's w→c is inverted in `colmap_to_tum.py`. | A3: pairwise errors reproduced with G = T_gt,j⁻¹ T_gt,i to 4e-5°. The opposite convention gives 5× larger errors. |
| 5 | Anchor | **Correct.** T_wc[0] = T_gt[0] exactly. | A2 anchor difference 0 m / 2e-8°. |
| 6 | Failed / rejected pair | **Behaves as documented, but is a design weakness.** The previous pose is held (zero motion), the garbage pose is never read, later steps are unchanged, and the missed motion is never recovered (permanent offset). ICP instead uses constant velocity, so the two methods are inconsistent. | Unit tests. The noisy-depth run's 643 held pairs are reproduced exactly. |
| 7 | Timestamp / GT association | **Correct in the project evaluator.** `frames.csv` GT is interpolated at t_rgb and lies within 2.5 mm of the nearest raw sample (≤ 5 ms away). RGB–depth Δt ≤ 17.2 ms (median 7.3 ms), and that offset is not compensated. | A4. |
| 8 | Alignment, ATE, RPE | **Correct** in the new evaluator (Umeyama SE(3)/Sim(3), RPE over 1 s and 1 frame, one-to-one 20 ms association). The project's own tables report **unaligned, anchored ATE** and **RPE over 1 frame**, which are not comparable with published TUM numbers. | Synthetic tests: exact transform → ATE 6e-10; scale 1/0.37 recovered; injected 10 cm drift measured as 9.98 cm. |
| 9 | Export = in-memory | **Positions and rotations yes; timestamps no.** | Issue A below. |

**Issues found.**
- **A. Timestamps in our exported TUM file.** `apps/pipeline_main.cpp` (trajectory.txt writer, near lines 485–487) writes `double(k)`, the frame index, as the timestamp, even in TUM mode. External TUM tools cannot associate this file with ground truth without mapping index → t_rgb. Workaround: `audit_ours_run.py` writes `trajectory_tum.txt`. Suggested fix: write `frames.csv` t_rgb when `--tum-frames` is given. Core code was not changed.
- **B. Failure policy.** Held pose in PnP vs constant velocity in ICP. A held pose permanently drops the missed motion.
- **C. Depth-edge filter fragility under noise** (§2).
- **D. Unguarded DLT refit in `RansacPnP`** (`ransac.cpp`): the refit is accepted even when it has fewer inliers. `RansacEssential` has such a guard. Found by the 46→47 audit (`AUDIT_TUM_46_47.md`): on that pair, 19 of 20 archived seeds succeed and only the default seed fails, via sample 52 inliers → refit 13 → 22° error.
- **E. Uncommitted stray edit:** `src/pipeline/pnp.cpp:7` reads `#include <Eigen/Dwense>` (modified 09:46 today, not by this session). Any rebuild fails until it is reverted. Left untouched for you. All binaries used here predate it.
- **F. Website:** the old hero image `/slam/images/bunny-hero.png` did not exist (broken link); it has been removed.

## 5. Website
Single page `website/src/pages/index.astro`:
- text in `website/src/content/*.md`;
- every number in `website/src/data/results.json`, generated by `scripts/export_website_data.py`;
- figure captions, sources and "what it shows" in `website/src/data/figures.json`;
- components `Figure.astro` and `DataTable.astro`; images in `website/public/figures/`.

To update after a rerun: `python3 experiments/baselines/scripts/export_website_data.py && (cd website && npx astro build)`.

Validation:
- Build passes.
- All 16 registered figures are used and present in `dist`; no NaN/undefined in the HTML.
- Desktop (1280 px) and phone (390 px) screenshots were checked, and the layout issues found were fixed.
- Lint and type-check are not configured in the website (no `@astrojs/check`), so they were not run.
- The legacy pages `methodology.astro`, `results.astro` and `experiments/index.astro` still build but are no longer linked. Their stale content was left unchanged.
- Every trajectory label maps to a file in `runs/methods.json`. No OpenCV reference output is used anywhere.

## 6. Files added or modified
- **Added:** `experiments/baselines/**`. This includes the scripts `prepare_tum.py`, `eval_trajectories.py`, `plot_trajectories.py`, `audit_ours_run.py`, `fuse_rgbd.py`, `render_clouds.py`, `cloud_to_gt_frame.py`, `colmap_to_tum.py`, `make_depth_variants.py`, `run_colmap.sh`, `run_colmap_dense.sh`, `run_orbslam3.sh`, `export_website_data.py`; the tests; `orbslam3/Dockerfile`; `env/pixi.toml`; the papers; `RESEARCH_NOTE.md`; `AUDIT_TUM_46_47.md`; this report; and `runs/`, `logs/`.
- **Added (website):** `website/src/{components,content,data}/*` and `website/public/figures/*`.
- **Modified:** `website/src/pages/index.astro` (rewritten) and `website/src/styles/global.css` (rules appended).
- **Not committed.** `experiments/baselines/env/.pixi` (8.9 GB) and `runs/` (3 GB, including derived depth) should probably be git-ignored before any commit.
- **Docker:** image `slam-baselines/orbslam3:v1.0` (4.7 GB). No existing images were removed.

## 7. Reproduce
See `website/src/content/reproducibility.md`. Exact per-run commands are in `logs/ours_*_cmd.txt`, `runs/orbslam3/*/command.txt` and `runs/colmap/*/commands.txt`. The method list is `runs/methods.json`.

## 8. Incomplete, failures, limitations
- **COLMAP dense MVS:** running when this report was written (about 6 s per view; photometric and geometric passes). When `dense/fused.ply` exists, rerun `export_website_data.py` and the page will show the point count. For a figure, use `cloud_to_gt_frame.py` + `render_clouds.py`.
- **COLMAP with TUM's full distortion model failed.** Incremental at 16° and at 4°, and global, all failed. Root cause unknown. The reported model is PINHOLE.
- **ORB-SLAM3 map-point export** is not available in the stock examples. Only trajectories and keyframes were saved.
- **No RGB-only mode in our pipeline** beyond the per-pair essential-matrix diagnostic.
- **ICP was not run on TUM** (Bunny-only loader).
- **Only one sequence was evaluated.**
- The distortion hypothesis for the scale bias is untested.
- Timing is coarse: one laptop, including container start-up.
