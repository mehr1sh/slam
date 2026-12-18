# Optimisation audit, corrected COLMAP baseline and Phase 3 depth sampling

Work done on branch `fix/slam-audit-phase1` (2026-12-17), merged into `main` 2026-12-19. One sequence per dataset (TUM fr1_xyz, 788 frames with ground truth; synthetic Bunny, 36 frames).
Treat every difference here as evidence from one sequence, not as a general result.
Dashboard: `dashboard.html`. Solver mathematics: `OPTIMISATION_MATH.md`. Scripts: `scripts/`.

## 1. Corrected COLMAP baseline (Part A)

**Root cause of the earlier failure.** The repo's earlier FULL_OPENCV attempt ("no acceptable initial pair, root cause not determined", `experiments/baselines/RESEARCH_NOTE.md`) reproduced exactly: 1000 initial pairs were tried and all rejected.
- Changing only the model to OPENCV (k3 dropped) let the mapper initialise immediately.
- COLMAP's camera sanity check `Mapper.max_extra_param` defaults to 1.0, and the TUM k3 is 1.1633, so the true calibration was being rejected as "bogus".
- Setting `--Mapper.max_extra_param 2` raises only that validity threshold; the camera model and parameters are unchanged.

**Distortion check.** Over 60 image pairs, undistorting with the TUM coefficients lowers the median epipolar residual from 0.281 px to 0.238 px (42 of 60 pairs improve). Negating the coefficients, as a control, raises it to 0.352 px. The images are distorted, and the coefficients are in OpenCV order.

**Setup.**
- Original SIFT features and matches.
- One shared FULL_OPENCV camera: fx 517.3, fy 516.5, cx 319.1, cy 255.8. This is the TUM principal point +0.5 px for COLMAP's corner-origin pixel convention.
- Geometric verification recomputed with this camera.
- No pose priors; seed 1.

| System (788 common frames) | ATE Sim(3) mm | Rot RMSE ° | RPE 1 s mm / ° | Paired Δ vs A, 95% block-bootstrap CI |
|---|---|---|---|---|
| **COLMAP A**: calibration fixed (798/798 registered; params verified unchanged after mapping; 40 min, 3.9 GB) | **9.23** | 1.67 | 15.5 / 0.94 | reference |
| COLMAP, repo PINHOLE model (earlier reported baseline) | 9.99 | 2.28 | 17.0 / 1.17 | +0.2 … +1.2 |
| COLMAP B: focal and distortion refined, pp fixed — **failed self-calibration** | 71.01 | 9.11 | 113.8 / 8.28 | +52.1 … +72.8 |
| Our SLAM, full defaults (RGB-D) | 13.86 (SE3 14.36) | 2.09 | 22.0 / 1.31 | **+3.0 … +6.2** |
| Our SLAM + lens distortion (RGB-D) | 11.80 (SE3 11.87) | 1.63 | 19.1 / 0.96 | +1.4 … +3.7 |

COLMAP B finished (9427 s) but its self-calibration collapsed on this sequence: the final camera has fx 258.6 / fy 384.6 px (true 517.3 / 516.5) with implausible distortion (k2 −0.77, k3 0.59, k4–k6 non-zero), and a second 2-image model was produced. It is kept as a documented failure, not as a calibration result or a measure of what COLMAP can do; A is the fair baseline. Numbers: `visual_inspection/final_comparisons/fair_eval_colmapA_colmapB_full_vo.json`.

SE(3) ATE is N/A for COLMAP: it is RGB-only and monocular, so its scale is arbitrary (Sim(3) scale 0.047). Our SLAM uses depth and is metric.

**Conclusion.** With a correct shared calibration, COLMAP is more accurate than our SLAM on this sequence, by a statistically clear margin.
- The earlier finding that "SLAM is comparable or better" came from the per-image, miscalibrated SIMPLE_RADIAL COLMAP project (18.67 mm). That comparison was not fair to COLMAP.
- COLMAP is an offline global method; our SLAM is causal. A gap of this size is expected, not a defect.

## 2. Ablations (Part G). TUM ATE SE(3), mm; seed 1 unless noted

| Config | TUM | Bunny | Notes |
|---|---|---|---|
| VO (frame-to-frame) | 57.9 | 15.4 | |
| SLAM, no BA, no loop | 29.9 (seeds 2/3: 46.9, 43.7) | 10.4 | **high seed variance** |
| SLAM, BA, no loop | 48.6 (seeds 2/3: 51.3, 40.7) | 6.6 | |
| SLAM, no BA, loops | 17.1 | 8.9 | |
| Loop: detection and verification only | 48.6 | 6.6 | identical to no-loop, as it must be (sanity check) |
| Loop: + PGO only | 40.8 | 4.7 | |
| Loop: + landmark fusion only | **15.8** | **3.4** | fusion carries almost all of the loop benefit |
| Loop: + BA-after only | 51.5 | 6.6 | no benefit alone |
| Full (current defaults) | **14.36** (seeds 2/3: 14.38, 14.51) | 3.33 | stable across seeds |
| Full, BA without depth residual | 16.7 | **38.1** | the depth residual is essential on Bunny |
| Full + lens distortion | 11.9 | N/A (synthetic, no distortion) | |
| Full + bilinear landmark depth (Phase 3) | 14.46 | 3.07 | see §4 |

The interpretation answers below reuse the seven questions from Part G of the brief.
- **Loop closure.** Loop closure improves accuracy, and the gain comes from landmark fusion, not from the pose graph. On TUM, PGO alone recovers only about 8 mm of the roughly 34 mm gain from full loop closure. Loop-triggered BA alone does nothing measurable.
- **BA without loops.** On TUM, whether BA helps without loops cannot be decided. The no-loop configurations vary by 10–17 mm across RANSAC seeds, which exceeds the BA/no-BA difference (seed means 40.2 mm without BA vs 46.8 mm with). The seed-1 observation "BA hurts" is not supported. On Bunny, BA helps clearly (10.4 → 6.6 mm).
- **Full configuration.** The full configuration is seed-stable (14.36–14.51 mm); the no-loop configurations are not.

## 3. Optimisation audit (Parts B and C)

The full derivations are in `OPTIMISATION_MATH.md`. Measured BA behaviour:

| | TUM full | Bunny full |
|---|---|---|
| BA calls / mean iterations | 121 / 13.9 | 32 / 4.3 |
| Calls at the 15-iteration cap | **78.5%** | 0% |
| Median depth χ² per residual, initial → final | 4.7 → **2.8** (1.0 expected) | 0.23 → 0.2 |
| Median reprojection χ² per observation, final | 0.92 | — |

**Defects:** none confirmed in the solvers.
- The Jacobians are verified against finite differences.
- The gauge handling is correct.
- Disabling a stage changes results exactly as the code paths predict; for example, loop detection alone leaves the result identical to no loop closure.

**Concerns, in priority order:**
1. **The depth residual model is inconsistent with TUM.** The final depth χ² is about 2.8 times its expected value, and BA rarely converges within 15 iterations. On Bunny, where the depth model is exact, BA converges in about 4 iterations.
   - Prime suspect, not yet tested: RGB-to-depth timing offsets. frames.csv shows |dt| ≈ 15 ms between RGB and depth, which at fr1_xyz speeds is several millimetres.
   - Next experiment: fit σ_z from the residuals and gate by |dt|. This is one change, and it does not use ground truth.
2. **Outliers are removed after the final solve, with no re-solve.** The returned state was fitted with outliers present (Huber-downweighted).
3. **PGO odometry edges use a fixed information matrix.** The Phase 2 PnP pose σ is available to weight them instead.
4. **Final global BA uses a dense reduced camera system.** Its cost is cubic in the number of keyframes; this is fine at 75 keyframes.
5. **Bunny "BA-after only" reproduces the no-loop result exactly**, even though 2 loops were accepted. This is plausible (window BA around both loop ends, with no correction applied), but not investigated.

**Roadmap (not implemented; each would need its own before/after experiment):** depth σ calibration and dt gating (1); re-solve after outlier removal (2); covariance-weighted odometry edges (3); a sparse Schur solver only if keyframe counts grow (4).

## 4. Phase 3: depth sampling (Part E)

**Finding.** Landmark creation and BA read depth at different locations:
- Tracking back-projects new 3-D points with the front end's **truncated-pixel** depth.
- BA's depth residual compares against the **bilinear** sample from `PrepareSlamFrame`.

On TUM depth images, the two differ by a median of 0.49 mm, a p90 of 3.5 mm and a p99 of 14 mm, with a systematic mean of −0.54 mm.

**Changes:**
- `detail::SampleKeypointDepth` was extracted from `PrepareSlamFrame`. The output is byte-identical.
- New test `tests/slam/test_depth_sampling.cpp` covers:
  - a slanted plane: bilinear is exact; truncation is biased by −1.5 mm;
  - an integer pixel location;
  - a discontinuity: the gate rejects it; with the gate disabled, bilinear mixes the two surfaces, which is documented;
  - invalid pixels and image bounds;
  - a curved surface: 0.04 mm error for bilinear vs 1.37 mm for truncation;
  - pixel noise: 1.34 mm vs 2.53 mm.
- Opt-in `SlamParams::landmark_depth_bilinear` (`--slam-landmark-depth-bilinear`); the default is unchanged.

**Before/after (one change):**
- Bunny: 3.33 → 3.07 mm.
- TUM: 14.36 → 14.46 mm, paired CI [−0.8, +1.1] mm, so no detectable change. Rotation RMSE 2.09° → 1.85°. Depth χ² per residual 2.84 → 2.53.

**Decision.** The default stays unchanged, because the real-data evidence is neutral. Making it the default is reasonable on consistency grounds if you agree.

## 5. Forensic conclusions (Part H)

- **Ground truth and the estimator.** No ground truth enters the estimator: SLAM reads only the frame, t_rgb, rgb and depth columns. The ground truth in frames.csv is read only by the evaluators.
- **The earlier "suspiciously good vs COLMAP" result is explained.** It came from a weak COLMAP baseline (per-image intrinsics, focal length 525–582 px, principal point fixed at the image centre). With a correct COLMAP baseline, our SLAM is not better.
- **Development-time leakage.** Parameters were chosen while looking at TUM ATE across earlier phases, so the TUM numbers are not held-out. A held-out sequence needs a dataset download, which needs your approval.
- **Single-run claims need seeds.** The no-loop variance of 10–17 mm shows that one seed is not enough.
- **Not done:** a SLAM run without any depth (depth-free tracking is not supported; only the BA depth term can be switched off); an optional COLMAP run with principal-point refinement.

## 6. Environment notes

- `/home` is 99% full (3.5 GB free).
- The earlier scratch audit directory (fair_eval.py and the Phase 2 audit REPORT.md) was cleared by scratch cleanup. The evaluator was rewritten into `scripts/fair_eval.py`.
- Runtimes were measured while COLMAP was running on the same machine, so they are indicative only.
