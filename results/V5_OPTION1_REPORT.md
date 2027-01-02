# v5 (Option 1): joint 3D–2D + bearing-only fallback: gate report

Date: 2027-01-02. Branch `fix/slam-audit-phase1`, nothing committed. **Verdict: the 3-sequence gate FAILS on TorWIC trajectory quality** after the single allowed refinement pass.
- TUM is unchanged. TorWIC now tracks 100% of frames, but with 5.06 m ATE and 349 mm/s RPE.
- **Update (MASTER PROMPT 12, 2027-01-02).** v5 was kept as the final candidate by decision, evaluated on all 9 sequences with the same binary (§5), and promoted in `results/EOD_SUMMARY.md`, with v2's numbers kept alongside.

| Item | Value |
|---|---|
| Baseline | frozen v2, `build/rgbd_slam` SHA-256 `bd484b35…7968` (`git diff` was empty before starting) |
| v5 gate-1 binary | `d4bb6346834f0bdb5f45193ed06e54c437e4520e0c97e8a3145e871d20fde3e8` |
| v5 final binary (gate 1 + refinement) | `7a6438c8bf8bfc5c31a31b8c3395bffaeffaeb0bbd78b6518b8329ea58d6a916`, identical before and after the gate-2 runs |
| Build | clean rebuild, **0 warnings** (`-Wall -Wextra`); `test_slam` **25/25** checks pass (20 existing + 5 new) |
| Code size | +612 / −3 lines across 10 files: **435 estimator code lines** excluding comments and blanks (26 in headers, 409 in sources) plus 75 test lines. This is above the ~250–380 target. |

## 1. What was implemented

### Joint pose solver
`EstimatePoseJoint` is in `include/slam/pnp.hpp` and `src/pnp.cpp`. Pose convention: X_2 = R X_1 + t. The tangent is ξ = (ρ, φ) with the codebase's left update R ← Exp(φ)R, t ← Exp(φ)t + ρ.

1. **Rotation.** 2-point RANSAC (650 iterations, seed 12345) with Kabsch on the unit bearings of *all* matches. R = U diag(1, 1, det(U Vᵀ)) Vᵀ from the SVD of Σ f₂f₁ᵀ. Gate 10 px (angular). The result is refitted on its inliers twice.
2. **Translation given R.**
   - Each 3D–2D match gives [−1 0 x] t = Y_x − xY_z and [0 −1 y] t = Y_y − yY_z, with Y = RX.
   - 2-point RANSAC (all pairs when there are ≤ 30 points): 4×3 least squares per sample, inliers with z₂ > 0.1 and ≤ 4 px, then a least-squares refit.
   - With fewer than 2 depth inliers, t comes from the constant-velocity prior and only R is refined.
3. **Joint LM on SE(3).**
   - Cost = Σ Huber(3D–2D reprojection) + 0.25 · Σ Huber(bearing residual), Huber 2 px.
   - Bearing term: p₂ = R x₁ + α t, with the closed-form α = −((x₂ × Rx₁)·(x₂ × t)) / ‖x₂ × t‖², clamped to [0, 1/0.3]. α = 0 if ‖x₂ × t‖² < 1e−10. The term requires p₂,z > 0.1.
   - Residual π(K p₂) − u₂. Jacobians: ∂p₂/∂ρ = αI, ∂p₂/∂φ = −[p₂]×, ∂p₂/∂α = t.
   - α is eliminated by the damped 1×1 Schur complement W = I − J_α J_αᵀ / (J_αᵀ J_α + 1e−4). W = I when α is clamped.
   - **Weight choice.** Bearing terms cannot fix the scale of t, because α absorbs it, so they cannot override the metric translation set by the depth points. The constant 0.25 per bearing residual keeps ~500 bearings from dominating the *direction* of t over a handful of 3D–2D points.
   - Inlier re-selection at 3 px until stable, at most 10 rounds.
4. **Acceptance.** At least 30 joint inliers, finite pose, step ≤ 1 m and ≤ 30°.

### Frontend and system
In `src/frontend.cpp` and `src/system.cpp`:
- **`TrackJoint`.** The 3D–2D set is chosen exactly as in `TrackAgainstKeyFrame` (map points, else depth); every other match becomes a bearing.
  - It runs only after the complete v2 path has failed, including v2's candidate-promotion retry: first against the reference keyframe, then against the last tracked frame. `TrackLocalMap` runs afterwards.
  - A joint-tracked frame is never stored as the promotion candidate. Otherwise v2's promotion rule would create a keyframe on every frame.
  - The constant-velocity prior is held in `System`.
- **Demand-driven triangulation (`TriangulateKeyFramePoints`, DLT `TriangulatePoint`).**
  - Runs only for keyframes with < 120 keypoints that have sensor depth. I read "depth-backed" as sensor-depth keypoints, the depth-starvation signal; TUM keyframes never trigger it.
  - Gates: baseline ≥ 0.10 m; symmetric epipolar distance ≤ 1.5 px (in both images, F = K⁻ᵀ[t]×R K⁻¹); 0.5 ≤ z ≤ 40 m in both views; parallax ≥ 2.5°; reprojection ≤ 2 px in both views.
  - `backend.cpp` already skips the depth residual when depth = 0.
- **Keyframe 0** requires ≥ 5 depth keypoints and ≥ 100 keypoints. Earlier frames are logged as lost. TorWIC frame 0 (7 depth points) qualifies.

### Refinement pass (the one allowed)
In `src/backend.cpp`, with `PoseWellConstrained` in `pnp.cpp`:
- A keyframe is freed in bundle adjustment only if its map-point observations pass the **existing PnP uncertainty test**: predicted 1σ ≤ 2 cm / 1° at 1 px noise, from `PnPParams`.
- Otherwise it keeps its tracked pose, and its points are still optimised. No new parameters.

### Unit checks
- `joint pose: 4 depth + 60 depth-less matches, all inliers` and `joint pose: exact pose from 4 depth points + bearings` (error < 1e−6).
- `joint pose: pure rotation from 60 bearings, no depth, finite`.
- `triangulation: DLT recovers the point` and `triangulation: valid points created; low-parallax and off-epipolar points rejected` (20 points at 30 m and 10 points 4 px off the epipolar line, all rejected).

## 2. Gate results

All runs used the default config and were evaluated with `results/diagnostics_v2/evaluate.py` and `results/baselines/evaluate_baselines.py`.
- Gate 1 outputs: `results/v5_gate1_before_refinement/`.
- Gate 2 (final) outputs: `results/tum_final_v5/` and `results/torwic_final_v5/` (each with `metrics.csv`).

| Sequence | v2 (frozen) | v5 gate 1 | **v5 gate 2 (final)** | ORB-SLAM3 [Local Run, Prompt 10] | Gate criterion | Met? |
|---|---|---|---|---|---|---|
| fr1_desk | 24.8 mm, 99.7%, RPE 31.0 / 1.72 | 24.88 mm, 100% | **24.88 mm, 100%**, RPE 31.0 / 1.73 | 17.7 mm, 100% | ≥ 99%, ATE within ~2 mm of 24.8 | ✓ |
| fr1_room | 51.6 mm, 100%, RPE 42.2 / 2.02 | 51.63 mm, 100% | **51.63 mm, 100%**, RPE 42.2 / 2.02 | 64.5 mm, 100% | 100%, ATE ≤ ~55 mm | ✓ |
| TorWIC Aisle_CCW_Run_1, coverage | 0.09% (1 pose) | 100%, 0 lost | **100%, 0 lost** | 90.9% (largest of 3 maps) | ≥ 80–100% | ✓ |
| TorWIC Aisle_CCW_Run_1, SE(3) / Sim(3) ATE | — | 2466 / 2373 mm (s 1.062) | **5060 / 5060 mm (s 0.995)** | 1936 / 1931 mm | "geometrically plausible" | ✗ |
| TorWIC Aisle_CCW_Run_1, RPE 1 s | — | 375 mm / 4.34° | **349 mm / 1.45°** | 47 mm / 0.72° | | ✗ |
| TorWIC: keyframes / triangulated points / loops | 1 / 0 / 0 | 467 / 9195 / 0 | 425 / 8219 / 0 | — | | |
| Runtime (3 runs in parallel) | | 280 / 617 / 1322 s | 282 / 618 / 1231 s | 137 s (TorWIC) | | |

- **TUM is untouched.** On fr1_desk the joint fallback fired on exactly the 2 frames v2 lost (158, 166), which are now tracked. On fr1_room it never fired, no point was triangulated, and the trajectory file is byte-identical to v2's.
- **TorWIC:**
  - v5 is the first of our variants to track the whole run. The joint fallback handled 463 of 1065 frames (10 against the last frame), and 8,219 far-field points were triangulated.
  - The trajectory is not accurate. Its SE(3) ATE is 2.6× ORB-SLAM3's, with 7× its 1 s translational RPE. It is also worse than COLMAP's 657.7 mm (Sim(3), offline).

## 3. Diagnosis

**Gate 1.** An instrumented copy of the tree logged every joint estimate (`v5_gate1_before_refinement/joint_fallback_debug_log.txt`). The joint estimates relative to the reference keyframe were plausible: 0.1–2° and 0.01–0.5 m per keyframe step, mean 519 bearing inliers and 13.4 depth inliers.
- The 33 large trajectory jumps (up to 1.5 m / 41°; `trajectory_jumps_vs_gt.txt`) were created *after* tracking.
- Local BA moved joint-tracked keyframes whose few or far map points cannot constrain their pose. Frame 30, for example, is tracked to within 11 mm of its near-static ground truth, then moved 752 mm by BA on its 6 map points.
- The refinement pass fixed exactly this: the maximum per-frame rotation error fell from 41.0° to 4.5°, the 1 s rotational RPE from 4.34° to 1.45°, and the path length from 93.7 to 82.2 m (ground truth 80.9 m).

**Gate 2, what remains.** Per-frame translation error is still large:
- The median is 35 mm on a ~90 mm true step, with a p90 of 84 mm, and 34 frames have > 150 mm errors.
- Translation comes from only a few near-floor depth points: 17% of joint frames have fewer than 6 depth inliers, and 6% have fewer than 2 (translation from the prior).
- There is no loop closure to bound heading drift.
- Segment ATE grows from 217 mm (frames 0–300) to 3866 mm (frames 600–1066). Removing the rotation spikes changed which way the remaining errors add up, so the final ATE is larger than gate 1's. That is why ATE rose while RPE and path length improved.

Fixing this would need more than one small change:
- windowed optimisation that includes the 2D–2D constraints (a local BA over bearings or inverse-depth landmarks);
- a metric-scale term from many frames of floor depth;
- loop closure / place recognition that works on this scene.

That is the ORB-SLAM-style system ORB-SLAM3 provides. It is outside the brief's one-pass limit, so I stopped here.

## 4. State left for review

- **Working tree.** v5 is in `include/` and `src/`: `pnp.*`, `frontend.*`, `geometry.*`, `system.*`, `backend.cpp`, plus `tests/test_slam.cpp`. `build/rgbd_slam` is the v5 binary `7a6438c8…`.
  - Nothing is committed. Frozen v2 is `HEAD`; a backup is at `/tmp/claude-1000/s/065377488463/scratchpad/v2_src_pre_v3/`.
  - Reverting to v2 = `git checkout -- include src tests` plus a clean rebuild, then check the SHA `bd484b35…`.
- **Outputs.** `results/tum_final_v5/{fr1_desk,fr1_room}/`, `results/torwic_final_v5/Aisle_CCW_Run_1/` and `results/v5_gate1_before_refinement/`, each with `metrics.csv`.
- **Remaining 6 sequences.** Run later under MASTER PROMPT 12; see §5.
- **Untouched.** Every protected directory.

## 5. Full 9-sequence results (MASTER PROMPT 12)

- **Binary.** `build/rgbd_slam` SHA-256 `7a6438c8…a916`, identical before and after. The 6 remaining sequences ran in parallel with the default config.
- **Checks.** All 9 runs exited with code 0 and wrote only finite poses.
- **Metrics.** Computed by `results/diagnostics_v5/evaluate_v5.py`, with outputs `tum_v5.csv`, `tum_common.csv` and `torwic_v5.csv`, copied as `metrics_full.csv` into `results/tum_final_v5/` and `results/torwic_final_v5/`.

**TUM.** Sanity check: no regression vs v2. Four trajectories are byte-identical to v2; on fr1_desk, v2's 2 lost frames are recovered.

| Sequence | v2 ATE (cov.) | **v5 ATE (cov.)** | v5 RPE 1 s (mm / deg) | loops v2 / v5 | pre-final-BA RMS v2 / v5 (px) | joint frames | triangulated |
|---|---|---|---|---|---|---|---|
| fr1_xyz | 13.35 (100%) | **13.35 (100%)**, identical | 22.7 / 1.03 | 2 / 2 | 1.055 / 1.055 | 0 | 0 |
| fr1_desk | 24.84 (99.65%) | **24.88 (100%)** | 31.0 / 1.73 | 0 / 0 | 1.019 / 1.019 | 2 | 0 |
| fr1_room | 51.63 (100%) | **51.63 (100%)**, identical | 42.2 / 2.02 | 6 / 6 | 2.088 / 2.088 | 0 | 0 |
| fr2_xyz | 10.20 (100%) | **10.20 (100%)**, identical | 4.5 / 0.33 | 0 / 0 | 0.962 / 0.962 | 0 | 0 |
| fr3_long_office_household | 21.19 (100%) | **21.19 (100%)**, identical | 11.8 / 0.50 | 1 / 1 | 0.967 / 0.967 | 0 | 0 |

**TorWIC.**

| Run | v2 cov. | **v5 cov.** | SE(3) ATE (mm) | Sim(3) ATE (mm), scale | RPE 1 s (mm / deg) | path est / GT (m) | keyframes | triangulated | joint frames | loops |
|---|---|---|---|---|---|---|---|---|---|---|
| Aisle_CCW_Run_1 | 0.09% | 100% | 5060 | 5060 (0.995) | 349 / 1.45 | 82.2 / 80.9 | 425 | 8219 | 463 | 0 |
| Aisle_CCW_Run_2 | 0.09% | 99.8% | 3537 | 3518 (1.036) | 470 / 1.42 | 83.2 / 80.7 | 438 | 6875 | 559 | 0 |
| Aisle_CW_Run_1 | 0.10% | 99.9% | 743 | 743 (0.999) | 81 / 0.81 | 83.6 / 79.8 | 452 | 6851 | 364 | 0 |
| Aisle_CW_Run_2 | 0.09% | 100% | 2464 | 2460 (1.013) | 313 / 1.54 | 96.4 / 79.1 | 489 | 6281 | 525 | 0 |

- **Lost frames.** Across all 4 TorWIC runs v5 lost only 3 frames (CCW_Run_2 frames 59 and 134, CW_Run_1 frame 993).
- **Comparison with ORB-SLAM3** (largest map, SE(3)): 1936 / 1218 / 855 / 252 mm at 90.9 / 86.0 / 86.1 / 43.9% coverage.
  - v5 is more accurate only on CW_Run_1 (743 vs 855 mm, at higher coverage).
  - It is 2.6–9.8× worse on the other three runs.
  - Its 1 s RPE is worse on all four (81–470 vs 45–52 mm).
- **Why.** The diagnosis in §3 holds on all four runs: open-loop per-frame translation noise from sparse floor depth, with no warehouse loop closure.
