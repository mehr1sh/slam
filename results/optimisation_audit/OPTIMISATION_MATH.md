# Optimisation audit: what each solver actually computes

Read from the code on branch `fix/slam-audit-phase1` (uncommitted working tree, 2026-12-16).
Conventions: `Twc` = camera→world, `Tcw = Twc⁻¹`. `Exp`, `Log` are SE(3)/SO(3) maps from `src/slam/se3.cpp` /
`src/pipeline/refine.cpp`. All solvers are hand-written Eigen code, no Ceres/g2o/OpenCV.

## Inventory

| Solver | Where called | Scope | Variables |
|---|---|---|---|
| `RefinePnP` (`src/pipeline/refine.cpp:42`) | every tracked frame, after RANSAC-PnP (odometry and SLAM tracking; loop PnP) | 1 pose | 6 |
| `LocalBundleAdjustment` (`src/slam/bundle_adjustment.cpp:240`) | (a) after each new keyframe, window = newest `ba_window` (= 8) keyframes by id, not covisibility; (b) after an accepted loop, covisible window around both ends (`run_local_ba_after`); (c) once at the end over **all** keyframes (`final_ba`) | window of keyframes + their landmarks | 6·K + 3·L |
| `OptimizePoseGraph` (`src/slam/pose_graph.cpp:125`) | on each accepted loop (`apply_pose_graph`) | all keyframes | 6·K |

Not present: incremental/iSAM-style solvers, marginalisation (window edges are hard-fixed, not marginal priors),
covisibility-weighted global BA triggered by loops, Sim(3) pose graph (not needed: depth fixes scale),
online calibration of intrinsics/distortion, IMU.

## 1. PnP refinement (`RefinePnP`)

- **State:** `R, t` of `Tcw` (6 DoF). Update on the left: `R ← Exp(δφ) R`, `t ← Exp(δφ) t + δρ`, SVD re-orthonormalisation after each accepted step.
- **Residual:** `e_k = π(K (R X_k + t)) − u_k` (pixels), observations are the RANSAC inliers.
- **Robust loss:** Huber, cost `½‖e‖²` for `‖e‖ ≤ δ`, else `δ(‖e‖ − δ/2)`; applied by IRLS weight `w = min(1, δ/‖e‖)`.
- **Jacobian:** analytic, `∂e/∂(δρ,δφ) = J_π · [I, −[X_c]×]`, with `J_π` the 2×3 projection Jacobian (fx/z, −fx x/z², …).
- **Normal equations:** `(Σ wJᵀJ + λI) δ = −Σ wJᵀe`, 6×6 dense, LDLT.
- **Damping:** Levenberg (`λI`), `λ₀ = 1e-3 · mean diag(H)`; accept → `λ/3`, reject → `λ·4`, up to 10 tries per iteration.
- **Gauge:** none needed (world points fixed).
- **Convergence:** step norm < 1e-10, or relative decrease < 1e-12, or 50 iterations.
- **Complexity:** O(N) per iteration.
- **Uncertainty (Phase 2):** `PnPPoseStd()` (`src/slam/loop_closure.cpp`) forms `σ²(JᵀJ)⁻¹` with `σ = max(rms, 0.5 px)` via `detail::LineariseObservation`; used to reject poorly constrained poses (thresholds 2 cm / 1°).

## 2. Local / global bundle adjustment (`LocalBundleAdjustment`)

- **State:** `Tcw` for each non-fixed window keyframe (left update `[I, −[X_c]×]`), world points `X_j ∈ ℝ³`.
- **Residuals per observation** (`detail::LineariseObservation`, `bundle_adjustment.cpp:103`):
  - reprojection `r_px = (π(K X_c) − u)/σ_px`, σ_px = 1;
  - depth, when valid and `use_depth`: `r_z = (z_c − z_meas)/σ_z`, `σ_z² = σ_axial(z)² + (σ_px·|∇Z|)²`,
    `σ_axial = a + b(z − z0)²` (Kinect axial model, a 1.2 mm, b 1.9 mm, z0 0.4 m; default since Phase 1) or the legacy `c z²`.
- **Objective:** `Σ ρ_H(‖r_px‖; 2) + Σ ρ_H(|r_z|; 2)` (Huber in whitened units).
- **Jacobians:** analytic; verified against finite differences in `tests/slam/test_bundle_adjustment.cpp` §9.
- **Normal equations:** block-sparse `[[H_cc, W],[Wᵀ, V]]`, `V` block-diagonal 3×3 per point.
- **Linear solver:** Schur complement on points (`SolveStep`, `:185`): each damped `V_j` is inverted via 3×3
  eigen-decomposition (points with near-singular `V_j` are held fixed for that step), reduced camera system
  `S = H_cc − W V⁻¹ Wᵀ` is assembled **dense** and solved with LDLT, falling back to column-pivoted QR if the
  residual check fails; points recovered by back-substitution.
- **Damping:** Marquardt, `H_ii += λ·max(H_ii, 1e-6)` on both blocks; `λ₀ = 1e-4`, ×0.1 on accept, ×10 on reject, abort at 1e10.
- **Gauge:** keyframes outside the window that observe window landmarks are fixed (the "rim"); additionally the
  lowest-id keyframe of each connected component without a fixed keyframe is fixed; keyframe 0 is always fixed in SLAM calls.
- **Convergence:** relative cost decrease < 1e-6, step < 1e-10, λ > 1e10, or **15 iterations** (cap).
- **Outliers:** after the solve, observations with whitened `‖r_px‖² > 5.991` (χ²₂ 95%) or `r_z² > 6.635`
  (χ²₁ 99%, Phase 1) are removed; landmarks with < 2 observations are dropped. No re-solve after removal.
- **Complexity:** O(obs) linearisation, O(L) point inversions, O(K²·obs/L) Schur fill, O((6K)³) dense LDLT —
  fine for windows; for final global BA with all keyframes this is the dominant cost (cubic in keyframes).

## 3. Pose graph (`OptimizePoseGraph`)

- **State:** `Twc_i`, right perturbation `Twc_i ← Twc_i · Exp(δξ_i)`.
- **Residual:** `e_ij = Log(T_ij⁻¹ · Twc_i⁻¹ · Twc_j)` (6-vector).
- **Jacobians:** `J_j = Jr⁻¹(e)`, `J_i = −Jr⁻¹(e) · Ad(T̂_ij⁻¹)` with `T̂_ij` the current relative pose (`:112`).
- **Edges / weights:** odometry edges between consecutive keyframes, re-measured from the current poses
  (so their initial residual is 0) with fixed information (σ 1 cm, 0.5°); loop edges from loop PnP with σ 2 cm, 1°,
  **Huber (δ = 1 whitened) on loop edges only**.
- **Normal equations:** sparse 6×6-block `H`, triplet assembly.
- **Linear solver:** `SimplicialLDLT`, dense LDLT fallback.
- **Damping:** `H_ii += λ(diag + 1e-9)`, `λ₀ = 1e-6`, ×0.1 / ×10, stop at λ > 1e12.
- **Gauge:** lowest node id per connected component fixed (union–find).
- **Convergence:** relative decrease < 1e-9, |δ| < 1e-12, or 30 iterations; result applied only if final cost ≤ initial.
- **After PGO:** `ApplyKeyframeCorrections` moves keyframes and re-anchors landmarks/frames with their reference keyframe's correction.
- **Complexity:** O(E) assembly, sparse LDLT on a near-banded matrix (chain + few loop edges).

## Observations from the audit (not yet acted on)

1. BA outlier removal happens **after** the final iteration without a re-solve, so the returned state was fit
   with the outliers present (Huber-downweighted). Concern, not a defect.
2. Fixed odometry information in PGO ignores how well each keyframe was tracked; the Phase 2 pose σ could supply it.
3. The 15-iteration BA cap: Phase 1 showed results depend on it (kinect 50 iterations 43.4 mm vs 32.7 mm at 15),
   i.e. the objective's optimum is not what minimises ATE in BA-only mode — a modelling, not solver, issue.
4. Final global BA uses a dense reduced system; acceptable at current keyframe counts, cubic beyond.
