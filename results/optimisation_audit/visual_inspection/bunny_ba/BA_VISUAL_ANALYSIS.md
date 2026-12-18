# Does bundle adjustment improve the Bunny reconstruction? Visual and quantitative analysis

**Short answer:** yes, on this synthetic sequence. The full system with BA ends with a map whose landmarks lie about 2.3× closer to the true surface than the no-BA system (median 1.15 vs 2.63 mm), and its trajectory error is 2.7× lower (ATE 3.33 vs 8.92 mm). The cleanest controlled evidence comes from the final BA, applied to one fixed set of landmarks: their median distance to the surface falls from 4.10 to 1.05 mm, and keyframe position error falls from 12.96 to 7.21 mm RMS.

Two qualifications follow from the data:
- **Local BA calls are surface-neutral one by one.** Taken individually they do not measurably move landmarks toward the surface.
- **Final BA mostly repairs distortion.** A large part of its gain repairs distortion introduced by loop-closure pose-graph optimisation (PGO).

Everything here concerns one synthetic, noise-free sequence and says nothing yet about TUM.

Files, definitions and commands are in [README.md](README.md). Figures are referred to as F1–F7.

---

## 1. Provenance of the numbers in the original table

| Claimed | Status | Where it actually comes from |
|---|---|---|
| No BA ATE 9.87 mm | **outdated** | `results/benchmarks/tum_freiburg1_xyz_slam/report.md`, produced by pre-audit code. The current code gives **8.92 mm** (default seed; 8.9–11.1 mm over 4 runs). |
| BA ATE 3.36 mm | **not found** | Appears in no saved output. The current full run gives **3.33 mm** (3.16–3.54 mm over 4 runs). |
| Depth residual on, 3.33 mm | **confirmed** | Identical to the full configuration. |
| Depth residual off, 38.1 mm | **confirmed** | 38.13 mm (default seed); 18.8–42.7 mm over 4 runs. |

**Reruns:** the traces needed for these figures had been cleared from scratch, so the three configurations were rerun with tracing on.
- **Deterministic:** the reruns reproduce the stored ablation exactly, and tracing does not change the output (byte-identical).
- **Exact invocation:** they use the stored ablation's own invocation, which passes no `--seed` (RANSAC seed 12345).
- **Seed flag:** "seed 1" in REPORT.md refers to this default; passing `--seed 1` selects a different seed (results in §8).

## 2. What was compared, and what was held fixed

| Experiment | Compared | Identical | Different |
|---|---|---|---|
| A: BA off vs on | `--no-ba` vs default | binary, data (36 frames), intrinsics, depth scale ×5000, RANSAC seed, loop closure, alignment procedure | **separate runs**: 30 vs 31 keyframes, 3,218 vs 3,419 landmarks, different landmark sets |
| B: depth residual on vs off | default vs `--slam-ba-no-depth` | as above | separate runs: 31 vs 27 keyframes, 3,419 vs 2,531 landmarks; the no-depth run closes no loop |
| C: before vs after final BA | the same run, consecutive trace stages | **everything**: the same 3,419 landmarks (0 removed), the same 31 keyframes, the same alignment | only the optimisation step |

A and B compare whole systems, and BA changes keyframe selection and the landmarks created afterwards. Only C isolates the optimiser. Density effects in A are handled with density-matched metrics (§4). No outlier filtering is applied before evaluation in any configuration; each run's own saved good-landmark set is used.

## 3. The mathematics of BA (as implemented)

The state is the keyframe poses $T_i \in SE(3)$, with keyframe 0 held fixed, and the landmark positions $X_j \in \mathbb{R}^3$. BA minimises

$$\sum_{(i,j)} \rho\!\left(\frac{\lVert \pi(K, T_i^{-1} X_j) - u_{ij}\rVert^2}{\sigma_{px}^2}\right) + \rho\!\left(\frac{(z(T_i^{-1}X_j) - d_{ij})^2}{\sigma_z(d_{ij})^2}\right)$$

where:
- $\pi$ is the pinhole projection, and $u_{ij}$ is the observed keypoint.
- $d_{ij}$ is the measured depth at that keypoint, and $\sigma_z(z)$ is the Kinect-style depth noise model, which grows with $z^2$, plus a depth-gradient term that down-weights edges.
- $\rho$ is the Huber loss.

The problem is solved with Levenberg–Marquardt. The landmark blocks are eliminated through the Schur complement, so only the pose system is solved densely. After optimisation, observations are gated by χ² (5.99 px², 6.635 depth).

The first term alone has a gauge freedom along each viewing ray: a landmark can slide along its ray at almost no reprojection cost, and over many frames the whole map can drift in scale and shape. The depth term pins each landmark to the measured range.

## 4. A: BA off vs on (F1, F2, F7)

Both maps are shown in the mesh frame, using each run's own SE(3) trajectory alignment, which is the ATE procedure. The anchor-alignment results are in brackets.

| Metric | No BA | With BA | Sided |
|---|---|---|---|
| Accuracy median [mm] | 2.63 (2.32) | **1.15** (1.05) | one-sided |
| Accuracy p90 [mm] | 6.54 | **2.79** | one-sided |
| Accuracy mean / RMS [mm] | 3.13 / 3.93 | **1.34 / 1.69** | one-sided |
| Precision @1 / 2 / 5 mm | 0.20 / 0.38 / 0.81 | **0.44 / 0.78 / 1.00** | one-sided |
| Completeness mean [mm] | 6.75 | 6.55 | one-sided |
| Recall @5 mm | 0.52 | 0.54 | one-sided |
| Chamfer-L1 [mm] | 4.94 | **3.95** | symmetric |
| Chamfer-L1, density-matched [mm] | 5.09 | **4.14** | symmetric |
| ATE SE(3) [mm] | 8.92 | **3.33** | trajectory |

F1 shows the difference by eye:
- **No BA:** points float off the ears and the back of the head.
- **With BA:** points follow the surface.

In F2 the error maps share one 0–10 mm scale. In the no-BA map the high-error regions are the head and ears, where the camera sees the surface obliquely; the BA map is almost entirely below 3 mm. Every BA landmark lies within 5.5 mm of the surface, whereas the no-BA map has a tail out to 12.5 mm (CDF panel).

Completeness and recall barely change, because both maps are sparse ORB-style landmarks. BA improves where points are, not how much of the surface they cover, so the symmetric Chamfer improves less than accuracy does. Matching density (subsets of 2,531 points) leaves the ordering unchanged.

## 5. C: what the final BA changes (F3, F4, F5): poses, landmarks or both?

The final BA acts on an identical landmark set, with a shared, fitted-nothing anchor transform.

**Landmarks (F3)**
- Median distance to the surface: 4.10 → **1.05 mm**. p90: 9.84 → 2.19 mm.
- 95.0% of landmarks end closer to the surface.
- Displacement: median 7.7 mm, max 9.7 mm.
- About half of that displacement is one common rigid motion (0.77°, 6.3 mm). The remainder is a non-rigid correction with median 3.5 mm. So the final BA both re-registers the map as a whole and reshapes it.

**Cameras (F4)**
- Keyframe position error: 12.96 → **7.21 mm** RMS.
- Rotation error: 1.36° → **1.02°** RMS.
- The poses improve along the whole path, most in the middle of the orbit (frames 7–20), where error was largest.

**Reprojection (F5)**
- Over all 8,674 observations: median 0.84 → **0.54 px**, RMS 1.27 → **0.73 px**.
- Every keyframe's median residual drops (bar chart).
- On frame 23 the error vectors before the final BA point coherently in one direction, which is a systematic pose/structure offset. Afterwards they are short and randomly oriented.

**So both poses and landmarks improve.** The joint optimisation reduces three independent quantities together: image residual, pose error against GT and landmark error against the mesh.

## 6. Where the final BA's "before" state comes from

`data/stage_progression.csv` traces how the map error evolves through each run (anchor alignment):

| Full run stage | Landmark median [mm] | Keyframe position RMS [mm] |
|---|---|---|
| before loop closure | **0.73** | 22.7 |
| after loop PGO | 4.06 | 12.8 |
| after loop fusion + loop BA | 4.10 | 13.0 |
| after final BA | **1.05** | **7.2** |

The no-BA run before loop closure is at 2.59 mm and 23.8 mm; after loop closure it is at 2.32 mm and 21.8 mm.

**Interpretation, limited to what the data shows:**
1. **Before loop closure**, the BA run's map (0.73 mm) is already much closer to the surface than the no-BA map (2.59 mm), although their trajectory errors are similar (22.7 vs 23.8 mm).
2. **Local BA calls** taken one at a time are neutral on surface distance: 30 calls, 14 improve, median of per-call medians 0.80 → 0.81 mm. Created landmarks are already accurate because depth is noise-free (0.74 mm median at creation). The benefit therefore builds up through the run, not within single calls. No single-call figure shows it.
3. **Loop-closure PGO** reduces trajectory error (22.7 → 12.8 mm) but moves landmarks rigidly with their keyframes, which distorts the map (0.73 → 4.06 mm).
4. **The final BA** removes that distortion and improves the poses further. Its large landmark gain (4.10 → 1.05 mm) is therefore mostly a repair of the PGO step and should not be presented as the gain of BA over a well-behaved map.

## 7. B: why the depth residual matters (F6)

| | Depth term on | Depth term off |
|---|---|---|
| ATE SE(3) | **3.33 mm** | 38.13 mm (18.8–42.7 over 4 runs) |
| Sim(3) scale | 1.000 | 1.019 |
| Landmark median, traj / anchor alignment | **1.15 / 1.05 mm** | 12.13 / 44.37 mm |
| Precision @5 mm | **1.00** | 0.20 |
| Reprojection median | 0.54 px | **0.29 px** |
| Depth residual, mean / abs-median | **+0.03 / 0.20 mm** | −17.1 / 13.7 mm |

**What the data demonstrates:**
- **Reprojection error is misleading here.** Without the depth term the image residual is *lower*. Reprojection alone is therefore not evidence of a correct reconstruction.
- **Systematic depth bias.** Landmarks sit on average 17 mm in front of the measured depth; residuals reach −100 mm. This is the ray-direction freedom of §3 being used.
- **Global and accumulated distortion.**
  - Scale drifts by 1.9%.
  - The trajectory error is largest at the start (frame 0: 88 mm after alignment), which shows a distorted global shape that no rigid alignment can fix.
  - With the anchor alignment, the map is 44 mm from the surface.
- **The final BA cannot recover without depth.** With no depth term, final BA leaves landmarks at 43.6 → 44.4 mm and keyframes at 121 mm. In this run its only constraints are reprojections, which are already satisfied.
- **No loop closure.** This run closes no loop, so the effect cannot be separated from the missing loop closure in this run alone.

## 8. Repeated runs

| Config | ATE range (4 runs) | Landmark median range |
|---|---|---|
| No BA | 8.92–11.06 mm | 2.63–3.51 mm |
| Full (BA + depth) | 3.16–3.54 mm | 0.90–1.15 mm |
| BA, no depth | 18.8–42.7 mm | 6.2–14.2 mm |

The full configuration's whole range lies below the no-BA minimum on both ATE and landmark median, so the ordering in A does not depend on the seed. Four runs is not enough for a confidence interval; the result is reported as ranges.

## 9. Independent support

- **Ground truth enters only the evaluation:** alignment, distances and plots. SLAM estimation never uses it.
- **Three unrelated quantities agree:** pose error against GT, landmark-to-mesh distance and image reprojection error all improve with BA.
- **The mesh is independent of the estimate:** it is the geometry the images were rendered from, and the distances are exact point-to-triangle distances.
- **Both alignments give the same ordering.** The anchor alignment fits nothing to the estimate, so the improvement is not an alignment artefact.

## 10. What this does **not** establish

- **TUM:** nothing about TUM fr1_xyz or real sensors. Bunny depth is noise-free, its RGB is rendered, the scene is a single object and the camera orbits it. The depth term's value on Kinect noise must be measured separately.
- **Single local BA calls:** that a single local BA call improves the map. The data shows they are neutral on surface distance.
- **Loop closure:** that loop closure improves the map. Its PGO step degrades landmark geometry here while improving poses.
- **Mechanism of the pre-loop gap:** why the BA run's map is better before loop closure (0.73 vs 2.59 mm). The difference builds up through the run (keyframe choice, landmark creation from refined poses); separating these would need a dedicated experiment.
- **Statistics:** significance beyond four runs on one sequence.
- **COLMAP:** any comparison with COLMAP.
