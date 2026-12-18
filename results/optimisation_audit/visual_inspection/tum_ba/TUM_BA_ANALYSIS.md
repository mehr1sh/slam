# Why is BA inconclusive on TUM fr1_xyz when it clearly helps on Bunny?

All numbers below come from saved runs: `runs/` here, `data/*.csv` and `metrics.json`. The script is `tools/visual_inspection/tum_ba_analysis.py`.

**Runs:**
- Default seed, re-run with `--trace-dir`. The reruns reproduce the stored ablation (`results/optimisation_audit/ablations/tum_ablations.csv`) exactly.
- The optimiser traces (368 MB) stayed in scratch and are not copied here. Regenerate them with the commands in `runs/*/cmd.txt`.

**Evaluation:**
- 788 frames with GT, the same association (frames.csv) and the same Umeyama alignment for every configuration.
- Ground truth is used only for alignment, scoring and the timing-offset test.

## Short answer

- **BA on TUM has almost nothing to correct, as far as its own measurements can tell.**
  - After tracking, the window's reprojection error is already about 0.7 px.
  - The depth residuals are already at or below the noise model BA uses.
  - Each local BA call moves keyframes by about 2 mm and landmarks by about 0.1 mm.
- **The trajectory error comes from elsewhere.** The 16 mm relative error between consecutive keyframes and the 30–50 mm drift are not visible as residuals, so BA can't remove them.
- **Bunny is the opposite case.** Its depth is exact, BA's model is exactly right there, and errors do show up as residuals.
- **Without loop closure, the BA/no-BA difference is smaller than the seed-to-seed spread.** The evidence:
  - single runs: 29.9 mm without BA vs 48.6 mm with BA;
  - over three seeds: 29.9–46.9 mm without BA vs 40.6–51.3 mm with BA;
  - per call: 39 of 74 local BA calls improve their window's relative pose error and 35 make it worse, median change −0.03 mm.

## 1. Provenance of the quoted numbers

| Quoted | Verified | Source / comparability |
|---|---|---|
| No BA, no loop 29.9 | **29.87** (seeds 2/3: 46.91, 43.71) | `tum_ablations.csv`, re-run identically here |
| BA, no loop 48.6 | **48.57** (seeds 2/3: 51.28, 40.65) | same |
| No BA, loops 17.1 | **17.06** | same; single run |
| Full SLAM 14.4 | **14.36** | same; REPORT.md gives 14.38 / 14.51 for seeds 2/3 (not re-run here) |
| Earlier "no BA" 31.86 | outdated | `results/benchmarks/tum_freiburg1_xyz_slam/report.md`, older code; **not comparable** with the rows above |
| Earlier "corrected BA" 33.23 | not in any saved file | appears only in the previous session's transcript, as BA-variant experiment "E3_kinect_gate" (BA, no loop, pre-audit code); **not comparable** |
| 78% of calls at the 15-iteration cap | **78.5%** full (84.0% BA no loop) | `ba_log.csv` |
| Depth χ² ≈ 2.8× expected | **2.84** per residual, full | a *per-call mean* over the residuals inside each call (see §5) |
| Bunny converges in about 4 iterations | **4.3** mean, 0% at the cap | `bunny_ablations.csv` |
| RGB–depth offset ≈ 15 ms | **median 7.3 ms, max 17.2 ms**; 187 of 792 frames above 10 ms | frames.csv |
| Bilinear depth 14.36 → 14.46, CI [−0.8, +1.1] | as reported in REPORT.md §4 | paired run of the earlier phase; not re-run here |
| No-loop spread 10–17 mm across seeds | max − min: 17.0 mm (no BA), 10.6 mm (BA) | 3 seeds each |

**Comparability of these numbers:**
- All rows except 31.86 and 33.23 are single runs of one binary on identical inputs.
- Only the no-loop rows have repeated seeds (n = 3). That is too few for an interval, so they are reported as ranges.
- No two configurations here form a paired comparison in the statistical sense: they are different runs with different keyframes.

## 2. Trajectories (`trajectories/`)

- `tum_trajectories_se3.png` / `_sim3.png`: GT vs each configuration, top (x-y) and side (x-z) views on identical axes.
  - SE(3) / Sim(3) ATE: 29.9 / 29.9, 48.6 / 48.6, 17.1 / 14.9, 14.4 / 13.9 mm.
  - Sim(3) scales: 1.006, 0.998, 1.047, 1.021.
- Both no-loop runs have the GT's cross shape. What differs is a slowly accumulating offset: the BA run's vertical strokes sit about 3 cm to the side.
- `tum_frame_by_frame_divergence.png`: per-frame error, with RGB thumbnails where the two no-loop runs diverge. The divergence is gradual, not a single event.

Lowest ATE in one run is not a general ranking: seed 2 of "no BA, no loop" is worse than seed 3 of "BA, no loop".

## 3. Camera poses before and after a local BA (`camera_poses/`)

Examples were chosen automatically from the 74 local calls of "BA, no loop" (calls with at least 4 keyframes). Each is scored by its window's relative pose error (RPE) against GT, which needs no alignment.

| Example | Window | RPE before → after | What it shows |
|---|---|---|---|
| improves | kf 56–63, frames 501–598 | 14.89 → 11.44 mm | BA shifts the newest keyframes by a few mm toward GT |
| little difference | kf 46–53, newest frame 443 | 14.56 → 14.56 mm | poses move < 1 mm; reprojection still improves 1.42 → 0.83 px |
| worse | kf 2–9, frames 14–88 | 22.58 → 29.67 mm | the newest keyframe (frame 88) moves 46 mm *away* from GT (below) |

The worse case is a real failure mode:
- The newest keyframe arrives with landmark depth residuals of about 60 mm: its tracked pose was already wrong.
- BA removes 109 of 222 of its observations as outliers, then fits the remainder by moving the keyframe further.

The GT shown in these figures is placed by an SE(3) fit to the *before* state, which favours "before". The alignment-free RPE in each header is the measure to trust.

## 4. Landmarks (`landmark_changes/`)

- **Movement:** landmarks move very little. The median over all calls is 0.1 mm, and the largest single-call median is 3.6 mm.
- **Reference geometry:** TUM has no reference surface, so the measured depth of the newest keyframe is drawn as the observed geometry.
- **Residual checks:** the bottom row of each figure checks displacement against the residuals.
  - Over all calls, the median depth χ² goes from 0.28 to 0.27, already below the calibrated 0.455 before BA.
  - There is little inconsistency left for BA to remove.

## 5. Image-space reprojection (`reprojection/`)

- **The overlays:** the original RGB of the newest keyframe, before and after BA.
  - Green marks accepted observations and red marks rejected ones.
  - Circles mark observed keypoints and × marks projections; the error lines are drawn ×5.
- **On the newest keyframe, BA reduces the image residual:** frame 598, 1.27 → 0.91 px; frame 443, 1.42 → 0.83 px.
- **Over the whole window it often does not:** only 15 of 74 calls lower the window's median reprojection on kept observations. The median change is +0.008 px, because BA trades image residual against the depth term.
- **The trajectory need not follow the image residual:** in the "little difference" case the newest keyframe's reprojection drops 40% while the RPE is unchanged.

## 6. Depth residuals (`depth_residuals/`)

Per-example figures show:
- the RGB frame and the depth image;
- the feature locations on the depth map, with features lacking valid depth marked;
- depth residual maps before and after BA, on a common ±20 mm scale;
- observations removed by BA and observations failing the depth gate;
- the residual plotted against image radius.

The aggregate figures are `noloop_depth_residual_diagnostics.png` and `full_*.png`. They cover every observation of the final map: 16,369 for BA no loop and 15,040 for full.

- **The "2.8× expected" figure is a per-call mean taken *before* outliers are removed, inside each BA call.** For the surviving observations the model is not too tight:
  - median (dz/σ)² is 0.24 (0.455 expected for a calibrated model);
  - the robust standard deviation is 0.72 (1 expected);
  - the mean dz is +0.01 mm.
  - So the model is slightly *conservative* for the bulk, with a heavy tail of gross errors: depth edges, wrong associations, and keyframes like frame 88.
- **σ_z vs depth:** the empirical spread follows the axial Kinect term and stays below the σ_z BA uses beyond 1.3 m.
- **Depth slope and image radius:** no strong dependence on either. Only the outermost radius bin is mildly higher, so unmodelled lens distortion has at most a small effect on depth residuals. Earlier, adding the distortion model did improve full-SLAM ATE: 14.4 → 11.9 mm, single run.
- **Timing offset: not supported.**
  - Test: per keyframe, the median dz against camera velocity along the optical axis × (t_depth − t_rgb).
  - Result: slope 0.00, r = 0.02 (BA, no loop); slope 0.01, r = 0.13 (full).
  - The keyframes with a predicted shift of ±5 mm show dz ≈ 0.
- **Iteration cap:** 84% of the no-loop calls stop at 15 iterations. Within a call the depth χ² roughly halves for the worst calls, but the pose and landmark steps are tiny (§3), so these calls are creeping slowly rather than diverging. Raising the cap is not expected to change much (not tested).

## 7. Why Bunny and TUM differ

| | Bunny | TUM fr1_xyz |
|---|---|---|
| Depth | exact (synthetic) | Kinect: noise, holes, edges |
| Lens | ideal pinhole | real distortion, not modelled by default |
| Residuals before BA | inconsistent: after loop PGO, map 4.1 mm off the surface | already consistent: about 0.7 px, depth χ² below 1 |
| What BA changes | 7.7 mm median landmark move; keyframe RMS 13 → 7 mm | 2 mm keyframe move, 0.1 mm landmark move per call |
| Trajectory effect | clear (ATE 8.9 → 3.3 mm, seed ranges do not overlap) | within seed noise without loops; full SLAM 14.4 vs no BA 17.1 mm (single runs) |

BA can only remove error that shows up as inconsistency among its measurements. On TUM the remaining error is mostly consistent with the measurements. Likely sources: drift of the overall frame, unmodelled distortion, and possibly calibration or GT effects. That error is invisible to BA. Loop closure (landmark fusion) attacks it directly, which is why loops, not BA, carry the TUM gain.

## 8. What is not established

- **Unmodelled distortion as the source:** the 16 mm consecutive-keyframe error has not been attributed to any one cause. A distortion-on run with traces would test that hypothesis.
- **BA with loops on TUM:** whether BA helps once loops are enabled (14.4 vs 17.1 mm) needs paired multi-seed runs. These are single runs.
- **Generality:** everything here comes from one sequence, which was also used during development.
- **Logging gaps:** the trace has no per-iteration LM cost and no per-observation σ_z. I recomputed σ_z from the depth PNG using the estimator's own formula. Logging both would make §6 exact rather than re-derived.
