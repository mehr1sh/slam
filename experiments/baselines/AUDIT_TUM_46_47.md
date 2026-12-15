# Audit: TUM fr1_xyz stride-4 pair 46→47 (scratch_baseline, read-only)

Labels: **Confirmed** = from source or recorded output; **Likely** = strong indirect evidence; **Hypothesis** = plausible, not yet tested.
All errors here are **pairwise** relative-pose errors for this pair, not trajectory ATE.

## 1 Executive summary

- **Confirmed.** The matches can support a correct pose. The fixture export reproduces the run exactly (2017 rows, 1611 PnP inputs). Under the ground-truth relative pose, **826 of 1611 PnP inputs (51.3%) reproject within 8 px**. They span 359 distinct destination locations and 73 cells of 40 px. A DLT fit to those 826 rows has 0.58° rotation error. The archive shows the same share: `eval_correct_input_share = 0.5127`.
- **Confirmed.** The failure depends on the RANSAC seed. In the archived 20-seed sweep of this exact configuration (`M0`, same counts 2956/2017/1177/1294/1611), **19 of 20 seeds are accepted** (median rotation error 0.75°). Only seed 12345, the default, is rejected.
- **Confirmed: how seed 12345 fails.** The best 6-point sample model had only 52 inliers (rotation error 4.19°). `RansacPnP` then refits the DLT on those 52 rows and **keeps the refit with no inlier-count guard**. The refit collapses to 13 inliers (17.1° error). LM refinement on those 13 rows, which cover 8/6 locations and only 4 of which are GT-consistent, gives the final 22.2° / 0.758 m. The gate correctly rejects it: 13 rows < 20, distinct locations 8/6 < 20, cells 4/5 < 7.
- **Confirmed.** The many-to-one matching (2017 matches onto 1177 destinations) comes from `MatchBruteForce`, which takes each query's nearest neighbour with no uniqueness constraint. It is mostly *not* benign cross-level duplication: only 115 of the 454 shared destinations have all their queries within 2 px of each other.
- **Likely.** Rows that share a destination are much more often wrong: 78% of GT-inconsistent rows share one, against 50% of GT-consistent rows. They roughly halve the correct-input share, so a clean 6-point sample becomes rare (0.513⁶ ≈ 1.8% per draw). With a noise-sensitive minimal DLT and 300 iterations, a bad seed becomes possible. Strict mutual matching makes destinations one-to-one. In an offline simulation it raised the correct share to 78.9%. The archived `M3` run (mutual + ratio 0.8) is accepted on 20 of 20 seeds, with rotation error 0.615° ± 0.02°.

## 2 Actual configuration for 46→47 (traced, not header defaults)

`apps/baseline_main.cpp:main` builds `PipelineParams params; ApplyStage2Frontend(params); params.validity.enabled = true;` (lines 50–52). `--only` and `--out` change no parameters. **Confirmed.**

`ApplyStage2Frontend` (`src/pipeline/pipeline.cpp:50-54`) resets to `PipelineParams{}` and then sets `fast.cell_size = 30` and `fast.min_threshold = 7`. The resulting settings:

| Stage | Value | Source |
|---|---|---|
| FAST | threshold 20, arc 9, border 16, max 500 **per level**, cell fallback 30 px at threshold 7 | `frontend.hpp:200`, `fast.hpp` defaults, `pipeline.cpp:52-53` |
| Pyramid | 8 levels × 1.2, bilinear | `pyramid.hpp` defaults |
| Selection | Harris off, `total_features = 0` (legacy per-level cap) | `multiscale.hpp` defaults |
| Matcher | `MatchBruteForce` + `FilterMatchesByDistance(floor 30)`; `mutual_ratio = false`, `ranked_matcher = false` | `frontend.hpp:189-199` |
| Depth | scale 5000, `depth_edge_m = 0` (no edge test) | `frontend.hpp` |
| PnP RANSAC | 300 iterations, 8 px, seed 12345, 6-point DLT | `ransac.hpp:207-211` |
| Refinement | on; Huber 0 (plain least squares); 50 iterations | `refine.hpp` |
| `reselect_inliers` | **false** | `pipeline.hpp:235` |
| Validity gate | enabled; 20 rows / 20 keypoints / 20 locations (2 px) / 7 cells (40 px) / median ≤ 0.5·thr / p90 ≤ 1·thr | `validity.hpp:34-46` |
| Essential RANSAC | 2000 iterations, 2 px, seed 54321; **diagnostic only** | `pipeline.hpp:241-247` |

The report JSON echoes these values: FAST 20, floor 30, 300 iterations, 8 px, refine on. **Confirmed.** The recorded `d_min` is 1, so the distance cutoff is max(2, 30) = **30**. **Confirmed** (`pairs.csv`).

**Binary provenance (Likely).** `build/scratch_baseline` is dated 2026-11-06, before the stray uncommitted `#include <Eigen/Dwense>` edit (2026-11-14). The run therefore used committed code, which is consistent with it reproducing the lock. A rebuild from the current working tree would fail to compile.

## 3 Ordinary matcher audit (`src/features/matcher.cpp`)

- **Selection (Confirmed).** `MatchBruteForce` (line 12) scans every train descriptor for each query and keeps the strict minimum Hamming distance (`d < best.distance`, line 24). Ties go to the lowest train index. Every query gets exactly one match, so raw matches = 2956 = keypoints_i.
- **Many-to-one (Confirmed).** Nothing stops several queries from choosing the same train. In the export, the fan-in histogram is {1: 723, 2: 257, 3: 101, 4: 49, 5: 25, 6: 12, 7: 4, 8: 3, 10: 2, 12: 1}.
- **Cutoff (Confirmed).** `FilterMatchesByDistance` (lines 35–53) keeps matches with `distance <= max(2·d_min, floor)` (line 48). `d_min` is the global minimum, so one near-perfect match (d = 1) makes the floor of 30 the effective rule. The cutoff is absolute and has no ambiguity component.
- **Ties, repeated or ambiguous descriptors (Confirmed).** There is no second-best test, no uniqueness test and no check of the validity flag. Invalid descriptors (all zeros) would take part. In this pair the CSVs show 0 all-zero and 0 exactly duplicated descriptors in either frame, so this does not matter here.
- **Later constraints (Confirmed).** `MatchFrames` (`frontend.cpp:72-151`) only drops rows without source depth (`has_3d = depth_raw_i > 0`; edge test off). `ProcessPair` passes every `has_3d` row to PnP (`pipeline.cpp:102-110`). Nothing deduplicates by destination or location before RANSAC.

## 4 Ranked matcher audit (`MatchRanked`, lines 121–204) — available, **not enabled** in this run

Enabling it requires `ranked_matcher` (`--ranked-matcher`, `--match-*`, `--matcher-config`). **Confirmed.**

- **Forward NN:** as in `MatchBruteForce`, but invalid descriptors are skipped on both sides (`qvalid`/`tvalid`).
- **Reverse NN:** computed in the same pass. For each train, `col_best_q` holds the query with minimum distance, ties to the lowest query index (line 161).
- **Strict mutual** (`mutual`): `reverse_query == query` (line 181). This **guarantees one-to-one destinations**, because each train has exactly one reverse NN, even when duplicates sit at the same location. Simulation: 932 kept, 932 unique destinations. **Confirmed (source and simulation).**
- **Location-aware mutual** (`mutual_location_aware`): also accepts a reverse NN within `same_location_radius_px` (3 px) of the query. This does **not** guarantee one-to-one. Simulation: 1233 kept, 988 unique destinations. **Confirmed.**
- **Ratio test:** passes if there is no second-best or if `distance < ratio · second_distance` (line 190). The second-best skips trains within 3 px of the best train (line 168), so another level's copy of the same corner cannot veto the match.
- **Level consistency:** `max_level_diff` checks |level_q − level_t|.
- **Ranking:** a total quality order of ratio, then distance, then query index, compared in integer arithmetic. Used only for output order when `rank` is set; RANSAC is uniform either way.
- **Filter order:** distance, then mutual, then ratio, then level. Each removed match is counted once.
- **Separate from both:** `MatchMutualRatio` (`mutual_ratio`, 0.87) is a third path that bypasses the distance filter. It is off here.

## 5 End-to-end trace for 46→47

1. **Loading.** `MeasureFixture` (`baseline.cpp:229`) calls `LoadRgbdFiles` (`frontend.cpp:18`) on the fixture's explicit TUM RGB and depth paths, read via `$SLAM_TUM_ROOT`. It checks 8-bit RGB and 16-bit depth of equal size. Intrinsics are 517.3, 516.5, 318.6, 255.3. **Confirmed.**
2. **Gray and pyramid.** `GrayFromRGB` uses BT.601 weights. `BuildPyramid` makes 8 levels, each from the previous one, centre-aligned. **Confirmed.**
3. **Detection.** `ExtractMultiscale` (`multiscale.cpp:57-107`) runs **independently per level**. `DetectFast` does the segment test, the cell fallback, 3×3 NMS *within the level*, a score sort and a 500 cap (`fast.cpp:39-106`). Keypoints are mapped to level-0 coordinates and concatenated. **There is no cross-level NMS or deduplication.** **Confirmed.** Per-level counts: frame 46 = [500, 500, 500, 425, 348, 293, 219, 171] = 2956; frame 47 = [500, 500, 500, 500, 466, 344, 223, 169] = 3202.
4. **Descriptors.** Intensity-centroid orientation on the level image, Gaussian smoothing (σ 2), then 256-bit rotated BRIEF on that level. **Confirmed.**
5. **Matching.** `MatchBruteForce` + floor 30 gives 2956 raw and 2017 filtered matches, with 2017 unique sources and 1177 unique destinations. 1294 matches share a destination. **Confirmed** (report and export).
6. **Depth and back-projection.** Raw depth at the *truncated* level-0 pixel of the frame-46 keypoint; Z = raw/5000; X = ((u−cx)/fx·Z, (v−cy)/fy·Z, Z) using the sub-pixel u, v (`frontend.cpp:114-142`). Frame-47 depth is recorded but unused. 1611 rows have depth, with 992 unique destinations. **Confirmed.**
7. **PnP RANSAC.** `RansacPnP` (`ransac.cpp:75-118`):
   - 300 draws of 6 distinct rows, each solved with `solvePnPDLT`.
   - Score = rows with residual < 8 px; ties broken by smaller residual sum (lines 27–45).
   - Best sample: 52 inliers. It is then refit on all 52 rows and **used whenever it succeeds, with no guard** (lines 108–113). `RansacEssential` *does* have a guard (lines 157–164).
   - Refit: 13 inliers. Linear pose: 17.11° error; inlier mean 5.70 px. **Confirmed** (export `pairs.csv`, archive `sample_inliers = 52`, `refit_inliers = 13`).
8. **Refinement.** `RefinePnP` (`refine.cpp:42`) runs LM on the fixed 13-row mask with weight 1 per row (Huber 0, line 80). RMS falls from 5.89 to 1.93 px in 9 iterations. The final pose has 22.23° / 0.758 m error. Residuals are recomputed, but the mask stays RANSAC's. **Confirmed.**
9. **Inlier reselection.** Disabled (`reselect_inliers = false`). **Confirmed.**
10. **Validity gate.** `EvaluatePose` (`validity.cpp:69-137`) on the final pose and mask rejects with: rows 13 < 20; keypoints 13/10 < 20; locations 8/6 < 20; cells 4/5 < 7. The median (2.08 px) and p90 (2.75 px) residuals pass. The inlier ratio (0.81%) is recorded but not enforced. **Confirmed.**
    - Note: the harness's separate "pose_valid" diagnostic (at least 6 distinct keypoints) is **true**. Do not confuse it with the gate.

## 6 Root-cause candidates, ranked by evidence

1. **The RANSAC + unguarded DLT refit chain fails for seed 12345 — Confirmed (proximate cause).** 19 of 20 seeds succeed on identical inputs (`inputs_identical`). The failing seed's chain is sample 52 inliers / 4.19° → refit 13 inliers / 17.1° → LM 22.2°. Minimal 6-point DLT is very noise-sensitive. **Hypothesis-level offline check**, with my own numpy DLT port and a different RNG:
   - Random 6-samples drawn **only** from GT-consistent rows gave a median of 13 inliers (p90 476).
   - Samples from all rows gave a median of 0 (max 469 in 300 draws).
   - So even clean samples often produce poor models.
2. **Low correct-input share, driven by many-to-one "hub" destinations — Likely (upstream cause of the low success margin).** Evidence:
   - Fan-in: median 3 for GT-inconsistent rows, 1 for GT-consistent rows.
   - Level difference: GT-consistent rows are 563 at Δlevel 0 and 238 at Δlevel 1. GT-inconsistent rows are spread over Δlevel 0–7.
   - Offline filters on the same rows (share GT-consistent within 8 px):

     | Filter | Share | Unique destinations |
     |---|---|---|
     | Baseline | 51.3% | 992 |
     | Strict mutual | 78.9% | 724 (one-to-one) |
     | Location-aware mutual | 77.8% | 775 |
     | Location-aware ratio 0.8 | 82.2% | 643 |
     | Mutual + ratio 0.8 (≈ `M3`) | 87.4% | 579 |

   - Archive, `M3`: share 0.874 and 20/20 accepted. On pair 73→74, `M0` gets 12/20 and `M3` gets 20/20.
3. **Duplicate rows inflate RANSAC counts and bias the refinement — Confirmed mechanism, Likely minor contributor here.**
   - `Evaluate` counts rows, not distinct points or locations, and `RefinePnP` weights every row equally.
   - In the final 13 inliers, 6 rows sit in one corner cluster near (455, 140) in frame 46 / (407, 150) in frame 47. Another 4 rows sit near (443, 337) / (399, 344). Destinations 810, 2715 and 3094 are each used twice.
   - So LM is effectively fitting about 3 physical points, and only the (443, 337) cluster is GT-consistent (residuals 0.6–3.0 px).
4. **Cross-level duplicate keypoints — Confirmed present, Likely secondary.** They raise the number of rows per location (1611 inputs fall into 703 source location groups; 1233 rows share a group). Their direct role in this failure appears small. The descriptors of co-located cross-level keypoints are *not* identical: median Hamming 38 in frame 46 and 43 in frame 47; only ≈ 35% are ≤ 30. Many of the 339 non-co-located shared destinations are coarse-level hubs.
5. **Ruled out:**
   - Depth or ground-truth convention errors: a DLT on the GT-consistent rows recovers GT to 0.58° and 1 cm.
   - Invalid or zero descriptors: none present.
   - The gate itself: it behaved as designed.

## 7 One recommended controlled experiment

**Change:** switch only the matcher to strict mutual nearest neighbours (`--matcher-config M1`: ranked path with `mutual = true`, no ratio, no level limit). Keep everything else at the `M0` / Stage-2 settings, and sweep the same 20 seeds. Write outputs outside the repo, for example:

```
SLAM_TUM_ROOT=... build/scratch_baseline --only tum_xyz_stride4_46_47 --matcher-config M1 \
  --seed-count 20 --seed-out <scratch dir>
```

For the stage counts, add a second, non-seed run with `--expected none --expected-gate none --out <scratch dir>`.

**Why it is informative.**
- `M1` has never been run; the archive has only `M0`, `M3`, `L0` and `T0*`.
- It isolates the one-to-one constraint, the many-to-one question, from the ratio test, which `M3` bundles in.
- `ApplyMatcherConfig` only touches `ranked_matcher` and `matcher`. With default `MatcherParams`, `MatchRanked` is documented to reproduce `M0` exactly, so mutual is the only change.

**Compare against `M0` (archive):**
- Destination and input counts: unique destinations, shared-destination matches (expected 0), PnP inputs and unique PnP destinations.
- Accepted / rejected per seed, and specifically seed 12345.
- Rotation and translation error: median, p95, max and spread.
- Inlier rows and distinct inlier locations.
- If you also run `experiments_main` for the archive's diagnostics: sample vs refit inliers and the correct-input share.

**Interpretation.**
- *Supports* "many-to-one lowers the success margin" if:
  - shared destinations = 0 with about 724 PnP inputs,
  - seed 12345 is accepted at < 1° error,
  - 20/20 seeds are accepted with an `M3`-like tight spread,
  - `refit_inliers ≥ sample_inliers` on most seeds.
- *Refutes it* (pointing at the solver instead) if `M1` still has rejected or > 2° seeds at a rate like `M0`, or still shows refit collapses. The natural next single-change test would then be a refit guard in `RansacPnP` that mirrors `RansacEssential`.
- If `M1` ≈ `M3`, the ratio test adds little on this pair. If `M1` is clearly worse than `M3`, rejecting ambiguity (ratio) matters more than uniqueness.

## 8 File:function(:line) references

- `apps/baseline_main.cpp:main:50-52` — configuration; 82–98 matcher flags; 144–170 seed sweep honours `--only`.
- `src/pipeline/pipeline.cpp:ApplyStage2Frontend:50-54`; `ApplyImprovedDefaults:39-48` (not used here); `ProcessPair:56-193` (PnP inputs 102–110, refine 129–146, reselect 147–169, gate 180–191).
- `include/slam/pipeline/pipeline.hpp:PipelineParams:229-248`; `include/slam/pipeline/frontend.hpp:FrontendParams:183-201`.
- `src/features/matcher.cpp:MatchBruteForce:12-33` (tie rule 24); `FilterMatchesByDistance:35-53` (cutoff 48); `MatchMutualRatio:55-85`; `MatchRanked:121-204` (reverse NN 161, location-aware second-best 163–170, mutual 181–186, filters 187–193, ranking 195–203).
- `src/features/fast.cpp:DetectFast:39-106` (cell fallback 54–71, NMS 73–97, cap 104).
- `src/features/multiscale.cpp:ExtractMultiscale:57-107` (per-level, no cross-level suppression).
- `src/features/brief.cpp:ComputeBriefDescriptor:76-93`; `src/features/orientation.cpp:AssignOrientations`; `src/features/pyramid.cpp:BuildPyramid`.
- `src/pipeline/frontend.cpp:LoadRgbdFiles:18-40`; `ExtractFeatures:42-70`; `MatchFrames:72-151` (depth and back-projection 114–142).
- `src/pipeline/ransac.cpp:RansacPnP:75-118` (scoring 27–45, unguarded refit 108–113); `RansacEssential` guard 157–164.
- `HEAD:src/pipeline/pnp.cpp:solvePnPDLT` (6-point Hartley-normalised DLT).
- `src/pipeline/refine.cpp:RefinePnP:42` (equal weights, Huber 80–83).
- `src/pipeline/validity.cpp:EvaluatePose:69-137`; `include/slam/pipeline/validity.hpp:ValidityParams:34-46`.
- `src/evaluation/baseline.cpp:CountCrossLevelNearDuplicates:152` (counts keypoints with a keypoint from **another level** within 2 px in level-0 coordinates; a location measure, not a descriptor measure); `CountSharedDestinationMatches:165`; `Measure:174`; `MeasureFixture:229`.
- `src/evaluation/experiment.cpp:ApplyMatcherConfig:44-70`, `ApplyIntegrationConfig`.

**Evidence files (read-only):**
- `tests/fixtures/baseline_expected*.csv`
- `tests/fixtures/stage1_tum_exports/rgbd_dataset_freiburg1_xyz/n100_stride4/{pairs.csv, correspondences/pair_46_47.csv, keypoints/frame_00004{6,7}.csv}`
- `results/archive/integration_2026-11/raw/fixtures_20seeds/{runs,matchsets}.csv`
- `results/archive/integration_2026-11/analysis_final2.md`

Scratch scripts: `/tmp/claude-1000/-home-mehirizz-IIITH-RRC-slam-integration-teammate/7f3739a8-11fd-40c2-949c-81fc207650a4/scratchpad/an.py` and `.../scratchpad/sim.py`.

## What I could not establish

- I did not replay the per-iteration RANSAC trace for seed 12345. The archive records only the sample and refit counts and errors. My DLT and RANSAC simulation used numpy's RNG, not `std::mt19937`, so it shows tendencies only.
- "GT-consistent within 8 px" includes ground-truth and timing noise: depth is captured 7.8 ms before RGB. The 51% share is approximate. It matches the archive's own `eval_correct_input_share`.
- I did not run the ranked-matcher equivalence test (`features_matcher_ranked_test`). The claim that `MatchRanked` with defaults equals `M0` comes from the header comment.
- The mutual, ratio and level simulations reuse the export's depth, so they cover only rows that pass the distance filter. That is valid, because those filters come after the distance filter, but it is a simulation, not a pipeline run.
- I did not check whether the binary exactly matches HEAD beyond the fact that it reproduced the lock.
