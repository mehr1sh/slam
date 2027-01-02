# fr1_room drift: diagnosis, fix and gate test (2027-01-01)

## FINAL (frozen): v2 = local-map tracking + covisible local BA

- **Final binary:** `build/rgbd_slam` (Release).
  - Rebuilt cleanly from the v2 sources after the v2b trial was reverted: 0 warnings, `ctest` 1/1 passed,
    20 checks.
  - SHA-256 `bd484b35977b068da81d1c547bbbdfab26a9ded73f61bfa5c6c5ff1b2d6f7968`.
  - Check: the rebuilt binary reproduces `results/tum_final_v2/fr1_desk/trajectory.txt` byte for byte.
- **Final TUM results:** `results/tum_final_v2/<sequence>/` (`trajectory.txt`, `keyframes.txt`,
  `map_points.ply`, `run.log`).
  - One run per sequence, with the same default configuration.
  - Evaluated with `results/diagnostics_v2/evaluate.py`: 20 ms one-to-one association, rigid SE(3), no scale.

| Sequence | Coverage | ATE RMSE (mm) | 1 s RPE (mm) | 1 s RPE (deg) | Accepted loops | Pre-final-BA RMS (px) | Lost frames |
|---|---:|---:|---:|---:|---:|---:|---:|
| fr1_xyz | 100.0 % | 13.3 | 22.7 | 1.03 | 2 | 1.06 | 0 |
| fr1_desk | 99.7 % | 24.8 | 31.0 | 1.72 | 0 | 1.02 | 2 (frames 158, 166) |
| fr1_room | 100.0 % | 51.6 | 42.2 | 2.02 | 6 | 2.09 | 0 |
| fr2_xyz | 100.0 % | 10.2 | 4.5 | 0.33 | 0 | 0.96 | 0 |
| fr3_long_office_household | 100.0 % | 21.2 | 11.8 | 0.50 | 1 | 0.97 | 0 |

### after_fix vs v2 vs v2b (all five sequences)

v2b was one surgical pass on top of v2:

- the local BA frees an older covisible keyframe only if it shares at least 15 map points with the new keyframe;
- the `TrackLocalMap` Hamming bound is the 75th percentile of the reference inliers' distances, not the worst;
- local-map matches are recorded only within BA's gate, √5.991 ≈ 2.45 px.

| Sequence | Version | Coverage % | ATE mm | 1 s RPE mm | 1 s RPE deg | Loops | Pre-final-BA RMS px |
|---|---|---:|---:|---:|---:|---:|---:|
| fr1_xyz | after_fix | 100.0 | 15.0 | 23.9 | 1.12 | 46 | 1.06 |
| fr1_xyz | v2 | 100.0 | 13.3 | 22.7 | 1.03 | 2 | 1.06 |
| fr1_xyz | v2b | 100.0 | 14.2 | 23.6 | 1.08 | 4 | 0.97 |
| fr1_desk | after_fix | 100.0 | 25.5 | 32.4 | 1.70 | 13 | 1.03 |
| fr1_desk | v2 | 99.7 | 24.8 | 31.0 | 1.72 | 0 | 1.02 |
| fr1_desk | v2b | 99.7 | 25.2 | 31.1 | 1.71 | 2 | 1.18 |
| fr1_room | after_fix | 100.0 | 64.6 | 40.2 | 1.94 | 21 | 1.44 |
| fr1_room | v2 | 100.0 | 51.6 | 42.2 | 2.02 | 6 | 2.09 |
| fr1_room | v2b | 100.0 | 57.8 | 41.0 | 2.05 | 8 | 1.62 |
| fr2_xyz | after_fix | 100.0 | 9.5 | 4.6 | 0.33 | 55 | 0.87 |
| fr2_xyz | v2 | 100.0 | 10.2 | 4.5 | 0.33 | 0 | 0.96 |
| fr2_xyz | v2b | 100.0 | 10.3 | 4.7 | 0.33 | 1 | 0.87 |
| fr3_long_office_household | after_fix | 100.0 | 19.5 | 13.2 | 0.51 | 16 | 0.89 |
| fr3_long_office_household | v2 | 100.0 | 21.2 | 11.8 | 0.50 | 1 | 0.97 |
| fr3_long_office_household | v2b | 100.0 | 19.9 | 12.0 | 0.52 | 3 | 0.92 |

Mean local-map inliers per frame (fr1_xyz / fr1_desk / fr1_room / fr2_xyz / fr3):

- v2: 254 / 99 / 61 / 263 / 166;
- v2b: 127 / 30 / 24 / 141 / 67.

The full table is in `metrics_after_fix_v2_v2b.csv`. The v2b outputs are kept in `results/tum_final_v2b/` for
reference.

**Decision (by the agreed rule): v2b reverted, v2 kept.**

- **What v2b improved.** Map consistency: pre-final-BA RMS fell on fr1_xyz, fr1_room, fr2_xyz and fr3 (fr1_room
  2.09 → 1.62 px), but rose on fr1_desk (1.02 → 1.18 px).
- **What it did not improve.** Coverage is unchanged (fr1_desk still loses frames 158 and 166), and RPE is mixed.
- **Why it was reverted.** It lost about half of the fr1_room ATE gain (51.6 → 57.8 mm, against 64.6 after_fix),
  and its ATE is worse than v2's on 4 of 5 sequences. Only fr3 is better (21.2 → 19.9 mm).
- Only the two v2b edits (in `src/frontend.cpp` and `src/system.cpp`) were reverted, by restoring the v2 copies of
  those two files.

**Regressions of the final v2 against after_fix, not hidden:**

- fr1_desk loses 2 frames (99.7 % coverage);
- ATE is worse on fr2_xyz (+0.7 mm) and fr3 (+1.7 mm);
- 1 s RPE on fr1_room is +5 %;
- accepted loop closures drop sharply (revisits are now covisible, so corrections come through the local BA);
- pre-final-BA reprojection RMS on fr1_room is 2.09 px, against 1.44 px.

---

The sections below are the Step 3 gate record, when only fr1_room had been run.

## 1. Root cause (evidence)

All numbers are for the `tum_final_after_fix` run of fr1_room: ATE 64.6 mm, 1 s RPE 40.2 mm / 1.94°, 100 %
coverage.

- **Drift is open-loop odometry drift, mostly rotational.** The alignment-free drift from frame 0 grows from
  16 mm / 1.3° at frame 100 to 208 mm / 6.4° at frame 300, stays at 230–270 mm while the camera crosses the room,
  and peaks at 10.6° around frame 700. It falls only when loops close: frame 710, then frames 992–1318. Between
  frame 109 and frame 991 only one loop closes (710).
  - 1 s RPE in fr1_room is about 2°/s while the camera turns at about 31°/s, against 0.33° on fr2_xyz.
  - There is no scale bias: estimated / ground-truth rotation magnitude is 1.01 and translation 0.98.
- **Loop closure, the pose graph and the final BA are not the cause; they repair the drift.**

  | fr1_room (after_fix code) | ATE (mm) |
  |---|---:|
  | Loop closure disabled | 232.2 |
  | Loop closure on, before the final BA | 92.0 |
  | Loop closure on, after the final BA | 64.6 |

  The loop-pair check from the previous diagnosis still holds: every accepted loop links keyframes that are truly
  close to each other.
- **The code bottleneck is data association against a single reference keyframe.**
  - `TrackAgainstKeyFrame` matches only the reference keyframe's descriptors. A landmark missed once is never found
    again, so map points live for one keyframe pair:
    - of 21,170 map points, 81 % have exactly 2 observations and 95 % have at most 3;
    - of the median 251 PnP inliers per frame, only 18 % are existing map points; 82 % are fresh two-view depth
      back-projections.
  - Local BA therefore sees little multi-view structure, and each keyframe pose rests on a two-view link to its
    predecessor. An example is keyframe 194, promoted with 68 inliers, behind the 193 mm spike at frame 1188.
  - Unused support (measured with a read-only instrumented copy of the code): per frame, a median of 196 map
    points from the covisible keyframes project into the image, and 77 of them match a descriptor within 12 px.
- **RANSAC:** 6-point DLT minimal sample, a median of 251 inliers per frame, and no lost frames. It is not the
  drift source, and the iteration count was not changed. It does still fail in a few very fast frames
  (196–201: "tracking weak (0 inliers)").

## 2. Changes (C++)

| File | Function | Change |
|---|---|---|
| `src/pnp.cpp`, `include/slam/pnp.hpp` | `RefinePosePnP` (new, split out of `EstimatePosePnP`) | The existing LM refinement, inlier re-selection and pose-uncertainty check, started from a given pose. `EstimatePosePnP` = RANSAC + `RefinePosePnP`; its behaviour is unchanged (the earlier tests pass unchanged). |
| `src/frontend.cpp`, `include/slam/frontend.hpp` | `TrackLocalMap` (new); `TrackingResult::local_map_matches` | Local-map tracking after ORB-SLAM2's `TrackLocalMap`; see below. |
| `src/system.cpp`, `include/slam/system.hpp` | `ProcessFrame` | Calls `TrackLocalMap` after every successful reference tracking; logs a mean inlier line at the end. |
| | `CreateKeyFrame` | (a) Adds the local-map matches as observations of the new keyframe. (b) The local BA window is the newest `ba_window` keyframes **plus every keyframe sharing map points with the new one** (added after gate attempt 1; see §4). |
| `tests/test_slam.cpp` | `TestLocalMapTracking` | 2 checks: the 80 map points unmatched by the reference are all found by projection, and the pose error drops below 10 % of its start. |
| `README.md` | pipeline list | Steps 4, 6 and 7 updated. |

**How `TrackLocalMap` works.** Let T_cw = T_cur,ref · T_ref,w, the pose from reference tracking.

1. **Local keyframes:** the reference keyframe, the keyframes sharing at least one map point with it, and the
   keyframes sharing with those.
2. **Candidates:** their map points that are not already reference inliers.
3. **Viewing conditions.** A candidate is searched only if:
   - it lies in front of the camera (z_c > 0);
   - the angle between the current viewing ray and the ray from its most recent observing keyframe is at most 60°;
   - the distance ratio d_now / d_then lies within the pyramid's scale range, 1.2^±7.

   The image bounds are enforced implicitly: only detected keypoints can match.
4. **Matching.** Among unused keypoints within 2 × 3 px × 1.2^level of the projection (3 px is the PnP inlier
   threshold; the factor 1.2 per level follows the pyramid's localisation precision), take the nearest descriptor.
   Accept it if:
   - it passes the existing ratio test (0.87) against the second nearest in the window;
   - its Hamming distance is no larger than the worst distance among this frame's verified reference inliers.

   Each keypoint keeps only its best map point.
5. **Refinement.** The pose is refined on the world-frame reference inliers plus the candidates with
   `RefinePosePnP`: Huber LM, inlier re-selection at 3 px, and the same 2 cm / 1° uncertainty check. If the
   refinement fails, the reference result is kept unchanged.

No new configuration parameters. The keyframe decision still uses the reference inlier counts. Loop closure,
pose graph and map-point fusion are unchanged.

**Size:** source plus tests grew from 3,204 to 3,386 lines (+182: about 120 in the estimator, 62 in the test).
A clean Release build has **0 warnings**. `ctest` 1/1 passed, with **20 checks** (18 before, 2 new).

## 3. Evaluator

- Script: `results/diagnostics_v2/evaluate.py`, offline Python, with no ground truth in the estimator.
  - Rule: 20 ms one-to-one association; one global SE(3) Horn/Umeyama alignment with no scale; 1 s RPE with a
    tolerance of 50 ms around 1 s.
  - It reproduces every stored ATE in `tum_final` and `tum_final_after_fix` exactly.
- Commands:
  - `python3 results/diagnostics_v2/evaluate.py summary results/tum_final_after_fix [out.csv]`
  - `python3 results/diagnostics_v2/evaluate.py single <trajectory.txt> fr1_room`
  - `python3 results/diagnostics_v2/evaluate.py common <trajA> <trajB> fr1_room`
  - `python3 results/diagnostics_v2/evaluate.py perframe <trajectory.txt> fr1_room <out.csv>`
- Plots: `python3 results/diagnostics_v2/plot_fr1_room.py <out.png> label=<trajectory>[@<log>] ...`, run from
  `results/diagnostics_v2/`.
- All-sequence metrics: `metrics_tum_final.csv` and `metrics_tum_final_after_fix.csv`, which include the 1 s RPE.

### Common-timestamp ATE (tum_final vs tum_final_after_fix)

| Sequence | Common stamps | Old coverage | New coverage | Old ATE on common | New ATE on common |
|---|---:|---:|---:|---:|---:|
| fr1_desk | 439 (76.6 %) | 76.6 % | 100 % | 33.9 mm | 21.5 mm |
| fr1_room | 550 (40.7 %) | 40.7 % | 100 % | 35.0 mm | 31.2 mm |

Each trajectory is aligned separately on the common stamps.

## 4. fr1_room gate (default configuration, one run per attempt)

| fr1_room | tum_final | tum_final_after_fix | v2 attempt 1: local map only | **v2: local map + covisible local BA** |
|---|---:|---:|---:|---:|
| Exit code / finite poses | 0 / yes | 0 / yes | 0 / yes | 0 / yes |
| Coverage | 40.7 % | 100 % | 100 % | 100 % |
| ATE RMSE (mm) | 35.0 (tracked only) | 64.6 | 64.4 | **51.6** |
| 1 s RPE translation (mm) | 37.1 (tracked only) | 40.2 | 40.8 | 42.2 |
| 1 s RPE rotation (deg) | 2.36 (tracked only) | 1.94 | 1.94 | 2.02 |
| Mean reference-keyframe inliers / frame | – | – | 269 | 271 |
| Mean local-map inliers / frame | – | – | 60 | 61 |
| Accepted loop corrections | 22 | 21 | 7 | 6 |
| Keyframes | 102 | 214 | 213 | 213 |
| Final-BA reprojection RMS before → after (px) | – | 1.44 → 0.89 | 1.91 → 0.98 | 2.09 → 0.96 |
| Run time (s) | 1061 | 622 | 608 | 606 |

**Drift from frame 0 (mm / deg):**

| Frame | after_fix | v2 attempt 1 | v2 |
|---:|---:|---:|---:|
| 300 | 208 / 6.4 | 154 / 5.2 | 208 / 6.4 |
| 400 | 263 / 4.8 | 193 / 4.2 | 231 / 4.1 |
| 700 | 269 / 10.6 | 247 / 9.4 | 237 / 10.2 |
| 800 | 132 / 9.4 | 140 / 8.1 | 70 / 8.5 |
| 900 | 73 / 3.1 | 103 / 3.5 | 29 / 3.0 |
| 1188 | 93 / 4.0 | 67 / 2.9 | 43 / 3.3 |

**What happened.**

- **Attempt 1, local-map tracking alone.** It works as designed: 60 extra inliers per frame, and open-loop drift
  25 % lower around frames 300–400. But ATE did not change (64.4 mm).
  - Because neighbouring keyframes now share map points, the loop closer correctly treats them as covisible and no
    longer closes short loops. Loops fell from 21 to 7, and the loop at frame 710, which gave the largest
    correction, is no longer accepted.
  - The local BA window (the newest 8 keyframes) left those older covisible keyframes fixed, so nothing replaced
    that correction.
- **Attempt 2, the gated result.** It also frees the keyframes covisible with the new keyframe in local BA, as
  ORB-SLAM's local mapping does.
  - ATE improves by 20 %, to 51.6 mm.
  - The gain comes from frames 700–1190: drift is 70 mm at frame 800 against 132 mm, and the frame-1188 spike falls
    from 193 mm to 43 mm.

**Gate verdict: partly passed.**

- ATE improved meaningfully and coverage stays at 100 %.
- But local accuracy did not improve:
  - 1 s RPE is 5 % worse in translation and 4 % worse in rotation;
  - orientation error over frames 300–450 is higher than after_fix in both v2 variants;
  - the pre-final-BA reprojection RMS is higher (2.09 px against 1.44 px);
  - the open-loop drift reduction of attempt 1 is mostly lost in attempt 2 before frame 700.
- A new 156 mm spike at frames 200–205 appears in both v2 runs, against 90 mm after_fix. It follows reference
  tracking failures at frames 196–201 ("tracking weak (0 inliers)"). Local-map tracking runs only after a
  successful reference PnP, so it cannot help those frames.

## Open points (after the freeze)

1. Resolved: v2 was run on all five sequences and v2b was tried once and reverted (see the FINAL section at the
   top).
2. Not attempted, because each would be a further algorithmic change:
   - tracking against the local map when reference PnP fails (frames 196–201 of fr1_room, and the two fr1_desk
     losses);
   - a better RANSAC minimal solver.

## Files

- `results/tum_final_v2/fr1_room/`: `trajectory.txt`, `keyframes.txt`, `map_points.ply`, `run.log` (v2).
- `results/diagnostics_v2/`:
  - `evaluate.py`, `plot_fr1_room.py`;
  - `metrics_*.csv`;
  - `fr1_room_after_fix_{perframe,drift}.csv`, `fr1_room_v2_perframe.csv`;
  - `fr1_room_after_fix_errors.png`, `fr1_room_after_fix_vs_v2.png`;
  - `fr1_room_v2_attempt1_localmap_only_{trajectory.txt,.log}`.
- `results/tum_final/` and `results/tum_final_after_fix/` are unchanged.
