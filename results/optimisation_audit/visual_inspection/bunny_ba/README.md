# Bunny bundle-adjustment visual evidence

Interpretation: see [BA_VISUAL_ANALYSIS.md](BA_VISUAL_ANALYSIS.md). This file covers contents, definitions and how to reproduce.

## Figures
| Folder | File | Content |
|---|---|---|
| before_after/ | fig1_bunny_noba_vs_ba_vs_reference.png | Reference / no BA / BA, same view, limits, point size |
| error_maps/ | fig2_error_maps_noba_vs_ba_traj.png | Surface-distance maps (common 0–10 mm), histogram, CDF, metric table, seed spread; trajectory SE(3) alignment |
| error_maps/ | fig2_error_maps_noba_vs_ba_anchor.png | Same, with anchor alignment |
| landmark_displacements/ | fig3_final_ba_landmark_displacement.png | Final BA before→after on the same 3,419 landmarks: arrows (×3), displacement magnitude, rigid/non-rigid split |
| camera_poses/ | fig4_final_ba_camera_poses.png | Keyframe frusta before/after final BA vs GT; per-keyframe position and rotation error |
| reprojection/ | fig5_final_ba_reprojection.png | Keypoints, projections and error vectors (×20) on frames 23 (largest change) and 5 (median change) |
| depth_ablation/ | fig6_depth_residual_ablation.png | Depth residual on vs off |
| presentation/ | fig7_bunny_ba_summary_16x9.png | Slide-ready summary |

## Data
`metrics.json` holds all headline numbers; `figure_metrics.json` holds the figure-derived numbers (rigid/non-rigid split, rotation RMS, reprojection).

`data/` contains:
- `points_{noba,full,nodepth}_{traj,anchor}.csv`: per-landmark position in the mesh frame and its distance to the surface.
- `trajectory_error_*.csv`
- `ba_calls_{full,nodepth}.csv`: every local and final BA call, before and after.
- `final_ba_landmarks_full.csv` and `final_ba_cameras_full.csv`
- `creation_vs_final_full.csv`
- `stage_progression.csv`: map error at loop closure, PGO, fusion and final BA.
- `reprojection_change_per_keyframe.csv`
- `seed_variation.csv`
- `observed_reference_mask.npy`

`runs/` holds the saved SLAM outputs these numbers were computed from:
- `full/`, `noba/` and `nodepth/`, each with its `trace/`;
- `seeds/{config}_s{1,2,3}/`.

## Definitions
- **Distance**: the exact point-to-triangle distance to `data/meshes/bunny/bun_zipper.ply` (69,451 faces), the mesh the synthetic frames were rendered from.
- **Accuracy (one-sided)**: landmark → surface. The figures report median, p90, mean, RMS and max.
- **Completeness (one-sided)**: observed reference vertex → nearest landmark. The observed reference is the 32,782 of 35,947 vertices that are visible in some GT depth image.
- **Chamfer-L1 (symmetric)**: ½ (accuracy mean + completeness mean).
- **Precision / recall / F @ 1, 2, 5 mm**: precision uses the accuracy side and recall uses the completeness side.
- **Density-matched**: the mean over 20 random subsets of 2,531 landmarks, which is the size of the smallest map. It removes the advantage a denser map has on completeness.
- **traj alignment**: SE(3) Umeyama fit of the run's own trajectory to GT, the same fit used for ATE.
- **anchor alignment**: `X = T_wc_gt(frame 0)·X_slam`. Keyframe 0 is fixed in every BA, so this fits nothing to the estimate and is identical before and after BA.
- **Reprojection error**: px, computed in the SLAM frame. **Depth residual**: z_cam(landmark) − measured depth, in mm. ATE, surface error, reprojection and depth residual are reported separately and never merged.

## Reproduce
```
# runs (same binary, data, calibration, depth ×5000, default RANSAC seed 12345; no --seed flag)
./build/scratch_pipeline --repo $PWD --mode slam               --out R/full    --trace-dir R/full/trace
./build/scratch_pipeline --repo $PWD --mode slam --no-ba       --out R/noba    --trace-dir R/noba/trace
./build/scratch_pipeline --repo $PWD --mode slam --slam-ba-no-depth --out R/nodepth --trace-dir R/nodepth/trace
# seeds: same commands with --seed N (no trace), output to S/{full,noba,nodepth}_sN
PY=.pixi/envs/results/bin/python
$PY tools/visual_inspection/bunny_ba_analysis.py R results/optimisation_audit/visual_inspection/bunny_ba S   # ~4.5 min
$PY tools/visual_inspection/bunny_ba_figures.py  R results/optimisation_audit/visual_inspection/bunny_ba     # ~1 min
```
With `R = runs` and `S = runs/seeds`, the saved outputs here regenerate everything. The runs are deterministic: rerunning reproduced ATE 3.33 / 8.92 / 38.13 mm exactly. `--no-ba` gives byte-identical results with or without `--no-final-ba`.
