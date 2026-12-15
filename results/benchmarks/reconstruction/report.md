# Reconstruction benchmark: sparse and dense clouds from SLAM, odometry, COLMAP and GT poses

Scenes: synthetic Bunny (`data/synthetic_bunny`, 36 frames) and TUM fr1_xyz (792 frames).
All numbers come from files in this directory; each table names its source.

> **Correction (2026-12-12 audit, section 10).** Every COLMAP number in sections 1-9 (ATE 14.32 cm, dense capped Chamfer 106.22 cm, dense F@5cm 0.006, sparse P/R) comes from the benchmark COLMAP model built with a **misconfigured camera**: an OPENCV model without the TUM fr1 k3 = 1.1633 term, with all intrinsic refinement disabled. These results are kept below as historical but are **invalid for a fair COLMAP comparison**. An independently configured COLMAP project on the same frames reaches **1.87 cm** Sim(3) ATE, against **1.66 cm** Sim(3) for our RGB-D SLAM: the two are approximately comparable on this sequence, with different sensor inputs (RGB-D vs RGB only). Earlier wording that implied our SLAM was far more accurate than COLMAP (about 8x) is withdrawn.

## 1. What was run
| step | tool | output |
|---|---|---|
| Sparse SLAM re-run (default config, same command as `../tum_freiburg1_xyz_slam/runs/*/slam_default/command.txt`, new build `build_recon`, `--out` under `~/slam_benchmarks/reconstruction/runs/`) | `scratch_pipeline --mode slam` | `clouds/{bunny,tum}/sparse_*_slam_poses.ply` (+ `sparse_slam_*_aux/`: observations.csv, cameras.csv/ply) |
| Dense voxel fusion (`scripts/run_dense.sh`) with SLAM, odometry, GT poses | `scratch_reconstruct` | `clouds/{bunny,tum}/dense_*_{slam,odometry}_poses.ply`, `dense_*_gt_reference_eval_only.ply` |
| COLMAP sparse | existing `../tum_freiburg1_xyz/colmap/sparse_points.ply` (read-only) | not copied |
| COLMAP dense | **available (attempt 2)**: `colmap_dense/fused.ply` has 673,450 points. COLMAP 4.2.0 with CUDA: image_undistorter, then patch_match_stereo (geom_consistency, max_image_size 640), then stereo_fusion, over all 792 images. Wall time: 8 s + 7364 s + 42 s, about 2.05 h; peak RSS 4.4 / 5.0 GB. Attempt 1 stopped at view 22; its logs are in `colmap_dense/logs_attempt1_stopped_at_view22/`. Metadata: `colmap_dense/colmap_dense_meta.json`. | Sim(3) via the COLMAP trajectory (see section 4) |

**Byte-identity check (done before using anything):** the re-run `trajectory.txt keyframes.txt landmarks.ply loops.csv trajectory_states.csv ba_log.csv pose_graph_log.csv` are byte-identical (`cmp`) to `../tum_freiburg1_xyz_slam/runs/{bunny,tum_fr1_xyz}/slam_default/` for both scenes. So the sparse clouds belong to exactly the benchmarked SLAM runs.

Dense fusion settings (from `evaluation/recon_summaries/*.json`): point-voxel fusion (not TSDF), inverse-variance weights, min 2 frames per voxel, depth-edge 0.02 m, depth range 0.3-3.0 m, pixel stride 1, zero distortion.
- **Voxel size TUM 1 cm**: room-scale scene, depth 0.5-3 m; Kinect pixel footprint 1-6 mm and depth noise several mm at 2 m, so 1 cm is around the noise level.
- **Voxel size Bunny 2 mm**: the mesh bounding box is 0.156 x 0.154 x 0.121 m and depth is 0.42-0.58 m (`evaluation/bunny_mesh_frame_check.json`), so one pixel covers ~1 mm; 1 cm would leave only ~15 voxels across the object. 2 mm is about 2 pixels.
- TUM SLAM/odometry trajectories contain all 792 frames; GT has 788 (4 frames without GT are skipped by the gt_reference fusion).

## 2. Alignment (everything is evaluated in the ground-truth world frame)
Transforms are computed **from trajectory files only** (`scripts/compute_alignments.py`, using the unmodified `umeyama` of `../tum_freiburg1_xyz/scripts/traj_metrics.py`, association tolerance 0.02 s) and passed to `scratch_cloud_compare --transform-a/-b` as 4x4 files (`evaluation/alignment/*.txt`, details `alignments.json`). Convention: X_gt = s R X + t.

| cloud source | alignment | n frames | scale | ATE rmse of the fit (reproduces existing number) |
|---|---|---|---|---|
| TUM SLAM | SE(3) | 788 | 1 | 17.31 mm (= `../tum_freiburg1_xyz_slam/evaluation/tum_fr1_xyz_table.txt`) |
| TUM odometry (GT-anchored at frame 0, still aligned) | SE(3) | 788 | 1 | 57.86 mm (same file) |
| TUM COLMAP benchmark model, standard (historical; **invalid for a fair COLMAP comparison**, see section 10) | Sim(3), all frames | 788 | 0.02210 | 143.17 mm (= `../tum_freiburg1_xyz/colmap/diagnostics.json` ate_sim3_all) |
| TUM COLMAP benchmark model, **diagnostic** (historical; **invalid for a fair COLMAP comparison**, see section 10) | Sim(3), frame 758 excluded (the gross outlier in `diagnostics.json`) | 787 | 0.04092 | 94.33 mm (= diagnostics.json ate_sim3_excluding_gross); 175.09 mm over all 788 frames |
| Bunny SLAM | SE(3) | 36 | 1 | 3.42 mm (`../tum_freiburg1_xyz_slam/evaluation/bunny_table.txt`) |
| Bunny odometry | SE(3) | 36 | 1 | 15.36 mm (same file) |
| gt_reference clouds | identity | - | - | - |

The COLMAP scale nearly doubles when one frame is dropped: the COLMAP model's Sim(3) is poorly constrained, which dominates its cloud metrics below. The audit traced this to the misconfigured camera model (section 10).

## 3. References and caveats
- **Bunny, true geometry**: `data/meshes/bunny/bun_zipper.ply`, sampled with 200 000 area-weighted points (seed 1). Frame check (`scripts/verify_bunny_mesh_frame.py` -> `evaluation/bunny_mesh_frame_check.json`): mesh vertices projected with the GT pose read as T_wc land on the rendered depth with median |depth - z| = **0.51 mm**, p90 2.58 mm (84 050 visible vertex samples over frames 0, 6, ..., 30; nearest-pixel lookup, which explains the sub-mm residual on slopes). The control (pose read as T_cw) gives 0 consistent vertices. So the mesh is used untransformed.
- **Bunny completeness vs mesh** includes surfaces no camera saw (e.g. the bottom); the **visible-surface reference** = `dense_bunny_gt_reference_eval_only.ply` (GT poses + rendered depth) is reported as a second reference ("vs_visible_gtref"). The gt_reference cloud itself reaches 0.37 mm median accuracy and 0.833 voxel coverage vs the mesh.
- **TUM: no ground-truth geometry exists.** The reference is the **PSEUDO-reference** `dense_tum_gt_reference_eval_only.ply` (GT poses + the same Kinect depth). It shares the depth sensor with the RGB-D (SLAM/odometry) reconstructions, which biases it in their favour, and it is independent of COLMAP's photometric depth. It covers only what the Kinect saw within 0.3-3 m; COLMAP points outside that range count as imprecise.
- GT-pose clouds are evaluation references only; their names say so (`gt_reference_eval_only`, PLY/JSON labelled by `scratch_reconstruct`).
- Distances are truncated at max-dist (Bunny 0.1 m, TUM 1.0 m; count in each JSON `truncated`). Means are outlier-sensitive; medians and P/R/F are the robust measures.
- **Precision** measures point quality, **recall/completeness** measures coverage. More points do not mean a better cloud (e.g. Bunny odometry dense has 42 198 points vs 18 619 for SLAM because drift doubles surfaces). Sparse clouds necessarily have low completeness.

## 4. Results
Definitions: accuracy = A->B NN distance, completeness = B->A; Chamfer = **capped Chamfer**: the sum (not the average) of the two directional mean NN distances, with every distance capped at `max_dist` (TUM 1 m, Bunny 0.1 m); see section 10.3 for its limitations; P/R/F at d <= t; voxel coverage at the scene voxel size (Bunny 2 mm, TUM 1 cm).

Caveats: (1) both the dense clouds and the GT-pose references are voxel means on the same grid, so thresholds at or below the voxel size (Bunny 1-2 mm, TUM <= 1 cm) mostly measure voxel quantisation/grid phase, not pose error; dense medians near the voxel size (e.g. Bunny SLAM 2.00/1.96 mm) should be read the same way. (2) The Bunny "visible surface" reference (`vs_visible_gtref`) is itself a GT-pose fusion with the same depth, voxel size and filters, so results against it (e.g. P/R/F 1.000 @5 mm) are a consistency measure, not accuracy; the mesh rows are the accuracy reference.

#### bunny / sparse  (source: evaluation/compare/bunny_*.json)

| cloud (A) | reference (B) | n_A | n_B | acc mean/med/p90 [mm] | comp mean/med/p90 [mm] | Chamfer (sum of means) [mm] | P/R/F @1mm | P/R/F @2mm | P/R/F @5mm | P/R/F @10mm | vox A/B/both | IoU | B covered by A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse_slam | vs_mesh | 3424 | 200000 | 1.32/1.10/2.63 | 7.59/5.11/18.07 | 8.90 | 0.455/0.037/0.068 | 0.785/0.153/0.256 | 1.000/0.491/0.659 | 1.000/0.741/0.852 | 1979/18465/1015 | 0.052 | 0.055 |
| sparse_slam | vs_visible_gtref | 3424 | 18128 | 1.46/1.27/2.58 | 6.31/4.18/14.49 | 7.77 | 0.322/0.046/0.080 | 0.782/0.185/0.300 | 1.000/0.575/0.730 | 1.000/0.811/0.896 | 1979/18128/1178 | 0.062 | 0.065 |

#### bunny / dense  (source: evaluation/compare/bunny_*.json)

| cloud (A) | reference (B) | n_A | n_B | acc mean/med/p90 [mm] | comp mean/med/p90 [mm] | Chamfer (sum of means) [mm] | P/R/F @1mm | P/R/F @2mm | P/R/F @5mm | P/R/F @10mm | vox A/B/both | IoU | B covered by A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_gt_reference | vs_mesh | 18128 | 200000 | 0.38/0.37/0.57 | 2.06/0.79/4.01 | 2.44 | 1.000/0.733/0.846 | 1.000/0.879/0.935 | 1.000/0.908/0.952 | 1.000/0.941/0.970 | 18128/18465/15378 | 0.725 | 0.833 |
| dense_odometry | vs_mesh | 42198 | 200000 | 4.97/3.80/10.41 | 3.39/2.08/6.53 | 8.36 | 0.129/0.196/0.156 | 0.263/0.487/0.341 | 0.635/0.821/0.716 | 0.893/0.946/0.919 | 33881/18465/5792 | 0.124 | 0.314 |
| dense_odometry | vs_visible_gtref | 42198 | 18128 | 5.01/3.77/10.35 | 2.27/1.71/4.58 | 7.28 | 0.076/0.187/0.108 | 0.248/0.563/0.344 | 0.639/0.926/0.756 | 0.894/1.000/0.944 | 33881/18128/6517 | 0.143 | 0.359 |
| dense_slam | vs_mesh | 18619 | 200000 | 2.05/2.03/3.60 | 3.41/2.37/5.71 | 5.46 | 0.232/0.140/0.175 | 0.493/0.410/0.447 | 0.999/0.885/0.938 | 1.000/0.943/0.971 | 13423/18465/4347 | 0.158 | 0.235 |
| dense_slam | vs_visible_gtref | 18619 | 18128 | 2.05/2.00/3.41 | 2.03/1.96/3.42 | 4.08 | 0.175/0.178/0.177 | 0.500/0.511/0.505 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 13423/18128/5258 | 0.200 | 0.290 |

#### bunny / sparse_vs_sparse  (source: evaluation/compare/bunny_*.json)

#### tum / sparse  (source: evaluation/compare/tum_*.json)

| cloud (A) | reference (B) | n_A | n_B | acc mean/med/p90 [cm] | comp mean/med/p90 [cm] | Chamfer (sum of means) [cm] | P/R/F @1cm | P/R/F @2cm | P/R/F @5cm | P/R/F @10cm | vox A/B/both | IoU | B covered by A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse_colmap_sim3_all | vs_gtref | 38043 | 564422 | 31.51/32.11/44.24 | 36.64/33.44/72.96 | 68.15 | 0.005/0.001/0.002 | 0.008/0.007/0.007 | 0.021/0.058/0.030 | 0.051/0.181/0.080 | 24542/564422/169 | 0.000 | 0.000 |
| sparse_colmap_sim3_excl758_diagnostic | vs_gtref | 38043 | 564422 | 16.96/12.61/37.85 | 19.48/16.77/42.25 | 36.44 | 0.092/0.013/0.022 | 0.139/0.049/0.073 | 0.253/0.186/0.214 | 0.427/0.356/0.388 | 32411/564422/2431 | 0.004 | 0.004 |
| sparse_slam | vs_gtref | 8837 | 564422 | 0.73/0.53/1.47 | 37.70/22.03/96.38 | 38.42 | 0.841/0.012/0.024 | 0.946/0.039/0.075 | 0.999/0.151/0.262 | 1.000/0.304/0.466 | 3421/564422/2673 | 0.005 | 0.005 |

#### tum / dense  (source: evaluation/compare/tum_*.json)

| cloud (A) | reference (B) | n_A | n_B | acc mean/med/p90 [cm] | comp mean/med/p90 [cm] | Chamfer (sum of means) [cm] | P/R/F @1cm | P/R/F @2cm | P/R/F @5cm | P/R/F @10cm | vox A/B/both | IoU | B covered by A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_odometry | vs_gtref | 813819 | 564422 | 4.31/3.04/10.18 | 3.06/1.60/8.14 | 7.37 | 0.287/0.415/0.340 | 0.400/0.545/0.461 | 0.661/0.781/0.716 | 0.896/0.942/0.918 | 671739/564422/175178 | 0.165 | 0.310 |
| dense_slam | vs_gtref | 520117 | 564422 | 2.13/1.12/5.22 | 2.39/1.28/5.99 | 4.53 | 0.477/0.450/0.463 | 0.635/0.599/0.617 | 0.890/0.850/0.870 | 0.985/0.982/0.983 | 409185/564422/174859 | 0.219 | 0.310 |
| dense_colmap_sim3_all | vs_gtref | 673450 | 564422 | 31.73/32.45/41.04 | 74.49/95.40/100.00 | 106.22 | 0.000/0.000/0.000 | 0.001/0.001/0.001 | 0.005/0.008/0.006 | 0.017/0.026/0.020 | 35005/564422/47 | 0.000 | 0.000 |
| dense_colmap_sim3_excl758_diagnostic | vs_gtref | 673450 | 564422 | 14.95/10.83/36.52 | 41.57/36.09/90.91 | 56.52 | 0.084/0.016/0.027 | 0.129/0.034/0.054 | 0.248/0.085/0.126 | 0.469/0.158/0.237 | 110485/564422/5519 | 0.008 | 0.010 |

COLMAP dense rows (historical; **invalid for a fair COLMAP comparison**, see section 10): the cloud is in COLMAP's arbitrary-scale frame. It is mapped into the ground-truth frame with the same trajectory Sim(3) used for COLMAP sparse. The "excl758" alignment is a diagnostic only: it drops the one badly registered frame from the alignment fit. The cloud is compared against the ground-truth-pose RGB-D pseudo-reference, not true geometry. Its low precision and recall mainly reflect the poor COLMAP registration and Sim(3) alignment on this sequence, the same pattern as COLMAP sparse. They do not measure the quality of MVS depth in isolation. Having more points (673k) than SLAM dense (520k) does not make it better. In `figures/tum_panel_grid.png` the Sim(3)-aligned COLMAP dense cloud looks visibly shrunk and offset compared with the reference. This is consistent with the scale error of the all-frames Sim(3) fit. It was not corrected here.

#### tum / sparse_vs_sparse  (source: evaluation/compare/tum_*.json)

| cloud (A) | reference (B) | n_A | n_B | acc mean/med/p90 [cm] | comp mean/med/p90 [cm] | Chamfer (sum of means) [cm] | P/R/F @1cm | P/R/F @2cm | P/R/F @5cm | P/R/F @10cm | vox A/B/both | IoU | B covered by A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sparse_slam | vs__sparse_colmap_sim3_all | 8837 | 38043 | 8.73/7.48/14.04 | 35.71/35.13/49.51 | 44.44 | 0.006/0.000/0.001 | 0.027/0.001/0.001 | 0.200/0.004/0.009 | 0.716/0.013/0.026 | 3421/24542/5 | 0.000 | 0.000 |
| sparse_slam | vs__sparse_colmap_sim3_excl758_diagnostic | 8837 | 38043 | 5.35/4.58/8.82 | 24.68/18.48/50.55 | 30.03 | 0.034/0.004/0.007 | 0.123/0.013/0.023 | 0.539/0.051/0.093 | 0.946/0.200/0.330 | 3421/32411/42 | 0.001 | 0.001 |

#### runtime / memory of producing each cloud (source: evaluation/runtime/*.json; os.wait4)

| run | wall [s] | user CPU [s] | sys CPU [s] | peak RSS [MB] | exit |
|---|---|---|---|---|---|
| dense_bunny_gt_reference | 0.26 | 0.26 | 0.00 | 16.3 | 0 |
| dense_bunny_odometry | 0.27 | 0.27 | 0.00 | 22.5 | 0 |
| dense_bunny_slam | 0.27 | 0.26 | 0.00 | 16.9 | 0 |
| dense_tum_gt_reference | 18.10 | 17.95 | 0.13 | 145.5 | 0 |
| dense_tum_odometry | 18.27 | 18.11 | 0.13 | 176.5 | 0 |
| dense_tum_slam | 18.10 | 17.94 | 0.13 | 123.3 | 0 |
| sparse_slam_bunny | 22.56 | 22.49 | 0.03 | 45.9 | 0 |
| sparse_slam_tum | 442.57 | 441.21 | 0.70 | 109.5 | 0 |

Bunny sparse_vs_sparse is empty (no COLMAP on Bunny).

### Reading the numbers
- **Bunny dense**: SLAM poses give accuracy median 2.03 mm vs mesh (F 0.938 @5 mm); odometry 3.80 mm (F 0.716 @5 mm); GT poses 0.37 mm. Against the visible surface SLAM dense reaches P=R=1.000 at 5 mm. The ranking follows trajectory ATE (3.42 vs 15.36 mm).
- **Bunny sparse**: SLAM landmarks are precise (P 1.000 @5 mm, median 1.10 mm vs mesh) but cover little (recall 0.491 @5 mm vs mesh, 0.575 vs visible surface).
- **TUM dense** (pseudo-reference): SLAM accuracy median 1.12 cm, F 0.870 @5 cm; odometry 3.04 cm, F 0.716 @5 cm.
- **TUM sparse**: SLAM landmarks median 0.53 cm to the pseudo-reference, P 0.999 @5 cm, recall 0.151 @5 cm. COLMAP sparse (historical; **invalid for a fair COLMAP comparison**, see section 10) with the standard Sim(3): median 32.11 cm, P 0.021 @5 cm; with the frame-758-excluded diagnostic Sim(3): 12.61 cm, P 0.253 @5 cm. COLMAP's cloud quality here is limited by its poorly determined Sim(3) (scale 0.0221 vs 0.0409) and its 94-143 mm trajectory error, plus the pseudo-reference bias toward Kinect depth; this is not a statement about photometric MVS in general.
- **Sparse vs sparse (TUM)** (COLMAP side: historical; **invalid for a fair COLMAP comparison**, see section 10): SLAM->COLMAP median 7.48 cm (standard) / 4.58 cm (diagnostic); COLMAP->SLAM median 35.13 / 18.48 cm. The two sparse maps barely overlap at 1 cm voxels (5 / 42 shared voxels).

## 5. Runtime and memory
See table above (`evaluation/runtime/*.json`, os.wait4: wall, user/sys CPU, peak RSS). The TUM SLAM re-run took 442.6 s here vs 570.3 s in the SLAM benchmark (different load). Dense fusion: ~0.27 s Bunny, ~18.1 s TUM, single-threaded. COLMAP sparse timing is in `../tum_freiburg1_xyz/colmap/colmap_meta.json` (not re-run).

## 6. Figures
Same elevation/azimuth and axis limits per scene for all clouds (limits from the gt_reference cloud's 0.5-99.5 percentiles); deterministic subsampling (`default_rng(0)`) for plotting only; points in their stored RGB colour (Bunny images are grey). Trajectory figures widen the limits to include all poses.

Bunny panel: ![](figures/bunny_panel_grid.png)
TUM panel: ![](figures/tum_panel_grid.png)
Trajectories on geometry: ![](figures/bunny_trajectories_on_geometry.png) ![](figures/tum_trajectories_on_geometry.png)
Precision/recall vs threshold and accuracy histograms: ![](figures/bunny_prf_hist__vs_mesh.png) ![](figures/bunny_prf_hist__vs_visible_gtref.png) ![](figures/tum_prf_hist__vs_gtref.png)

Single clouds: `figures/bunny_slam_sparse_landmarks.png`, `bunny_slam_dense__slam_poses.png`, `bunny_odometry_dense__odometry_poses.png`, `bunny_gt_reference_dense__gt_poses__eval_only.png`, `bunny_true_mesh__bun_zipper_vertices.png`, `tum_slam_sparse_landmarks.png`, `tum_colmap_sparse__sim_3__all_frames.png`, `tum_colmap_sparse__sim_3__excl__758__diagnostic.png`, `tum_slam_dense__slam_poses.png`, `tum_odometry_dense__odometry_poses.png`, `tum_gt_reference_dense__gt_poses__pseudo_reference.png`, `tum_colmap_dense_fused__sim_3__all_frames.png`.

Trajectory accuracy itself is not re-evaluated here; see `../tum_freiburg1_xyz_slam/evaluation/{bunny,tum_fr1_xyz}.json` and `../tum_freiburg1_xyz/colmap/evaluation.json`.

## 7. Limitations
- COLMAP dense is evaluated only after a trajectory-derived Sim(3) alignment against an RGB-D pseudo-reference. No independent ICP refinement was done, so its metrics mix registration and alignment error with MVS error.
- TUM reference is a pseudo-reference sharing the Kinect depth (biased toward RGB-D methods).
- All COLMAP cloud and trajectory metrics in sections 1-9 come from a misconfigured COLMAP model (section 10). There are no valid COLMAP cloud metrics yet.
- The capped Chamfer saturates for grossly misaligned clouds (section 10.3).
- Single run per configuration; dense fusion is deterministic, SLAM was shown identical to the earlier benchmark run.
- Plots are matplotlib scatters (no occlusion handling).
- To get histograms, `apps/cloud_compare_main.cpp` gained an opt-in `--dump-distances PREFIX` flag (raw float32 NN distances; default output unchanged; `test_cloud_compare` still passes). Dumps are in `~/slam_benchmarks/reconstruction/distances/`.

## 8. Reproduction
```
REPO=/home/mehirizz/IIITH/RRC/slam/integration-teammate; B=<build dir>; PY=$REPO/.pixi/envs/results/bin/python
cmake -S $REPO -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build $B -j 8
cd $REPO/results/benchmarks/reconstruction/scripts
O=~/slam_benchmarks/reconstruction/runs
$PY run_timed.py ../evaluation/runtime/sparse_slam_bunny.json $O/sparse_slam_bunny.log -- $B/scratch_pipeline --repo $REPO --mode slam --out $O/sparse_slam_bunny
$PY run_timed.py ../evaluation/runtime/sparse_slam_tum.json $O/sparse_slam_tum.log -- $B/scratch_pipeline --repo $REPO --mode slam \
   --tum-frames $REPO/results/benchmarks/tum_freiburg1_xyz/dataset/frames.csv --tum-sequence ~/datasets/tum/rgbd_dataset_freiburg1_xyz \
   --intrinsics 517.3,516.5,318.6,255.3 --out $O/sparse_slam_tum
# copy $O/sparse_slam_*/sparse_landmarks.ply -> ../clouds/{bunny,tum}/sparse_*_slam_poses.ply
./run_dense.sh $B     # then copy ~/slam_benchmarks/reconstruction/dense/*/ *.ply -> ../clouds (names as above)
$PY verify_bunny_mesh_frame.py ../evaluation/bunny_mesh_frame_check.json
$PY compute_alignments.py
$PY evaluate_clouds.py $B
$PY make_tables.py
$PY make_figures.py
```

## 9. TUM fr1_xyz three-way comparison: odometry (baseline) vs RGB-D SLAM vs COLMAP (baseline)

This section was added after COLMAP dense finished. **No experiment was re-run for it, and no existing result file was changed.** `scripts/make_three_way.py` reads existing outputs only and writes new files: `evaluation/three_way/three_way.{json,md}` and `figures/tum_three_way_comparison.png`. The odometry and COLMAP numbers are the historical baselines from `../tum_freiburg1_xyz/`, unchanged. The COLMAP alignment protocol is unchanged: trajectory Sim(3) over all frames. The excl-758 rows are diagnostic only.

### 9.1 Where each result comes from

| result | pipeline / binary | components active |
|---|---|---|
| Odometry trajectory, dense odometry cloud | `scratch_pipeline` default mode (frame-to-frame RGB-D odometry), `../tum_freiburg1_xyz/rgbd_runs/run1`; dense cloud from `scratch_reconstruct --pose-source odometry` | no keyframes, no BA, no loop closure, no distortion |
| SLAM trajectory, sparse landmarks, dense SLAM cloud | `scratch_pipeline --mode slam` with default flags (`../tum_freiburg1_xyz_slam/runs/tum_fr1_xyz/slam_default/command.txt`); dense cloud from `scratch_reconstruct --pose-source slam` on that `trajectory.txt` | keyframes, local + loop-triggered + final BA, loop closure (BoW retrieval, PnP + 3D-3D verification, SE(3) pose graph). **Lens distortion OFF**: it is opt-in, and the default run passes no `--distortion` |
| SLAM + distortion (trajectory only) | same, plus `--distortion 0.2624,-0.9531,-0.0054,0.0026,1.1633` (`slam_distortion/command.txt`) | as above + Brown-Conrady undistortion of keypoints (order k1 k2 p1 p2 k3 is our interpretation of the TUM list) |
| COLMAP trajectory, sparse cloud (benchmark model; historical, **invalid**: misconfigured camera, section 10) | COLMAP 4.2.0 SfM, `../tum_freiburg1_xyz/colmap/` | RGB only; OPENCV camera without k3, intrinsics fixed |
| COLMAP trajectory (project model, added by the audit) | user-configured COLMAP 4.2.0 project `/home/mehirizz/colmap_projects/tum`, evaluated by `scripts/eval_colmap_project.py` -> `evaluation/colmap_project/` | RGB only; per-image SIMPLE_RADIAL, focal + radial refined. Trajectory only, no dense |
| COLMAP dense cloud (historical, **invalid**: built on the misconfigured benchmark model) | COLMAP 4.2.0 patch_match_stereo + stereo_fusion on that sparse model, `colmap_dense/` (section 1) | RGB only |

**Provenance check.** The benchmark binary (`slam_bench_bin`) and a build of the current working tree (`build_recon`, `../reconstruction` re-run) give byte-identical `trajectory.txt`, `keyframes.txt`, `landmarks.ply`, `ba_log.csv`, `loops.csv`, `pose_graph_log.csv` and `trajectory_states.csv` for the default SLAM run (`cmp`). Every summary counter also matches. No SLAM source file changed after that build; only `apps/reconstruct_main.cpp`, `apps/cloud_compare_main.cpp` and `src/recon/cloud_compare.cpp` did.

**Code audit.** This was an independent read-only audit, with each finding re-checked by a second reviewer.
- **BA** runs after every new keyframe (window of 8, keyframe 0 fixed), after each accepted loop, and once at the end (`src/slam/slam_system.cpp:97-101, 37, 321-328`). It writes poses and landmarks back only if the cost did not increase (`src/slam/bundle_adjustment.cpp:391-394`). `--no-ba` disables all three.
- **Loop closure**: accepted loops add an SE(3) edge and run the pose graph (`src/slam/loop_closure.cpp:384, 396`). The corrected keyframe poses propagate to every output frame through `FrameTwc` (`src/slam/map.cpp:105-118`, `src/slam/slam_output.cpp:133`).
- **Distortion**: the zero-coefficient path bypasses undistortion at every call site (`src/pipeline/projection.cpp:20,30`, `src/slam/tracking.cpp:32`, `src/slam/bundle_adjustment.cpp:250,408`).

### 9.2 SLAM internals (from each run's logs)

| run | BA runs | BA iters | BA converged | total BA cost reduction | median per-run reduction | median reproj. RMS px before->after | loops proposed / verified / accepted | pose-graph runs |
|---|---|---|---|---|---|---|---|---|
| slam_default | 117 | 1752 | 1 | 8.7% | 6.5% | 1.059->1.036 | 189 / 62 / 37 | 37 |
| slam_distortion | 108 | 1612 | 7 | 9.2% | 7.1% | 1.031->1.009 | 176 / 54 / 31 | 31 |
| slam_no_ba | 0 | 0 | 0 | - | - | - | 172 / 50 / 27 | 27 |
| slam_no_loop | 76 | 1128 | 5 | 9.4% | 8.6% | 0.982->0.972 | 0 / 0 / 0 | 0 |

- "Verified" means the candidate passed geometric verification: accepted, plus "verified; not selected" (a better candidate won for the same query).
- In the default run, 116 of 117 BA runs stopped at the 15-iteration cap. They are partial optimisations, and cost reduction is not accuracy.
- `min_consistent_detections` = 1, so each single verified detection closes a loop. fr1_xyz has no large loop: the accepted loops are short-range revisits such as KF 9 -> KF 0.

### 9.3 Results (all completed; details in `evaluation/three_way/three_way.md`)

Trajectory, compared on the same 788 frames with Sim(3) for every method (the only alignment valid across methods, because COLMAP has no metric scale). Source: `evaluation/colmap_project/evaluation.json`.

| | odometry | RGB-D SLAM (default) | COLMAP project (user-configured) | COLMAP benchmark model (historical, **invalid**) |
|---|---|---|---|---|
| ATE RMSE / median / max [cm], Sim(3) | 5.74 / 5.18 / 11.30 | **1.66** / 1.19 / 6.73 | **1.87** / 1.29 / 6.32 | 14.32 / 9.72 / 220.85 |
| Sim(3) scale | 0.9587 | 1.0275 | 0.04627 m per COLMAP unit | 0.02210 m per COLMAP unit |
| Input | RGB-D | RGB-D | RGB only | RGB only |

The original table follows unchanged. Its COLMAP columns are historical and **invalid for a fair COLMAP comparison** (section 10); "Chamfer" there is the capped Chamfer (section 10.3).

| | odometry | RGB-D SLAM (default) | COLMAP benchmark model (Sim(3), all frames; historical, invalid) | same, excl. 758 (diagnostic; historical, invalid) |
|---|---|---|---|---|
| ATE RMSE / median / max [cm] (788 GT frames) | 5.79 / 5.32 / 10.70 (SE(3)) | 1.73 / 1.26 / 7.28 (SE(3)) | 14.32 / 9.72 / 220.85 | 9.43 / 5.21 / 30.22 |
| Dense cloud: points | 813,819 | 520,117 | 673,450 | (same cloud) |
| Dense: accuracy / completeness median [cm] | 3.04 / 1.60 | 1.12 / 1.28 | 32.45 / 95.40 | 10.83 / 36.09 |
| Dense: Chamfer [cm] | 7.37 | 4.53 | 106.22 | 56.52 |
| Dense: P / R / F @5 cm | 0.661 / 0.781 / 0.716 | 0.890 / 0.850 / 0.870 | 0.005 / 0.008 / 0.006 | 0.248 / 0.085 / 0.126 |
| Sparse: points; P / R @5 cm | (no map) | 8,837; 0.999 / 0.151 | 38,043; 0.021 / 0.058 | 0.253 / 0.186 |

SLAM with distortion: ATE 1.61 / 1.12 / 4.76 cm. No dense cloud was made from this run.

![three-way comparison](figures/tum_three_way_comparison.png)

**What these numbers do and do not show**
- **Against odometry, on this sequence:** SLAM has lower ATE (1.73 vs 5.79 cm) and a better dense cloud against the pseudo-reference (F@5cm 0.870 vs 0.716, Chamfer 4.53 vs 7.37 cm).
  - SLAM's 1-frame RPE is *worse* (8.88 vs 5.39 mm, `../tum_freiburg1_xyz_slam/report.md`).
  - Odometry has more dense points (813k vs 520k), but that is not evidence of better quality.
- **What drives the gain:** the ablation (`../tum_freiburg1_xyz_slam/report.md`) attributes it to loop closure. With loops, ATE is 1.73 cm with BA and 1.74 cm without it. Without loops it is 4.98 cm with BA and 3.19 cm without, so in that ablation BA made ATE *worse*. **BA does not improve ATE on TUM in these runs**, although it does on Bunny (9.87 -> 3.42 mm). Cost reduction (section 9.2) does not translate into better accuracy here.
- **Distortion:** one run each, 1.61 vs 1.73 cm (max 4.76 vs 7.28 cm). The runs are deterministic, but a single configuration change on one sequence also changes keyframe and loop decisions (77 vs 80 keyframes, 31 vs 37 loops). The difference is too small to attribute to the distortion model, so no improvement is claimed.
- **Against COLMAP (corrected by the audit, section 10):** with the same Sim(3) alignment on the same 788 frames, our RGB-D SLAM (1.66 cm) and the independently configured COLMAP project (1.87 cm) are **approximately comparable** on this sequence. They use different sensor inputs (RGB-D vs RGB only), and this is one sequence with one run each, so no ranking is claimed. The benchmark COLMAP model's 14.32 cm and its cloud metrics come from a misconfigured camera model; they are kept as historical but are invalid for a fair comparison. There are no valid COLMAP dense or sparse cloud metrics yet.
- **The reference cloud** is fused from our own depth with GT poses, using the same fusion code. That favours the RGB-D clouds. It is a pseudo-reference, not independent ground-truth geometry.
- One sequence, one run per configuration (the SLAM default was run twice and the two runs are byte-identical).

### 9.4 Completed vs planned

| item | status |
|---|---|
| SLAM on full fr1_xyz with the same associations, ATE and RPE vs the same GT | **completed** (default, distortion, 3 ablations, repeat) |
| Sparse landmark export and dense fusion from SLAM poses | **completed** |
| Dense/sparse evaluation vs the same pseudo-reference, alignment and metrics | **completed** |
| COLMAP dense on the existing sparse model | **completed** (attempt 2; attempt 1 stopped at view 22) |
| Dense cloud from the `slam_distortion` poses | **not run** |
| RGB-only ablation of our SLAM (equal-input comparison with COLMAP) | **planned, not started** |
| Independent geometry reference for TUM (e.g. a laser scan); TUM provides none | **planned / not available** |
| COLMAP fused cloud with ICP refinement after Sim(3) | **not done**; deliberately not part of the protocol |
| More TUM sequences with real loops (e.g. fr2_desk, fr3_long_office) | **planned**; needs a dataset download, which requires approval |
| Relocalisation exercised end-to-end | **not tested**: 0 LOST frames on fr1_xyz |
| Audit of the COLMAP comparison; trajectory evaluation of the user-configured COLMAP project | **completed** (section 10) |
| COLMAP rerun with a correct camera model (FULL_OPENCV with k3, or undistorted images, or refinement enabled), then dense and cloud evaluation | **planned, not started** (expensive; awaiting approval) |
| Dense and sparse cloud metrics for a correctly configured COLMAP | **not available** (depends on the rerun above) |

## 10. Audit of the COLMAP comparison (2026-12-12)

A read-only forensic audit checked whether the SLAM-vs-COLMAP comparison in section 9 was valid. Five independent auditors covered trajectory, sparse, dense, reference fairness and SLAM provenance. A second reviewer re-checked every finding, and a critic looked for gaps. No benchmark, SLAM run or COLMAP run was repeated. All pre-existing result files are unchanged (checksums in the final verification).

### 10.1 Findings

**Confirmed: the benchmark COLMAP baseline was misconfigured (root cause).**
- `../tum_freiburg1_xyz/scripts/colmap_baseline.py:33` passes `517.3,516.5,318.6,255.3,0.2624,-0.9531,-0.0054,0.0026`: the fr1 k3 = 1.1633 term is missing.
- Lines `83-84` select COLMAP's `OPENCV` model, which has no k3 parameter.
- Lines `91-92` disable focal, principal-point and distortion refinement, so bundle adjustment cannot compensate.
- Dropping k3 moves image points by **79 px at the corner (0,0)**, 64 px at (639,479), 18 px at (0,240) and 0.9 px at (160,120).
- The resulting model is geometrically inconsistent: frame 758 (`1305031127.647358.png`) is registered from only 133 3D-supported keypoints and lies 2.21 m from ground truth; the median rotation error after alignment is about 15 degrees; and the scale drifts 1.25x along the sequence.
- **Consequence for the clouds:** the dense COLMAP run started from this same sparse model and was aligned with its Sim(3) scale 0.0221. Scale-independent estimates of the true scale are 0.038 (sensor depth against COLMAP depth) and 0.046 (the project model). The dense cloud is therefore shrunk about 1.7-2x into a small part of the reference, so its capped Chamfer (106.22 cm) and F@5cm (0.006) mostly measure scale error, not stereo quality.
- Which part of the misconfiguration (dropping k3, fixing the intrinsics, or the matcher settings) causes most of the error is **not isolated**: the project model differs in several respects, and COLMAP was not rerun.

**Confirmed: the capped Chamfer was not defined.** See 10.3.

**Verified correct:**
- COLMAP world-to-camera convention, camera centre `-R^T t`, quaternion order (w,x,y,z in COLMAP; x,y,z,w in TUM).
- Umeyama direction estimate -> GT, with scale applied to positions only.
- The image-name to timestamp to GT mapping, with linear GT interpolation reproducing `frames.csv` to 5e-10 m.
- The identical 788-frame set for every method; frame 758 is the right image and stays in the primary results.
- The same transform is used for COLMAP sparse and dense; every cloud is in the GT world frame, in metres.
- The PLY readers and the symmetric nearest-neighbour computation.
- **SLAM provenance:** the 1.73 cm SE(3) and 1.66 cm Sim(3) ATE reproduce exactly from `trajectory.txt` and raw `groundtruth.txt`. BA and loop closure were enabled. The dense SLAM cloud was fused from that same trajectory. No ground truth reaches SLAM: `--mode slam` returns at `apps/pipeline_main.cpp:429`, before the only GT reads at `:445` and `:466-467` (odometry path), and the SLAM loader reads only the frame, t_rgb, rgb and depth columns of `frames.csv`.

**Unconfirmed / structural:**
- The pseudo-reference is fused from the same TUM depth with the same code as the RGB-D clouds, so it favours them. COLMAP cannot reconstruct textureless far walls and floor, which hurts its recall.
- There is a constant ~3.5 degree rotation offset between the SLAM estimate and GT.

### 10.2 Corrected trajectory comparison (`scripts/eval_colmap_project.py` -> `evaluation/colmap_project/`)

Same 788 frames for every method; frame 758 included; Umeyama from the benchmark's `traj_metrics.py`, cross-checked against an independent implementation (difference 0).

| method | input | alignment | ATE RMSE [cm] | median [cm] | max [cm] | scale | valid for fair COLMAP comparison |
|---|---|---|---|---|---|---|---|
| RGB-D SLAM (default) | RGB-D | Sim(3) | **1.66** | 1.19 | 6.73 | 1.0275 | yes |
| RGB-D SLAM (default) | RGB-D | SE(3) | 1.73 | 1.26 | 7.28 | 1 | yes (not comparable to Sim(3) rows) |
| COLMAP project (user-configured: 798 images, per-image SIMPLE_RADIAL, focal + radial refined, 31,679 points) | RGB only | Sim(3) | **1.87** | 1.29 | 6.32 | 0.04627 | yes |
| odometry | RGB-D | Sim(3) | 5.74 | 5.18 | 11.30 | 0.9587 | yes |
| COLMAP benchmark model (792 images, one fixed OPENCV camera without k3, 38,043 points) | RGB only | Sim(3) | 14.32 | 9.72 | 220.85 | 0.02210 | **no: historical, misconfigured** |
| same, frame 758 excluded (diagnostic only) | RGB only | Sim(3) | 9.43 | 5.21 | 30.22 | 0.04092 | **no: historical, misconfigured** |

**Conclusion.** On TUM fr1_xyz, our RGB-D SLAM (1.66 cm Sim(3) ATE) and the independently configured COLMAP project (1.87 cm Sim(3) ATE) are approximately comparable.
- They use different sensor inputs: our SLAM uses RGB-D, COLMAP uses RGB only.
- COLMAP is an offline global method; our SLAM runs causally.
- This is one sequence with one run each, so the 0.2 cm gap is not evidence that either method is better.
- The earlier claim that our SLAM was about 8x more accurate than COLMAP is withdrawn.

Per-frame residuals: `evaluation/colmap_project/residuals_*.csv`. Model inventory with file sizes, timestamps, sha256 and selected `project.ini` settings: `evaluation/colmap_project/evaluation.json`. The COLMAP project has no dense reconstruction, and its sparse cloud has not been evaluated, so **no valid COLMAP cloud metrics exist yet**.

### 10.3 The capped Chamfer metric

- **Definition** (`src/recon/cloud_compare.cpp:315,331`): `Chamfer = mean_a min(d(a,B), c) + mean_b min(d(b,A), c)`, with cap `c = max_dist` (TUM 1 m, Bunny 0.1 m).
- **It is a sum, not an average.** Some papers use the half-sum (reported separately as `chamfer_half_sum_of_means`); ours is twice as large.
- **It saturates.** Any point farther than `c` from the other cloud counts as exactly `c`, so for grossly misaligned clouds it is a lower bound. For the historical COLMAP dense cloud, 264,047 of 564,422 reference points (46.8%) hit the 1 m cap.
- **It mixes two effects:** accuracy (estimate -> reference) and completeness (reference -> estimate). A cloud covering only part of the reference is penalised through completeness, even if every point it has is correct.
- **It depends on point density and voxel size**, so values at or below the voxel size (TUM 1 cm) mostly reflect quantisation.
- **It depends on the alignment** (here a trajectory-derived Sim(3)/SE(3), no ICP), so it measures pose and scale error as well as geometry.

Read it together with the precision/recall/F at fixed thresholds and the truncation counts in `evaluation/compare/*.json`.

### 10.4 Files

- New: `scripts/eval_colmap_project.py`, `evaluation/colmap_project/` (evaluation.json + 6 residual CSVs), `evaluation/three_way/historical_pre_audit_2026-12-12/` (byte-for-byte copies of the pre-audit three-way outputs, figure and script, plus a README marking them invalid for a fair COLMAP comparison).
- Revised: `scripts/make_three_way.py`, `evaluation/three_way/three_way.{json,md}`, `figures/tum_three_way_comparison.png`, this report, `README.md`.
- Unchanged: every other result file, including `../tum_freiburg1_xyz/` (the historical COLMAP benchmark) and `evaluation/compare/`.

### 10.5 Smallest fix for the baseline (not applied; needs approval)

Use `FULL_OPENCV` with `517.3,516.5,318.6,255.3,0.2624,-0.9531,-0.0054,0.0026,1.1633,0,0,0`, or undistort the images first and use `PINHOLE`, or allow intrinsic refinement. Then rerun the COLMAP sparse model (about 67 min), the dense run (about 2 h) and the cloud evaluation into new directories.
