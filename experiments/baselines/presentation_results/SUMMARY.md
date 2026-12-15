# Presentation results: TUM RGB-D freiburg1_xyz

All numbers come from experiment outputs that already exist in `experiments/baselines/runs/`. Nothing was rerun for this package.

Labels: **[measured]** = read from those outputs; **[unavailable]** = not produced; **[interpretation]** = our reading of the measurements.

Regenerate everything, from `experiments/baselines/`:

```bash
pixi run --manifest-path env/pixi.toml python presentation_results/make_trajectory_figures.py
pixi run --manifest-path env/pixi.toml python presentation_results/make_colmap_figures.py
pixi run --manifest-path env/pixi.toml python presentation_results/make_colmap_dense_figures.py
pixi run --manifest-path env/pixi.toml python presentation_results/make_tables.py
```

The B2, B3 and C1–C4 reconstruction panels were re-rendered at 250 DPI with `scripts/render_clouds.py` (DPI raised from 150).

**Data.** 788 associated frames (798 RGB images; RGB–depth |Δt| ≤ 20 ms; ground truth available). Every system received the same frames.

**Versions.**
- "Ours T0" is the default configuration of our from-scratch C++/Eigen pipeline, run **before** the RANSAC refit fix (run `runs/ours/T0_full`).
- ORB-SLAM3 v1.0 (commit 0df83dd) with the official `TUM1.yaml` settings.
- COLMAP 4.2.1 with a PINHOLE camera (fixed intrinsics; lens distortion ignored).

## Key findings (slide bullets)

1. **[measured] ORB-SLAM3 RGB-D is about 5× more accurate than our pipeline over the whole sequence.** Aligned ATE is 1.03 cm against 5.52 cm. Raw drift at the last frame is 2.0 cm against 14.8 cm.
2. **[measured] Frame to frame, our pipeline is as accurate as ORB-SLAM3.** RPE over 1 frame is 5.6 mm for ours and 6.1 mm for ORB-SLAM3. Over 1 s, ours is 2.3× worse (3.84 cm vs 1.70 cm). **[interpretation]** The gap is accumulated drift, not per-frame error.
3. **[measured] Once scale is supplied, RGB-only trajectories are as accurate as RGB-D on this sequence.** ORB-SLAM3 monocular reaches 0.94 cm and COLMAP 0.99 cm, both after Sim(3) alignment. ORB-SLAM3 RGB-D reaches 1.03 cm with SE(3). **[interpretation]** On fr1_xyz, depth contributes metric scale and robustness, not extra accuracy.
4. **[measured] Our translations are about 3% too long.** Our trajectory needs a Sim(3) scale of 0.970; ORB-SLAM3 RGB-D, using the same depth maps, needs 1.007. **[interpretation, untested]** Unmodelled lens distortion is the likely cause.
5. **[measured] COLMAP registered all 788 images.** It produced 36,370 sparse points with a mean track length of 29.8 images and 0.86 px mean reprojection error, but needed 55 min of incremental mapping. ORB-SLAM3 tracks at about 16 ms per frame.
6. **[measured] COLMAP dense MVS produced 1,282,829 points from RGB alone, but mostly on textured surfaces.** Against the depth-sensor reference it has 3.6 cm mean accuracy and 20% completeness within 2 cm (sparse: 5.5 cm and 14%), with its scale fitted to ground truth. The desk is dense; the floor, walls and chair are nearly absent. **[interpretation]** Photometric multi-view stereo cannot match low-texture surfaces; a depth sensor measures them anyway.
7. **[measured] Pose accuracy shows up directly in reconstruction quality.** Fusing the same depth maps with our poses gives 5.9 cm mean accuracy and 18% completeness within 2 cm. With ORB-SLAM3 RGB-D poses it is 2.5 cm and 42%.

## Figures and slide-ready captions

| File | Caption |
|---|---|
| `figures/A1_traj3d_gt_ours_orbrgbd.png` | 3D camera trajectories on TUM fr1_xyz. Ground truth (dashed black), our pipeline and ORB-SLAM3 RGB-D, each after one SE(3) alignment. Equal axis scales. |
| `figures/A2_traj_xy_gt_ours_orbrgbd.png` | Top-down (XY) view. The camera traces a '+' pattern. ORB-SLAM3 follows the ground truth; ours repeats each stroke with an offset, which is drift accumulating over time. |
| `figures/A3_traj_xz_yz_gt_ours_orbrgbd.png` | Side projections (XZ, YZ) with the same axis scale as A2. |
| `figures/A4a_traj3d_orbslam3_rgb_vs_rgbd.png` | ORB-SLAM3 with RGB only (monocular, Sim(3)-aligned: scale fitted to ground truth, factor 1.355) vs RGB-D (SE(3)). Same system, same frames; only the input differs. |
| `figures/A4b_traj_proj_orbslam3_rgb_vs_rgbd.png` | The same comparison in XY, XZ and YZ. Once scaled, the two are nearly identical; the monocular run misses only its first 4 frames (initialisation). |
| `figures/A5_position_error_over_time.png` | Per-frame position error after alignment. ORB-SLAM3 stays mostly below 2 cm; ours varies between 1 and 10 cm, because a single rigid alignment cannot remove drift that changes direction. |
| `figures/A6_orientation_error_over_time.png` | Per-frame orientation error after the same alignment. |
| `figures/B1_colmap_sparse_points_cameras.png` | COLMAP sparse reconstruction in its own SfM frame (arbitrary scale): 36,370 SIFT points in true colour and all 788 registered camera centres (blue), with viewing directions for every 40th frame. |
| `figures/B2_colmap_sparse_in_gt_frame.png` | The COLMAP sparse points moved into the ground-truth frame with the trajectory's Sim(3). Points concentrate on textured desk objects; floor and walls are almost empty. |
| `figures/B3_rgbd_fusion_with_colmap_poses.png` | Separate experiment: TUM depth maps fused with COLMAP's camera poses (scaled to metric with ground truth). COLMAP itself uses no depth. |
| `figures/B4_colmap_trajectory_vs_gt.png` | COLMAP camera centres vs ground truth after Sim(3) alignment (ATE 0.99 cm). |
| `figures/B5_colmap_reprojection_error_hist.png` | Distribution of per-point reprojection error in the COLMAP sparse model (mean 0.86 px). |
| `figures/B6_colmap_dense_multiview.png` | COLMAP dense reconstruction (PatchMatch stereo + fusion, RGB only): 1,282,829 points from three viewpoints, moved into the ground-truth frame with the trajectory's Sim(3). |
| `figures/B7_colmap_sparse_vs_dense_vs_depth.png` | Same viewpoint and axis limits: COLMAP sparse (36k points), COLMAP dense (1.28 M points), and TUM depth fused with ground-truth poses. Dense MVS fills in the textured desk but misses the low-texture floor, walls and chair that the depth sensor captures. |
| `figures/C1_rgbd_fusion_groundtruth_poses.png` | Reference: all 788 depth maps fused (TSDF, 1.25 cm voxels) with ground-truth poses. Holes are surfaces the sensor never measured. |
| `figures/C2_rgbd_fusion_ours_T0_poses.png` | Same depth maps fused with our poses. Drift doubles and smears surfaces (yellow = 5–10 cm from the reference). |
| `figures/C3_rgbd_fusion_orbslam3_rgbd_poses.png` | Same depth maps fused with ORB-SLAM3 RGB-D poses: mostly within 2–4 cm of the reference. |
| `figures/C4_rgbd_fusion_orbslam3_mono_poses.png` | Same depth maps fused with ORB-SLAM3 monocular poses, scaled to metric with ground truth (information a real monocular system does not have). |

## Tables

Each table is provided as both CSV and Markdown in `tables/`.

- `tables/trajectory_accuracy.*`
  - ATE with SE(3) and with Sim(3), shown separately. SE(3) is reported as n/a for the RGB-only methods: their scale is arbitrary, so the number has no meaning.
  - RPE over 1 frame and over 1 s, translation and rotation.
  - Number of associated poses and anchored final error.
- `tables/performance.*`: wall-clock time, time per frame, ORB-SLAM3's own tracking time, tracked frames, failed frames.
- `tables/colmap.*`: registered images, points, observations, mean track length, reprojection error, time per stage, dense status, failed attempts.
- `tables/rgbd_fusion.*`: reconstruction accuracy and completeness for each pose source.
- `tables/colmap_cloud_vs_depth_reference.{csv,json}`: COLMAP sparse and dense clouds against the depth-sensor reference (accuracy, completeness within 2 cm, share of points more than 5 cm off). Both are Sim(3)-scaled with ground truth.

## Analysis

**Why our trajectory differs from ORB-SLAM3** [interpretation of measured results]
- Our pipeline estimates each frame only against the previous one (PnP with depth, then refinement) and never revisits a pose. Every small relative error is added to all later poses.
- ORB-SLAM3 tracks each frame against a local map of 3D points seen from many keyframes, runs local bundle adjustment, and corrects the map continuously. Per-frame errors are similar (5.6 vs 6.1 mm), but its errors do not accumulate.
- Two further measured differences:
  - our translations are about 3% too long (Sim(3) scale 0.970), likely from unmodelled lens distortion (untested);
  - ORB-SLAM3 models the fr1 distortion, our pipeline does not.

**What RGB-D adds over RGB** [measured + interpretation]
- With RGB alone, consecutive frames give rotation and translation *direction* only. Our own RGB-only essential-matrix estimate has a median 61° translation-direction error, because there is almost no parallax between consecutive frames (about 4 mm of motion with the scene 1–2 m away).
- Depth makes each correspondence metric, so even a single pair gives the full translation.
- Monocular ORB-SLAM3 avoids the parallax problem by initialising over frames that are further apart, and then matches RGB-D accuracy once a scale is supplied. Without that, its trajectory has no physical units.
- Depth therefore adds metric scale and frame-to-frame observability. On this slow, textured sequence it does not add accuracy.

**What COLMAP demonstrates** [measured + interpretation]
- Offline structure-from-motion, using RGB only, recovers a camera trajectory as accurate as real-time RGB-D SLAM (0.99 cm after Sim(3)). It does this by matching images across the whole sequence and repeatedly re-optimising all cameras and points (bundle adjustment).
- The costs: about an hour of computation, no metric scale, and a sparse, texture-dependent point cloud.
- On this small-baseline sequence, its standard initialisation also had to be helped: the fixed full distortion model failed and a pinhole camera succeeded.
- **Dense MVS shows that density is not completeness.** It produces 35× more points than sparse SfM and is more accurate (3.6 vs 5.5 cm), yet it covers less of the scene than depth fusion (20% vs 42% within 2 cm, the latter with ORB-SLAM3 poses), because untextured surfaces give photometric matching nothing to work with.

**Limitations of each comparison**
- **One short, slow, textured sequence.** Results may not generalise.
- **Sim(3) uses ground truth.** Sim(3) ATE for monocular and COLMAP uses ground truth to fix scale, so it measures trajectory *shape*, not usable metric accuracy.
- **Aligned ATE hides drift.** A single global alignment absorbs part of it; anchored final errors are given for the metric methods.
- **Runtimes are coarse.** Whole-run wall-clock on one laptop; ORB-SLAM3 includes Docker start-up; ours is unoptimised.
- **Our figures are pre-fix.** Our results predate the RANSAC refit fix; a post-fix single-seed run gave 5.79 cm ATE, which is within seed-to-seed spread.
- **COLMAP assumes a pinhole camera** (distortion ignored); the root cause of the full-distortion failure is unknown.
- **Reconstruction metrics are relative.** They are measured against a fusion that is itself noisy.

## Unavailable / status

- **COLMAP dense MVS: now complete [measured].** 788/788 geometric depth maps, 1,282,829 fused points. PatchMatch took 7,852 s and fusion 74 s; the PatchMatch time is inflated because other jobs were running on the same CPU and GPU.
- **ORB-SLAM3 map points** [unavailable]: the stock examples do not export them.
