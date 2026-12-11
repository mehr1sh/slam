| Quantity | Value |
|---|---|
| Images input / registered | 788 / 788 |
| Sparse 3D points | 36370 |
| Observations | 1082660 |
| Mean track length [images] | 29.77 |
| Mean reprojection error [px] | 0.859 |
| Verified image pairs (planar/panoramic) | 6567 (4515) |
| Camera model | PINHOLE fx 517.3 fy 516.5 cx 318.6 cy 255.3, fixed (distortion ignored) |
| Time: feature extraction [s] | 7.11 |
| Time: sequential matching [s] | 26.59 |
| Time: incremental mapping [s] | 3326.6 |
| Time: image undistortion (dense) [s] | 7.55 |
| Time: PatchMatch stereo, photometric + geometric (dense) [s] | 7852.36 |
| Time: stereo fusion (dense) [s] | 74.17 |
| Dense MVS status | complete |
| Dense depth maps (geometric) | 788 |
| Dense fused points | 1282829 |
| Failed attempts (FULL_OPENCV, fixed TUM distortion) | incremental 16 deg & 4 deg init angle: no model; global mapper: all tracks filtered |

Source: runs/colmap/diag_pinhole/{colmap_stats.json,timing.csv,dense/fused.ply}, runs/colmap/fr1_xyz/logs. Dense: max_image_size 640, geometric consistency on, fusion with COLMAP defaults (min 5 views, 2 px, 10 deg). The PatchMatch time is inflated: it ran concurrently with other CPU/GPU jobs.
