| Poses used | Alignment | Frames fused | Points (1 cm grid) | Accuracy [cm] | Completeness @2 cm [%] | Points >5 cm off [%] |
|---|---|---|---|---|---|---|
| Ground truth (reference) | - | 788 | 78467 | - | - | - |
| Ours T0 (RGB-D) | SE3 | 788 | 93474 | 5.94 | 18.3 | 50.1 |
| ORB-SLAM3 RGB-D | SE3 | 788 | 75415 | 2.52 | 42.1 | 8.1 |
| ORB-SLAM3 mono (RGB) | SIM3 | 784 | 76072 | 1.87 | 56.2 | 1.0 |
| COLMAP SfM (RGB) | SIM3 | 788 | 75516 | 2.56 | 41.3 | 8.4 |

Same 788 TUM depth maps for every row (Open3D TSDF, 1.25 cm voxels); only the poses differ. Compared with the fusion built from ground-truth poses. RGB-only poses were scaled with the GT Sim(3) first.
