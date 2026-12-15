| Method | Input | Associated poses (of 788) | ATE SE(3) [cm] | ATE Sim(3) [cm] | Sim(3) scale | Primary alignment | RPE 1 frame trans [mm] | RPE 1 frame rot [deg] | RPE 1 s trans [cm] | RPE 1 s rot [deg] | Anchored final error [cm] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours T0 (RGB-D) | RGB-D | 788 | 5.52 | 5.5 | 0.97 | SE(3) | 5.61 | 0.384 | 3.84 | 2.23 | 14.76 |
| ORB-SLAM3 RGB-D | RGB-D | 788 | 1.03 | 1.02 | 1.007 | SE(3) | 6.1 | 0.401 | 1.7 | 1.1 | 2.0 |
| ORB-SLAM3 mono (RGB) | RGB | 784 | n/a (arbitrary scale) | 0.94 | 1.355 | Sim(3) | 6.41 | 0.415 | 1.5 | 0.96 | n/a (scale-free) |
| COLMAP SfM (RGB) | RGB | 788 | n/a (arbitrary scale) | 0.99 | 0.046 | Sim(3) | 5.32 | 0.362 | 1.68 | 1.19 | n/a (scale-free) |

ATE: RMSE after one Umeyama alignment to TUM ground truth (nearest GT sample within 20 ms). The primary metric is SE(3) for metric RGB-D methods and Sim(3) for scale-free RGB methods (SE(3) ATE of an RGB-only method is not meaningful: its scale is arbitrary). RPE uses the Sim(3) scale for scale-free methods. Source: runs/eval/full/metrics.json.
