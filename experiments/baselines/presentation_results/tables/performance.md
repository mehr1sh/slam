| Method | Wall-clock [s] | Wall-clock per frame [ms] | Tracking-only mean [ms/frame] | Frames with a pose (of 788) | Failed / untracked |
|---|---|---|---|---|---|
| Ours T0 (RGB-D) | 437.5 | 555.2 |  | 788 | 0 failed pairs (pose held) |
| ORB-SLAM3 RGB-D | 38.5 | 48.8 | 16.9 | 788 | 0 untracked |
| ORB-SLAM3 mono (RGB) | 40.9 | 52.0 | 16.1 | 784 | 4 untracked (monocular initialisation) |
| COLMAP SfM (RGB) | 3360.3 | 4264.3 |  | 788 | 0 unregistered |

Wall-clock = whole run on one laptop (24-thread CPU, RTX 4060); ORB-SLAM3 includes Docker start-up and vocabulary loading; ours is single-threaded and unoptimised; COLMAP = feature extraction + matching + incremental mapping (the 55-min mapper dominates), excluding the three failed FULL_OPENCV mapper attempts and dense MVS.
