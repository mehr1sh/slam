| System | Input it uses | What it is | Output scale |
|---|---|---|---|
| **Ours** | RGB + depth | Frame-to-frame visual odometry; each pair solved once, never revisited | metric |
| **ORB-SLAM3 RGB-D** | RGB + depth | Real-time SLAM: tracks each frame against a local map, keyframes, local bundle adjustment, loop closure | metric |
| **ORB-SLAM3 monocular** | RGB only | Same system without depth; initialises from parallax between frames | arbitrary (Sim(3)) |
| **COLMAP** | RGB only | Offline structure-from-motion: matches images across the whole sequence, incremental reconstruction with repeated global bundle adjustment | arbitrary (Sim(3)) |

COLMAP's standard pipeline never reads the depth maps; it is *not* RGB-D odometry. The RGB-D reconstructions labelled "COLMAP poses" below are a separate experiment, in which we fuse TUM depth using COLMAP's camera poses after scaling them to metric.

**COLMAP needed a camera-model change.** With the full distortion model fixed to TUM's coefficients, the incremental mapper found no usable initial image pair (even with the 16° triangulation-angle requirement lowered to 4°), and the global mapper lost every track during filtering. Of 6,567 verified image pairs, 4,515 were classified as planar or panoramic, which is consistent with the small camera motion. With the same features and matches but a PINHOLE camera, the incremental mapper registered all 788 images. That pinhole run is the one reported. We did not determine why the distortion model failed.
