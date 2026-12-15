**Dataset.** TUM RGB-D `freiburg1_xyz`: a handheld Kinect moved along its x, y and z axes over a cluttered desk. The directory contains 798 RGB and 798 depth images and motion-capture ground truth at 100 Hz. We associate RGB with depth (|Δt| ≤ 20 ms) and with ground truth, which gives **788 frames** covering 26.6 s. Exactly the same 788 frames are given to every system. The association leaves one 0.16 s gap, which is common to all methods.

**Calibration.** TUM's published freiburg1 intrinsics (fx 517.3, fy 516.5, cx 318.6, cy 255.3) and depth factor 5000. ORB-SLAM3 also uses TUM's distortion coefficients. Our pipeline and the reported COLMAP run assume an undistorted pinhole camera.

**Configurations.** *Ours T0* is the current default. *Ours T0C* is T0 with 300 RANSAC iterations, an 8 px threshold and no global feature budget. ORB-SLAM3 v1.0 (commit 0df83dd) uses the official `TUM1.yaml` settings. COLMAP 4.2.1 uses SIFT with sequential matching (overlap 20, quadratic) and the incremental mapper, with intrinsics fixed.

**Environment.** One laptop: 24-thread CPU, 30 GB RAM, RTX 4060 (8 GB), Arch Linux. COLMAP runs natively from conda-forge with CUDA, ORB-SLAM3 in an Ubuntu 20.04 Docker container (CPU), ours as a native single-threaded Release build.
