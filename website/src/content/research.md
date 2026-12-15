**Photo Tourism** (Snavely, Seitz, Szeliski, SIGGRAPH 2006) recovered camera poses, focal lengths and sparse 3D points from unordered Internet photos, with no GPS or calibration. Its pipeline is the template that COLMAP still follows:

1. SIFT features.
2. Pairwise matching with geometric verification (RANSAC on the fundamental matrix).
3. Linking matches into multi-image *tracks*.
4. Incremental reconstruction: start from a pair with many matches *and a wide baseline that a homography cannot explain*, then add cameras one at a time. Each new camera is initialised by **DLT inside RANSAC** and everything is refined by bundle adjustment.

Our PnP stage is the same DLT-inside-RANSAC idea. The difference is what follows: Photo Tourism immediately re-optimises the new camera together with all points and cameras, while we refine one relative pose and never revisit it. The initial-pair rule is exactly what made COLMAP's default initialisation fail on fr1_xyz, where most pairs looked planar or panoramic because the baselines were small.

**Building Rome in a Day** (Agarwal et al., ICCV 2009) scaled this to 150,000 images in under a day on a cluster:

- vocabulary-tree image retrieval proposes which pairs to match, instead of matching all 10⁹–10¹⁰ pairs;
- query expansion densifies the match graph, with every proposal still verified;
- *skeletal sets* reconstruct a minimal spanning subset first;
- a sparse bundle adjuster uses the Schur complement and preconditioned conjugate gradients.

**How this maps onto our project.** Visual odometry (ours), SLAM (ORB-SLAM3) and SfM (COLMAP) estimate the same quantities. They differ in what they are allowed to revisit. Odometry never revisits a pose. SLAM revisits a local window in real time and the whole map at loop closure. SfM revisits everything, offline. That ordering matches the accuracy ordering we measured. The lessons we take for our architecture:

1. Choose keyframes with enough parallax instead of strictly consecutive frames.
2. Track against a local map of 3D points (tracks), not only the previous frame.
3. Add windowed bundle adjustment with the Schur complement.
4. Use place recognition (a vocabulary tree) for loop closure, followed by pose-graph or global optimisation.
5. Verify every association geometrically before using it.

A longer note with page-level references is in `experiments/baselines/RESEARCH_NOTE.md`.
