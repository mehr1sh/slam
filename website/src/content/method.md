Each consecutive frame pair (i → i+1) is processed independently by `ProcessPair` (`src/pipeline/pipeline.cpp`):

- **Features.** The image is converted to grayscale and an 8-level pyramid (scale 1.2) is built. On each level we run FAST corner detection, Harris-score ranking with a global budget of 1,400 features, intensity-centroid orientation, and a 256-bit rotated BRIEF descriptor (`src/features/`).
- **Matching.** Brute-force Hamming nearest neighbours, keeping only mutual matches that pass a ratio test (0.87).
- **3D–2D correspondences.** Each matched keypoint in frame *i* is back-projected with its depth: Z = d / 5000, X = Z·K⁻¹[u v 1]ᵀ. Points on depth discontinuities are dropped (3×3 depth range ≥ 1.2 cm). Lens distortion is not modelled.
- **PnP.** `solvePnPDLT` (`src/pipeline/pnp.cpp`) solves a Hartley-normalised 6-point direct linear transform. It projects the result onto SO(3), fixes the sign by cheirality, and re-solves the translation by least squares.
- **RANSAC.** `RansacPnP` (`src/pipeline/ransac.cpp`) draws 650 random 6-point samples, scores each model by reprojection inliers (3 px), and refits on the best inlier set. Since the refit-guard fix (section 8), the refit is kept only if it scores at least as well as the sample model it came from.
- **Refinement.** `RefinePnP` (`src/pipeline/refine.cpp`) runs Levenberg–Marquardt on SE(3) with an analytic Jacobian and Huber weights (δ = 2 px). Inliers are then re-selected with the refined pose and the refinement is run again.
- **Trajectory.** The relative pose T<sub>i+1←i</sub> (X<sub>i+1</sub> = R X<sub>i</sub> + t) is inverted and composed: T<sub>wc,i+1</sub> = T<sub>wc,i</sub> · T<sub>i+1←i</sub><sup>−1</sup>, starting from the ground-truth first pose. A failed pair keeps the previous pose. Nothing is re-optimised later: there is no map, no bundle adjustment and no loop closure.

An 8-point essential-matrix estimate is also computed for every pair from the same matches. It does not feed the trajectory, but it gives an **RGB-only** estimate of rotation and translation direction for the modality comparison.

**The ICP experiment** (`experiments/rgbd_icp/`, a teammate's work) is a separate, also from-scratch method. It aligns back-projected depth point clouds with point-to-point and then point-to-plane ICP (own k-d tree, Gauss–Newton) and adds loop closure with a pose graph. It currently runs only on the synthetic Bunny sequence, so it is not part of the TUM comparison below.
