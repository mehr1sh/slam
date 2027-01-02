#pragma once

// Camera pose from 3D-2D correspondences (book chapter 6, "3D-2D: PnP"):
//   1. RANSAC around the linear DLT solution (6-point minimal sample),
//   2. Levenberg-Marquardt refinement of the reprojection error on SE(3) with a Huber loss,
//   3. inlier re-selection under the refined pose, repeated until the inlier set stops changing,
//   4. rejection of poses whose predicted uncertainty is too large (degenerate geometry).

#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "slam/geometry.hpp"

namespace slam {

struct PnPParams {
  int ransac_iterations = 650;
  double inlier_threshold_px = 3.0;
  uint32_t ransac_seed = 12345;
  double huber_px = 2.0;
  int max_reselect_rounds = 10;
  double max_pose_std_t_m = 0.02;     // reject a pose whose 1-sigma translation uncertainty exceeds this
  double max_pose_std_r_deg = 1.0;    // ... or whose 1-sigma rotation uncertainty exceeds this
};

struct PnPResult {
  bool ok = false;
  std::string reason;
  Pose T;                    // X_camera = T.R * X + T.t
  std::vector<bool> inlier;  // one flag per correspondence
  int num_inliers = 0;
  double rms_px = 0;         // reprojection RMS over the inliers
};

// Linear PnP (DLT) from n >= 6 correspondences; false if degenerate.
bool SolvePnPDLT(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv, const Camera &camera,
                 Pose &T);

// X: 3D points in the source frame; uv: their observed pixels in the target camera.
// RANSAC (DLT) for an initial pose, then RefinePosePnP.
PnPResult EstimatePosePnP(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                          const Camera &camera, const PnPParams &params);

// Steps 2-4 from a known initial pose: inliers are the correspondences within the threshold under T_initial, then
// LM refinement and inlier re-selection until stable, then the uncertainty check.
PnPResult RefinePosePnP(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                        const Camera &camera, const PnPParams &params, const Pose &T_initial);

// True if the points X observed under pose T (X_camera = T.R X + T.t) constrain it: the predicted 1-sigma pose
// uncertainty for 1 px image noise is within params.max_pose_std_t_m / max_pose_std_r_deg (the PnP test).
bool PoseWellConstrained(const std::vector<Eigen::Vector3d> &X, const Pose &T, const Camera &camera,
                         const PnPParams &params);

struct JointResult {
  bool ok = false;
  std::string reason;
  Pose T;                                       // X_2 = T.R * X_1 + T.t
  std::vector<bool> inlier_3d, inlier_bearing;  // one flag per 3D-2D / 2D-2D match
  int num_inliers_3d = 0, num_inliers_bearing = 0;
  double rms_px = 0;
  bool translation_from_prior = false;  // fewer than 2 depth inliers: t is the prior's, only R was estimated
};

// Fallback pose from frame 1 to frame 2 when 3D-2D PnP fails (few or badly spread depth points), combining
// book chapters 6 (PnP) and 7 (2D-2D epipolar geometry):
//   X, uv:          3D-2D matches (points in camera 1, pixels in camera 2),
//   rays, uv_rays:  depth-less 2D-2D matches (normalised rays K^-1 [u v 1]^T in camera 1, pixels in camera 2),
//   T_prior:        predicted pose (constant velocity), used for t when the depth points cannot fix it.
// 1. R by 2-point RANSAC + Kabsch on the unit bearings of all matches (exact for t = 0, never degenerate).
// 2. t given R by 2-point linear RANSAC on the 3D-2D matches (2 equations per point, 3 unknowns).
// 3. Levenberg-Marquardt on SE(3): Huber reprojection error of the 3D-2D inliers plus, per depth-less inlier,
//    the reprojection of p2 = R x1 + alpha t with its inverse depth alpha eliminated (closed-form optimum and a
//    Schur complement in the normal equations), alternated with inlier re-selection until stable.
JointResult EstimatePoseJoint(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                              const std::vector<Eigen::Vector3d> &rays, const std::vector<Eigen::Vector2d> &uv_rays,
                              const Camera &camera, const PnPParams &params, const Pose &T_prior);

}  // namespace slam
