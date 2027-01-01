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

}  // namespace slam
