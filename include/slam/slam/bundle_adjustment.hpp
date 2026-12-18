#pragma once

// Local bundle adjustment over a keyframe window (implemented in src/slam/bundle_adjustment.cpp: an Eigen rewrite
// that follows the original file's Schur / Levenberg-Marquardt design).
//
// Conventions:
//   * Optimised variables: Tcw = Inverse(Twc) of each window keyframe (world -> camera), LEFT perturbation
//     xi = (rho, phi): R <- Exp(phi) R, t <- Exp(phi) t + rho (scratch::LeftUpdate); landmark positions Xw.
//   * Reprojection residual in UNDISTORTED pixels with the pinhole K (projectPoint) against Keyframe::uv,
//     whitened by sigma_px. Depth residual (z_c - z_meas) / sigma_z with sigma_z = DepthResidualSigma() [m]
//     (axial Kinect model, in quadrature with the depth-gradient term), only where Keyframe::depth[kp] > 0 and
//     use_depth. Huber IRLS (huber_px, huber_depth in sigma units). After the solve, observations failing the
//     reprojection chi-square test or the depth chi-square test (depth_outlier_chi2) are removed.
//   * Fixed keyframes: (a) every keyframe outside the window that observes a window landmark (fixed rim);
//     (b) per connected component of the window (connected through shared landmarks) with no keyframe fixed by
//     (a) or `fixed_extra`, its lowest id (gauge).
//   * Landmarks optimised: observed by >= 1 window keyframe and by >= min_observations_per_landmark included
//     (window + rim) keyframes.
//   * Solver: Schur complement on points (3x3 blocks), reduced camera system with Eigen LDLT (dense) and
//     ColPivHouseholderQR fallback; LM with a cost check. A step is rejected (lambda *= 10) if non-finite or if
//     any optimised point goes behind a camera observing it.
//   * The Map is updated in place only if final_cost <= initial_cost. After optimisation (remove_outliers)
//     observations whose whitened squared reprojection error exceeds outlier_chi2_px are removed
//     (Map::RemoveObservation) and landmarks left with too few observations are marked bad.

#include <string>
#include <vector>

#include "projection.hpp"
#include "slam/slam/map.hpp"

namespace scratch {

// Axial depth-noise model used to whiten the BA depth residual (before the gradient term is added).
//   kQuadratic:   sigma_z = depth_sigma_coeff * z^2                          (original model)
//   kKinectAxial: sigma_z = kinect_a + kinect_b * (z - kinect_z0)^2          (Nguyen, Izadi, Lovell 2012,
//                 "Modeling Kinect Sensor Noise for Improved 3D Reconstruction and Tracking", axial noise for
//                 surfaces at 10-60 deg incidence; defaults are the published coefficients, not fitted here)
enum class DepthNoiseModel { kQuadratic, kKinectAxial };

struct BundleAdjustmentOptions {
  int max_iterations = 15;
  double huber_px = 2.0;
  double sigma_px = 1.0;
  bool use_depth = true;
  double depth_sigma_coeff = 0.0012;  // sigma_z = c * z^2 metres (kQuadratic)
  DepthNoiseModel depth_noise_model = DepthNoiseModel::kKinectAxial;
  double kinect_a = 0.0012, kinect_b = 0.0019, kinect_z0 = 0.4;  // metres (kKinectAxial)
  // > 0 (default 6.635): after the solve, an observation whose whitened squared DEPTH residual exceeds this is removed like a
  // reprojection outlier (same rule, same persistence). 0 disables the test (pre-2026-12 behaviour: only the
  // reprojection error is tested). 6.635 = chi-square 1 dof, 99%.
  double depth_outlier_chi2 = 6.635;
  double huber_depth = 2.0;           // in sigma units
  // sigma_z^2 = (c z^2)^2 + (sigma_px * |grad Z|)^2 when Keyframe::depth_grad is available: the depth read at a
  // keypoint that is itself uncertain by ~sigma_px pixels carries the surface slope times that error.
  bool depth_gradient_noise = true;
  double initial_lambda = 1e-4;
  double max_lambda = 1e10;
  double rel_cost_tol = 1e-6;
  double step_tol = 1e-10;
  double outlier_chi2_px = 5.991;  // whitened squared reprojection error above this -> observation removed
  int min_observations_per_landmark = 2;
  bool remove_outliers = true;
};

struct BundleAdjustmentReport {
  bool ran = false, converged = false;
  int keyframes_optimised = 0, keyframes_fixed = 0, landmarks = 0, observations = 0, depth_residuals = 0;
  int iterations = 0, accepted_iterations = 0, rejected_steps = 0, outliers_removed = 0, components = 0;
  int depth_outliers_removed = 0;  // subset of outliers_removed rejected by depth_outlier_chi2 only
  double initial_cost = 0, final_cost = 0, initial_rms_px = 0, final_rms_px = 0;
  // Non-robust whitened chi-square sums, split by residual type (diagnostics; the objective is the Huber cost).
  // Reprojection: sum |d / sigma_px|^2 over all observations; depth: sum ((z_c - z_meas) / sigma_z)^2 over the
  // n_depth depth residuals. A well-calibrated sigma_z gives final_chi2_depth / final_n_depth close to 1.
  double initial_chi2_px = 0, final_chi2_px = 0, initial_chi2_depth = 0, final_chi2_depth = 0;
  int initial_n_depth = 0, final_n_depth = 0;
  std::string reason;
  // Robust cost of the initial state followed by the cost after every ACCEPTED LM step (non-increasing).
  std::vector<double> cost_history;
  int points_dropped_from_step = 0;  // point blocks skipped (singular / non-finite) summed over all LM trials
};

// Standard deviation (m) of the BA depth residual for a keypoint depth z (m) and local depth gradient
// grad (m/px, < 0 or non-finite = unavailable): the axial model above, combined in quadrature with
// sigma_px * grad when depth_gradient_noise is set. Returns 0 (no depth residual) for invalid input.
double DepthResidualSigma(double z, double grad, const BundleAdjustmentOptions &opt);

namespace detail {
// Whitened residuals and Jacobians of one BA observation, exposed for tests. Camera perturbation is the left
// update Tcw <- Exp(xi) * Tcw with xi = (rho, phi); r_px = (pi(Tcw Xw) - uv) / sigma_px and, when sigma_z > 0,
// r_depth = ((Tcw Xw).z - z_meas) / sigma_z.
struct BaObservationLinearisation {
  Eigen::Vector2d r_px = Eigen::Vector2d::Zero();
  Eigen::Matrix<double, 2, 6> J_cam_px = Eigen::Matrix<double, 2, 6>::Zero();
  Eigen::Matrix<double, 2, 3> J_point_px = Eigen::Matrix<double, 2, 3>::Zero();
  bool has_depth = false;
  double r_depth = 0;
  Eigen::Matrix<double, 1, 6> J_cam_depth = Eigen::Matrix<double, 1, 6>::Zero();
  Eigen::Matrix<double, 1, 3> J_point_depth = Eigen::Matrix<double, 1, 3>::Zero();
};
BaObservationLinearisation LineariseObservation(const Pose &Tcw, const Eigen::Vector3d &Xw, const Eigen::Vector2d &uv,
                                                double z_meas, double sigma_z, const Intrinsics &K, double sigma_px);
}  // namespace detail

// window: keyframes to optimise; fixed_extra: additional keyframes held fixed (count toward the gauge rule).
BundleAdjustmentReport LocalBundleAdjustment(Map &map, const std::vector<KeyframeId> &window,
                                             const std::vector<KeyframeId> &fixed_extra, const Intrinsics &K,
                                             const BundleAdjustmentOptions &opt);

}  // namespace scratch
