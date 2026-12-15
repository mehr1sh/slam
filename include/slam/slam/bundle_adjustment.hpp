#pragma once

// Local bundle adjustment over a keyframe window (implemented in src/slam/bundle_adjustment.cpp: an Eigen rewrite
// that follows the original file's Schur / Levenberg-Marquardt design).
//
// Conventions:
//   * Optimised variables: Tcw = Inverse(Twc) of each window keyframe (world -> camera), LEFT perturbation
//     xi = (rho, phi): R <- Exp(phi) R, t <- Exp(phi) t + rho (scratch::LeftUpdate); landmark positions Xw.
//   * Reprojection residual in UNDISTORTED pixels with the pinhole K (projectPoint) against Keyframe::uv,
//     whitened by sigma_px. Depth residual (z_c - z_meas) / sigma_z with sigma_z = depth_sigma_coeff * z^2 [m],
//     only where Keyframe::depth[kp] > 0 and use_depth. Huber IRLS (huber_px, huber_depth in sigma units).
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

struct BundleAdjustmentOptions {
  int max_iterations = 15;
  double huber_px = 2.0;
  double sigma_px = 1.0;
  bool use_depth = true;
  double depth_sigma_coeff = 0.0012;  // sigma_z = c * z^2 metres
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
  double initial_cost = 0, final_cost = 0, initial_rms_px = 0, final_rms_px = 0;
  std::string reason;
  // Robust cost of the initial state followed by the cost after every ACCEPTED LM step (non-increasing).
  std::vector<double> cost_history;
  int points_dropped_from_step = 0;  // point blocks skipped (singular / non-finite) summed over all LM trials
};

// window: keyframes to optimise; fixed_extra: additional keyframes held fixed (count toward the gauge rule).
BundleAdjustmentReport LocalBundleAdjustment(Map &map, const std::vector<KeyframeId> &window,
                                             const std::vector<KeyframeId> &fixed_extra, const Intrinsics &K,
                                             const BundleAdjustmentOptions &opt);

}  // namespace scratch
