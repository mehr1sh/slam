#pragma once

// Backend (book chapter 8): bundle adjustment over a window of keyframes and the map points they observe.
//
//   Variables : Tcw = Twc^-1 of every free keyframe (left perturbation) and the map point positions.
//   Residuals : reprojection error (pixels) of every observation and, where the keyframe measured a depth at the
//               keypoint, the depth error (z_predicted - z_measured) / sigma_z with a Kinect axial noise model.
//               Both use a Huber loss.
//   Fixed     : keyframe 0 (the world origin) and every keyframe outside the window that observes a window point.
//   Solver    : Levenberg-Marquardt; the 3x3 point blocks are eliminated with the Schur complement and the reduced
//               camera system is solved densely.
// After the solve, observations with a large reprojection or depth error are removed, and map points left with
// fewer than two observations are marked bad.

#include <vector>

#include "slam/config.hpp"
#include "slam/map.hpp"

namespace slam {

struct BundleAdjustmentReport {
  bool ran = false;
  int iterations = 0;
  double initial_rms_px = 0, final_rms_px = 0;
  int outliers_removed = 0;
};

// Standard deviation (metres) of a depth measurement z (metres).
double DepthSigma(double z, const Config &config);

BundleAdjustmentReport BundleAdjustment(Map &map, const std::vector<int> &window, const Camera &camera,
                                        const Config &config);

}  // namespace slam
