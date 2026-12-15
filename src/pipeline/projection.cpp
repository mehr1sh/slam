#include "projection.hpp"

#include "slam/pipeline/lens_distortion.hpp"

Eigen::Vector2d projectPoint(const Eigen::Vector3d &X, const Eigen::Matrix3d &R, const Eigen::Vector3d &t,
                             const Intrinsics &K, double *depth) {
  const Eigen::Vector3d Xc = R * X + t;  // object frame -> camera frame
  if (depth) *depth = Xc.z();
  return Eigen::Vector2d(K.fx * Xc.x() / Xc.z() + K.cx,   // perspective division + intrinsics
                         K.fy * Xc.y() / Xc.z() + K.cy);
}

namespace {
scratch::Calibration Calib(const Intrinsics &K) { return {K.fx, K.fy, K.cx, K.cy}; }
// Intrinsics order k1, k2, p1, p2, k3 -> DistortionCoefficients member order k1, k2, k3, p1, p2.
scratch::DistortionCoefficients Coeffs(const Intrinsics &K) { return {K.k1, K.k2, K.k3, K.p1, K.p2}; }
}  // namespace

Eigen::Vector2d UndistortPixel(const Eigen::Vector2d &raw, const Intrinsics &K, bool *converged) {
  if (!K.HasDistortion()) {
    if (converged) *converged = true;
    return raw;
  }
  const scratch::UndistortionResult r = scratch::undistortPixel({raw.x(), raw.y()}, Calib(K), Coeffs(K));
  if (converged) *converged = r.converged;
  return Eigen::Vector2d(r.point.x, r.point.y);
}

Eigen::Vector2d DistortPixel(const Eigen::Vector2d &undist, const Intrinsics &K) {
  if (!K.HasDistortion()) return undist;
  const scratch::Vec2 d = scratch::distortPixel({undist.x(), undist.y()}, Calib(K), Coeffs(K));
  return Eigen::Vector2d(d.x, d.y);
}

Eigen::Vector2d projectPointDistorted(const Eigen::Vector3d &X, const Eigen::Matrix3d &R, const Eigen::Vector3d &t,
                                      const Intrinsics &K, double *depth) {
  return DistortPixel(projectPoint(X, R, t, K, depth), K);
}
