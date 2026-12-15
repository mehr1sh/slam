#pragma once

#include <Eigen/Core>

// Pinhole intrinsics plus optional Brown-Conrady lens distortion (OpenCV / ROS
// "plumb_bob" order k1, k2, p1, p2, k3; all zero by default -- the synthetic
// renders have none). The geometry of the whole pipeline runs in UNDISTORTED
// pixel space with the pinhole (fx, fy, cx, cy): keypoints are undistorted once
// (UndistortPixel) and projectPoint stays a pure pinhole projection.
struct Intrinsics {
  double fx, fy, cx, cy;
  double k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;
  // true iff any distortion coefficient is non-zero
  bool HasDistortion() const { return k1 != 0 || k2 != 0 || p1 != 0 || p2 != 0 || k3 != 0; }
};

// Projects an object-frame 3D point X into the image of a camera with pose
// (R, t), where X_camera = R * X + t:
//   u = fx * Xc / Zc + cx,   v = fy * Yc / Zc + cy.
// If `depth` is non-null it receives Zc (the point is in front of the camera
// only if Zc > 0). Pinhole only: the result is in UNDISTORTED pixel space.
Eigen::Vector2d projectPoint(const Eigen::Vector3d &X, const Eigen::Matrix3d &R, const Eigen::Vector3d &t,
                             const Intrinsics &K, double *depth = nullptr);

// Raw (distorted) pixel -> undistorted pixel (scratch::undistortPixel, damped Newton,
// 20 iterations, tolerance 1e-9 normalised). Exact bypass: if !K.HasDistortion() the input is
// returned unchanged (no arithmetic) and *converged = true. On non-convergence the best finite
// estimate is returned and *converged = false.
Eigen::Vector2d UndistortPixel(const Eigen::Vector2d &raw, const Intrinsics &K, bool *converged = nullptr);
// Undistorted pixel -> raw (distorted) pixel; exact bypass when !K.HasDistortion().
Eigen::Vector2d DistortPixel(const Eigen::Vector2d &undist, const Intrinsics &K);
// DistortPixel(projectPoint(X, R, t, K, depth), K): where the real lens images X (raw pixel space).
Eigen::Vector2d projectPointDistorted(const Eigen::Vector3d &X, const Eigen::Matrix3d &R, const Eigen::Vector3d &t,
                                      const Intrinsics &K, double *depth = nullptr);
