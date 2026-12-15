#pragma once

// SO(3) / SE(3) helpers for the SLAM back end (Eigen only). Implemented in src/slam/se3.cpp.
//
// Conventions (shared with the production pipeline):
//   * scratch::Pose{R, t} maps frame a -> frame b: X_b = R X_a + t (common.hpp); Inverse / Compose in
//     accumulate.hpp; ExpSO3 (Rodrigues) in refine.hpp.
//   * Tangent vectors are 6-vectors xi = (rho, phi): TRANSLATION FIRST, rotation second (as refine.cpp).
//   * ExpSE3 / LogSE3 are the true SE(3) exponential / logarithm (t = V(phi) rho, V = left Jacobian of SO(3)).
//   * LeftUpdate is the SO(3) x R^3 LEFT retraction used by RefinePnP and by bundle adjustment on Tcw:
//       R <- Exp(phi) R,   t <- Exp(phi) t + rho
//     (equal to ExpSE3(xi) * T only to first order; it is what the analytic Jacobians d/dxi assume).

#include <Eigen/Core>

#include "accumulate.hpp"
#include "common.hpp"

namespace scratch {

using Vector6d = Eigen::Matrix<double, 6, 1>;

// [v]_x such that [v]_x w = v x w.
Eigen::Matrix3d Skew(const Eigen::Vector3d &v);

// Rotation matrix -> rotation vector phi (|phi| in [0, pi]); robust near 0 (Taylor) and near pi (axis from the
// symmetric part). R is assumed orthonormal (use Orthonormalize first otherwise).
Eigen::Vector3d LogSO3(const Eigen::Matrix3d &R);

// Right Jacobian of SO(3): Exp(phi + d) ~= Exp(phi) Exp(Jr(phi) d). Jr(-phi) is the left Jacobian.
Eigen::Matrix3d RightJacobianSO3(const Eigen::Vector3d &phi);
// Its inverse (finite for |phi| < 2 pi).
Eigen::Matrix3d RightJacobianInvSO3(const Eigen::Vector3d &phi);

// Full SE(3) exponential of xi = (rho, phi): R = Exp(phi), t = Jl(phi) rho.
Pose ExpSE3(const Vector6d &xi);
// Inverse of ExpSE3 (rotation angle in [0, pi]).
Vector6d LogSE3(const Pose &T);

// Left SO(3) x R^3 retraction (matches refine.cpp): R <- Exp(phi) R, t <- Exp(phi) t + rho.
Pose LeftUpdate(const Pose &T, const Vector6d &xi);

// Nearest rotation (SVD projection, det = +1) of T.R; t unchanged.
Pose Orthonormalize(const Pose &T);

// All 12 entries finite.
bool IsFinite(const Pose &T);

}  // namespace scratch
