#include "slam/slam/se3.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/SVD>

#include "refine.hpp"

namespace scratch {

namespace {
Eigen::Vector3d Vee(const Eigen::Matrix3d &W) {  // skew part -> vector: vee(R - R^T) = 2 sin(theta) axis
  return Eigen::Vector3d(W(2, 1) - W(1, 2), W(0, 2) - W(2, 0), W(1, 0) - W(0, 1));
}
}  // namespace

// Skew(v) is declared in slam/slam/se3.hpp but DEFINED once, in src/pipeline/essential.cpp (scratch_core, same
// signature and formula): a second definition here made every target that links both se3.cpp and essential.cpp
// fail with a duplicate symbol.

Eigen::Vector3d LogSO3(const Eigen::Matrix3d &R) {
  const Eigen::Vector3d w = Vee(R);            // 2 sin(theta) a
  const double s = 0.5 * w.norm();              // sin(theta) >= 0
  const double c = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);  // cos(theta)
  const double theta = std::atan2(s, c);        // accurate over [0, pi]
  if (theta < 1e-5) {
    // theta / sin(theta) = 1 + theta^2 / 6 + O(theta^4)
    return 0.5 * (1.0 + theta * theta / 6.0) * w;
  }
  if (c > -0.7) return 0.5 * theta / s * w;
  // Near pi: sin(theta) is small and loses relative precision. Use the symmetric part:
  //   (R + R^T)/2 - cos(theta) I = (1 - cos(theta)) a a^T.
  const Eigen::Matrix3d B = (0.5 * (R + R.transpose()) - c * Eigen::Matrix3d::Identity()) / (1.0 - c);
  int k = 0;
  B.diagonal().maxCoeff(&k);
  Eigen::Vector3d a = B.col(k) / std::sqrt(std::max(B(k, k), 1e-300));
  a.normalize();
  if (a.dot(w) < 0) a = -a;  // sign from the skew part (undetermined, hence irrelevant, at exactly pi)
  return theta * a;
}

Eigen::Matrix3d RightJacobianSO3(const Eigen::Vector3d &phi) {
  const double t2 = phi.squaredNorm(), t = std::sqrt(t2);
  const Eigen::Matrix3d K = Skew(phi);
  double a, b;  // Jr = I - a K + b K^2
  if (t < 1e-5) {
    a = 0.5 - t2 / 24.0;
    b = 1.0 / 6.0 - t2 / 120.0;
  } else {
    a = (1.0 - std::cos(t)) / t2;
    b = (t - std::sin(t)) / (t2 * t);
  }
  return Eigen::Matrix3d::Identity() - a * K + b * K * K;
}

Eigen::Matrix3d RightJacobianInvSO3(const Eigen::Vector3d &phi) {
  const double t2 = phi.squaredNorm(), t = std::sqrt(t2);
  const Eigen::Matrix3d K = Skew(phi);
  double b;  // Jr^-1 = I + K/2 + b K^2,  b = 1/t^2 - cot(t/2) / (2 t)
  if (t < 1e-5)
    b = 1.0 / 12.0 + t2 / 720.0;
  else
    b = 1.0 / t2 - std::cos(0.5 * t) / (2.0 * t * std::sin(0.5 * t));
  return Eigen::Matrix3d::Identity() + 0.5 * K + b * K * K;
}

Pose ExpSE3(const Vector6d &xi) {
  const Eigen::Vector3d rho = xi.head<3>(), phi = xi.tail<3>();
  Pose T;
  T.R = ExpSO3(phi);
  T.t = RightJacobianSO3(-phi) * rho;  // left Jacobian V(phi) = Jr(-phi)
  return T;
}

Vector6d LogSE3(const Pose &T) {
  const Eigen::Vector3d phi = LogSO3(T.R);
  Vector6d xi;
  xi.head<3>() = RightJacobianInvSO3(-phi) * T.t;  // V^-1 = Jl^-1 = Jr^-1(-phi)
  xi.tail<3>() = phi;
  return xi;
}

Pose LeftUpdate(const Pose &T, const Vector6d &xi) {
  const Eigen::Matrix3d dR = ExpSO3(xi.tail<3>());
  Pose r;
  r.R = dR * T.R;
  r.t = dR * T.t + xi.head<3>();
  return r;
}

Pose Orthonormalize(const Pose &T) {
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(T.R, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d U = svd.matrixU();
  const Eigen::Matrix3d V = svd.matrixV();
  if ((U * V.transpose()).determinant() < 0) U.col(2) = -U.col(2);
  Pose r;
  r.R = U * V.transpose();
  r.t = T.t;
  return r;
}

bool IsFinite(const Pose &T) { return T.R.allFinite() && T.t.allFinite(); }

}  // namespace scratch
