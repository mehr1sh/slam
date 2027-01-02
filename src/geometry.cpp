#include "slam/geometry.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

namespace slam {

Pose Inverse(const Pose &T) {
  Pose inv;
  inv.R = T.R.transpose();
  inv.t = -inv.R * T.t;
  return inv;
}

Pose Compose(const Pose &A, const Pose &B) {
  Pose AB;
  AB.R = A.R * B.R;
  AB.t = A.R * B.t + A.t;
  return AB;
}

bool IsFinite(const Pose &T) { return T.R.allFinite() && T.t.allFinite(); }

Eigen::Matrix3d Skew(const Eigen::Vector3d &v) {
  Eigen::Matrix3d S;
  S << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return S;
}

Eigen::Matrix3d ExpSO3(const Eigen::Vector3d &phi) {
  const double angle = phi.norm();
  const Eigen::Matrix3d W = Skew(phi);
  if (angle < 1e-12) return Eigen::Matrix3d::Identity() + W;
  // Rodrigues: R = I + sin(a)/a W + (1 - cos(a))/a^2 W^2
  return Eigen::Matrix3d::Identity() + std::sin(angle) / angle * W + (1 - std::cos(angle)) / (angle * angle) * W * W;
}

Eigen::Vector3d LogSO3(const Eigen::Matrix3d &R) {
  // w = vee(R - R^T) = 2 sin(theta) * axis
  const Eigen::Vector3d w(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  const double sin_theta = 0.5 * w.norm();
  const double cos_theta = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
  const double theta = std::atan2(sin_theta, cos_theta);
  if (theta < 1e-5) return 0.5 * (1.0 + theta * theta / 6.0) * w;  // Taylor expansion near 0
  if (cos_theta > -0.7) return 0.5 * theta / sin_theta * w;
  // Near theta = pi the skew part vanishes: take the axis from the symmetric part instead.
  const Eigen::Matrix3d B = (0.5 * (R + R.transpose()) - cos_theta * Eigen::Matrix3d::Identity()) / (1.0 - cos_theta);
  int k = 0;
  B.diagonal().maxCoeff(&k);
  Eigen::Vector3d axis = B.col(k) / std::sqrt(std::max(B(k, k), 1e-300));
  axis.normalize();
  if (axis.dot(w) < 0) axis = -axis;
  return theta * axis;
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

Eigen::Matrix3d RightJacobianInverseSO3(const Eigen::Vector3d &phi) {
  const double t2 = phi.squaredNorm(), t = std::sqrt(t2);
  const Eigen::Matrix3d K = Skew(phi);
  double b;  // Jr^-1 = I + K/2 + b K^2,  b = 1/t^2 - cot(t/2) / (2t)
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
  T.t = RightJacobianSO3(-phi) * rho;  // left Jacobian Jl(phi) = Jr(-phi)
  return T;
}

Vector6d LogSE3(const Pose &T) {
  const Eigen::Vector3d phi = LogSO3(T.R);
  Vector6d xi;
  xi.head<3>() = RightJacobianInverseSO3(-phi) * T.t;
  xi.tail<3>() = phi;
  return xi;
}

Pose LeftUpdate(const Pose &T, const Vector6d &xi) {
  const Eigen::Matrix3d dR = ExpSO3(xi.tail<3>());
  Pose updated;
  updated.R = dR * T.R;
  updated.t = dR * T.t + xi.head<3>();
  return updated;
}

Pose Orthonormalize(const Pose &T) {
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(T.R, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d U = svd.matrixU();
  const Eigen::Matrix3d V = svd.matrixV();
  if ((U * V.transpose()).determinant() < 0) U.col(2) = -U.col(2);
  Pose out;
  out.R = U * V.transpose();
  out.t = T.t;
  return out;
}

double RotationAngleDeg(const Eigen::Matrix3d &R) {
  const double c = std::clamp((R.trace() - 1.0) / 2.0, -1.0, 1.0);
  return std::acos(c) * 180.0 / M_PI;
}

Eigen::Vector4d RotationToQuaternion(const Eigen::Matrix3d &R) {
  // Shepperd's method: divide by the largest of the four quaternion components.
  const double trace = R.trace();
  double x, y, z, w;
  if (trace > 0) {
    const double s = std::sqrt(trace + 1.0) * 2;
    w = 0.25 * s, x = (R(2, 1) - R(1, 2)) / s, y = (R(0, 2) - R(2, 0)) / s, z = (R(1, 0) - R(0, 1)) / s;
  } else if (R(0, 0) > R(1, 1) && R(0, 0) > R(2, 2)) {
    const double s = std::sqrt(1.0 + R(0, 0) - R(1, 1) - R(2, 2)) * 2;
    w = (R(2, 1) - R(1, 2)) / s, x = 0.25 * s, y = (R(0, 1) + R(1, 0)) / s, z = (R(0, 2) + R(2, 0)) / s;
  } else if (R(1, 1) > R(2, 2)) {
    const double s = std::sqrt(1.0 + R(1, 1) - R(0, 0) - R(2, 2)) * 2;
    w = (R(0, 2) - R(2, 0)) / s, x = (R(0, 1) + R(1, 0)) / s, y = 0.25 * s, z = (R(1, 2) + R(2, 1)) / s;
  } else {
    const double s = std::sqrt(1.0 + R(2, 2) - R(0, 0) - R(1, 1)) * 2;
    w = (R(1, 0) - R(0, 1)) / s, x = (R(0, 2) + R(2, 0)) / s, y = (R(1, 2) + R(2, 1)) / s, z = 0.25 * s;
  }
  Eigen::Vector4d q(x, y, z, w);
  if (q.w() < 0) q = -q;
  return q.normalized();
}

Eigen::Vector2d Camera::Distort(const Eigen::Vector2d &pixel) const {
  const double x = (pixel.x() - cx) / fx, y = (pixel.y() - cy) / fy, r2 = x * x + y * y;
  const double radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
  const double xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
  const double yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
  return Eigen::Vector2d(fx * xd + cx, fy * yd + cy);
}

Eigen::Vector2d Camera::Undistort(const Eigen::Vector2d &pixel) const {
  if (k1 == 0 && k2 == 0 && p1 == 0 && p2 == 0 && k3 == 0) return pixel;
  const double xd = (pixel.x() - cx) / fx, yd = (pixel.y() - cy) / fy;
  double x = xd, y = yd;
  for (int iteration = 0; iteration < 20; ++iteration) {  // x = (xd - tangential(x, y)) / radial(x, y)
    const double r2 = x * x + y * y;
    const double radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
    x = (xd - (2 * p1 * x * y + p2 * (r2 + 2 * x * x))) / radial;
    y = (yd - (p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)) / radial;
  }
  return Eigen::Vector2d(fx * x + cx, fy * y + cy);
}

Eigen::Vector2d Camera::Project(const Eigen::Vector3d &Xc) const {
  return Eigen::Vector2d(fx * Xc.x() / Xc.z() + cx, fy * Xc.y() / Xc.z() + cy);
}

Eigen::Vector3d Camera::BackProject(const Eigen::Vector2d &uv, double depth) const {
  return Eigen::Vector3d((uv.x() - cx) / fx * depth, (uv.y() - cy) / fy * depth, depth);
}

Eigen::Matrix<double, 2, 3> Camera::ProjectionJacobian(const Eigen::Vector3d &Xc) const {
  const double inv_z = 1.0 / Xc.z();
  Eigen::Matrix<double, 2, 3> J;
  J << fx * inv_z, 0, -fx * Xc.x() * inv_z * inv_z,  //
      0, fy * inv_z, -fy * Xc.y() * inv_z * inv_z;
  return J;
}

Eigen::Matrix<double, 3, 6> PointJacobianLeftPerturbation(const Eigen::Vector3d &Xc) {
  Eigen::Matrix<double, 3, 6> J;
  J.leftCols<3>().setIdentity();
  J.rightCols<3>() = -Skew(Xc);
  return J;
}

bool TriangulatePoint(const Pose &Tcw1, const Eigen::Vector3d &ray1, const Pose &Tcw2, const Eigen::Vector3d &ray2,
                      Eigen::Vector3d &X_w) {
  // Each view gives x (P_3 X) - P_1 X = 0 and y (P_3 X) - P_2 X = 0 with P = [R | t]; X = smallest singular vector.
  Eigen::Matrix4d A;
  const Pose *T[2] = {&Tcw1, &Tcw2};
  const Eigen::Vector3d *ray[2] = {&ray1, &ray2};
  for (int v = 0; v < 2; ++v) {
    Eigen::Matrix<double, 3, 4> P;
    P << T[v]->R, T[v]->t;
    A.row(2 * v) = ray[v]->x() * P.row(2) - P.row(0);
    A.row(2 * v + 1) = ray[v]->y() * P.row(2) - P.row(1);
  }
  const Eigen::Vector4d X = Eigen::JacobiSVD<Eigen::Matrix4d>(A, Eigen::ComputeFullV).matrixV().col(3);
  if (!(std::abs(X(3)) > 1e-12)) return false;
  X_w = X.head<3>() / X(3);
  return X_w.allFinite();
}

}  // namespace slam
