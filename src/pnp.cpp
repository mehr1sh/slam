#include "slam/pnp.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>

#include <Eigen/Dense>

namespace slam {

namespace {

constexpr int kMinimalSample = 6;  // DLT needs 6 points for the 12 unknowns of [R | t] (2 equations per point)
constexpr double kInfinity = std::numeric_limits<double>::infinity();

// Reprojection error of every correspondence under T (infinity for a point behind the camera).
std::vector<double> ReprojectionErrors(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                                       const Pose &T, const Camera &camera) {
  std::vector<double> errors(X.size());
  for (size_t k = 0; k < X.size(); ++k) {
    const Eigen::Vector3d Xc = T.R * X[k] + T.t;
    errors[k] = Xc.z() > 0 ? (camera.Project(Xc) - uv[k]).norm() : kInfinity;
  }
  return errors;
}

// RANSAC score: more inliers is better; ties are broken by a smaller sum of inlier errors.
struct Score {
  int inliers = -1;
  double error_sum = kInfinity;
  bool BetterThan(const Score &other) const {
    return inliers > other.inliers || (inliers == other.inliers && error_sum < other.error_sum);
  }
};

Score ScoreModel(const std::vector<double> &errors, double threshold, std::vector<bool> *inlier = nullptr) {
  Score s;
  s.inliers = 0;
  s.error_sum = 0;
  if (inlier) inlier->assign(errors.size(), false);
  for (size_t k = 0; k < errors.size(); ++k)
    if (errors[k] < threshold) {
      ++s.inliers;
      s.error_sum += errors[k];
      if (inlier) (*inlier)[k] = true;
    }
  return s;
}

template <typename T>
std::vector<T> Subset(const std::vector<T> &values, const std::vector<int> &indices) {
  std::vector<T> out;
  out.reserve(indices.size());
  for (int i : indices) out.push_back(values[i]);
  return out;
}

std::vector<int> Indices(const std::vector<bool> &mask) {
  std::vector<int> idx;
  for (size_t k = 0; k < mask.size(); ++k)
    if (mask[k]) idx.push_back(int(k));
  return idx;
}

// k distinct indices out of [0, n) by a partial Fisher-Yates shuffle. rng() % m is used instead of
// std::uniform_int_distribution (implementation-defined) so that results are the same on every platform.
std::vector<int> SampleIndices(std::mt19937 &rng, int n, int k) {
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  for (int i = 0; i < k; ++i) std::swap(idx[i], idx[i + int(rng() % uint32_t(n - i))]);
  idx.resize(k);
  return idx;
}

// RANSAC around the DLT. The best minimal-sample model is refitted on all of its inliers; the refit is kept only
// if it scores at least as well (a refit on a contaminated set can lose support).
bool RansacPnP(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv, const Camera &camera,
               const PnPParams &params, Pose &T, std::vector<bool> &inlier) {
  const int n = int(X.size());
  std::mt19937 rng(params.ransac_seed);
  Score best;
  Pose best_T;
  std::vector<bool> best_inlier;
  for (int it = 0; it < params.ransac_iterations; ++it) {
    const std::vector<int> sample = SampleIndices(rng, n, kMinimalSample);
    Pose model;
    if (!SolvePnPDLT(Subset(X, sample), Subset(uv, sample), camera, model)) continue;
    std::vector<bool> mask;
    const Score score = ScoreModel(ReprojectionErrors(X, uv, model, camera), params.inlier_threshold_px, &mask);
    if (score.BetterThan(best)) {
      best = score;
      best_T = model;
      best_inlier = mask;
    }
  }
  if (best.inliers < kMinimalSample) return false;
  T = best_T;
  const std::vector<int> in = Indices(best_inlier);
  Pose refit;
  if (SolvePnPDLT(Subset(X, in), Subset(uv, in), camera, refit) && IsFinite(refit)) {
    const Score refit_score = ScoreModel(ReprojectionErrors(X, uv, refit, camera), params.inlier_threshold_px);
    if (!best.BetterThan(refit_score)) T = refit;
  }
  ScoreModel(ReprojectionErrors(X, uv, T, camera), params.inlier_threshold_px, &inlier);
  return true;
}

// Robust (Huber) reprojection cost over the selected points; false if a point is behind the camera.
bool HuberCost(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
               const std::vector<int> &use, const Pose &T, const Camera &camera, double delta, double &cost) {
  cost = 0;
  for (int k : use) {
    const Eigen::Vector3d Xc = T.R * X[k] + T.t;
    if (!(Xc.z() > 0)) return false;
    const double e = (camera.Project(Xc) - uv[k]).norm();
    cost += e > delta ? delta * (e - 0.5 * delta) : 0.5 * e * e;
  }
  return true;
}

// Levenberg-Marquardt on SE(3) (left perturbation) minimising the Huber reprojection cost of the points in
// `use`, starting from T. The Jacobian of one residual is  d(pixel)/d(Xc) * [ I | -[Xc]x ].
bool RefinePose(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                const std::vector<bool> &mask, const Camera &camera, double huber, Pose &T) {
  const std::vector<int> use = Indices(mask);
  double cost;
  if (use.size() < 3 || !HuberCost(X, uv, use, T, camera, huber, cost)) return false;
  double lambda = -1;
  for (int iteration = 0; iteration < 50; ++iteration) {
    Matrix6d H = Matrix6d::Zero();
    Vector6d g = Vector6d::Zero();
    for (int k : use) {
      const Eigen::Vector3d Xc = T.R * X[k] + T.t;
      const Eigen::Vector2d e = camera.Project(Xc) - uv[k];
      const Eigen::Matrix<double, 2, 6> J = camera.ProjectionJacobian(Xc) * PointJacobianLeftPerturbation(Xc);
      const double w = e.norm() > huber ? huber / e.norm() : 1.0;  // iteratively reweighted Huber
      H += w * J.transpose() * J;
      g += w * J.transpose() * e;
    }
    if (lambda < 0) lambda = 1e-3 * H.diagonal().mean();
    bool accepted = false;
    for (int attempt = 0; attempt < 10 && !accepted; ++attempt) {
      Matrix6d A = H;
      A.diagonal().array() += lambda;
      const Vector6d xi = A.ldlt().solve(-g);
      if (!xi.allFinite()) break;
      const Pose candidate = LeftUpdate(T, xi);
      double new_cost;
      if (HuberCost(X, uv, use, candidate, camera, huber, new_cost) && new_cost < cost) {
        const double relative_decrease = (cost - new_cost) / std::max(cost, 1e-300);
        T = candidate;
        cost = new_cost;
        lambda = std::max(lambda / 3, 1e-12);
        accepted = true;
        if (xi.norm() < 1e-10 || relative_decrease < 1e-12) iteration = 50;  // converged
      } else {
        lambda *= 4;
      }
    }
    if (!accepted) break;  // no damping gives a decrease: at a minimum
  }
  T = Orthonormalize(T);
  return true;
}

// Predicted 1-sigma pose uncertainty (worst direction) from the Gauss-Newton information J^T J of the inliers:
// covariance = sigma_px^2 (J^T J)^-1, split into its translation and rotation blocks.
void PoseStandardDeviation(const std::vector<Eigen::Vector3d> &X, const std::vector<bool> &mask, const Pose &T,
                           const Camera &camera, double sigma_px, double &std_t_m, double &std_r_deg) {
  Matrix6d H = Matrix6d::Zero();
  for (size_t k = 0; k < X.size(); ++k) {
    if (!mask[k]) continue;
    const Eigen::Vector3d Xc = T.R * X[k] + T.t;
    const Eigen::Matrix<double, 2, 6> J = camera.ProjectionJacobian(Xc) * PointJacobianLeftPerturbation(Xc);
    H += J.transpose() * J;
  }
  std_t_m = std_r_deg = kInfinity;
  Eigen::SelfAdjointEigenSolver<Matrix6d> eigen(H);
  if (eigen.info() != Eigen::Success || !(eigen.eigenvalues()(0) > 1e-12 * std::max(eigen.eigenvalues()(5), 1e-300)))
    return;  // singular information: unconstrained direction
  const Matrix6d covariance = sigma_px * sigma_px * H.inverse();
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> trans(covariance.topLeftCorner<3, 3>());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> rot(covariance.bottomRightCorner<3, 3>());
  std_t_m = std::sqrt(std::max(0.0, trans.eigenvalues()(2)));
  std_r_deg = std::sqrt(std::max(0.0, rot.eigenvalues()(2))) * 180.0 / M_PI;
}

}  // namespace

bool SolvePnPDLT(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv, const Camera &camera,
                 Pose &T) {
  const int n = int(X.size());
  if (n < kMinimalSample || uv.size() != X.size()) return false;

  // 1. Normalised image coordinates x = K^-1 [u v 1]^T: the unknown is then M = lambda [R | t].
  std::vector<Eigen::Vector2d> xn(n);
  for (int k = 0; k < n; ++k)
    xn[k] = Eigen::Vector2d((uv[k].x() - camera.cx) / camera.fx, (uv[k].y() - camera.cy) / camera.fy);

  // 2. Hartley normalisation for conditioning: centroid -> 0, mean distance -> sqrt(2) (2D) / sqrt(3) (3D).
  Eigen::Vector2d c2 = Eigen::Vector2d::Zero();
  Eigen::Vector3d c3 = Eigen::Vector3d::Zero();
  for (int k = 0; k < n; ++k) c2 += xn[k], c3 += X[k];
  c2 /= n;
  c3 /= n;
  double d2 = 0, d3 = 0;
  for (int k = 0; k < n; ++k) d2 += (xn[k] - c2).norm(), d3 += (X[k] - c3).norm();
  const double s2 = std::sqrt(2.0) / (d2 / n), s3 = std::sqrt(3.0) / (d3 / n);
  Eigen::Matrix3d T2 = Eigen::Matrix3d::Identity();
  T2(0, 0) = T2(1, 1) = s2;
  T2.block<2, 1>(0, 2) = -s2 * c2;
  Eigen::Matrix4d T3 = Eigen::Matrix4d::Identity();
  T3.block<3, 3>(0, 0) *= s3;
  T3.block<3, 1>(0, 3) = -s3 * c3;

  // 3. Two equations per point (m1, m2, m3 = rows of M, P = homogeneous point):
  //      x (m3 . P) - m1 . P = 0,   y (m3 . P) - m2 . P = 0
  Eigen::MatrixXd A(2 * n, 12);
  for (int k = 0; k < n; ++k) {
    const Eigen::Vector3d p = T2 * Eigen::Vector3d(xn[k].x(), xn[k].y(), 1.0);
    const Eigen::Vector4d P = T3 * X[k].homogeneous();
    const double x = p.x() / p.z(), y = p.y() / p.z();
    A.row(2 * k) << P.transpose(), Eigen::RowVector4d::Zero(), -x * P.transpose();
    A.row(2 * k + 1) << Eigen::RowVector4d::Zero(), P.transpose(), -y * P.transpose();
  }

  // 4. Least-squares solution of A m = 0, |m| = 1: the right singular vector of the smallest singular value.
  Eigen::JacobiSVD<Eigen::MatrixXd> svd_A(A, Eigen::ComputeFullV);
  const Eigen::VectorXd m = svd_A.matrixV().col(11);
  Eigen::Matrix<double, 3, 4> Mn;
  Mn << m.segment<4>(0).transpose(), m.segment<4>(4).transpose(), m.segment<4>(8).transpose();

  // 5. Undo the normalisation, then fix the sign so that most points are in front of the camera.
  Eigen::Matrix<double, 3, 4> M = T2.inverse() * Mn * T3;
  int in_front = 0;
  for (int k = 0; k < n; ++k) in_front += M.row(2).dot(X[k].homogeneous()) > 0;
  if (2 * in_front < n) M = -M;

  // 6. Nearest rotation to the left 3x3 block: B = U S V^T -> R = U diag(1, 1, det(U V^T)) V^T.
  const Eigen::Matrix3d B = M.leftCols<3>();
  Eigen::JacobiSVD<Eigen::Matrix3d> svd_B(B, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::Matrix3d U = svd_B.matrixU(), V = svd_B.matrixV();
  Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
  D(2, 2) = (U * V.transpose()).determinant() < 0 ? -1.0 : 1.0;
  const Eigen::Matrix3d R = U * D * V.transpose();
  const double scale = svd_B.singularValues().mean();
  if (!(scale > 0) || !std::isfinite(scale)) return false;

  // 7. Re-solve t for the orthonormal R (linear least squares, 3 unknowns). With Xr = R X:
  //      [-1  0  x] t = Xr_x - x Xr_z,   [0 -1  y] t = Xr_y - y Xr_z
  Eigen::MatrixXd At(2 * n, 3);
  Eigen::VectorXd bt(2 * n);
  for (int k = 0; k < n; ++k) {
    const Eigen::Vector3d Xr = R * X[k];
    const double x = xn[k].x(), y = xn[k].y();
    At.row(2 * k) << -1, 0, x;
    At.row(2 * k + 1) << 0, -1, y;
    bt(2 * k) = Xr.x() - x * Xr.z();
    bt(2 * k + 1) = Xr.y() - y * Xr.z();
  }
  T.R = R;
  T.t = At.colPivHouseholderQr().solve(bt);
  return IsFinite(T);
}

PnPResult EstimatePosePnP(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                          const Camera &camera, const PnPParams &params) {
  PnPResult result;
  if (int(X.size()) < kMinimalSample) {
    result.reason = "fewer than 6 correspondences";
    return result;
  }
  Pose T;
  std::vector<bool> inlier;
  if (!RansacPnP(X, uv, camera, params, T, inlier)) {
    result.reason = "RANSAC found no model with 6 inliers";
    return result;
  }
  return RefinePosePnP(X, uv, camera, params, T);
}

PnPResult RefinePosePnP(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                        const Camera &camera, const PnPParams &params, const Pose &T_initial) {
  PnPResult result;
  result.T = T_initial;
  ScoreModel(ReprojectionErrors(X, uv, result.T, camera), params.inlier_threshold_px, &result.inlier);
  // Refine on the inliers, re-select the inliers under the refined pose, and repeat until the set is stable:
  // a poor linear start (near-planar structure) otherwise leaves true inliers outside the threshold.
  for (int round = 0; round < params.max_reselect_rounds; ++round) {
    if (!RefinePose(X, uv, result.inlier, camera, params.huber_px, result.T)) break;
    std::vector<bool> reselected;
    ScoreModel(ReprojectionErrors(X, uv, result.T, camera), params.inlier_threshold_px, &reselected);
    const bool stable = reselected == result.inlier;
    result.inlier = reselected;
    if (stable) break;
  }
  const std::vector<double> errors = ReprojectionErrors(X, uv, result.T, camera);
  double squared = 0;
  for (size_t k = 0; k < X.size(); ++k)
    if (result.inlier[k]) ++result.num_inliers, squared += errors[k] * errors[k];
  if (result.num_inliers < kMinimalSample || !IsFinite(result.T)) {
    result.reason = "too few inliers after refinement";
    return result;
  }
  result.rms_px = std::sqrt(squared / result.num_inliers);

  double std_t_m, std_r_deg;
  PoseStandardDeviation(X, result.inlier, result.T, camera, std::max(result.rms_px, 0.5), std_t_m, std_r_deg);
  if (!(std_t_m <= params.max_pose_std_t_m) || !(std_r_deg <= params.max_pose_std_r_deg)) {
    result.reason = "poorly constrained pose";
    return result;
  }
  result.ok = true;
  return result;
}

bool PoseWellConstrained(const std::vector<Eigen::Vector3d> &X, const Pose &T, const Camera &camera,
                         const PnPParams &params) {
  double std_t_m, std_r_deg;
  PoseStandardDeviation(X, std::vector<bool>(X.size(), true), T, camera, 1.0, std_t_m, std_r_deg);
  return std_t_m <= params.max_pose_std_t_m && std_r_deg <= params.max_pose_std_r_deg;
}

// ---- Joint 3D-2D + 2D-2D fallback (EstimatePoseJoint) ----

namespace {

constexpr double kMaxInverseDepth = 1.0 / 0.3;  // depth-less points are at least 0.3 m away
constexpr double kBearingWeight = 0.25;          // per 2D-2D residual, relative to a 3D-2D residual (see below)
constexpr double kRotationRansacPx = 10.0;       // stage-1 gate: the rotation-only model ignores parallax
constexpr double kTranslationRansacPx = 4.0;     // stage-2 gate
constexpr int kJointMinInliers = 30;
constexpr double kJointMaxStepM = 1.0, kJointMaxStepDeg = 30.0;  // sanity bound on the estimated motion

// A depth-less match (ray x1 in camera 1, pixel u2 in camera 2) under T: p2(alpha) = R x1 + alpha t is the point
// in camera 2 scaled by its inverse depth alpha in camera 1. alpha minimises |x2 x p2|^2 in closed form,
//   alpha = -((x2 x R x1) . (x2 x t)) / |x2 x t|^2, clamped to [0, kMaxInverseDepth],
// and the residual is the pixel error pi(K p2) - u2.
struct BearingTerm {
  Eigen::Vector2d r;
  Eigen::Vector3d p2;
  double alpha = 0;
  bool clamped = true;  // alpha at a bound (or t ~ 0): alpha is then held fixed instead of eliminated
};

bool EvaluateBearing(const Pose &T, const Eigen::Vector3d &x1, const Eigen::Vector2d &u2, const Camera &camera,
                     BearingTerm &b) {
  const Eigen::Vector3d x2((u2.x() - camera.cx) / camera.fx, (u2.y() - camera.cy) / camera.fy, 1.0);
  const Eigen::Vector3d Rx1 = T.R * x1, a = x2.cross(Rx1), c = x2.cross(T.t);
  const double cc = c.squaredNorm();
  const double alpha = cc < 1e-10 ? 0.0 : -a.dot(c) / (cc + 1e-12);
  b.clamped = !(alpha > 0 && alpha < kMaxInverseDepth);
  b.alpha = std::clamp(alpha, 0.0, kMaxInverseDepth);
  b.p2 = Rx1 + b.alpha * T.t;
  if (!(b.p2.z() > 0.1)) return false;
  b.r = camera.Project(b.p2) - u2;
  return b.r.allFinite();
}

double HuberRho(double e, double delta) { return e > delta ? delta * (e - 0.5 * delta) : 0.5 * e * e; }

// Pixel errors of every match under T (infinity where a point is behind a camera).
void JointErrors(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                 const std::vector<Eigen::Vector3d> &rays, const std::vector<Eigen::Vector2d> &uv_rays, const Pose &T,
                 const Camera &camera, std::vector<double> &e3, std::vector<double> &eb) {
  e3 = ReprojectionErrors(X, uv, T, camera);
  eb.assign(rays.size(), kInfinity);
  BearingTerm b;
  for (size_t k = 0; k < rays.size(); ++k)
    if (EvaluateBearing(T, rays[k], uv_rays[k], camera, b)) eb[k] = b.r.norm();
}

// Cost: sum of Huber(3D-2D error) + kBearingWeight * sum of Huber(2D-2D error). The bearing terms do not depend
// on the scale of t (alpha absorbs it), so however many there are they fix R and the direction of t only; the
// weight keeps hundreds of them from overriding the few 3D-2D points on the direction of t as well.
bool JointCost(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
               const std::vector<int> &use3, const std::vector<Eigen::Vector3d> &rays,
               const std::vector<Eigen::Vector2d> &uv_rays, const std::vector<int> &useb, const Pose &T,
               const Camera &camera, double huber, double &cost) {
  if (!HuberCost(X, uv, use3, T, camera, huber, cost)) return false;
  BearingTerm b;
  for (int k : useb) {
    if (!EvaluateBearing(T, rays[k], uv_rays[k], camera, b)) return false;
    cost += kBearingWeight * HuberRho(b.r.norm(), huber);
  }
  return true;
}

// LM on SE(3) (left perturbation, xi = (rho, phi)). A 3D-2D term has the usual Jacobian d(pixel)/d(Xc) [I | -[Xc]x].
// A 2D-2D term: dp2/drho = alpha I, dp2/dphi = -[p2]x, dp2/dalpha = t, each times J_pi(p2). Its alpha is
// eliminated by the Schur complement of the (damped) 1x1 alpha block: with Ja = J_pi t,
//   W = I - Ja Ja^T / (Ja^T Ja + 1e-4),  H += w Jx^T W Jx,  g += w Jx^T W r.
// rotation_only: t is not observable (fewer than 2 depth inliers); only phi is solved for.
bool RefineJoint(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                 const std::vector<bool> &mask3, const std::vector<Eigen::Vector3d> &rays,
                 const std::vector<Eigen::Vector2d> &uv_rays, const std::vector<bool> &maskb, const Camera &camera,
                 double huber, bool rotation_only, Pose &T) {
  const std::vector<int> use3 = Indices(mask3), useb = Indices(maskb);
  double cost;
  if (use3.size() + useb.size() < 3 || !JointCost(X, uv, use3, rays, uv_rays, useb, T, camera, huber, cost))
    return false;
  double lambda = -1;
  for (int iteration = 0; iteration < 50; ++iteration) {
    Matrix6d H = Matrix6d::Zero();
    Vector6d g = Vector6d::Zero();
    for (int k : use3) {
      const Eigen::Vector3d Xc = T.R * X[k] + T.t;
      const Eigen::Vector2d e = camera.Project(Xc) - uv[k];
      const Eigen::Matrix<double, 2, 6> J = camera.ProjectionJacobian(Xc) * PointJacobianLeftPerturbation(Xc);
      const double w = e.norm() > huber ? huber / e.norm() : 1.0;
      H += w * J.transpose() * J;
      g += w * J.transpose() * e;
    }
    BearingTerm b;
    for (int k : useb) {
      if (!EvaluateBearing(T, rays[k], uv_rays[k], camera, b)) continue;
      const Eigen::Matrix<double, 2, 3> Jp = camera.ProjectionJacobian(b.p2);
      Eigen::Matrix<double, 2, 6> Jx;
      Jx.leftCols<3>() = b.alpha * Jp;
      Jx.rightCols<3>() = -Jp * Skew(b.p2);
      Eigen::Matrix2d W = Eigen::Matrix2d::Identity();
      if (!b.clamped) {
        const Eigen::Vector2d Ja = Jp * T.t;
        W -= Ja * Ja.transpose() / (Ja.squaredNorm() + 1e-4);
      }
      const double e = b.r.norm();
      const double w = kBearingWeight * (e > huber ? huber / e : 1.0);
      H += w * Jx.transpose() * W * Jx;
      g += w * Jx.transpose() * W * b.r;
    }
    if (lambda < 0) lambda = 1e-3 * H.diagonal().mean();
    bool accepted = false;
    for (int attempt = 0; attempt < 10 && !accepted; ++attempt) {
      Matrix6d A = H;
      A.diagonal().array() += lambda;
      Vector6d xi = Vector6d::Zero();
      if (rotation_only)
        xi.tail<3>() = A.bottomRightCorner<3, 3>().ldlt().solve(-g.tail<3>());
      else
        xi = A.ldlt().solve(-g);
      if (!xi.allFinite()) break;
      const Pose candidate = LeftUpdate(T, xi);
      double new_cost;
      if (JointCost(X, uv, use3, rays, uv_rays, useb, candidate, camera, huber, new_cost) && new_cost < cost) {
        const double relative_decrease = (cost - new_cost) / std::max(cost, 1e-300);
        T = candidate;
        cost = new_cost;
        lambda = std::max(lambda / 3, 1e-12);
        accepted = true;
        if (xi.norm() < 1e-10 || relative_decrease < 1e-12) iteration = 50;
      } else {
        lambda *= 4;
      }
    }
    if (!accepted) break;
  }
  T = Orthonormalize(T);
  return true;
}

// Kabsch: the rotation minimising sum |f2 - R f1|^2 over unit vectors, R = U diag(1, 1, det(U V^T)) V^T from the
// SVD of sum f2 f1^T.
Eigen::Matrix3d Kabsch(const std::vector<Eigen::Vector3d> &f1, const std::vector<Eigen::Vector3d> &f2,
                       const std::vector<int> &use) {
  Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
  for (int k : use) M += f2[k] * f1[k].transpose();
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
  D(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? -1.0 : 1.0;
  return svd.matrixU() * D * svd.matrixV().transpose();
}

// t given R from 3D-2D matches: with Y = R X and normalised pixel (x, y),
//   [-1  0  x] t = Y_x - x Y_z,   [0 -1  y] t = Y_y - y Y_z   (linear least squares).
bool SolveTranslation(const Eigen::Matrix3d &R, const std::vector<Eigen::Vector3d> &X,
                      const std::vector<Eigen::Vector2d> &uv, const std::vector<int> &use, const Camera &camera,
                      Eigen::Vector3d &t) {
  Eigen::MatrixXd A(2 * use.size(), 3);
  Eigen::VectorXd rhs(2 * use.size());
  for (size_t i = 0; i < use.size(); ++i) {
    const Eigen::Vector3d Y = R * X[use[i]];
    const double x = (uv[use[i]].x() - camera.cx) / camera.fx, y = (uv[use[i]].y() - camera.cy) / camera.fy;
    A.row(2 * i) << -1, 0, x;
    A.row(2 * i + 1) << 0, -1, y;
    rhs(2 * i) = Y.x() - x * Y.z();
    rhs(2 * i + 1) = Y.y() - y * Y.z();
  }
  t = A.colPivHouseholderQr().solve(rhs);
  return t.allFinite();
}

}  // namespace

JointResult EstimatePoseJoint(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                              const std::vector<Eigen::Vector3d> &rays, const std::vector<Eigen::Vector2d> &uv_rays,
                              const Camera &camera, const PnPParams &params, const Pose &T_prior) {
  JointResult result;
  const int n3 = int(X.size()), nb = int(rays.size());
  std::mt19937 rng(params.ransac_seed);

  // 1. Rotation from the unit bearings of all matches (3D-2D ones included).
  std::vector<Eigen::Vector3d> f1, f2;
  auto unit_ray = [&](const Eigen::Vector2d &u) {
    return Eigen::Vector3d((u.x() - camera.cx) / camera.fx, (u.y() - camera.cy) / camera.fy, 1.0).normalized();
  };
  for (int k = 0; k < n3; ++k) f1.push_back(X[k].normalized()), f2.push_back(unit_ray(uv[k]));
  for (int k = 0; k < nb; ++k) f1.push_back(rays[k].normalized()), f2.push_back(unit_ray(uv_rays[k]));
  const int n = int(f1.size());
  if (n < kJointMinInliers) {
    result.reason = "fewer than 30 matches";
    return result;
  }
  const double cos_gate = std::cos(kRotationRansacPx / camera.fx);
  auto rotation_inliers = [&](const Eigen::Matrix3d &R) {
    std::vector<int> in;
    for (int k = 0; k < n; ++k)
      if (f2[k].dot(R * f1[k]) >= cos_gate) in.push_back(k);
    return in;
  };
  std::vector<int> best_rot;
  for (int it = 0; it < params.ransac_iterations; ++it) {
    const std::vector<int> sample = SampleIndices(rng, n, 2);
    if (f1[sample[0]].cross(f1[sample[1]]).norm() < 1e-3) continue;  // (nearly) parallel rays
    const std::vector<int> in = rotation_inliers(Kabsch(f1, f2, sample));
    if (in.size() > best_rot.size()) best_rot = in;
  }
  if (int(best_rot.size()) < kJointMinInliers) {
    result.reason = "no rotation consensus";
    return result;
  }
  Pose T;
  T.R = Kabsch(f1, f2, best_rot);
  T.R = Kabsch(f1, f2, rotation_inliers(T.R));

  // 2. Translation given R: 2-point RANSAC (all pairs when few points), then least squares on the inliers.
  auto translation_inliers = [&](const Eigen::Vector3d &t, double gate) {
    std::vector<int> in;
    for (int k = 0; k < n3; ++k) {
      const Eigen::Vector3d Xc = T.R * X[k] + t;
      if (Xc.z() > 0.1 && (camera.Project(Xc) - uv[k]).norm() <= gate) in.push_back(k);
    }
    return in;
  };
  std::vector<int> best_t;
  Eigen::Vector3d t;
  const bool enumerate = n3 <= 30;
  const int pairs = enumerate ? n3 * (n3 - 1) / 2 : params.ransac_iterations;
  for (int i = 0, a = 0, b = 1; i < pairs; ++i) {
    std::vector<int> sample = {a, b};
    if (enumerate) {
      if (++b == n3) ++a, b = a + 1;
    } else {
      sample = SampleIndices(rng, n3, 2);
    }
    if (!SolveTranslation(T.R, X, uv, sample, camera, t)) continue;
    const std::vector<int> in = translation_inliers(t, kTranslationRansacPx);
    if (in.size() > best_t.size()) best_t = in;
  }
  result.translation_from_prior = best_t.size() < 2;
  if (result.translation_from_prior || !SolveTranslation(T.R, X, uv, best_t, camera, T.t)) T.t = T_prior.t;

  // 3. Joint refinement with inlier re-selection (loose stage-1/2 gates first, then the PnP inlier threshold).
  std::vector<double> e3, eb;
  JointErrors(X, uv, rays, uv_rays, T, camera, e3, eb);
  for (int k = 0; k < n3; ++k) result.inlier_3d.push_back(e3[k] <= kTranslationRansacPx);
  for (int k = 0; k < nb; ++k) result.inlier_bearing.push_back(eb[k] <= kRotationRansacPx);
  for (int round = 0; round < params.max_reselect_rounds; ++round) {
    const bool rotation_only = std::count(result.inlier_3d.begin(), result.inlier_3d.end(), true) < 2;
    if (!RefineJoint(X, uv, result.inlier_3d, rays, uv_rays, result.inlier_bearing, camera, params.huber_px,
                     rotation_only, T))
      break;
    JointErrors(X, uv, rays, uv_rays, T, camera, e3, eb);
    std::vector<bool> in3(n3), inb(nb);
    for (int k = 0; k < n3; ++k) in3[k] = e3[k] <= params.inlier_threshold_px;
    for (int k = 0; k < nb; ++k) inb[k] = eb[k] <= params.inlier_threshold_px;
    const bool stable = in3 == result.inlier_3d && inb == result.inlier_bearing;
    result.inlier_3d = in3;
    result.inlier_bearing = inb;
    if (stable) break;
  }
  JointErrors(X, uv, rays, uv_rays, T, camera, e3, eb);
  double squared = 0;
  for (int k = 0; k < n3; ++k)
    if (result.inlier_3d[k]) ++result.num_inliers_3d, squared += e3[k] * e3[k];
  for (int k = 0; k < nb; ++k)
    if (result.inlier_bearing[k]) ++result.num_inliers_bearing, squared += eb[k] * eb[k];
  const int total = result.num_inliers_3d + result.num_inliers_bearing;
  result.translation_from_prior = result.num_inliers_3d < 2;
  result.T = T;
  if (total < kJointMinInliers || !IsFinite(T)) {
    result.reason = "too few joint inliers";
    return result;
  }
  result.rms_px = std::sqrt(squared / total);
  if (!(T.t.norm() <= kJointMaxStepM) || !(RotationAngleDeg(T.R) <= kJointMaxStepDeg)) {
    result.reason = "implausible motion";
    return result;
  }
  result.ok = true;
  return result;
}

}  // namespace slam
