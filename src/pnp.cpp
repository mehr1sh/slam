#include "slam/pnp.hpp"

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

}  // namespace slam
