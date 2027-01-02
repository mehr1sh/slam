#include "slam/backend.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>

#include <Eigen/Dense>

namespace slam {

namespace {

using Matrix63 = Eigen::Matrix<double, 6, 3>;
constexpr double kMinDepth = 1e-6;

struct Camera6 {  // one keyframe in the problem
  int keyframe = -1;
  Pose Tcw;
  int variable = -1;  // index among the free cameras, -1 = fixed
};

struct Point3 {  // one map point in the problem
  int id = -1;
  Eigen::Vector3d position;
  std::vector<int> observations;  // indices into the observation list
};

struct Residual {  // one observation
  int camera = -1, point = -1;
  Eigen::Vector2d uv;
  double depth = 0, depth_sigma = 0;  // depth_sigma > 0 iff a depth residual is used
};

struct Problem {
  std::vector<Camera6> cameras;
  std::vector<Point3> points;
  std::vector<Residual> residuals;
  int num_free = 0;
};

// Huber loss rho(s) for a squared whitened error s, and the IRLS weight for an error e.
double HuberLoss(double s, double delta) { return s <= delta * delta ? s : 2.0 * delta * std::sqrt(s) - delta * delta; }
double HuberWeight(double e, double delta) { return e <= delta ? 1.0 : delta / e; }

// Total robust cost; false if a point is behind an observing camera or the cost is not finite.
bool TotalCost(const Problem &P, const Camera &camera, const Config &config, double &cost, double &squared_px) {
  cost = squared_px = 0;
  for (const Residual &r : P.residuals) {
    const Pose &T = P.cameras[r.camera].Tcw;
    const Eigen::Vector3d Xc = T.R * P.points[r.point].position + T.t;
    if (!Xc.allFinite() || Xc.z() <= kMinDepth) return false;
    const double e2 = (camera.Project(Xc) - r.uv).squaredNorm();
    squared_px += e2;
    cost += HuberLoss(e2, config.ba_huber_px);
    if (r.depth_sigma > 0) {
      const double d = (Xc.z() - r.depth) / r.depth_sigma;
      cost += HuberLoss(d * d, config.ba_huber_depth);
    }
  }
  return std::isfinite(cost);
}

// Gauss-Newton normal equations split into camera (c) and point (p) blocks:
//   [ Hcc  W ] [dc]   [-gc]
//   [ W^T  V ] [dp] = [-gp]
struct NormalEquations {
  Eigen::MatrixXd Hcc;
  Eigen::VectorXd gc;
  std::vector<Eigen::Matrix3d> V;
  std::vector<Eigen::Vector3d> gp;
  std::vector<std::vector<std::pair<int, Matrix63>>> W;  // per point: (free camera, 6x3 block)
};

NormalEquations Linearise(const Problem &P, const Camera &camera, const Config &config) {
  NormalEquations N;
  N.Hcc = Eigen::MatrixXd::Zero(6 * P.num_free, 6 * P.num_free);
  N.gc = Eigen::VectorXd::Zero(6 * P.num_free);
  N.V.assign(P.points.size(), Eigen::Matrix3d::Zero());
  N.gp.assign(P.points.size(), Eigen::Vector3d::Zero());
  N.W.resize(P.points.size());
  for (size_t p = 0; p < P.points.size(); ++p) {
    for (int ri : P.points[p].observations) {
      const Residual &r = P.residuals[ri];
      const Camera6 &cam = P.cameras[r.camera];
      const Eigen::Vector3d Xc = cam.Tcw.R * P.points[p].position + cam.Tcw.t;
      const Eigen::Matrix<double, 3, 6> dXc_dxi = PointJacobianLeftPerturbation(Xc);
      const Eigen::Matrix3d &dXc_dX = cam.Tcw.R;

      // reprojection residual
      const Eigen::Vector2d e = camera.Project(Xc) - r.uv;
      const Eigen::Matrix<double, 2, 3> Jproj = camera.ProjectionJacobian(Xc);
      const Eigen::Matrix<double, 2, 6> Jc = Jproj * dXc_dxi;
      const Eigen::Matrix<double, 2, 3> Jp = Jproj * dXc_dX;
      const double w = HuberWeight(e.norm(), config.ba_huber_px);
      Matrix6d Hc = w * Jc.transpose() * Jc;
      Vector6d gc = w * Jc.transpose() * e;
      Matrix63 Wcp = w * Jc.transpose() * Jp;
      N.V[p] += w * Jp.transpose() * Jp;
      N.gp[p] += w * Jp.transpose() * e;

      // depth residual: the camera-frame z of the point against the measured depth
      if (r.depth_sigma > 0) {
        const double d = (Xc.z() - r.depth) / r.depth_sigma;
        const Eigen::Matrix<double, 1, 6> Jcd = dXc_dxi.row(2) / r.depth_sigma;
        const Eigen::Matrix<double, 1, 3> Jpd = dXc_dX.row(2) / r.depth_sigma;
        const double wd = HuberWeight(std::abs(d), config.ba_huber_depth);
        Hc += wd * Jcd.transpose() * Jcd;
        gc += wd * Jcd.transpose() * d;
        Wcp += wd * Jcd.transpose() * Jpd;
        N.V[p] += wd * Jpd.transpose() * Jpd;
        N.gp[p] += wd * Jpd.transpose() * d;
      }
      if (cam.variable >= 0) {
        N.Hcc.block<6, 6>(6 * cam.variable, 6 * cam.variable) += Hc;
        N.gc.segment<6>(6 * cam.variable) += gc;
        N.W[p].emplace_back(cam.variable, Wcp);
      }
    }
  }
  return N;
}

// Damped step by the Schur complement: S = Hcc - W V^-1 W^T, S dc = -gc + W V^-1 gp, dp = V^-1 (-gp - W^T dc).
bool SolveStep(const NormalEquations &N, double lambda, Eigen::VectorXd &dc, std::vector<Eigen::Vector3d> &dp) {
  const int n = int(N.gc.size());
  const size_t num_points = N.V.size();
  Eigen::MatrixXd S = N.Hcc;
  Eigen::VectorXd rhs = -N.gc;
  for (int i = 0; i < n; ++i) S(i, i) += lambda * std::max(N.Hcc(i, i), 1e-6);
  std::vector<Eigen::Matrix3d> V_inv(num_points, Eigen::Matrix3d::Zero());
  for (size_t p = 0; p < num_points; ++p) {
    Eigen::Matrix3d V = N.V[p];
    for (int i = 0; i < 3; ++i) V(i, i) += lambda * std::max(N.V[p](i, i), 1e-6);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(V);
    const Eigen::Vector3d ev = eigen.eigenvalues();
    if (eigen.info() != Eigen::Success || !(ev(0) > 1e-12 * std::max(ev(2), 1e-300))) continue;  // point held
    V_inv[p] = eigen.eigenvectors() * ev.cwiseInverse().asDiagonal() * eigen.eigenvectors().transpose();
    for (const auto &[ci, Wi] : N.W[p]) {
      const Matrix63 WV = Wi * V_inv[p];
      rhs.segment<6>(6 * ci) += WV * N.gp[p];
      for (const auto &[cj, Wj] : N.W[p]) S.block<6, 6>(6 * ci, 6 * cj) -= WV * Wj.transpose();
    }
  }
  dc = n > 0 ? Eigen::VectorXd(S.ldlt().solve(rhs)) : Eigen::VectorXd();
  if (!dc.allFinite()) return false;
  dp.assign(num_points, Eigen::Vector3d::Zero());
  for (size_t p = 0; p < num_points; ++p) {
    Eigen::Vector3d r = -N.gp[p];
    for (const auto &[ci, Wi] : N.W[p]) r -= Wi.transpose() * dc.segment<6>(6 * ci);
    dp[p] = V_inv[p] * r;
  }
  return true;
}

// Builds the problem: points seen by the window, every keyframe observing them, the fixed keyframes.
Problem BuildProblem(const Map &map, const std::vector<int> &window, const Config &config) {
  Problem P;
  const std::set<int> in_window(window.begin(), window.end());
  std::set<int> point_ids;
  for (int k : window)
    for (int point : map.keyframes[k].map_point)
      if (point >= 0) point_ids.insert(point);

  std::map<int, int> camera_index;  // keyframe id -> camera index
  auto add_camera = [&](int keyframe) {
    auto it = camera_index.find(keyframe);
    if (it != camera_index.end()) return it->second;
    P.cameras.push_back({keyframe, Inverse(map.keyframes[keyframe].Twc), -1});
    return camera_index[keyframe] = int(P.cameras.size()) - 1;
  };
  for (int k : window) add_camera(k);

  for (int id : point_ids) {
    const MapPoint &mp = map.map_points[id];
    if (mp.observations.size() < 2) continue;
    Point3 point{id, mp.position, {}};
    for (const Observation &o : mp.observations) {
      const KeyFrame &kf = map.keyframes[o.keyframe];
      const Pose Tcw = Inverse(kf.Twc);
      if (!((Tcw.R * mp.position + Tcw.t).z() > kMinDepth)) continue;  // cannot be linearised; removed later
      Residual r;
      r.camera = add_camera(o.keyframe);
      r.point = int(P.points.size());
      r.uv = kf.frame.Pixel(o.keypoint);
      r.depth = kf.frame.depth[o.keypoint];
      r.depth_sigma = r.depth > 0 ? DepthSigma(r.depth, config) : 0;
      point.observations.push_back(int(P.residuals.size()));
      P.residuals.push_back(r);
    }
    if (!point.observations.empty()) P.points.push_back(point);
  }

  // Free cameras: window keyframes except keyframe 0. Keyframes outside the window stay fixed.
  bool any_fixed = false;
  for (Camera6 &c : P.cameras) {
    if (in_window.count(c.keyframe) && c.keyframe != 0) c.variable = P.num_free++;
    else any_fixed = true;
  }
  if (!any_fixed && !P.cameras.empty()) {  // fix the oldest window keyframe to remove the gauge freedom
    P.num_free = 0;
    for (size_t i = 0; i < P.cameras.size(); ++i) P.cameras[i].variable = i == 0 ? -1 : P.num_free++;
  }
  return P;
}

// Removes observations whose reprojection or depth error is an outlier; points left with < 2 observations die.
int RemoveOutliers(Map &map, const std::set<int> &points, const Camera &camera, const Config &config) {
  int removed = 0;
  for (int id : points) {
    if (map.map_points[id].bad) continue;
    std::vector<int> outlier_keyframes;
    for (const Observation &o : map.map_points[id].observations) {
      const KeyFrame &kf = map.keyframes[o.keyframe];
      const Pose Tcw = Inverse(kf.Twc);
      const Eigen::Vector3d Xc = Tcw.R * map.map_points[id].position + Tcw.t;
      bool outlier = !(Xc.z() > kMinDepth) || !((camera.Project(Xc) - kf.frame.Pixel(o.keypoint)).squaredNorm() <=
                                                 config.ba_outlier_chi2);
      const double z = kf.frame.depth[o.keypoint];
      if (!outlier && z > 0) {
        const double d = (Xc.z() - z) / DepthSigma(z, config);
        outlier = d * d > config.ba_depth_outlier_chi2;
      }
      if (outlier) outlier_keyframes.push_back(o.keyframe);
    }
    for (int k : outlier_keyframes) map.RemoveObservation(id, k), ++removed;
    if (map.map_points[id].observations.size() < 2) map.MarkMapPointBad(id);
  }
  return removed;
}

}  // namespace

double DepthSigma(double z, const Config &config) {
  const double dz = z - config.depth_noise_z0;
  return config.depth_noise_a + config.depth_noise_b * dz * dz;
}

BundleAdjustmentReport BundleAdjustment(Map &map, const std::vector<int> &window, const Camera &camera,
                                        const Config &config) {
  BundleAdjustmentReport report;
  Problem P = BuildProblem(map, window, config);
  // A keyframe is moved only if its observations in the problem constrain its pose (the PnP uncertainty test).
  // Others, e.g. keyframes tracked by the joint fallback with few or only distant map points, keep their tracked
  // pose: the 2D-2D constraints that fixed it are not part of bundle adjustment.
  std::vector<std::vector<Eigen::Vector3d>> seen(P.cameras.size());
  for (const Residual &r : P.residuals) seen[r.camera].push_back(P.points[r.point].position);
  P.num_free = 0;
  for (size_t i = 0; i < P.cameras.size(); ++i)
    if (P.cameras[i].variable >= 0)
      P.cameras[i].variable = PoseWellConstrained(seen[i], P.cameras[i].Tcw, camera, config.pnp) ? P.num_free++ : -1;
  double cost, squared_px;
  if (P.points.empty() || !TotalCost(P, camera, config, cost, squared_px)) return report;
  report.ran = true;
  report.initial_rms_px = report.final_rms_px = std::sqrt(squared_px / P.residuals.size());
  const double initial_cost = cost;

  double lambda = 1e-4;
  for (int iteration = 0; iteration < config.ba_max_iterations; ++iteration) {
    ++report.iterations;
    const NormalEquations N = Linearise(P, camera, config);
    bool accepted = false, converged = false;
    while (!accepted) {
      Eigen::VectorXd dc;
      std::vector<Eigen::Vector3d> dp;
      Problem trial = P;
      double trial_cost = 0, trial_squared = 0;
      bool valid = SolveStep(N, lambda, dc, dp);
      if (valid) {
        double step = dc.squaredNorm();
        for (const Eigen::Vector3d &d : dp) step += d.squaredNorm();
        if (std::sqrt(step) < 1e-10) {
          converged = true;
          break;
        }
        for (Camera6 &c : trial.cameras)
          if (c.variable >= 0) c.Tcw = LeftUpdate(c.Tcw, dc.segment<6>(6 * c.variable));
        for (size_t p = 0; p < trial.points.size(); ++p) trial.points[p].position += dp[p];
        valid = TotalCost(trial, camera, config, trial_cost, trial_squared);
      }
      if (valid && trial_cost < cost) {
        const double relative_decrease = (cost - trial_cost) / std::max(cost, 1e-300);
        P = std::move(trial);
        cost = trial_cost;
        squared_px = trial_squared;
        lambda = std::max(lambda / 10.0, 1e-12);
        accepted = true;
        converged = relative_decrease < 1e-6;
      } else {
        lambda *= 10.0;
        if (lambda > 1e10) {
          converged = true;
          break;
        }
      }
    }
    if (converged) break;
  }
  report.final_rms_px = std::sqrt(squared_px / P.residuals.size());

  if (cost < initial_cost) {  // write back only a real improvement
    for (const Camera6 &c : P.cameras)
      if (c.variable >= 0) map.keyframes[c.keyframe].Twc = Inverse(c.Tcw);
    for (const Point3 &p : P.points) map.map_points[p.id].position = p.position;
  }
  std::set<int> points;
  for (const Point3 &p : P.points) points.insert(p.id);
  report.outliers_removed = RemoveOutliers(map, points, camera, config);
  return report;
}

}  // namespace slam
