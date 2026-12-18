// Local bundle adjustment (Eigen rewrite of the original Schur-complement / Levenberg-Marquardt design).
//
// Variables: Tcw (world -> camera) of every free window keyframe, left perturbation xi = (rho, phi):
//   R <- Exp(phi) R, t <- Exp(phi) t + rho, so for Xc = R Xw + t:  dXc/dxi = [ I | -[Xc]x ],  dXc/dXw = R.
// Residuals: whitened reprojection (undistorted pixel, pinhole K) and optional whitened depth, both Huber (IRLS).
// Linear system: point blocks (3x3) eliminated by the Schur complement, reduced camera system solved densely.

#include "slam/slam/bundle_adjustment.hpp"

#include <algorithm>
#include <functional>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <utility>

#include <Eigen/Dense>

#include "accumulate.hpp"
#include "slam/slam/se3.hpp"

namespace scratch {
namespace {

using Mat63 = Eigen::Matrix<double, 6, 3>;
using Mat66 = Eigen::Matrix<double, 6, 6>;

constexpr double kMinDepth = 1e-6;

struct Cam {
  KeyframeId id = -1;
  Pose Tcw;
  int var = -1;  // index among free cameras, -1 = fixed
};

struct Obs {
  int cam = -1, point = -1;
  KeyframeId kf = -1;
  Eigen::Vector2d uv;
  double z_meas = 0, sigma_z = 0;  // sigma_z > 0 iff a depth residual is used
};

struct Point {
  LandmarkId id = -1;
  Eigen::Vector3d Xw;
  std::vector<int> obs;
};

// Huber: rho(s) for squared whitened error s, and IRLS weight.
double HuberRho(double s, double h) {
  if (s <= h * h) return s;
  return 2.0 * h * std::sqrt(s) - h * h;
}
double HuberWeight(double e, double h) { return e <= h ? 1.0 : h / e; }

struct CostResult {
  double cost = 0, sq_px = 0;
  double chi2_px = 0, chi2_z = 0;  // non-robust whitened sums (diagnostics only; not the objective)
  int n_px = 0, n_z = 0;
  bool valid = true;  // false if non-finite or a point behind an observing camera
};

CostResult Evaluate(const std::vector<Cam> &cams, const std::vector<Point> &pts, const std::vector<Obs> &obs,
                    const Intrinsics &K, const BundleAdjustmentOptions &opt) {
  CostResult c;
  for (const Obs &o : obs) {
    const Pose &T = cams[o.cam].Tcw;
    const Eigen::Vector3d Xc = T.R * pts[o.point].Xw + T.t;
    if (!Xc.allFinite() || Xc.z() <= kMinDepth) {
      c.valid = false;
      c.cost = std::numeric_limits<double>::infinity();
      return c;
    }
    const Eigen::Vector2d d = projectPoint(pts[o.point].Xw, T.R, T.t, K) - o.uv;
    c.sq_px += d.squaredNorm();
    ++c.n_px;
    c.chi2_px += (d / opt.sigma_px).squaredNorm();
    c.cost += HuberRho((d / opt.sigma_px).squaredNorm(), opt.huber_px);
    if (o.sigma_z > 0) {
      const double r = (Xc.z() - o.z_meas) / o.sigma_z;
      c.chi2_z += r * r;
      ++c.n_z;
      c.cost += HuberRho(r * r, opt.huber_depth);
    }
  }
  if (!std::isfinite(c.cost)) c.valid = false;
  return c;
}

}  // namespace

double DepthResidualSigma(double z, double grad, const BundleAdjustmentOptions &opt) {
  if (!(z > 0) || !std::isfinite(z)) return 0;
  double s = opt.depth_noise_model == DepthNoiseModel::kKinectAxial
                 ? opt.kinect_a + opt.kinect_b * (z - opt.kinect_z0) * (z - opt.kinect_z0)
                 : opt.depth_sigma_coeff * z * z;
  if (opt.depth_gradient_noise && std::isfinite(grad) && grad >= 0) s = std::hypot(s, opt.sigma_px * grad);
  return s > 0 && std::isfinite(s) ? s : 0;
}

namespace detail {
BaObservationLinearisation LineariseObservation(const Pose &Tcw, const Eigen::Vector3d &Xw, const Eigen::Vector2d &uv,
                                                double z_meas, double sigma_z, const Intrinsics &K, double sigma_px) {
  BaObservationLinearisation l;
  const Eigen::Vector3d Xc = Tcw.R * Xw + Tcw.t;
  const double x = Xc.x(), y = Xc.y(), z = Xc.z(), iz = 1.0 / z;
  Eigen::Matrix<double, 3, 6> dXc_dxi;
  dXc_dxi.leftCols<3>().setIdentity();
  dXc_dxi.rightCols<3>() = -Skew(Xc);
  const Eigen::Matrix3d &dXc_dX = Tcw.R;
  Eigen::Matrix<double, 2, 3> Jproj;
  Jproj << K.fx * iz, 0, -K.fx * x * iz * iz, 0, K.fy * iz, -K.fy * y * iz * iz;
  Jproj /= sigma_px;
  l.r_px = (Eigen::Vector2d(K.fx * x * iz + K.cx, K.fy * y * iz + K.cy) - uv) / sigma_px;
  l.J_cam_px = Jproj * dXc_dxi;
  l.J_point_px = Jproj * dXc_dX;
  if (sigma_z > 0) {
    l.has_depth = true;
    l.r_depth = (z - z_meas) / sigma_z;
    l.J_cam_depth = dXc_dxi.row(2) / sigma_z;
    l.J_point_depth = dXc_dX.row(2) / sigma_z;
  }
  return l;
}
}  // namespace detail

namespace {

// Linearised normal equations at the current state (undamped).
struct Normal {
  Eigen::MatrixXd Hcc;
  Eigen::VectorXd gc;
  std::vector<Eigen::Matrix3d> V;
  std::vector<Eigen::Vector3d> gp;
  std::vector<std::vector<std::pair<int, Mat63>>> W;  // per point: (camera var, W block), increasing var
};

Normal Linearise(const std::vector<Cam> &cams, const std::vector<Point> &pts, const std::vector<Obs> &obs,
                 int n_var, const Intrinsics &K, const BundleAdjustmentOptions &opt) {
  Normal N;
  N.Hcc = Eigen::MatrixXd::Zero(6 * n_var, 6 * n_var);
  N.gc = Eigen::VectorXd::Zero(6 * n_var);
  N.V.assign(pts.size(), Eigen::Matrix3d::Zero());
  N.gp.assign(pts.size(), Eigen::Vector3d::Zero());
  N.W.resize(pts.size());
  for (size_t p = 0; p < pts.size(); ++p) {
    for (int oi : pts[p].obs) {
      const Obs &o = obs[oi];
      const Cam &cam = cams[o.cam];
      const detail::BaObservationLinearisation l =
          detail::LineariseObservation(cam.Tcw, pts[p].Xw, o.uv, o.z_meas, o.sigma_z, K, opt.sigma_px);
      const Eigen::Vector2d &r = l.r_px;
      const double w = HuberWeight(r.norm(), opt.huber_px);
      const Eigen::Matrix<double, 2, 6> &Jc = l.J_cam_px;
      const Eigen::Matrix<double, 2, 3> &Jp = l.J_point_px;
      Mat66 Hc = w * Jc.transpose() * Jc;
      Eigen::Matrix<double, 6, 1> gcl = w * Jc.transpose() * r;
      Mat63 Wl = w * Jc.transpose() * Jp;
      N.V[p] += w * Jp.transpose() * Jp;
      N.gp[p] += w * Jp.transpose() * r;
      if (l.has_depth) {
        const double rd = l.r_depth;
        const double wd = HuberWeight(std::abs(rd), opt.huber_depth);
        const Eigen::Matrix<double, 1, 6> &Jcd = l.J_cam_depth;
        const Eigen::Matrix<double, 1, 3> &Jpd = l.J_point_depth;
        Hc += wd * Jcd.transpose() * Jcd;
        gcl += wd * Jcd.transpose() * rd;
        Wl += wd * Jcd.transpose() * Jpd;
        N.V[p] += wd * Jpd.transpose() * Jpd;
        N.gp[p] += wd * Jpd.transpose() * rd;
      }
      if (cam.var >= 0) {
        N.Hcc.block<6, 6>(6 * cam.var, 6 * cam.var) += Hc;
        N.gc.segment<6>(6 * cam.var) += gcl;
        N.W[p].emplace_back(cam.var, Wl);  // a keyframe observes a landmark at most once
      }
    }
    std::sort(N.W[p].begin(), N.W[p].end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  }
  return N;
}

// Damped Schur solve. Returns false if the reduced system could not be solved to a finite step.
bool SolveStep(const Normal &N, double lambda, int n_var, Eigen::VectorXd *dc, std::vector<Eigen::Vector3d> *dp,
               int *dropped) {
  const size_t np = N.V.size();
  Eigen::MatrixXd S = N.Hcc;
  Eigen::VectorXd rhs = -N.gc;
  for (int i = 0; i < 6 * n_var; ++i) S(i, i) += lambda * std::max(N.Hcc(i, i), 1e-6);
  std::vector<Eigen::Matrix3d> Vinv(np);
  std::vector<bool> use(np, false);
  for (size_t p = 0; p < np; ++p) {
    Eigen::Matrix3d Vd = N.V[p];
    for (int i = 0; i < 3; ++i) Vd(i, i) += lambda * std::max(N.V[p](i, i), 1e-6);
    if (!Vd.allFinite() || !N.gp[p].allFinite()) {
      ++*dropped;
      continue;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(Vd);
    const Eigen::Vector3d ev = es.eigenvalues();
    if (es.info() != Eigen::Success || !(ev(0) > 1e-12 * std::max(ev(2), 1e-300))) {
      ++*dropped;  // singular point block: point held fixed for this step
      continue;
    }
    Vinv[p] = es.eigenvectors() * ev.cwiseInverse().asDiagonal() * es.eigenvectors().transpose();
    use[p] = true;
    for (const auto &[ci, Wi] : N.W[p]) {
      const Mat63 WV = Wi * Vinv[p];
      rhs.segment<6>(6 * ci) += WV * N.gp[p];
      for (const auto &[cj, Wj] : N.W[p]) S.block<6, 6>(6 * ci, 6 * cj) -= WV * Wj.transpose();
    }
  }
  *dc = Eigen::VectorXd::Zero(6 * n_var);
  if (n_var > 0) {
    Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
    bool ok = false;
    if (ldlt.info() == Eigen::Success) {
      *dc = ldlt.solve(rhs);
      ok = dc->allFinite() && (S * *dc - rhs).norm() <= 1e-6 * std::max(rhs.norm(), 1e-12);
    }
    if (!ok) {
      *dc = Eigen::ColPivHouseholderQR<Eigen::MatrixXd>(S).solve(rhs);
      if (!dc->allFinite()) return false;
    }
  }
  dp->assign(np, Eigen::Vector3d::Zero());
  for (size_t p = 0; p < np; ++p) {
    if (!use[p]) continue;
    Eigen::Vector3d r = -N.gp[p];
    for (const auto &[ci, Wi] : N.W[p]) r -= Wi.transpose() * dc->segment<6>(6 * ci);
    (*dp)[p] = Vinv[p] * r;
    if (!(*dp)[p].allFinite()) return false;
  }
  return true;
}

}  // namespace

BundleAdjustmentReport LocalBundleAdjustment(Map &map, const std::vector<KeyframeId> &window,
                                             const std::vector<KeyframeId> &fixed_extra, const Intrinsics &K,
                                             const BundleAdjustmentOptions &opt) {
  BundleAdjustmentReport rep;
  auto good_kf = [&](KeyframeId k) { return k >= 0 && k < map.NumKeyframes() && !map.kf(k).bad && IsFinite(map.kf(k).Twc); };
  std::set<KeyframeId> win, fixed;
  for (KeyframeId k : window)
    if (good_kf(k)) win.insert(k);
  for (KeyframeId k : fixed_extra)
    if (good_kf(k)) fixed.insert(k);
  if (win.empty()) {
    rep.reason = "empty window";
    return rep;
  }

  // Landmarks observed by the window; included keyframes = window + every other observer (fixed rim).
  std::set<LandmarkId> lm_set;
  for (KeyframeId k : win)
    for (LandmarkId L : map.kf(k).landmark)
      if (L >= 0 && !map.lm(L).bad) lm_set.insert(L);

  std::vector<Cam> cams;
  std::map<KeyframeId, int> cam_of;
  auto cam_index = [&](KeyframeId k) {
    auto it = cam_of.find(k);
    if (it != cam_of.end()) return it->second;
    Cam c;
    c.id = k;
    c.Tcw = Inverse(map.kf(k).Twc);
    cams.push_back(c);
    return cam_of[k] = static_cast<int>(cams.size()) - 1;
  };

  std::vector<Point> pts;
  std::vector<Obs> obs;
  for (LandmarkId L : lm_set) {
    const Landmark &lm = map.lm(L);
    if (!lm.Xw.allFinite()) continue;
    std::vector<Obs> lo;
    for (const Observation &ob : lm.obs) {
      if (!good_kf(ob.kf)) continue;
      const Keyframe &kf = map.kf(ob.kf);
      Obs o;
      o.kf = ob.kf;
      if (!kf.uv.empty()) {
        o.uv = kf.uv[ob.kp];
      } else if (!K.HasDistortion()) {
        o.uv = Eigen::Vector2d(kf.features.keypoints[ob.kp].x, kf.features.keypoints[ob.kp].y);
      } else {
        continue;  // no undistorted pixel available
      }
      if (!o.uv.allFinite()) continue;
      // An observation already behind its camera cannot be linearised: left out (removed as outlier later).
      const Pose T = Inverse(kf.Twc);
      if (!((T.R * lm.Xw + T.t).z() > kMinDepth)) continue;
      if (opt.use_depth && !kf.depth.empty() && kf.depth[ob.kp] > 0 && std::isfinite(kf.depth[ob.kp])) {
        o.z_meas = kf.depth[ob.kp];
        o.sigma_z = DepthResidualSigma(o.z_meas, kf.depth_grad.size() == kf.depth.size() ? kf.depth_grad[ob.kp] : -1,
                                       opt);
      }
      lo.push_back(o);
    }
    bool seen_by_window = false;
    for (const Obs &o : lo) seen_by_window |= win.count(o.kf) > 0;
    if (!seen_by_window || static_cast<int>(lo.size()) < std::max(1, opt.min_observations_per_landmark)) continue;
    Point p;
    p.id = L;
    p.Xw = lm.Xw;
    for (Obs &o : lo) {
      o.cam = cam_index(o.kf);
      o.point = static_cast<int>(pts.size());
      p.obs.push_back(static_cast<int>(obs.size()));
      obs.push_back(o);
      if (o.sigma_z > 0) ++rep.depth_residuals;
    }
    pts.push_back(p);
  }
  // Window keyframes without any optimised landmark still count (they stay where they are).
  for (KeyframeId k : win) cam_index(k);

  // Connected components over included keyframes (union-find through shared landmarks).
  std::vector<int> parent(cams.size());
  for (size_t i = 0; i < cams.size(); ++i) parent[i] = static_cast<int>(i);
  std::function<int(int)> find = [&](int a) { return parent[a] == a ? a : parent[a] = find(parent[a]); };
  for (const Point &p : pts)
    for (size_t i = 1; i < p.obs.size(); ++i) {
      const int a = find(obs[p.obs[0]].cam), b = find(obs[p.obs[i]].cam);
      if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
  for (size_t i = 0; i < cams.size(); ++i)
    if (!win.count(cams[i].id)) fixed.insert(cams[i].id);  // rim
  std::map<int, KeyframeId> comp_gauge;  // root -> lowest window id (only components containing window kfs)
  std::set<int> anchored;
  for (size_t i = 0; i < cams.size(); ++i) {
    const int r = find(static_cast<int>(i));
    if (fixed.count(cams[i].id)) anchored.insert(r);
    if (win.count(cams[i].id)) {
      auto it = comp_gauge.find(r);
      if (it == comp_gauge.end() || cams[i].id < it->second) comp_gauge[r] = cams[i].id;
    }
  }
  rep.components = static_cast<int>(comp_gauge.size());
  for (const auto &[root, k] : comp_gauge)
    if (!anchored.count(root)) fixed.insert(k);

  int n_var = 0;
  for (Cam &c : cams) {
    if (fixed.count(c.id)) {
      ++rep.keyframes_fixed;
    } else {
      c.var = n_var++;
    }
  }
  rep.keyframes_optimised = n_var;
  rep.landmarks = static_cast<int>(pts.size());
  rep.observations = static_cast<int>(obs.size());
  if (pts.empty()) {
    rep.reason = "no landmarks to optimise";
    return rep;
  }
  rep.ran = true;

  CostResult cur = Evaluate(cams, pts, obs, K, opt);
  if (!cur.valid) {
    rep.ran = false;
    rep.reason = "initial cost not finite";
    return rep;
  }
  rep.initial_cost = rep.final_cost = cur.cost;
  rep.initial_rms_px = rep.final_rms_px = std::sqrt(cur.sq_px / std::max(1, cur.n_px));
  rep.initial_chi2_px = rep.final_chi2_px = cur.chi2_px;
  rep.initial_chi2_depth = rep.final_chi2_depth = cur.chi2_z;
  rep.initial_n_depth = rep.final_n_depth = cur.n_z;
  rep.cost_history.push_back(cur.cost);

  double lambda = opt.initial_lambda;
  rep.reason = "max iterations";
  for (int it = 0; it < opt.max_iterations; ++it) {
    ++rep.iterations;
    const Normal N = Linearise(cams, pts, obs, n_var, K, opt);
    bool accepted = false, stop = false;
    while (!accepted) {
      Eigen::VectorXd dc;
      std::vector<Eigen::Vector3d> dp;
      const bool solved = SolveStep(N, lambda, n_var, &dc, &dp, &rep.points_dropped_from_step);
      double step_norm = solved ? dc.squaredNorm() : 0;
      if (solved)
        for (const auto &d : dp) step_norm += d.squaredNorm();
      step_norm = std::sqrt(step_norm);
      if (solved && step_norm < opt.step_tol) {
        rep.converged = true, rep.reason = "step below tolerance", stop = true;
        break;
      }
      CostResult trial;
      trial.valid = false;
      std::vector<Cam> new_cams = cams;
      std::vector<Point> new_pts = pts;
      if (solved) {
        for (Cam &c : new_cams)
          if (c.var >= 0) c.Tcw = LeftUpdate(c.Tcw, dc.segment<6>(6 * c.var));
        for (size_t p = 0; p < pts.size(); ++p) new_pts[p].Xw += dp[p];
        trial = Evaluate(new_cams, new_pts, obs, K, opt);  // invalid if non-finite or behind a camera
      }
      if (trial.valid && trial.cost < cur.cost) {
        const double rel = (cur.cost - trial.cost) / std::max(cur.cost, 1e-300);
        cams.swap(new_cams);
        pts.swap(new_pts);
        cur = trial;
        rep.cost_history.push_back(cur.cost);
        ++rep.accepted_iterations;
        lambda = std::max(lambda / 10.0, 1e-12);
        accepted = true;
        if (rel < opt.rel_cost_tol) rep.converged = true, rep.reason = "relative cost change below tolerance", stop = true;
      } else {
        ++rep.rejected_steps;
        lambda *= 10.0;
        if (lambda > opt.max_lambda) {
          rep.converged = true, rep.reason = "lambda exceeded max_lambda (no further decrease)", stop = true;
          break;
        }
      }
    }
    if (stop) break;
  }
  rep.final_cost = cur.cost;
  rep.final_rms_px = std::sqrt(cur.sq_px / std::max(1, cur.n_px));
  rep.final_chi2_px = cur.chi2_px;
  rep.final_chi2_depth = cur.chi2_z;
  rep.final_n_depth = cur.n_z;

  // Write back only on a real (accepted) improvement; fixed keyframes are never written.
  if (rep.accepted_iterations > 0 && rep.final_cost <= rep.initial_cost) {
    for (const Cam &c : cams)
      if (c.var >= 0) map.kf(c.id).Twc = Inverse(c.Tcw);
    for (const Point &p : pts) map.lm(p.id).Xw = p.Xw;
  }

  if (opt.remove_outliers) {
    std::set<LandmarkId> touched;
    for (LandmarkId L : lm_set) {
      const Landmark &lm = map.lm(L);
      if (lm.bad) continue;
      std::vector<KeyframeId> remove;
      for (const Observation &ob : lm.obs) {
        if (!good_kf(ob.kf)) continue;
        const Keyframe &kf = map.kf(ob.kf);
        Eigen::Vector2d uv;
        if (!kf.uv.empty()) uv = kf.uv[ob.kp];
        else if (!K.HasDistortion()) uv = Eigen::Vector2d(kf.features.keypoints[ob.kp].x, kf.features.keypoints[ob.kp].y);
        else continue;
        const Pose T = Inverse(kf.Twc);
        double z = 0;
        const Eigen::Vector2d d = projectPoint(lm.Xw, T.R, T.t, K, &z) - uv;
        const double chi2 = (d / opt.sigma_px).squaredNorm();
        if (!(z > kMinDepth) || !(chi2 <= opt.outlier_chi2_px)) {
          remove.push_back(ob.kf);
        } else if (opt.depth_outlier_chi2 > 0 && opt.use_depth && !kf.depth.empty() && kf.depth[ob.kp] > 0 &&
                   std::isfinite(kf.depth[ob.kp])) {
          const double sz = DepthResidualSigma(
              kf.depth[ob.kp], kf.depth_grad.size() == kf.depth.size() ? kf.depth_grad[ob.kp] : -1, opt);
          const double rd = sz > 0 ? (z - kf.depth[ob.kp]) / sz : 0;
          if (rd * rd > opt.depth_outlier_chi2) remove.push_back(ob.kf), ++rep.depth_outliers_removed;
        }
      }
      for (KeyframeId k : remove) {
        map.RemoveObservation(L, k);
        ++rep.outliers_removed;
        touched.insert(L);
      }
    }
    for (LandmarkId L : touched)
      if (static_cast<int>(map.lm(L).obs.size()) < std::max(2, opt.min_observations_per_landmark)) map.MarkLandmarkBad(L);
  }
  return rep;
}
}  // namespace scratch
