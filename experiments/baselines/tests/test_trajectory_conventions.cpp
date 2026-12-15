// Non-destructive convention tests for the production pipeline (built standalone, no CMake change):
//   g++ -O2 -std=c++17 -I include/slam/pipeline -I include/slam $(pkg-config --cflags eigen3) \
//       experiments/baselines/tests/test_trajectory_conventions.cpp src/pipeline/{pnp,projection,ransac,essential,refine}.cpp \
//       -o experiments/baselines/runs/test_trajectory_conventions
// Covers: Inverse / Compose algebra (accumulate.hpp), identity motion, a known synthetic trajectory
// recovered by solvePnPDLT + RansacPnP + RefinePnP and accumulated with AccumulateTrajectory, failed-pair
// handling (previous pose held), the X_j = R X_i + t convention of PnP, and the GT relative-pose formula.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "accumulate.hpp"
#include "pnp.hpp"
#include "ransac.hpp"
#include "refine.hpp"

using namespace scratch;
static int fails = 0, checks = 0;
static void check(bool ok, const char *what, double v = NAN) {
  ++checks;
  if (!ok) ++fails;
  std::printf("%s  %s%s", ok ? "PASS" : "FAIL", what, std::isnan(v) ? "\n" : "");
  if (!std::isnan(v)) std::printf("  (%.3g)\n", v);
}
static Eigen::Matrix3d Rot(double ax, double ay, double az) {
  return (Eigen::AngleAxisd(az, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(ay, Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(ax, Eigen::Vector3d::UnitX())).toRotationMatrix();
}
static double RotErr(const Eigen::Matrix3d &A, const Eigen::Matrix3d &B) {
  return Eigen::AngleAxisd(A.transpose() * B).angle() * 180 / M_PI;
}
static Pose P(const Eigen::Matrix3d &R, const Eigen::Vector3d &t) { Pose p; p.R = R; p.t = t; return p; }

int main() {
  // 1. algebra
  Pose A = P(Rot(.1, -.2, .3), {.5, -1, 2}), B = P(Rot(-.3, .05, .2), {-.2, .3, .1});
  Pose I = Compose(A, Inverse(A));
  check((I.R - Eigen::Matrix3d::Identity()).norm() < 1e-12 && I.t.norm() < 1e-12, "A * A^-1 = identity");
  Eigen::Vector3d x(.3, .7, 1.9);
  check(((Compose(A, B).R * x + Compose(A, B).t) - (A.R * (B.R * x + B.t) + A.t)).norm() < 1e-12,
        "Compose(A,B) applies B first, then A");
  check((Inverse(Compose(A, B)).t - Compose(Inverse(B), Inverse(A)).t).norm() < 1e-12, "(AB)^-1 = B^-1 A^-1");

  // 2. a known camera trajectory T_wc[k] (camera -> world) observing a fixed world point cloud
  const Intrinsics K{517.3, 516.5, 318.6, 255.3};
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> U(-1, 1);
  std::vector<Eigen::Vector3d> Xw;
  for (int k = 0; k < 400; ++k) Xw.push_back({U(rng) * 1.2, U(rng) * .9, 2.0 + U(rng) * .6});
  std::vector<Pose> Twc;
  for (int k = 0; k < 12; ++k) Twc.push_back(P(Rot(.02 * k, -.015 * k, .01 * std::sin(k)), {.03 * k, -.01 * k, .02 * std::cos(k)}));
  std::vector<RelativeStep> steps;
  std::normal_distribution<double> px(0, .3);
  for (size_t k = 0; k + 1 < Twc.size(); ++k) {
    const Pose Tci = Inverse(Twc[k]), Tcj = Inverse(Twc[k + 1]);       // world -> camera
    std::vector<Eigen::Vector3d> Xi;  std::vector<Eigen::Vector2d> uv;  // 3D in camera i, pixels in camera j
    for (size_t n = 0; n < Xw.size(); ++n) {
      const Eigen::Vector3d xi = Tci.R * Xw[n] + Tci.t, xj = Tcj.R * Xw[n] + Tcj.t;
      Eigen::Vector2d p(K.fx * xj.x() / xj.z() + K.cx + px(rng), K.fy * xj.y() / xj.z() + K.cy + px(rng));
      if (n % 5 == 0) p += Eigen::Vector2d(40 + 60 * U(rng), -50 + 30 * U(rng));  // 20% gross outliers
      Xi.push_back(xi); uv.push_back(p);
    }
    RansacParams rp; rp.iterations = 400; rp.threshold_px = 3; rp.seed = 1 + k;
    const RansacPnPResult r = RansacPnP(Xi, uv, K, rp);
    const RefineResult f = RefinePnP(Xi, uv, r.inlier_mask, K, r.R, r.t, RefineParams{});
    const Pose G = Compose(Tcj, Twc[k]);  // T_{j<-i} = T_cw,j * T_wc,i  (= T_gt,j^-1 T_gt,i)
    if (k == 0) {
      check(r.ok && RotErr(G.R, f.R) < .1 && (G.t - f.t).norm() < 2e-3, "PnP returns T_{j<-i} (X_j = R X_i + t)", RotErr(G.R, f.R));
      const Pose Gwrong = Inverse(G);
      check((Gwrong.t - f.t).norm() > 10 * (G.t - f.t).norm(), "...and not its inverse T_{i<-j}");
    }
    RelativeStep s; s.accepted = r.ok && f.ok; s.T = P(f.R, f.t); steps.push_back(s);
  }
  AccumulatedTrajectory acc = AccumulateTrajectory(Twc[0], steps);
  double emax = 0;
  for (size_t k = 0; k < Twc.size(); ++k) emax = std::max(emax, (acc.Twc[k].t - Twc[k].t).norm());
  check(emax < 0.01, "accumulated trajectory matches the known T_wc (max position error, m)", emax);
  check((acc.Twc[0].t - Twc[0].t).norm() == 0 && acc.source[0] == "gt_anchor", "anchor T_wc[0] = given pose exactly");

  // 3. identity motion: identical observations -> R = I, t = 0, trajectory constant
  {
    const Pose Tc = Inverse(Twc[0]);
    std::vector<Eigen::Vector3d> Xi; std::vector<Eigen::Vector2d> uv;
    for (auto &X : Xw) { Eigen::Vector3d xc = Tc.R * X + Tc.t; Xi.push_back(xc);
      uv.push_back({K.fx * xc.x() / xc.z() + K.cx, K.fy * xc.y() / xc.z() + K.cy}); }
    const PnPResult r = solvePnPDLT(Xi, uv, K);
    check(r.ok && (r.R - Eigen::Matrix3d::Identity()).norm() < 1e-9 && r.t.norm() < 1e-9, "identity motion -> (I, 0)");
  }
  // 4. failed pair: previous pose held, later accepted steps continue from the held pose
  {
    std::vector<RelativeStep> s2 = steps;
    s2[4].accepted = false; s2[4].held_source = "held_previous_pose_pair_failed";
    s2[4].T = P(Rot(1, 1, 1), {9, 9, 9});  // garbage must never be read
    AccumulatedTrajectory a2 = AccumulateTrajectory(Twc[0], s2);
    check((a2.Twc[5].t - a2.Twc[4].t).norm() == 0 && a2.source[5] == "held_previous_pose_pair_failed",
          "failed pair: T_wc[k+1] = T_wc[k] (zero motion assumed)");
    const Pose d = Compose(Inverse(a2.Twc[5]), a2.Twc[6]), d0 = Compose(Inverse(acc.Twc[5]), acc.Twc[6]);
    check((d.t - d0.t).norm() < 1e-12, "steps after the failure are composed unchanged");
    double gap = (a2.Twc.back().t - acc.Twc.back().t).norm();
    check(gap > 0.01, "a held pose leaves a permanent offset (the missed motion is never recovered)", gap);
  }
  // 5. too few correspondences -> RANSAC reports failure instead of a pose
  {
    std::vector<Eigen::Vector3d> X(5, Eigen::Vector3d(0, 0, 2)); std::vector<Eigen::Vector2d> uv(5, Eigen::Vector2d(300, 200));
    check(!RansacPnP(X, uv, K, RansacParams{}).ok, "RansacPnP with 5 correspondences fails (minimal sample 6)");
  }
  std::printf("%d/%d checks passed\n", checks - fails, checks);
  return fails ? 1 : 0;
}
