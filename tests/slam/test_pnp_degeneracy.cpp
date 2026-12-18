// PnP on planar, near-planar, non-planar and genuinely degenerate synthetic scenes (EstimatePosePnP, the SLAM
// tracking / loop-verification path). Ground truth is used only to score the estimates.
//
// Findings these tests lock in (2026-12 Phase 2 audit):
//   * Planar structure is NOT degenerate for PnP with known 3D points: the Gauss-Newton pose covariance on a plane
//     is as small as on a box. Planar scenes must therefore be accepted, not rejected.
//   * The 12-parameter DLT used to seed RANSAC is ill-posed on a plane (4-dimensional null space), so its model is
//     poor; one refine + re-select round then keeps only part of the true inliers and the refinement converges on a
//     truncated set. Iterating refine + re-select to a fixed point (reselect_max_rounds) removes that failure.
//   * The DLT null-space ratio sigma12/sigma11 tracks planarity, not pose reliability (a collinear structure scores
//     lower than a good plane), so it is not used for rejection. The predicted pose sigma is.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "check.hpp"
#include "pnp.hpp"
#include "slam/slam/loop_closure.hpp"
#include "slam/slam/se3.hpp"
#include "slam/slam/tracking.hpp"

using namespace scratch;

namespace {

const Intrinsics kK{517.3, 516.5, 318.6, 255.3};

double SigmaZ(double z) { return 0.0012 + 0.0019 * (z - 0.4) * (z - 0.4); }

struct Problem {
  Pose T;  // true X_b = R X_a + t
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> uv;
};

// scene: "plane" (thickness thick_m along the normal), "box" (depth 1-3 m), "line" (collinear, 1 cm scatter)
Problem Make(const std::string &scene, double thick_m, double outlier_frac, double pix, int n, unsigned seed) {
  Problem P;
  std::mt19937 rng(seed);
  std::normal_distribution<double> N(0, 1);
  std::uniform_real_distribution<double> U(0, 1);
  Vector6d xi;
  for (int i = 0; i < 6; ++i) xi(i) = 0.03 * N(rng);
  P.T = ExpSE3(xi);
  const Eigen::Vector3d nrm = ExpSO3(Eigen::Vector3d(0.17, 0.61, 0)) * Eigen::Vector3d(0, 0, 1);
  const Eigen::Vector3d ldir = Eigen::Vector3d(1, 0.3, 0.4).normalized();
  int guard = 0;
  while (static_cast<int>(P.X.size()) < n && ++guard < 100000) {
    Eigen::Vector3d Xt;
    if (scene == "line") {
      Xt = Eigen::Vector3d(0, 0, 1.5) + (U(rng) - 0.5) * 1.2 * ldir + 0.01 * Eigen::Vector3d(N(rng), N(rng), N(rng));
    } else {
      const double u = 20 + 600 * U(rng), v = 20 + 440 * U(rng);
      const Eigen::Vector3d ray((u - kK.cx) / kK.fx, (v - kK.cy) / kK.fy, 1);
      const double z = scene == "box" ? 1.0 + 2.0 * U(rng)
                                      : (nrm.dot(Eigen::Vector3d(0, 0, 1.5)) + (U(rng) - 0.5) * thick_m) / nrm.dot(ray);
      Xt = z * ray;
    }
    if (!(Xt.z() > 0.5 && Xt.z() < 4.0)) continue;
    const double ua = kK.fx * Xt.x() / Xt.z() + kK.cx, va = kK.fy * Xt.y() / Xt.z() + kK.cy;
    if (ua < 0 || va < 0 || ua >= 640 || va >= 480) continue;
    double zb = 0;
    Eigen::Vector2d q = projectPoint(Xt, P.T.R, P.T.t, kK, &zb);
    if (zb <= 0.1 || q.x() < 0 || q.y() < 0 || q.x() >= 640 || q.y() >= 480) continue;
    // measured 3D point: depth noise (Kinect axial model) and pixel noise in frame a; pixel noise in frame b
    const double zm = Xt.z() + SigmaZ(Xt.z()) * N(rng);
    const Eigen::Vector3d raym((ua + pix * N(rng) - kK.cx) / kK.fx, (va + pix * N(rng) - kK.cy) / kK.fy, 1);
    q += pix * Eigen::Vector2d(N(rng), N(rng));
    if (U(rng) < outlier_frac) q = Eigen::Vector2d(640 * U(rng), 480 * U(rng));
    P.X.push_back(zm * raym);
    P.uv.push_back(q);
  }
  return P;
}

struct Stats {
  int trials = 0, ok = 0, poorly_constrained = 0;
  std::vector<double> rot_deg, trans_mm, nsr, std_t_mm;
  double max(const std::vector<double> &v) const { return v.empty() ? 0 : *std::max_element(v.begin(), v.end()); }
  double p95(std::vector<double> v) const {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(0.95 * v.size()))];
  }
};

Stats Run(const std::string &scene, double thick, double out, double pix, int n, const PipelineParams &pp,
          int trials = 60) {
  Stats s;
  for (int tr = 0; tr < trials; ++tr) {
    const Problem P = Make(scene, thick, out, pix, n, 1000u * tr + 7u);
    const PnPEstimate e = EstimatePosePnP(P.X, P.uv, kK, pp);
    ++s.trials;
    s.poorly_constrained += e.poorly_constrained;
    if (!e.ok) continue;
    ++s.ok;
    s.rot_deg.push_back(LogSO3(e.T.R * P.T.R.transpose()).norm() * 180 / M_PI);
    s.trans_mm.push_back(1e3 * (e.T.t - P.T.t).norm());
    s.std_t_mm.push_back(1e3 * e.pose_std_t_m);
    std::vector<Eigen::Vector3d> Xi;
    std::vector<Eigen::Vector2d> ui;
    for (size_t k = 0; k < P.X.size(); ++k)
      if (e.mask[k]) Xi.push_back(P.X[k]), ui.push_back(P.uv[k]);
    if (Xi.size() >= 6) s.nsr.push_back(solvePnPDLT(Xi, ui, kK).nullspace_ratio);
  }
  return s;
}

void Print(const char *tag, const Stats &s) {
  std::printf("    %-34s ok %d/%d (poorly constrained %d)  rot p95 %.3f deg  trans p95 %.2f mm  pred sigma_t p95 %.2f mm"
              "  DLT nullspace ratio p95 %.3f\n",
              tag, s.ok, s.trials, s.poorly_constrained, s.p95(s.rot_deg), s.p95(s.trans_mm), s.p95(s.std_t_mm),
              s.p95(s.nsr));
}

}  // namespace

int main() {
  const SlamParams sp;  // SLAM defaults
  PipelineParams one = sp.pipeline;
  one.reselect_max_rounds = 1;
  one.pnp_max_pose_std_t_m = one.pnp_max_pose_std_r_deg = 0;
  PipelineParams iter = one;
  iter.reselect_max_rounds = 10;

  std::printf("1. planar scene, 1 px noise, 30%% outliers: single vs iterated re-selection\n");
  {
    const Stats a = Run("plane", 0.0, 0.3, 1.0, 200, one), b = Run("plane", 0.0, 0.3, 1.0, 200, iter);
    Print("single re-selection", a);
    Print("iterated re-selection", b);
    // Known limitation: on an EXACTLY planar scene with 30% outliers the 6-point DLT minimal solver of RANSAC
    // often finds no model with >= 6 inliers at 3 px (the DLT is ill-posed on a plane); those trials fail
    // explicitly. Fixing it needs a planar minimal solver inside RansacPnP (shared with odometry).
    CHECK(b.ok >= 0.75 * b.trials, "iterated: >= 75%% of exactly-planar 30%%-outlier trials succeed (%d/%d)", b.ok,
          b.trials);
    // Without the pose-sigma test a few 11-12 inlier garbage poses are still accepted here (max error printed);
    // section 4 checks that the SLAM defaults reject them.
    std::printf("    iterated, no pose-sigma test: max error %.2f deg, %.1f mm\n", b.max(b.rot_deg), b.max(b.trans_mm));
    CHECK(b.p95(b.rot_deg) < 0.5 && b.p95(b.trans_mm) < 15, "iterated: planar p95 error %.3f deg / %.2f mm",
          b.p95(b.rot_deg), b.p95(b.trans_mm));
    CHECK(a.p95(a.trans_mm) > 3 * b.p95(b.trans_mm), "single re-selection is much worse on the plane (%.1f vs %.1f mm)",
          a.p95(a.trans_mm), b.p95(b.trans_mm));
  }

  std::printf("2. near-planar (2 cm, 5 cm) and non-planar scenes: iterated re-selection is not worse\n");
  for (double thick : {0.02, 0.05}) {
    const Stats a = Run("plane", thick, 0.3, 1.0, 200, one), b = Run("plane", thick, 0.3, 1.0, 200, iter);
    Print(thick < 0.03 ? "near-planar 2 cm, single" : "near-planar 5 cm, single", a);
    Print(thick < 0.03 ? "near-planar 2 cm, iterated" : "near-planar 5 cm, iterated", b);
    CHECK(b.ok == b.trials && b.p95(b.trans_mm) <= a.p95(a.trans_mm) * 1.05 + 0.1,
          "iterated not worse at %.0f cm (%.2f vs %.2f mm)", 100 * thick, b.p95(b.trans_mm), a.p95(a.trans_mm));
  }
  {
    const Stats a = Run("box", 0, 0.3, 1.0, 200, one), b = Run("box", 0, 0.3, 1.0, 200, iter);
    Print("box, single", a);
    Print("box, iterated", b);
    CHECK(b.ok == b.trials && a.ok == a.trials, "non-planar: every trial succeeds");
    CHECK(b.p95(b.trans_mm) <= a.p95(a.trans_mm) * 1.1 + 0.1 && b.p95(b.rot_deg) <= a.p95(a.rot_deg) * 1.1 + 0.005,
          "non-planar: iterated within 10%% of single (%.2f vs %.2f mm)", b.p95(b.trans_mm), a.p95(a.trans_mm));
  }

  std::printf("3. the DLT null-space ratio measures planarity, not reliability\n");
  {
    const Stats plane = Run("plane", 0.0, 0.0, 1.0, 200, iter), box = Run("box", 0, 0.0, 1.0, 200, iter),
                line = Run("line", 0, 0.0, 1.0, 200, iter);
    Print("plane", plane);
    Print("box", box);
    Print("line (degenerate)", line);
    std::vector<double> pn = plane.nsr, ln = line.nsr;
    std::sort(pn.begin(), pn.end());
    std::sort(ln.begin(), ln.end());
    CHECK(pn[pn.size() / 2] > ln[ln.size() / 2],
          "median ratio of a good plane (%.3f) exceeds that of a degenerate line (%.3f): unusable as a rejection rule",
          pn[pn.size() / 2], ln[ln.size() / 2]);
    CHECK(plane.p95(plane.std_t_mm) < 0.2 * line.p95(line.std_t_mm) || line.p95(line.std_t_mm) > 10,
          "predicted pose sigma separates them (plane p95 %.2f mm, line p95 %.2f mm)", plane.p95(plane.std_t_mm),
          line.p95(line.std_t_mm));
  }

  std::printf("4. pose-sigma rejection (SLAM defaults): degenerate rejected, planar and non-planar accepted\n");
  {
    const PipelineParams def = sp.pipeline;
    CHECK(def.reselect_max_rounds > 1 && def.pnp_max_pose_std_t_m > 0 && def.pnp_max_pose_std_r_deg > 0,
          "SLAM defaults enable iterated re-selection and the pose-sigma test");
    for (double out : {0.0, 0.3}) {
      const Stats plane = Run("plane", 0.0, out, 1.0, 200, def), box = Run("box", 0, out, 1.0, 200, def),
                  line = Run("line", 0, out, 1.0, 200, def);
      Print(out > 0 ? "plane, 30% outliers" : "plane", plane);
      Print(out > 0 ? "box, 30% outliers" : "box", box);
      Print(out > 0 ? "line, 30% outliers" : "line", line);
      CHECK(box.poorly_constrained == 0 && box.ok == box.trials, "non-planar poses never rejected (outliers %.0f%%)",
            100 * out);
      if (out == 0)
        CHECK(plane.poorly_constrained == 0 && plane.ok == plane.trials, "outlier-free planar poses never rejected");
      CHECK(plane.max(plane.rot_deg) < 1.0 && plane.max(plane.trans_mm) < 25,
            "every accepted planar pose is accurate (max %.3f deg, %.2f mm)", plane.max(plane.rot_deg),
            plane.max(plane.trans_mm));
      CHECK(line.trials - line.ok >= 0.8 * line.trials && line.poorly_constrained >= 0.6 * line.trials,
            "collinear structure: >= 80%% rejected (%d/%d), mostly by the pose-sigma test (%d)", line.trials - line.ok,
            line.trials, line.poorly_constrained);
    }
  }

  std::printf("5. unsuccessful RANSAC outcomes keep their own failure reason\n");
  {
    const PipelineParams def = sp.pipeline;
    Problem P = Make("box", 0, 0.0, 1.0, 5, 3);
    PnPEstimate e = EstimatePosePnP(P.X, P.uv, kK, def);
    CHECK(!e.ok && !e.poorly_constrained && !e.reason.empty(), "5 points: fails (%s), not flagged", e.reason.c_str());
    P = Make("box", 0, 1.0, 1.0, 200, 4);  // every correspondence random
    e = EstimatePosePnP(P.X, P.uv, kK, def);
    std::printf("    all outliers: ok=%d inliers=%d reason '%s'\n", e.ok, e.inliers, e.reason.c_str());
    CHECK(!e.ok || e.inliers < 20, "all-outlier input does not produce a well-supported pose");
  }

  std::printf("6. PnPPoseStd: closed-form check against the covariance of repeated noisy solves\n");
  {
    // Fix structure and pose; resample only the pixel noise; compare predicted and empirical translation spread.
    const Problem base = Make("box", 0, 0.0, 0.0, 200, 11);
    std::mt19937 rng(5);
    std::normal_distribution<double> N(0, 1);
    std::vector<Eigen::Vector3d> dt;
    for (int r = 0; r < 200; ++r) {
      std::vector<Eigen::Vector2d> uv = base.uv;
      for (auto &q : uv) q += Eigen::Vector2d(N(rng), N(rng));
      const PnPEstimate e = EstimatePosePnP(base.X, uv, kK, iter);
      if (e.ok) dt.push_back(e.T.t - base.T.t);
    }
    Eigen::Vector3d m = Eigen::Vector3d::Zero();
    for (auto &d : dt) m += d;
    m /= dt.size();
    Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
    for (auto &d : dt) C += (d - m) * (d - m).transpose();
    C /= dt.size() - 1;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(C);
    const double emp = std::sqrt(es.eigenvalues()(2));
    double st = 0, sr = 0;
    PnPPoseStd(base.X, base.uv, std::vector<bool>(base.X.size(), true), kK, base.T, 1.0, &st, &sr);
    std::printf("    worst-direction translation sigma: predicted %.3f mm, empirical %.3f mm (%zu solves)\n", 1e3 * st,
                1e3 * emp, dt.size());
    CHECK(emp > 0.7 * st && emp < 1.4 * st, "predicted sigma matches the empirical spread within 30-40%%");
  }

  return scratch_test::Finish("test_pnp_degeneracy");
}
