// Local bundle adjustment (slam/slam/bundle_adjustment.hpp) on synthetic scenes with known ground truth.

#include <cmath>
#include <cstring>
#include <random>

#include "accumulate.hpp"
#include "check.hpp"
#include "refine.hpp"
#include "slam/slam/bundle_adjustment.hpp"
#include "slam/slam/se3.hpp"

using namespace scratch;

namespace {

const Intrinsics kK{525.0, 525.0, 319.5, 239.5};

struct Scene {
  Map map;
  std::vector<Pose> gt_Twc;
  std::vector<Eigen::Vector3d> gt_X;  // per landmark id
};

struct SceneSpec {
  int n_kf = 6, n_pts = 300;
  double baseline = 0.12;  // metres between consecutive keyframes (x direction)
  double pix_noise = 0.5;
  bool depth = true;
  double pose_noise_t = 0.02, pose_noise_deg = 1.0, point_noise = 0.02;
  std::vector<int> group;  // optional: keyframe group per kf; landmarks only seen inside their group
  double outlier_frac = 0;
  unsigned seed = 7;
  std::vector<int> unperturbed;  // keyframes left at ground truth
};

Pose Perturb(const Pose &T, double t_sigma, double deg, std::mt19937 &rng) {
  std::normal_distribution<double> n(0, 1);
  Eigen::Vector3d phi(n(rng), n(rng), n(rng)), dt(n(rng), n(rng), n(rng));
  phi = phi.normalized() * (deg * M_PI / 180.0);
  dt = dt.normalized() * t_sigma;
  return Pose{ExpSO3(phi) * T.R, T.t + dt};
}

// Keyframes along x looking at +z with a small yaw; points in a box 2-4 m ahead (shifted per group).
Scene Build(const SceneSpec &s, std::vector<int> *outlier_flags = nullptr) {
  Scene sc;
  std::mt19937 rng(s.seed);
  std::normal_distribution<double> n(0, 1);
  std::uniform_real_distribution<double> u(0, 1);
  const int groups = s.group.empty() ? 1 : *std::max_element(s.group.begin(), s.group.end()) + 1;
  for (int k = 0; k < s.n_kf; ++k) {
    const int g = s.group.empty() ? 0 : s.group[k];
    Pose Twc{ExpSO3(Eigen::Vector3d(0, 0.02 * k, 0)), Eigen::Vector3d(s.baseline * k + 20.0 * g, 0.01 * k, 0)};
    sc.gt_Twc.push_back(Twc);
  }
  std::vector<int> pt_group(s.n_pts);
  for (int i = 0; i < s.n_pts; ++i) {
    pt_group[i] = i % groups;
    // centre the box under the group's keyframes
    double cx = 0;
    int cnt = 0;
    for (int k = 0; k < s.n_kf; ++k)
      if ((s.group.empty() ? 0 : s.group[k]) == pt_group[i]) cx += sc.gt_Twc[k].t.x(), ++cnt;
    cx /= cnt;
    sc.gt_X.emplace_back(cx + (u(rng) - 0.5) * 2.4, (u(rng) - 0.5) * 1.8, 2.0 + 2.0 * u(rng));
  }
  // observations
  std::vector<std::vector<std::pair<int, Eigen::Vector2d>>> per_kf(s.n_kf);  // (point, uv)
  std::vector<std::vector<double>> per_kf_depth(s.n_kf);
  for (int k = 0; k < s.n_kf; ++k) {
    const Pose Tcw = Inverse(sc.gt_Twc[k]);
    for (int i = 0; i < s.n_pts; ++i) {
      if ((s.group.empty() ? 0 : s.group[k]) != pt_group[i]) continue;
      double z = 0;
      Eigen::Vector2d uv = projectPoint(sc.gt_X[i], Tcw.R, Tcw.t, kK, &z);
      if (z <= 0.1 || uv.x() < 0 || uv.y() < 0 || uv.x() >= 640 || uv.y() >= 480) continue;
      uv += s.pix_noise * Eigen::Vector2d(n(rng), n(rng));
      const double zm = s.depth ? z + 0.0012 * z * z * n(rng) : 0.0;
      per_kf[k].emplace_back(i, uv);
      per_kf_depth[k].push_back(zm);
    }
  }
  for (int k = 0; k < s.n_kf; ++k) {
    Keyframe kf;
    kf.frame_index = k;
    const bool keep = std::find(s.unperturbed.begin(), s.unperturbed.end(), k) != s.unperturbed.end();
    kf.Twc = keep ? sc.gt_Twc[k] : Perturb(sc.gt_Twc[k], s.pose_noise_t, s.pose_noise_deg, rng);
    const int m = static_cast<int>(per_kf[k].size());
    kf.features.keypoints.resize(m);
    kf.features.descriptors.resize(m);
    for (int j = 0; j < m; ++j) {
      kf.uv.push_back(per_kf[k][j].second);
      kf.depth.push_back(per_kf_depth[k][j]);
    }
    sc.map.AddKeyframe(kf);
  }
  features::BriefDescriptor d;
  for (int i = 0; i < s.n_pts; ++i) {
    const Eigen::Vector3d X = sc.gt_X[i] + s.point_noise / std::sqrt(3.0) * Eigen::Vector3d(n(rng), n(rng), n(rng));
    int ref = -1;
    for (int k = 0; k < s.n_kf && ref < 0; ++k)
      for (auto &pr : per_kf[k])
        if (pr.first == i) ref = k;
    sc.map.AddLandmark(X, ref < 0 ? 0 : ref, d, 0);
  }
  for (int k = 0; k < s.n_kf; ++k)
    for (int j = 0; j < static_cast<int>(per_kf[k].size()); ++j) {
      sc.map.AddObservation(per_kf[k][j].first, k, j);
      if (outlier_flags) outlier_flags->push_back(0);
    }
  if (s.outlier_frac > 0) {
    std::mt19937 orng(s.seed + 100);
    std::uniform_real_distribution<double> ang(0, 2 * M_PI);
    for (int k = 0; k < s.n_kf; ++k)
      for (auto &uv : sc.map.kf(k).uv)
        if (u(orng) < s.outlier_frac) {
          const double a = ang(orng);
          uv += 30.0 * Eigen::Vector2d(std::cos(a), std::sin(a));
        }
  }
  return sc;
}

struct Err {
  double pose_t = 0, pose_deg = 0, point = 0;  // RMS translation (m), RMS rotation (deg), RMS point error (m)
};
Err Errors(const Scene &sc, bool only_good = true) {
  Err e;
  const int nk = static_cast<int>(sc.gt_Twc.size());
  for (int k = 0; k < nk; ++k) {
    const Pose &A = sc.map.kf(k).Twc, &B = sc.gt_Twc[k];
    e.pose_t += (A.t - B.t).squaredNorm();
    const double deg = LogSO3(A.R * B.R.transpose()).norm() * 180.0 / M_PI;
    e.pose_deg += deg * deg;
  }
  e.pose_t = std::sqrt(e.pose_t / nk);
  e.pose_deg = std::sqrt(e.pose_deg / nk);
  int n = 0;
  for (int i = 0; i < static_cast<int>(sc.gt_X.size()); ++i) {
    if (only_good && sc.map.lm(i).bad) continue;
    e.point += (sc.map.lm(i).Xw - sc.gt_X[i]).squaredNorm();
    ++n;
  }
  e.point = std::sqrt(e.point / std::max(1, n));
  return e;
}

bool SameBits(const Pose &a, const Pose &b) {
  return std::memcmp(a.R.data(), b.R.data(), sizeof(double) * 9) == 0 &&
         std::memcmp(a.t.data(), b.t.data(), sizeof(double) * 3) == 0;
}

bool AllFinite(const Map &m) {
  for (int k = 0; k < m.NumKeyframes(); ++k)
    if (!IsFinite(m.kf(k).Twc)) return false;
  for (int i = 0; i < m.NumLandmarks(false); ++i)
    if (!m.lm(i).Xw.allFinite()) return false;
  return true;
}

bool ReportFinite(const BundleAdjustmentReport &r) {
  bool ok = std::isfinite(r.initial_cost) && std::isfinite(r.final_cost) && std::isfinite(r.initial_rms_px) &&
            std::isfinite(r.final_rms_px);
  for (double c : r.cost_history) ok = ok && std::isfinite(c);
  return ok;
}

std::vector<KeyframeId> All(const Map &m) {
  std::vector<KeyframeId> w;
  for (int k = 0; k < m.NumKeyframes(); ++k) w.push_back(k);
  return w;
}

void Print(const char *tag, const BundleAdjustmentReport &r) {
  std::printf("    %s: ran=%d conv=%d kf_opt=%d kf_fix=%d lm=%d obs=%d depth=%d it=%d acc=%d rej=%d out=%d comp=%d "
              "cost %.4g->%.4g rms %.3f->%.3f px (%s)\n",
              tag, r.ran, r.converged, r.keyframes_optimised, r.keyframes_fixed, r.landmarks, r.observations,
              r.depth_residuals, r.iterations, r.accepted_iterations, r.rejected_steps, r.outliers_removed,
              r.components, r.initial_cost, r.final_cost, r.initial_rms_px, r.final_rms_px, r.reason.c_str());
}

}  // namespace

int main() {
  std::string why;
  BundleAdjustmentOptions opt;

  std::printf("1. synthetic scene: 6 kf, 300 landmarks, 2 cm / 1 deg pose, 2 cm point noise, 0.5 px\n");
  {
    SceneSpec s;
    s.unperturbed = {0};
    Scene sc = Build(s);
    const Err e0 = Errors(sc);
    const BundleAdjustmentReport r = LocalBundleAdjustment(sc.map, All(sc.map), {}, kK, opt);
    const Err e1 = Errors(sc);
    Print("BA", r);
    std::printf("    pose t %.4f -> %.5f m, rot %.3f -> %.4f deg, points %.4f -> %.5f m\n", e0.pose_t, e1.pose_t,
                e0.pose_deg, e1.pose_deg, e0.point, e1.point);
    CHECK(r.ran && r.keyframes_optimised == 5 && r.keyframes_fixed == 1 && r.landmarks == 300, "problem set up");
    CHECK(e1.pose_t < 0.2 * e0.pose_t && e1.pose_deg < 0.2 * e0.pose_deg, "pose error drops >5x (%.4f->%.5f m)",
          e0.pose_t, e1.pose_t);
    CHECK(e1.point < 0.3 * e0.point, "point error drops >3x (%.4f->%.5f m)", e0.point, e1.point);
    CHECK(r.final_cost < r.initial_cost, "cost decreases (%.4g -> %.4g)", r.initial_cost, r.final_cost);
    CHECK(r.final_rms_px > 0.3 && r.final_rms_px < 0.75, "final rms %.3f px ~ pixel noise (0.5 px/axis, 0.707 2D)",
          r.final_rms_px);
    CHECK(sc.map.CheckConsistency(&why), "map consistent (%s)", why.c_str());
  }

  std::printf("2. gauge: fixed keyframe and rim keyframes bit-identical\n");
  {
    SceneSpec s;
    Scene sc = Build(s);  // all perturbed, including kf0
    const Pose kf0 = sc.map.kf(0).Twc;
    const BundleAdjustmentReport r = LocalBundleAdjustment(sc.map, All(sc.map), {}, kK, opt);
    Print("full window", r);
    CHECK(r.accepted_iterations > 0 && SameBits(sc.map.kf(0).Twc, kf0), "gauge kf0 bit-identical after BA");
    bool moved = false;
    for (int k = 1; k < 6; ++k) moved |= !SameBits(sc.map.kf(k).Twc, Build(s).map.kf(k).Twc);
    CHECK(moved, "other keyframes did move");

    SceneSpec s2 = s;
    s2.unperturbed = {0, 1};  // rim keyframes at their true poses
    Scene sc2 = Build(s2);
    const Err e2a = Errors(sc2);
    const Pose rim0 = sc2.map.kf(0).Twc, rim1 = sc2.map.kf(1).Twc;
    const BundleAdjustmentReport r2 = LocalBundleAdjustment(sc2.map, {2, 3, 4, 5}, {}, kK, opt);
    Print("window 2..5", r2);
    CHECK(r2.keyframes_fixed == 2 && r2.keyframes_optimised == 4, "rim kf0,kf1 fixed, no extra gauge (fixed=%d)",
          r2.keyframes_fixed);
    const Err e2b = Errors(sc2);
    CHECK(e2b.pose_t < 0.2 * e2a.pose_t, "window poses improve against the fixed rim (%.4f -> %.5f m)", e2a.pose_t,
          e2b.pose_t);
    CHECK(SameBits(sc2.map.kf(0).Twc, rim0) && SameBits(sc2.map.kf(1).Twc, rim1), "rim keyframes bit-identical");

    Scene sc3 = Build(s);
    const Pose f3 = sc3.map.kf(3).Twc;
    const BundleAdjustmentReport r3 = LocalBundleAdjustment(sc3.map, All(sc3.map), {3}, kK, opt);
    CHECK(r3.keyframes_fixed == 1 && SameBits(sc3.map.kf(3).Twc, f3) && !SameBits(sc3.map.kf(0).Twc, Build(s).map.kf(0).Twc),
          "fixed_extra kf3 serves as gauge: kf3 bit-identical, kf0 free");
  }

  std::printf("3. two landmark-disjoint keyframe groups in one window\n");
  {
    SceneSpec s;
    s.group = {0, 0, 0, 1, 1, 1};
    Scene sc = Build(s);
    const Pose g0 = sc.map.kf(0).Twc, g1 = sc.map.kf(3).Twc;
    const Err e0 = Errors(sc);
    const BundleAdjustmentReport r = LocalBundleAdjustment(sc.map, All(sc.map), {}, kK, opt);
    const Err e1 = Errors(sc);
    Print("BA", r);
    std::printf("    points %.4f -> %.5f m (each group gauge-fixed at its perturbed lowest kf)\n", e0.point, e1.point);
    CHECK(r.components == 2 && r.keyframes_fixed == 2 && r.keyframes_optimised == 4, "2 components, 2 gauge kfs");
    CHECK(SameBits(sc.map.kf(0).Twc, g0) && SameBits(sc.map.kf(3).Twc, g1), "gauge kf0 and kf3 bit-identical");
    CHECK(AllFinite(sc.map) && ReportFinite(r) && r.final_cost < r.initial_cost, "finite, cost decreased");
    CHECK(r.final_rms_px < 0.75, "final rms %.3f px", r.final_rms_px);
  }

  std::printf("4. 5%% gross outliers (30 px)\n");
  {
    SceneSpec s;
    s.unperturbed = {0};
    Scene clean = Build(s);
    LocalBundleAdjustment(clean.map, All(clean.map), {}, kK, opt);
    const Err ec = Errors(clean);
    s.outlier_frac = 0.05;
    Scene rob = Build(s), plain = Build(s);
    int n_obs = 0;
    for (int i = 0; i < rob.map.NumLandmarks(); ++i) n_obs += static_cast<int>(rob.map.lm(i).obs.size());
    const BundleAdjustmentReport rr = LocalBundleAdjustment(rob.map, All(rob.map), {}, kK, opt);
    BundleAdjustmentOptions no_robust = opt;
    no_robust.huber_px = 1e12;
    no_robust.huber_depth = 1e12;
    no_robust.remove_outliers = false;
    const BundleAdjustmentReport rp = LocalBundleAdjustment(plain.map, All(plain.map), {}, kK, no_robust);
    const Err er = Errors(rob), ep = Errors(plain);
    Print("huber+removal", rr);
    Print("no robust", rp);
    std::printf("    pose t: clean %.5f  huber %.5f  plain %.5f m | rot: %.4f %.4f %.4f deg | points: %.5f %.5f %.5f m\n",
                ec.pose_t, er.pose_t, ep.pose_t, ec.pose_deg, er.pose_deg, ep.pose_deg, ec.point, er.point, ep.point);
    CHECK(rr.outliers_removed > 0, "outliers removed: %d of %d observations", rr.outliers_removed, n_obs);
    CHECK(er.pose_t < 2.0 * ec.pose_t + 1e-3 && er.point < 2.0 * ec.point + 1e-3, "huber result close to clean");
    CHECK(ep.pose_t > er.pose_t && ep.point > er.point, "without robust loss worse (pose %.5f > %.5f, pts %.5f > %.5f)",
          ep.pose_t, er.pose_t, ep.point, er.point);
    CHECK(rob.map.CheckConsistency(&why), "map consistent after removal (%s)", why.c_str());
  }

  std::printf("5. degenerate inputs\n");
  {
    // empty window / unknown ids
    Map empty;
    const BundleAdjustmentReport r0 = LocalBundleAdjustment(empty, {0, 5}, {}, kK, opt);
    CHECK(!r0.ran && !r0.reason.empty(), "invalid window -> not run (%s)", r0.reason.c_str());

    SceneSpec s;
    s.n_pts = 60;
    s.unperturbed = {0};
    Scene sc = Build(s);
    Map &m = sc.map;
    features::BriefDescriptor d;
    // extra keypoints on kf0..kf2 for the degenerate landmarks
    auto add_kp = [&](KeyframeId k, Eigen::Vector2d uv, double depth) {
      Keyframe &kf = m.kf(k);
      kf.features.keypoints.emplace_back();
      kf.features.descriptors.emplace_back();
      kf.uv.push_back(uv);
      kf.depth.push_back(depth);
      kf.landmark.push_back(-1);
      return static_cast<int>(kf.uv.size()) - 1;
    };
    auto proj = [&](KeyframeId k, const Eigen::Vector3d &X) {
      const Pose T = Inverse(m.kf(k).Twc);
      return projectPoint(X, T.R, T.t, kK);
    };
    // (a) single observation
    const Eigen::Vector3d Xa(0.1, 0.1, 3.0);
    const LandmarkId La = m.AddLandmark(Xa, 0, d, 0);
    m.AddObservation(La, 1, add_kp(1, proj(1, Xa), 0));
    // (b) near infinity
    const Eigen::Vector3d Xb(0.3, -0.2, 1e5);
    const LandmarkId Lb = m.AddLandmark(Xb, 0, d, 0);
    for (int k = 0; k < 3; ++k) m.AddObservation(Lb, k, add_kp(k, proj(k, Xb), 0));
    // (c) behind kf1 (observed by kf0 and kf1 with arbitrary pixels)
    const Eigen::Vector3d Xc(0.1, 0.0, -2.0);
    const LandmarkId Lc = m.AddLandmark(Xc, 0, d, 0);
    m.AddObservation(Lc, 0, add_kp(0, Eigen::Vector2d(300, 200), 0));
    m.AddObservation(Lc, 1, add_kp(1, Eigen::Vector2d(310, 200), 0));
    // (d) two extra keyframes at the SAME pose seeing the same pixel (no depth): zero baseline
    for (int r = 0; r < 2; ++r) {
      Keyframe kf;
      kf.Twc = m.kf(2).Twc;
      m.AddKeyframe(kf);
    }
    const Eigen::Vector3d Xd(0.0, 0.2, 2.5);
    const LandmarkId Ld = m.AddLandmark(Xd, 6, d, 0);
    const Eigen::Vector2d uvd = proj(6, Xd);
    m.AddObservation(Ld, 6, add_kp(6, uvd, 0));
    m.AddObservation(Ld, 7, add_kp(7, uvd, 0));
    CHECK(m.CheckConsistency(&why), "degenerate map consistent before BA (%s)", why.c_str());
    BundleAdjustmentOptions o2 = opt;
    o2.remove_outliers = true;
    const BundleAdjustmentReport r = LocalBundleAdjustment(m, All(m), {}, kK, o2);
    Print("degenerate", r);
    CHECK(r.ran && AllFinite(m) && ReportFinite(r), "ran, all finite");
    CHECK(r.final_cost <= r.initial_cost, "cost not increased (%.4g -> %.4g)", r.initial_cost, r.final_cost);
    CHECK(m.lm(La).Xw == Xa, "single-observation landmark untouched");
    CHECK(m.lm(Lc).bad && m.lm(Lc).obs.empty(), "behind-camera landmark removed and marked bad");
    CHECK(m.lm(Lb).Xw.allFinite() && m.lm(Ld).Xw.allFinite(), "far point / zero-baseline point finite (Ld moved %.3g m)",
          (m.lm(Ld).Xw - Xd).norm());
    CHECK(m.CheckConsistency(&why), "map consistent after BA (%s)", why.c_str());
    const Err e = Errors(sc, false);
    CHECK(e.pose_t <= 0.0125, "regular part still improves (pose t rms %.5f m original 6 kfs)", e.pose_t);

    // window that sees only a single-observation landmark
    Map tiny;
    Keyframe k1;
    k1.features.keypoints.resize(1);
    k1.features.descriptors.resize(1);
    k1.uv.push_back(Eigen::Vector2d(320, 240));
    k1.depth.push_back(2.0);
    tiny.AddKeyframe(k1);
    tiny.AddObservation(tiny.AddLandmark(Eigen::Vector3d(0, 0, 2), 0, d, 0), 0, 0);
    const Pose p0 = tiny.kf(0).Twc;
    const BundleAdjustmentReport rt = LocalBundleAdjustment(tiny, {0}, {}, kK, opt);
    CHECK(!rt.ran && SameBits(tiny.kf(0).Twc, p0), "nothing optimisable -> not run, map unchanged (%s)",
          rt.reason.c_str());
  }

  std::printf("6. depth residual on a weak-baseline window (1 cm baseline)\n");
  {
    SceneSpec s;
    s.n_kf = 4;
    s.baseline = 0.01;
    s.point_noise = 0.10;
    s.unperturbed = {0};
    Scene on = Build(s), off = Build(s);
    const Err e0 = Errors(on);
    BundleAdjustmentOptions o_off = opt;
    o_off.use_depth = false;
    const BundleAdjustmentReport r_on = LocalBundleAdjustment(on.map, All(on.map), {}, kK, opt);
    const BundleAdjustmentReport r_off = LocalBundleAdjustment(off.map, All(off.map), {}, kK, o_off);
    const Err a = Errors(on), b = Errors(off);
    Print("depth on", r_on);
    Print("depth off", r_off);
    std::printf("    points: start %.4f, depth on %.4f, depth off %.4f m | pose t: start %.4f on %.4f off %.4f m\n",
                e0.point, a.point, b.point, e0.pose_t, a.pose_t, b.pose_t);
    CHECK(r_on.depth_residuals > 0 && r_off.depth_residuals == 0, "depth residuals used only when enabled");
    CHECK(a.point < 0.5 * b.point, "depth on: point error %.4f m < half of depth off %.4f m", a.point, b.point);
    CHECK(a.pose_t <= b.pose_t, "depth on: pose error not worse (%.5f vs %.5f m)", a.pose_t, b.pose_t);
  }

  std::printf("7. numerics: monotone cost, finite, re-evaluation equals reported cost\n");
  {
    SceneSpec s;
    s.pose_noise_t = 0.05;
    s.pose_noise_deg = 3.0;
    s.point_noise = 0.08;
    s.outlier_frac = 0.02;
    s.seed = 11;
    Scene sc = Build(s);
    BundleAdjustmentOptions o = opt;
    o.remove_outliers = false;
    o.max_iterations = 30;
    const BundleAdjustmentReport r = LocalBundleAdjustment(sc.map, All(sc.map), {}, kK, o);
    Print("BA", r);
    bool mono = r.cost_history.size() == static_cast<size_t>(r.accepted_iterations) + 1;
    for (size_t i = 1; i < r.cost_history.size(); ++i) mono = mono && r.cost_history[i] <= r.cost_history[i - 1];
    std::printf("    cost history:");
    for (double c : r.cost_history) std::printf(" %.6g", c);
    std::printf("\n");
    CHECK(mono && r.cost_history.front() == r.initial_cost && r.cost_history.back() == r.final_cost,
          "cost non-increasing over %d accepted iterations", r.accepted_iterations);
    CHECK(ReportFinite(r) && AllFinite(sc.map), "everything finite");
    o.max_iterations = 0;
    const Map snap = sc.map;
    const BundleAdjustmentReport re = LocalBundleAdjustment(sc.map, All(sc.map), {}, kK, o);
    CHECK(std::abs(re.initial_cost - r.final_cost) <= 1e-9 * r.final_cost,
          "re-evaluated cost %.10g == reported final %.10g", re.initial_cost, r.final_cost);
    bool same = true;
    for (int k = 0; k < sc.map.NumKeyframes(); ++k) same = same && SameBits(sc.map.kf(k).Twc, snap.kf(k).Twc);
    CHECK(same && re.iterations == 0, "0-iteration call leaves map bit-identical");
  }

  return scratch_test::Finish("test_bundle_adjustment");
}
