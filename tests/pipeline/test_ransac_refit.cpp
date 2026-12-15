// Regression tests for the RansacPnP refit guard (src/pipeline/ransac.cpp).
//
// Before the guard, RansacPnP always replaced the best minimal-sample model by the DLT refit on its inliers,
// even when the refit had far less support (TUM fr1_xyz stride-4 pair 46->47, seed 12345: 52 -> 13 inliers,
// 22 deg final error). The guard keeps the refit only if it is not worse by the RANSAC score itself.
//
//  1. synthetic sweep (deterministic): invariants on every problem -- the returned support is never below the
//     best sample's, refit_used <=> refit not worse, pose / residuals / mask belong to one model -- and both
//     branches (refit improves / refit rejected) are exercised;
//  2. degenerate and non-finite inputs: planar scene, NaN correspondences -> no crash, finite pose, invariants;
//  3. the 46->47 pair from the frozen Stage-1 export (exact PnP inputs, no TUM images needed): seed 12345
//     reproduces the collapse of the refit candidate, which is now rejected, and the returned linear pose is
//     close to ground truth;
//  4. the 20 archived seeds on the same inputs: never less support than the old always-refit rule, and a smaller
//     worst-case linear rotation error. Per seed, more support does not always mean a smaller error (seed 9:
//     869 vs 862 inliers, 0.84 vs 0.69 deg); such trade-offs are printed, not hidden.
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "check.hpp"
#include "pnp.hpp"
#include "projection.hpp"
#include "ransac.hpp"

using namespace scratch;

namespace {

double AngleBetweenDeg(const Eigen::Matrix3d &A, const Eigen::Matrix3d &B) {
  const Eigen::Matrix3d E = A.transpose() * B;
  const Eigen::Vector3d w(E(2, 1) - E(1, 2), E(0, 2) - E(2, 0), E(1, 0) - E(0, 1));
  return std::atan2(w.norm() / 2, (E.trace() - 1) / 2) * 180 / M_PI;
}

int Support(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv, const Eigen::Matrix3d &R,
            const Eigen::Vector3d &t, const Intrinsics &K, double thr) {
  int n = 0;
  for (size_t k = 0; k < X.size(); ++k) {
    double z;
    const Eigen::Vector2d p = projectPoint(X[k], R, t, K, &z);
    n += z > 0 && (p - uv[k]).norm() < thr;
  }
  return n;
}

// Invariants of one RansacPnP result. Returns false (and prints why) on any violation.
bool Invariants(const RansacPnPResult &r, const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                const Intrinsics &K, double thr, std::string *why) {
  auto fail = [&](const std::string &s) { *why = s; return false; };
  if (!r.ok) return true;
  if (!r.R.allFinite() || !r.t.allFinite()) return fail("non-finite pose");
  if ((r.R.transpose() * r.R - Eigen::Matrix3d::Identity()).norm() > 1e-9) return fail("R not orthonormal");
  if (r.num_inliers < r.best_sample_inliers) return fail("returned support below the best sample's");
  if (r.refit_used && r.refit_inliers < r.best_sample_inliers) return fail("refit used although it lost support");
  if (r.refit_used && r.num_inliers != r.refit_inliers) return fail("refit used but support differs from refit's");
  if (!r.refit_used && r.num_inliers != r.best_sample_inliers) return fail("sample kept but support differs");
  if (!r.refit_used && r.refit_inliers > r.best_sample_inliers) return fail("better-supported refit rejected");
  if (r.inlier_mask.size() != X.size() || r.residual_px.size() != X.size()) return fail("mask / residual size");
  int cnt = 0;
  for (size_t k = 0; k < X.size(); ++k) {
    double z;
    const Eigen::Vector2d p = projectPoint(X[k], r.R, r.t, K, &z);
    const double res = z > 0 ? (p - uv[k]).norm() : INFINITY;
    const bool same = (std::isinf(res) && std::isinf(r.residual_px[k])) || std::abs(res - r.residual_px[k]) < 1e-9 ||
                      (std::isnan(res) && std::isnan(r.residual_px[k]));
    if (!same) return fail("residual does not belong to the returned pose");
    if (r.inlier_mask[k] != (r.residual_px[k] < thr)) return fail("mask does not belong to the returned pose");
    cnt += r.inlier_mask[k];
  }
  if (cnt != r.num_inliers) return fail("mask count != num_inliers");
  return true;
}

struct Problem {
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> uv;
};

Problem Synthetic(std::mt19937 &rng, int n, double outlier_share, double noise_px, const Intrinsics &K, bool planar) {
  std::uniform_real_distribution<double> U(-1, 1);
  std::normal_distribution<double> N(0, noise_px);
  const Eigen::Matrix3d R = (Eigen::AngleAxisd(.05 * U(rng), Eigen::Vector3d::UnitX()) *
                             Eigen::AngleAxisd(.05 * U(rng), Eigen::Vector3d::UnitY())).toRotationMatrix();
  const Eigen::Vector3d t(.05 * U(rng), .05 * U(rng), .05 * U(rng));
  Problem p;
  for (int k = 0; k < n; ++k) {
    Eigen::Vector3d X(U(rng) * 1.0, U(rng) * .75, planar ? 2.0 : 2.0 + .7 * U(rng));
    const Eigen::Vector3d Xc = R * X + t;
    Eigen::Vector2d uv(K.fx * Xc.x() / Xc.z() + K.cx + N(rng), K.fy * Xc.y() / Xc.z() + K.cy + N(rng));
    if (U(rng) * .5 + .5 < outlier_share) uv = Eigen::Vector2d(320 + 300 * U(rng), 240 + 220 * U(rng));
    p.X.push_back(X), p.uv.push_back(uv);
  }
  return p;
}

}  // namespace

int main() {
  const Intrinsics K{517.3, 516.5, 318.6, 255.3};

  std::printf("1. synthetic sweep\n");
  {
    std::mt19937 rng(2024);
    int problems = 0, violations = 0, improved = 0, rejected = 0;
    std::string first_why;
    for (int n : {12, 25, 60, 150})
      for (double out : {.3, .5, .7})
        for (double noise : {.5, 2.0, 4.0})
          for (int rep = 0; rep < 6; ++rep) {
            const Problem p = Synthetic(rng, n, out, noise, K, false);
            RansacParams rp;
            rp.iterations = 60, rp.threshold_px = 3, rp.seed = 1 + rep;
            const RansacPnPResult r = RansacPnP(p.X, p.uv, K, rp);
            ++problems;
            std::string why;
            if (!Invariants(r, p.X, p.uv, K, rp.threshold_px, &why)) {
              if (!violations) first_why = why;
              ++violations;
            }
            if (r.ok && r.refit_used && r.refit_inliers > r.best_sample_inliers) ++improved;
            if (r.ok && !r.refit_used && r.refit_inliers >= 0 && r.refit_inliers < r.best_sample_inliers) ++rejected;
          }
    CHECK(violations == 0, "invariants hold on all %d problems%s%s", problems, violations ? ": " : "",
          first_why.c_str());
    CHECK(improved > 0, "refit accepted when it improves the support (%d problems)", improved);
    CHECK(rejected > 0, "refit rejected when it loses support (%d problems)", rejected);
  }

  std::printf("2. degenerate and non-finite inputs\n");
  {
    std::mt19937 rng(7);
    int violations = 0, runs = 0;
    std::string why;
    for (int rep = 0; rep < 20; ++rep) {
      Problem p = Synthetic(rng, 40, .2, 1.0, K, true);  // planar scene: DLT is degenerate
      RansacParams rp;
      rp.iterations = 50, rp.threshold_px = 3, rp.seed = 100 + rep;
      ++runs;
      if (!Invariants(RansacPnP(p.X, p.uv, K, rp), p.X, p.uv, K, rp.threshold_px, &why)) ++violations;
      Problem q = Synthetic(rng, 40, .2, 1.0, K, false);  // NaN correspondences
      for (int k = 0; k < 40; k += 7) q.X[k] = Eigen::Vector3d::Constant(NAN);
      q.uv[3] = Eigen::Vector2d(NAN, NAN);
      ++runs;
      if (!Invariants(RansacPnP(q.X, q.uv, K, rp), q.X, q.uv, K, rp.threshold_px, &why)) ++violations;
    }
    CHECK(violations == 0, "planar and NaN inputs: finite pose, invariants hold (%d runs)%s%s", runs,
          violations ? " -- " : "", why.c_str());
  }

  std::printf("3./4. TUM fr1_xyz stride-4 pair 46->47 (frozen Stage-1 export)\n");
  const std::filesystem::path dir =
      scratch_test::Repo() / "tests/fixtures/stage1_tum_exports/rgbd_dataset_freiburg1_xyz/n100_stride4";
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> uv;
  {
    std::ifstream f(dir / "correspondences/pair_46_47.csv");
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      std::vector<std::string> c;
      std::stringstream ss(line);
      for (std::string v; std::getline(ss, v, ',');) c.push_back(v);
      if (c.size() < 17 || c[16] != "1") continue;  // pnp_used
      X.emplace_back(std::stod(c[12]), std::stod(c[13]), std::stod(c[14]));
      uv.emplace_back(std::stod(c[8]), std::stod(c[9]));
    }
  }
  Eigen::Matrix4d Tgt[2];
  {
    std::ifstream f(dir / "frames.csv");
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      std::vector<double> v;
      std::stringstream ss(line);
      std::string s;
      for (int k = 0; std::getline(ss, s, ','); ++k)
        if (k == 0 || k >= 6) v.push_back(std::stod(s));
      const int fr = int(v[0]);
      if (fr != 46 && fr != 47) continue;
      Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
      T.block<3, 3>(0, 0) = Eigen::Quaterniond(v[7], v[4], v[5], v[6]).normalized().toRotationMatrix();
      T.block<3, 1>(0, 3) = Eigen::Vector3d(v[1], v[2], v[3]);
      Tgt[fr - 46] = T;
    }
  }
  const Eigen::Matrix4d G = Tgt[1].inverse() * Tgt[0];  // T_{47<-46}
  CHECK(X.size() == 1611, "1611 PnP inputs read from the export (got %zu)", X.size());

  RansacParams rp;  // the Stage-2 / M0 configuration of the failed run: 300 iterations, 8 px
  rp.iterations = 300, rp.threshold_px = 8;
  std::vector<uint32_t> seeds{12345};
  for (uint32_t s = 1; s <= 19; ++s) seeds.push_back(s);
  int worse_support = 0, worse_rot = 0, collapses = 0, viol = 0;
  double max_old = 0, max_new = 0;
  for (uint32_t seed : seeds) {
    rp.seed = seed;
    const RansacPnPResult r = RansacPnP(X, uv, K, rp);
    std::string why;
    viol += !Invariants(r, X, uv, K, rp.threshold_px, &why);
    // the pre-guard rule, recomputed here: always take the DLT refit on the best sample's inliers if it solves
    Eigen::Matrix3d Rs = r.R;
    Eigen::Vector3d ts = r.t;
    std::vector<Eigen::Vector3d> Xi;
    std::vector<Eigen::Vector2d> ui;
    // best-sample inliers: when the refit was rejected the returned model IS the sample model; when accepted,
    // the refit was not worse, so the old rule returned the same pose
    if (!r.refit_used) {
      for (size_t k = 0; k < X.size(); ++k)
        if (r.inlier_mask[k]) Xi.push_back(X[k]), ui.push_back(uv[k]);
      const PnPResult old = solvePnPDLT(Xi, ui, K);
      if (old.ok) Rs = old.R, ts = old.t;
    }
    const int old_support = Support(X, uv, Rs, ts, K, rp.threshold_px);
    const double old_rot = AngleBetweenDeg(Eigen::Matrix3d(G.block<3, 3>(0, 0)), Rs), new_rot = AngleBetweenDeg(Eigen::Matrix3d(G.block<3, 3>(0, 0)), r.R);
    collapses += old_support < r.best_sample_inliers;
    worse_support += r.num_inliers < old_support;
    worse_rot += old_support < r.best_sample_inliers && new_rot > old_rot;
    max_old = std::max(max_old, old_rot), max_new = std::max(max_new, new_rot);
    std::printf("    seed %5u: sample %4d, refit candidate %4d -> %s; returned %4d inliers, linear rot err %.2f deg "
                "(old rule: %4d inliers, %.2f deg)\n",
                seed, r.best_sample_inliers, r.refit_inliers, r.refit_used ? "accepted" : "REJECTED", r.num_inliers,
                new_rot, old_support, old_rot);
    if (seed == 12345) {
      CHECK(r.ok && r.refit_inliers < r.best_sample_inliers / 2,
            "seed 12345: the refit candidate collapses (%d of %d sample inliers), as in the archived failure",
            r.refit_inliers, r.best_sample_inliers);
      CHECK(!r.refit_used && r.num_inliers == r.best_sample_inliers && r.num_inliers > 3 * r.refit_inliers,
            "seed 12345: collapsed refit rejected, the %d-inlier sample model is returned", r.num_inliers);
      CHECK(new_rot < old_rot && new_rot < 10, "seed 12345: linear rotation error %.2f deg (old rule %.2f deg)",
            new_rot, old_rot);
    }
  }
  CHECK(viol == 0, "20 seeds: invariants hold");
  CHECK(worse_support == 0, "20 seeds: support never below the old always-refit rule");
  CHECK(max_new < max_old, "20 seeds: worst-case linear rotation error %.2f deg (old rule %.2f deg)", max_new, max_old);
  std::printf("  [INFO] old refit lost support on %d seeds; on %d of them the kept (better-supported) sample model has "
              "a larger linear rotation error than the rejected refit\n", collapses, worse_rot);
  return scratch_test::Finish("test_ransac_refit");
}
