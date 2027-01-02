// Offline feasibility harness (not a production target; never used by the estimator). Links the frozen v2
// build/libslam.a: its ORB extractor, mutual + ratio matcher, depth sampling, undistortion and PNG loader.
//
//   harness pairs <sequence_dir> <associations.txt> <calibration.txt> <first> <last> <step>
//     For each frame pair (t, t+1): 2D-2D ORB matches on ALL keypoints (with and without depth), normalised
//     8-point essential matrix in RANSAC (Sampson gate 1.5 px), decomposition with the cheirality test, and the
//     metric scale of t_hat as the median closed-form scale over the depth-valid inliers. A pair whose median
//     pixel displacement is below 1 px is treated as pure rotation (Kabsch on the inlier bearings, t = 0).
//     One output line per pair: t matches inliers mode scale_points R(9) t(3) median_flow_px
//
//   harness epipolar <sequence_dir> <associations.txt> <calibration.txt> <keyframes.txt> <num_pairs>
//     Re-creates v4's triangulation candidates on pairs of consecutive keyframes of a v2 run (depth-less keypoints
//     of the newer keyframe vs all keypoints of the older one, mutual + ratio matcher, DLT, v4's four gates) and
//     measures the symmetric epipolar distance of the accepted matches under F from the keyframe poses.
//
//   harness wide <sequence_dir> <associations.txt> <calibration.txt> <dt> <first> <last> <step>
//     Pairs (t, t+dt): 8-point RANSAC essential matrix, raw and refined by Levenberg-Marquardt on the Sampson error
//     of the inliers (5-DOF: rotation and unit translation direction), each with its depth-median metric scale.
//
//   harness bootstrap <sequence_dir> <associations.txt> <calibration.txt> <search_from> <track_frames>
//     Wide-baseline two-view bootstrap (refined), gated triangulation of the matches without depth, then the
//     frozen EstimatePosePnP on the following frames against those landmarks plus the depth points of frame b.
#include <Eigen/Dense>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "slam/config.hpp"
#include "slam/features.hpp"
#include "slam/frontend.hpp"
#include "slam/png.hpp"
#include "slam/pnp.hpp"

using namespace slam;

namespace {

struct Assoc { double t; std::string rgb, depth; };

std::vector<Assoc> ReadAssoc(const std::string &path) {
  std::vector<Assoc> out;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream q(line);
    Assoc a;
    double td;
    q >> a.t >> a.rgb >> td >> a.depth;
    out.push_back(a);
  }
  return out;
}

Camera ReadCamera(const std::string &path) {
  std::ifstream f(path);
  Camera c;
  f >> c.fx >> c.fy >> c.cx >> c.cy >> c.depth_scale >> c.k1 >> c.k2 >> c.p1 >> c.p2 >> c.k3;
  return c;
}

Frame Load(const std::string &seq, const Assoc &a, int index, const Camera &camera, const Config &config) {
  PngImage rgb, depth;
  LoadPng(seq + "/" + a.rgb, rgb);
  LoadPng(seq + "/" + a.depth, depth);
  return MakeFrame(index, a.t, rgb, depth, camera, config);
}

Eigen::Vector3d Ray(const Frame &f, int k, const Camera &c) {
  return Eigen::Vector3d((f.keypoints[k].x - c.cx) / c.fx, (f.keypoints[k].y - c.cy) / c.fy, 1.0);
}

Eigen::Matrix3d Skew(const Eigen::Vector3d &v) {
  Eigen::Matrix3d S;
  S << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return S;
}

// Essential matrix from >= 8 normalised correspondences (x2^T E x1 = 0), projected to rank 2 with equal singular values.
Eigen::Matrix3d EightPoint(const std::vector<Eigen::Vector3d> &x1, const std::vector<Eigen::Vector3d> &x2,
                           const std::vector<int> &idx) {
  Eigen::MatrixXd A(idx.size(), 9);
  for (size_t r = 0; r < idx.size(); ++r) {
    const Eigen::Vector3d &a = x1[idx[r]], &b = x2[idx[r]];
    A.row(r) << b.x() * a.x(), b.x() * a.y(), b.x(), b.y() * a.x(), b.y() * a.y(), b.y(), a.x(), a.y(), 1;
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
  Eigen::VectorXd e = svd.matrixV().col(8);
  Eigen::Matrix3d E;
  E << e(0), e(1), e(2), e(3), e(4), e(5), e(6), e(7), e(8);
  Eigen::JacobiSVD<Eigen::Matrix3d> s2(E, Eigen::ComputeFullU | Eigen::ComputeFullV);
  return s2.matrixU() * Eigen::Vector3d(1, 1, 0).asDiagonal() * s2.matrixV().transpose();
}

double Sampson(const Eigen::Matrix3d &E, const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
  const Eigen::Vector3d Ea = E * a, Etb = E.transpose() * b;
  const double n = b.dot(Ea);
  return n * n / (Ea.x() * Ea.x() + Ea.y() * Ea.y() + Etb.x() * Etb.x() + Etb.y() * Etb.y());
}

bool TriangulateDLT(const Eigen::Matrix3d &R1, const Eigen::Vector3d &t1, const Eigen::Vector3d &r1,
                    const Eigen::Matrix3d &R2, const Eigen::Vector3d &t2, const Eigen::Vector3d &r2, Eigen::Vector3d &X) {
  Eigen::Matrix4d A;
  Eigen::Matrix<double, 3, 4> P1, P2;
  P1 << R1, t1;
  P2 << R2, t2;
  A.row(0) = r1.x() * P1.row(2) - P1.row(0);
  A.row(1) = r1.y() * P1.row(2) - P1.row(1);
  A.row(2) = r2.x() * P2.row(2) - P2.row(0);
  A.row(3) = r2.y() * P2.row(2) - P2.row(1);
  const Eigen::Vector4d h = Eigen::JacobiSVD<Eigen::Matrix4d>(A, Eigen::ComputeFullV).matrixV().col(3);
  if (std::abs(h(3)) < 1e-12) return false;
  X = h.head<3>() / h(3);
  return X.allFinite();
}

int Pairs(char **argv) {
  const std::string seq = argv[2];
  const std::vector<Assoc> assoc = ReadAssoc(argv[3]);
  const Camera camera = ReadCamera(argv[4]);
  const int first = std::atoi(argv[5]), last = std::atoi(argv[6]), step = std::atoi(argv[7]);
  const Config config;
  const double f = 0.5 * (camera.fx + camera.fy), gate = (1.5 / f) * (1.5 / f);
  for (int t = first; t <= last && t + 1 < int(assoc.size()); t += step) {
    const Frame a = Load(seq, assoc[t], t, camera, config), b = Load(seq, assoc[t + 1], t + 1, camera, config);
    const std::vector<Match> matches = MatchDescriptors(a.descriptors, b.descriptors, config.match_ratio);
    std::vector<Eigen::Vector3d> x1, x2;
    std::vector<double> z1, z2, flow;
    for (const Match &m : matches) {
      x1.push_back(Ray(a, m.query, camera));
      x2.push_back(Ray(b, m.train, camera));
      z1.push_back(a.depth[m.query]);
      z2.push_back(b.depth[m.train]);
      flow.push_back((a.Pixel(m.query) - b.Pixel(m.train)).norm());
    }
    const int n = int(x1.size());
    std::vector<double> sorted_flow = flow;
    std::sort(sorted_flow.begin(), sorted_flow.end());
    const double median_flow = n ? sorted_flow[n / 2] : 0;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d tv = Eigen::Vector3d::Zero();
    int inliers = 0, scale_points = 0;
    std::string mode = "fail";
    if (n >= 8) {
      std::mt19937 rng(1234 + t);
      std::uniform_int_distribution<int> pick(0, n - 1);
      std::vector<bool> best;
      Eigen::Matrix3d bestE;
      for (int it = 0; it < 500; ++it) {
        std::vector<int> s;
        while (s.size() < 8) {
          const int k = pick(rng);
          if (std::find(s.begin(), s.end(), k) == s.end()) s.push_back(k);
        }
        const Eigen::Matrix3d E = EightPoint(x1, x2, s);
        std::vector<bool> in(n);
        int c = 0;
        for (int k = 0; k < n; ++k) c += (in[k] = Sampson(E, x1[k], x2[k]) < gate);
        if (c > inliers) inliers = c, best = in, bestE = E;
      }
      if (inliers >= 15) {
        std::vector<int> idx;
        for (int k = 0; k < n; ++k)
          if (best[k]) idx.push_back(k);
        const Eigen::Matrix3d E = EightPoint(x1, x2, idx);  // refit on all inliers
        if (median_flow < 1.0) {
          // Pure rotation: Kabsch on inlier bearings, no translation.
          Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
          for (int k : idx) H += x2[k].normalized() * x1[k].normalized().transpose();
          Eigen::JacobiSVD<Eigen::Matrix3d> s(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
          const Eigen::Matrix3d D = Eigen::Vector3d(1, 1, (s.matrixU() * s.matrixV().transpose()).determinant()).asDiagonal();
          R = s.matrixU() * D * s.matrixV().transpose();
          mode = "rotation";
        } else {
          Eigen::JacobiSVD<Eigen::Matrix3d> s(E, Eigen::ComputeFullU | Eigen::ComputeFullV);
          Eigen::Matrix3d U = s.matrixU(), V = s.matrixV();
          if (U.determinant() < 0) U = -U;
          if (V.determinant() < 0) V = -V;
          Eigen::Matrix3d W;
          W << 0, -1, 0, 1, 0, 0, 0, 0, 1;
          const Eigen::Matrix3d Rs[2] = {U * W * V.transpose(), U * W.transpose() * V.transpose()};
          const Eigen::Vector3d ts[2] = {U.col(2), -U.col(2)};
          int best_front = -1;
          for (const auto &Rc : Rs)
            for (const auto &tc : ts) {
              int front = 0;
              for (int k : idx) {
                Eigen::Vector3d X;
                if (!TriangulateDLT(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), x1[k], Rc, tc, x2[k], X)) continue;
                front += X.z() > 0 && (Rc * X + tc).z() > 0;
              }
              if (front > best_front) best_front = front, R = Rc, tv = tc;
            }
          // Metric scale of t_hat: x2 ~ R X1 + s t  =>  s = -((x2 x R X1) . (x2 x t)) / |x2 x t|^2 per depth point,
          // and symmetrically from depth in frame t+1; median over all.
          std::vector<double> scales;
          for (int k : idx) {
            if (z1[k] > 0) {
              const Eigen::Vector3d X1 = x1[k] * z1[k], a1 = x2[k].cross(R * X1), b1 = x2[k].cross(tv);
              if (b1.squaredNorm() > 1e-12) scales.push_back(-a1.dot(b1) / b1.squaredNorm());
            }
            if (z2[k] > 0) {
              // X1 = R^T (X2 - s t): x1 x (R^T X2) = s x1 x (R^T t)
              const Eigen::Vector3d X2 = x2[k] * z2[k], a2 = x1[k].cross(R.transpose() * X2),
                                    b2 = x1[k].cross(R.transpose() * tv);
              if (b2.squaredNorm() > 1e-12) scales.push_back(a2.dot(b2) / b2.squaredNorm());
            }
          }
          scale_points = int(scales.size());
          if (scale_points >= 5) {
            std::sort(scales.begin(), scales.end());
            tv *= scales[scales.size() / 2];
            mode = "essential";
          } else {
            mode = "noscale";  // direction known, scale unknown
          }
        }
      }
    }
    std::printf("%d %d %d %s %d", t, n, inliers, mode.c_str(), scale_points);
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) std::printf(" %.9f", R(r, c));
    std::printf(" %.9f %.9f %.9f %.3f\n", tv.x(), tv.y(), tv.z(), median_flow);
    std::fflush(stdout);
  }
  return 0;
}

Eigen::Matrix3d QuatToR(double qx, double qy, double qz, double qw) {
  return Eigen::Quaterniond(qw, qx, qy, qz).normalized().toRotationMatrix();
}

int Epipolar(char **argv) {
  const std::string seq = argv[2];
  const std::vector<Assoc> assoc = ReadAssoc(argv[3]);
  const Camera camera = ReadCamera(argv[4]);
  const int num_pairs = std::atoi(argv[6]);
  const Config config;
  std::map<long long, int> index_of;  // timestamp (microseconds) -> association index
  for (size_t i = 0; i < assoc.size(); ++i) index_of[std::llround(assoc[i].t * 1e6)] = int(i);
  struct Kf { int index; Eigen::Matrix3d R; Eigen::Vector3d t; };  // Twc
  std::vector<Kf> kfs;
  std::ifstream f(argv[5]);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream q(line);
    double ts, tx, ty, tz, qx, qy, qz, qw;
    q >> ts >> tx >> ty >> tz >> qx >> qy >> qz >> qw;
    kfs.push_back({index_of.at(std::llround(ts * 1e6)), QuatToR(qx, qy, qz, qw), Eigen::Vector3d(tx, ty, tz)});
  }
  Eigen::Matrix3d K;
  K << camera.fx, 0, camera.cx, 0, camera.fy, camera.cy, 0, 0, 1;
  const double cos_par = std::cos(1.5 * M_PI / 180.0);
  long total = 0, accepted = 0, epi_fail = 0;
  std::vector<double> dz_pass, dz_fail, epi_all;
  const int stride = std::max<int>(1, int(kfs.size() - 1) / num_pairs);
  int pairs = 0;
  for (size_t j = 1; j < kfs.size() && pairs < num_pairs; j += stride) {
    // newer = j, older = the nearest earlier keyframe with baseline >= 5 cm (v4's candidate rule, first candidate)
    int i = int(j) - 1;
    while (i >= 0 && (kfs[i].t - kfs[j].t).norm() < 0.05) --i;
    if (i < 0) continue;
    ++pairs;
    const Frame fn = Load(seq, assoc[kfs[j].index], kfs[j].index, camera, config);
    const Frame fo = Load(seq, assoc[kfs[i].index], kfs[i].index, camera, config);
    const Eigen::Matrix3d R1 = kfs[j].R.transpose(), R2 = kfs[i].R.transpose();  // Tcw
    const Eigen::Vector3d t1 = -R1 * kfs[j].t, t2 = -R2 * kfs[i].t;
    // F_21 maps pixels of the newer keyframe (1) to epipolar lines in the older one (2).
    const Eigen::Matrix3d R21 = R2 * R1.transpose();
    const Eigen::Vector3d t21 = t2 - R21 * t1;
    const Eigen::Matrix3d F = K.inverse().transpose() * Skew(t21) * R21 * K.inverse();
    std::vector<int> mine;
    std::vector<Descriptor> md;
    for (size_t k = 0; k < fn.keypoints.size(); ++k)
      if (!(fn.depth[k] > 0)) mine.push_back(int(k)), md.push_back(fn.descriptors[k]);
    for (const Match &m : MatchDescriptors(md, fo.descriptors, config.match_ratio)) {
      ++total;
      const int k1 = mine[m.query], k2 = m.train;
      Eigen::Vector3d X;
      if (!TriangulateDLT(R1, t1, Ray(fn, k1, camera), R2, t2, Ray(fo, k2, camera), X)) continue;
      const Eigen::Vector3d X1 = R1 * X + t1, X2 = R2 * X + t2;
      if (!(X1.z() >= 0.2 && X1.z() <= 40 && X2.z() >= 0.2 && X2.z() <= 40)) continue;
      const Eigen::Vector3d c1 = kfs[j].t, c2 = kfs[i].t, a = X - c1, b = X - c2;
      if (a.dot(b) > cos_par * a.norm() * b.norm()) continue;
      if ((camera.Project(X1) - fn.Pixel(k1)).norm() > 2.45 || (camera.Project(X2) - fo.Pixel(k2)).norm() > 2.45) continue;
      ++accepted;
      const Eigen::Vector3d p1(fn.keypoints[k1].x, fn.keypoints[k1].y, 1), p2(fo.keypoints[k2].x, fo.keypoints[k2].y, 1);
      const Eigen::Vector3d l2 = F * p1, l1 = F.transpose() * p2;
      const double d2 = std::abs(p2.dot(l2)) / l2.head<2>().norm(), d1 = std::abs(p1.dot(l1)) / l1.head<2>().norm();
      const double sym = 0.5 * (d1 + d2);
      epi_all.push_back(sym);
      const bool fail = sym > 1.5;
      epi_fail += fail;
      if (fo.depth[k2] > 0) (fail ? dz_fail : dz_pass).push_back(std::abs(X2.z() - fo.depth[k2]) / fo.depth[k2]);
    }
  }
  auto med = [](std::vector<double> v) {
    if (v.empty()) return -1.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  std::printf("pairs %d  candidate matches %ld  accepted by v4 gates %ld  rejected by epipolar <=1.5 px gate %ld (%.1f%%)\n",
              pairs, total, accepted, epi_fail, accepted ? 100.0 * epi_fail / accepted : 0.0);
  std::printf("median symmetric epipolar distance of accepted %.2f px\n", med(epi_all));
  std::printf("depth check (older keyframe has sensor depth): epipolar-pass n=%zu median |dz|/z %.3f ; epipolar-fail n=%zu median |dz|/z %.3f\n",
              dz_pass.size(), med(dz_pass), dz_fail.size(), med(dz_fail));
  return 0;
}

// ---- wide-baseline two-view estimation with nonlinear refinement, and bootstrap + frozen PnP tracking ----

struct TwoView {
  bool ok = false;
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();  // unit direction; X2 = R X1 + s t
  std::vector<int> inliers;
};

// Signed Sampson residual (normalised coordinates).
double SampsonSigned(const Eigen::Matrix3d &E, const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
  const Eigen::Vector3d Ea = E * a, Etb = E.transpose() * b;
  return b.dot(Ea) / std::sqrt(Ea.x() * Ea.x() + Ea.y() * Ea.y() + Etb.x() * Etb.x() + Etb.y() * Etb.y());
}

Eigen::Matrix3d ExpRot(const Eigen::Vector3d &w) {
  const double th = w.norm();
  if (th < 1e-12) return Eigen::Matrix3d::Identity() + Skew(w);
  return Eigen::AngleAxisd(th, w / th).toRotationMatrix();
}

TwoView EstimateTwoView(const std::vector<Eigen::Vector3d> &x1, const std::vector<Eigen::Vector3d> &x2, double gate,
                        unsigned seed, bool refine) {
  TwoView out;
  const int n = int(x1.size());
  if (n < 8) return out;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> pick(0, n - 1);
  int best_count = 0;
  std::vector<bool> best;
  for (int it = 0; it < 500; ++it) {
    std::vector<int> smp;
    while (smp.size() < 8) {
      const int k = pick(rng);
      if (std::find(smp.begin(), smp.end(), k) == smp.end()) smp.push_back(k);
    }
    const Eigen::Matrix3d E = EightPoint(x1, x2, smp);
    std::vector<bool> in(n);
    int c = 0;
    for (int k = 0; k < n; ++k) c += (in[k] = Sampson(E, x1[k], x2[k]) < gate);
    if (c > best_count) best_count = c, best = in;
  }
  if (best_count < 15) return out;
  for (int k = 0; k < n; ++k)
    if (best[k]) out.inliers.push_back(k);
  const Eigen::Matrix3d E = EightPoint(x1, x2, out.inliers);
  Eigen::JacobiSVD<Eigen::Matrix3d> s(E, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d U = s.matrixU(), V = s.matrixV();
  if (U.determinant() < 0) U = -U;
  if (V.determinant() < 0) V = -V;
  Eigen::Matrix3d W;
  W << 0, -1, 0, 1, 0, 0, 0, 0, 1;
  const Eigen::Matrix3d Rs[2] = {U * W * V.transpose(), U * W.transpose() * V.transpose()};
  const Eigen::Vector3d ts[2] = {U.col(2), -U.col(2)};
  int best_front = -1;
  for (const auto &Rc : Rs)
    for (const auto &tc : ts) {
      int front = 0;
      for (int k : out.inliers) {
        Eigen::Vector3d X;
        if (TriangulateDLT(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), x1[k], Rc, tc, x2[k], X))
          front += X.z() > 0 && (Rc * X + tc).z() > 0;
      }
      if (front > best_front) best_front = front, out.R = Rc, out.t = tc;
    }
  out.ok = true;
  if (!refine) return out;
  // Levenberg-Marquardt on the 5-DOF essential manifold: R <- Exp(w) R, t <- normalise(t + B dt), Huber-free
  // (inliers only), residual = signed Sampson error in pixels-equivalent normalised units.
  auto cost = [&](const Eigen::Matrix3d &R, const Eigen::Vector3d &t) {
    const Eigen::Matrix3d Ec = Skew(t) * R;
    double c = 0;
    for (int k : out.inliers) { const double r = SampsonSigned(Ec, x1[k], x2[k]); c += r * r; }
    return c;
  };
  double lambda = 1e-3, c0 = cost(out.R, out.t);
  for (int iter = 0; iter < 20; ++iter) {
    Eigen::Vector3d b1 = out.t.unitOrthogonal(), b2 = out.t.cross(b1);
    auto apply = [&](const Eigen::Matrix<double, 5, 1> &d, Eigen::Matrix3d &R, Eigen::Vector3d &t) {
      R = ExpRot(d.head<3>()) * out.R;
      t = (out.t + d(3) * b1 + d(4) * b2).normalized();
    };
    const int m = int(out.inliers.size());
    Eigen::MatrixXd J(m, 5);
    Eigen::VectorXd r(m);
    const Eigen::Matrix3d E0 = Skew(out.t) * out.R;
    for (int i = 0; i < m; ++i) r(i) = SampsonSigned(E0, x1[out.inliers[i]], x2[out.inliers[i]]);
    const double h = 1e-7;
    for (int p = 0; p < 5; ++p) {
      Eigen::Matrix<double, 5, 1> d = Eigen::Matrix<double, 5, 1>::Zero();
      d(p) = h;
      Eigen::Matrix3d Rp;
      Eigen::Vector3d tp;
      apply(d, Rp, tp);
      const Eigen::Matrix3d Ep = Skew(tp) * Rp;
      for (int i = 0; i < m; ++i) J(i, p) = (SampsonSigned(Ep, x1[out.inliers[i]], x2[out.inliers[i]]) - r(i)) / h;
    }
    const Eigen::Matrix<double, 5, 5> H = J.transpose() * J;
    const Eigen::Matrix<double, 5, 1> g = J.transpose() * r;
    bool improved = false;
    for (int tries = 0; tries < 10 && !improved; ++tries) {
      Eigen::Matrix<double, 5, 5> A = H;
      A.diagonal() *= 1 + lambda;
      const Eigen::Matrix<double, 5, 1> d = A.ldlt().solve(-g);
      Eigen::Matrix3d Rn;
      Eigen::Vector3d tn;
      apply(d, Rn, tn);
      const double cn = cost(Rn, tn);
      if (cn < c0) out.R = Rn, out.t = tn, c0 = cn, lambda *= 0.3, improved = true;
      else lambda *= 10;
    }
    if (!improved) break;
  }
  return out;
}

struct PairData {
  std::vector<Eigen::Vector3d> x1, x2;
  std::vector<double> z1, z2, flow;
  std::vector<Match> matches;
};

PairData MakePair(const Frame &a, const Frame &b, const Camera &camera, const Config &config) {
  PairData p;
  p.matches = MatchDescriptors(a.descriptors, b.descriptors, config.match_ratio);
  for (const Match &m : p.matches) {
    p.x1.push_back(Ray(a, m.query, camera));
    p.x2.push_back(Ray(b, m.train, camera));
    p.z1.push_back(a.depth[m.query]);
    p.z2.push_back(b.depth[m.train]);
    p.flow.push_back((a.Pixel(m.query) - b.Pixel(m.train)).norm());
  }
  return p;
}

// Median closed-form metric scale of t over the depth-valid inliers (both frames); -1 if fewer than 5.
double DepthScale(const PairData &p, const TwoView &v) {
  std::vector<double> sc;
  for (int k : v.inliers) {
    if (p.z1[k] > 0) {
      const Eigen::Vector3d a1 = p.x2[k].cross(v.R * (p.x1[k] * p.z1[k])), b1 = p.x2[k].cross(v.t);
      if (b1.squaredNorm() > 1e-12) sc.push_back(-a1.dot(b1) / b1.squaredNorm());
    }
    if (p.z2[k] > 0) {
      const Eigen::Vector3d a2 = p.x1[k].cross(v.R.transpose() * (p.x2[k] * p.z2[k])),
                            b2 = p.x1[k].cross(v.R.transpose() * v.t);
      if (b2.squaredNorm() > 1e-12) sc.push_back(a2.dot(b2) / b2.squaredNorm());
    }
  }
  if (sc.size() < 5) return -1;
  std::sort(sc.begin(), sc.end());
  return sc[sc.size() / 2];
}

// harness wide <seq> <assoc> <calib> <dt> <first> <last> <step>
// line: t dt matches inliers median_flow | raw R(9) t(3) scale | refined R(9) t(3) scale
int Wide(char **argv) {
  const std::string seq = argv[2];
  const std::vector<Assoc> assoc = ReadAssoc(argv[3]);
  const Camera camera = ReadCamera(argv[4]);
  const int dt = std::atoi(argv[5]), first = std::atoi(argv[6]), last = std::atoi(argv[7]), step = std::atoi(argv[8]);
  const Config config;
  const double f = 0.5 * (camera.fx + camera.fy), gate = (1.5 / f) * (1.5 / f);
  for (int t = first; t <= last && t + dt < int(assoc.size()); t += step) {
    const Frame a = Load(seq, assoc[t], t, camera, config), b = Load(seq, assoc[t + dt], t + dt, camera, config);
    const PairData p = MakePair(a, b, camera, config);
    std::vector<double> fl = p.flow;
    std::sort(fl.begin(), fl.end());
    std::printf("%d %d %zu", t, dt, p.x1.size());
    const TwoView raw = EstimateTwoView(p.x1, p.x2, gate, 777 + t, false);
    const TwoView ref = EstimateTwoView(p.x1, p.x2, gate, 777 + t, true);
    std::printf(" %zu %.2f", raw.inliers.size(), fl.empty() ? 0.0 : fl[fl.size() / 2]);
    for (const TwoView *v : {&raw, &ref}) {
      std::printf(" %d", v->ok ? 1 : 0);
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) std::printf(" %.9f", v->R(r, c));
      std::printf(" %.9f %.9f %.9f %.6f", v->t.x(), v->t.y(), v->t.z(), v->ok ? DepthScale(p, *v) : -1.0);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  return 0;
}

// harness bootstrap <seq> <assoc> <calib> <search_from> <track_frames> [b]
// Finds the first pair (a, b), a = search_from, b > a, with median flow > 20 px and > 150 inliers; refined two-view
// pose, depth scale, gated triangulation; then the frozen EstimatePosePnP on frames b+1 .. b+track_frames against
// the fixed bootstrap landmarks (triangulated + depth points of frame b). World frame = camera a.
// Prints the bootstrap summary and one line per tracked frame: i ok inliers correspondences Twc(R9 t3).
int Bootstrap(char **argv) {
  const std::string seq = argv[2];
  const std::vector<Assoc> assoc = ReadAssoc(argv[3]);
  const Camera camera = ReadCamera(argv[4]);
  const int a_index = std::atoi(argv[5]), track = std::atoi(argv[6]);
  const Config config;
  const double f = 0.5 * (camera.fx + camera.fy), gate = (1.5 / f) * (1.5 / f);
  const Frame a = Load(seq, assoc[a_index], a_index, camera, config);
  Frame b;
  PairData p;
  TwoView v;
  int b_index = -1;
  const int fixed_b = argv[7] ? std::atoi(argv[7]) : -1;  // optional explicit second frame
  for (int j = fixed_b > 0 ? fixed_b : a_index + 1; j < a_index + 60; ++j) {
    b = Load(seq, assoc[j], j, camera, config);
    p = MakePair(a, b, camera, config);
    std::vector<double> fl = p.flow;
    std::sort(fl.begin(), fl.end());
    if (fixed_b < 0 && (fl.empty() || fl[fl.size() / 2] <= 20)) continue;
    v = EstimateTwoView(p.x1, p.x2, gate, 99, true);
    if (fixed_b > 0 || (v.ok && v.inliers.size() > 150)) { b_index = j; break; }
  }
  if (b_index < 0) { std::printf("no bootstrap pair found\n"); return 1; }
  const double s = DepthScale(p, v);
  std::printf("BOOT a %d b %d matches %zu inliers %zu scale %.4f\n", a_index, b_index, p.x1.size(), v.inliers.size(), s);
  std::printf("BOOTPOSE");
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) std::printf(" %.9f", v.R(r, c));
  std::printf(" %.9f %.9f %.9f\n", s * v.t.x(), s * v.t.y(), s * v.t.z());
  // Without metric scale (fewer than 5 depth inliers) the bootstrap continues up to scale (unit baseline) so that
  // rotation and tracking can still be judged; translations are then scale-free.
  const double scale = s > 0 ? s : 1.0;
  if (s <= 0) std::printf("NOSCALE: continuing with unit baseline (translations up to scale)\n");
  const Eigen::Vector3d tb = scale * v.t;  // Tcw of b (world = a)
  Eigen::Matrix3d K;
  K << camera.fx, 0, camera.cx, 0, camera.fy, camera.cy, 0, 0, 1;
  const Eigen::Matrix3d F = K.inverse().transpose() * Skew(tb) * v.R * K.inverse();  // x_b^T F x_a = 0
  const double cos_par = std::cos(3.0 * M_PI / 180.0);
  std::vector<Eigen::Vector3d> landmarks;
  std::vector<Descriptor> descriptors;
  int tri = 0, tri_shelf = 0, depth_pts = 0, rejected_epi = 0, rejected_par = 0, rejected_z = 0, rejected_rep = 0;
  std::vector<bool> used_b(b.keypoints.size(), false);
  for (const Match &m : p.matches) {
    const int ka = m.query, kb = m.train;
    if (b.depth[kb] > 0) continue;  // depth points are added below
    const Eigen::Vector3d pa(a.keypoints[ka].x, a.keypoints[ka].y, 1), pb(b.keypoints[kb].x, b.keypoints[kb].y, 1);
    const Eigen::Vector3d lb = F * pa, la = F.transpose() * pb;
    const double epi = 0.5 * (std::abs(pb.dot(lb)) / lb.head<2>().norm() + std::abs(pa.dot(la)) / la.head<2>().norm());
    if (epi > 1.5) { ++rejected_epi; continue; }
    Eigen::Vector3d X;
    if (!TriangulateDLT(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), Ray(a, ka, camera), v.R, tb, Ray(b, kb, camera), X)) continue;
    const Eigen::Vector3d Xb = v.R * X + tb;
    if (!(X.z() >= 0.2 && X.z() <= 40 && Xb.z() >= 0.2 && Xb.z() <= 40)) { ++rejected_z; continue; }
    const Eigen::Vector3d cb = -v.R.transpose() * tb, r1 = X, r2 = X - cb;
    if (r1.dot(r2) > cos_par * r1.norm() * r2.norm()) { ++rejected_par; continue; }
    if ((camera.Project(X) - a.Pixel(ka)).norm() > 2.0 || (camera.Project(Xb) - b.Pixel(kb)).norm() > 2.0) { ++rejected_rep; continue; }
    landmarks.push_back(X);
    descriptors.push_back(b.descriptors[kb]);
    used_b[kb] = true;
    ++tri;
    tri_shelf += !(a.depth[ka] > 0);
  }
  const Eigen::Matrix3d Rwb = v.R.transpose();
  const Eigen::Vector3d twb = -Rwb * tb;
  for (size_t k = 0; k < b.keypoints.size(); ++k)
    if (b.depth[k] > 0 && !used_b[k]) {
      landmarks.push_back(Rwb * camera.BackProject(b.Pixel(int(k)), b.depth[k]) + twb);
      descriptors.push_back(b.descriptors[k]);
      ++depth_pts;
    }
  std::printf("LANDMARKS triangulated %d (no depth in either view %d) depth %d | rejected: epipolar %d parallax %d depth-range %d reprojection %d\n",
              tri, tri_shelf, depth_pts, rejected_epi, rejected_par, rejected_z, rejected_rep);
  for (int i = b_index + 1; i <= b_index + track && i < int(assoc.size()); ++i) {
    const Frame c = Load(seq, assoc[i], i, camera, config);
    std::vector<Eigen::Vector3d> X;
    std::vector<Eigen::Vector2d> uv;
    int from_tri = 0;
    for (const Match &m : MatchDescriptors(descriptors, c.descriptors, config.match_ratio)) {
      X.push_back(landmarks[m.query]);
      uv.push_back(c.Pixel(m.train));
      from_tri += m.query < tri;
    }
    const PnPResult r = EstimatePosePnP(X, uv, camera, config.pnp);
    const bool tracked = r.ok && r.num_inliers >= config.track_min_inliers &&
                         double(r.num_inliers) / std::max<size_t>(1, X.size()) >= config.track_min_inlier_ratio;
    const Eigen::Matrix3d Rwc = r.T.R.transpose();
    const Eigen::Vector3d twc = -Rwc * r.T.t;
    std::printf("TRACK %d %d %d %zu %d", i, tracked ? 1 : 0, r.num_inliers, X.size(), from_tri);
    for (int rr = 0; rr < 3; ++rr)
      for (int cc = 0; cc < 3; ++cc) std::printf(" %.9f", Rwc(rr, cc));
    std::printf(" %.9f %.9f %.9f %s\n", twc.x(), twc.y(), twc.z(), r.ok ? "ok" : r.reason.c_str());
    std::fflush(stdout);
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc >= 9 && std::string(argv[1]) == "wide") return Wide(argv);
  if (argc >= 7 && std::string(argv[1]) == "bootstrap") return Bootstrap(argv);
  if (argc >= 8 && std::string(argv[1]) == "pairs") return Pairs(argv);
  if (argc >= 7 && std::string(argv[1]) == "epipolar") return Epipolar(argv);
  std::fprintf(stderr, "usage: see header\n");
  return 2;
}
