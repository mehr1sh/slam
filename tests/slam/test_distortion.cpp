// Lens distortion: scratch::lens_distortion (damped Newton), the Intrinsics wrappers (UndistortPixel /
// DistortPixel / projectPointDistorted) and the distortion path of MatchFrames.

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "check.hpp"
#include "frontend.hpp"
#include "projection.hpp"
#include "slam/pipeline/lens_distortion.hpp"

using scratch::DistortionCoefficients;

namespace {

// TUM freiburg1 RGB (d0..d4 interpreted as k1 k2 p1 p2 k3).
Intrinsics Fr1() {
  Intrinsics K{517.3, 516.5, 318.6, 255.3};
  K.k1 = 0.2624, K.k2 = -0.9531, K.p1 = -0.0054, K.p2 = 0.0026, K.k3 = 1.1633;
  return K;
}

bool BitEqual(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }
bool BitEqual(const Eigen::Vector2d &a, const Eigen::Vector2d &b) { return BitEqual(a.x(), b.x()) && BitEqual(a.y(), b.y()); }
bool BitEqual(const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
  return BitEqual(a.x(), b.x()) && BitEqual(a.y(), b.y()) && BitEqual(a.z(), b.z());
}

// Two synthetic frames whose descriptors match 1:1 (keypoint k of frame i <-> keypoint k of frame j).
void MakeFrames(scratch::FrameFeatures &fi, scratch::FrameFeatures &fj, scratch::PngImage &di, scratch::PngImage &dj) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> ux(0.f, 639.99f), uy(0.f, 479.99f);
  const float corners[][2] = {{0.f, 0.f}, {639.5f, 0.f}, {0.f, 479.5f}, {639.5f, 479.5f}, {318.6f, 255.3f}};
  for (int k = 0; k < 60; ++k) {
    features::Keypoint a, b;
    if (k < 5)
      a.x = corners[k][0], a.y = corners[k][1];
    else
      a.x = ux(rng), a.y = uy(rng);
    b.x = std::min(639.9f, a.x + 3.25f), b.y = std::min(479.9f, a.y + 1.5f);
    features::BriefDescriptor d;
    for (int w = 0; w < 4; ++w) d.bits[w] = (uint64_t(rng()) << 32) | rng();
    fi.keypoints.push_back(a), fj.keypoints.push_back(b);
    fi.descriptors.push_back(d), fj.descriptors.push_back(d);
    for (auto *f : {&fi, &fj}) {
      f->descriptor_valid.push_back(true);
      f->level.push_back(0);
      f->scale.push_back(1.f);
    }
  }
  for (auto *d : {&di, &dj}) {
    d->width = 640, d->height = 480, d->channels = 1, d->bit_depth = 16;
    d->samples.resize(640 * 480);
    for (int y = 0; y < 480; ++y)
      for (int x = 0; x < 640; ++x) d->samples[size_t(y) * 640 + x] = uint16_t(3000 + 7 * x + 11 * y);  // unique per pixel
  }
  di.samples[0] = 0;  // one keypoint without depth
}

}  // namespace

int main() {
  const Intrinsics K = Fr1();
  const scratch::Calibration C{K.fx, K.fy, K.cx, K.cy};
  const DistortionCoefficients D{K.k1, K.k2, K.k3, K.p1, K.p2};

  std::printf("1. round trips over the whole 640x480 image (fr1 coefficients)\n");
  {
    double max_back = 0, max_fwd = 0, max_res = 0;
    int n = 0, not_conv = 0, max_it = 0, sum_it = 0;
    std::vector<double> xs, ys;
    for (int x = 0; x < 640; x += 8) xs.push_back(x);
    for (int y = 0; y < 480; y += 8) ys.push_back(y);
    xs.push_back(639), ys.push_back(479), xs.push_back(639.999), ys.push_back(479.999);
    for (double x : xs)
      for (double y : ys) {
        const Eigen::Vector2d raw(x, y);
        bool conv = false;
        const Eigen::Vector2d u = UndistortPixel(raw, K, &conv);
        const Eigen::Vector2d back = DistortPixel(u, K);
        max_back = std::max(max_back, (back - raw).norm());
        const scratch::UndistortionResult r = scratch::undistortPixel({x, y}, C, D);
        max_it = std::max(max_it, r.iterations), sum_it += r.iterations;
        max_res = std::max(max_res, r.residual);
        not_conv += !conv;
        // undistorted -> distorted -> undistorted
        const Eigen::Vector2d u2 = UndistortPixel(DistortPixel(raw, K), K);
        max_fwd = std::max(max_fwd, (u2 - raw).norm());
        ++n;
      }
    CHECK(not_conv == 0, "all %d grid points converge (%d did not)", n, not_conv);
    CHECK(max_back < 1e-6, "raw -> undistort -> distort: max error %.3g px < 1e-6", max_back);
    CHECK(max_fwd < 1e-6, "undist -> distort -> undistort: max error %.3g px < 1e-6", max_fwd);
    CHECK(max_res < 1e-6, "reported residual max %.3g px < 1e-6", max_res);
    CHECK(max_it <= 8, "Newton iterations: max %d, mean %.2f (<= 8)", max_it, double(sum_it) / n);
    const Eigen::Vector2d corner = UndistortPixel(Eigen::Vector2d(0, 0), K);
    CHECK((corner - Eigen::Vector2d(0, 0)).norm() > 1.0, "the corner moves (%.2f, %.2f): distortion is active",
          corner.x(), corner.y());
  }

  std::printf("2. zero distortion: exact bypass\n");
  {
    const Intrinsics Z{517.3, 516.5, 318.6, 255.3};
    CHECK(!Z.HasDistortion() && K.HasDistortion(), "HasDistortion false for zero, true for fr1");
    Intrinsics one = Z;
    one.p2 = 1e-300;
    CHECK(one.HasDistortion(), "any single non-zero coefficient counts");
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(-1e3, 1e3);
    bool same = true, conv = true;
    for (int k = 0; k < 1000; ++k) {
      const Eigen::Vector2d p(u(rng) + 0.1 / 3.0, u(rng) * M_PI);
      bool c = false;
      same = same && BitEqual(UndistortPixel(p, Z, &c), p) && BitEqual(DistortPixel(p, Z), p);
      conv = conv && c;
      const Eigen::Vector3d X(u(rng), u(rng), 5 + std::abs(u(rng)));
      double z1, z2;
      same = same && BitEqual(projectPointDistorted(X, Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.1, 0, 0), Z, &z1),
                              projectPoint(X, Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.1, 0, 0), Z, &z2)) &&
             BitEqual(z1, z2);
    }
    CHECK(same, "UndistortPixel / DistortPixel / projectPointDistorted bit-identical to the input / pinhole");
    CHECK(conv, "converged flag true on bypass");
    const scratch::UndistortionResult r = scratch::undistortPixel({12.3, 45.6}, C, DistortionCoefficients{});
    // (the library itself normalises and de-normalises, so only the Intrinsics wrappers are bit-exact)
    CHECK(r.converged && r.iterations == 0 && std::abs(r.point.x - 12.3) < 1e-12 && std::abs(r.point.y - 45.6) < 1e-12,
          "scratch::undistortPixel with zero coefficients: 0 iterations, point unchanged to 1e-12");
  }

  std::printf("3. distortion Jacobian vs central differences\n");
  {
    double max_err = 0;
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(-0.7, 0.7);
    for (int k = 0; k < 200; ++k) {
      const scratch::Vec2 p{u(rng), u(rng)};
      const scratch::DistortionJacobian J = scratch::distortionJacobian(p, D);
      const double h = 1e-6;
      const scratch::Vec2 xp = scratch::distortNormalized({p.x + h, p.y}, D), xm = scratch::distortNormalized({p.x - h, p.y}, D);
      const scratch::Vec2 yp = scratch::distortNormalized({p.x, p.y + h}, D), ym = scratch::distortNormalized({p.x, p.y - h}, D);
      const double fd[4] = {(xp.x - xm.x) / (2 * h), (yp.x - ym.x) / (2 * h), (xp.y - xm.y) / (2 * h), (yp.y - ym.y) / (2 * h)};
      const double an[4] = {J.dxdx, J.dxdy, J.dydx, J.dydy};
      for (int i = 0; i < 4; ++i) max_err = std::max(max_err, std::abs(fd[i] - an[i]));
    }
    CHECK(max_err < 1e-7, "max |analytic - numeric| = %.3g < 1e-7", max_err);
  }

  std::printf("4. strong distortion: stable and honest\n");
  {
    const DistortionCoefficients S{-2.5, 4.0, -3.0, 0.2, -0.15};  // folds the image: not invertible everywhere
    int nan = 0, conv = 0, notconv = 0, dishonest = 0, worse = 0;
    for (double x = -2.0; x <= 2.0; x += 0.05)
      for (double y = -2.0; y <= 2.0; y += 0.05) {
        const scratch::UndistortionResult r = scratch::undistortNormalized({x, y}, S, 20, 1e-12);
        if (!std::isfinite(r.point.x) || !std::isfinite(r.point.y) || !std::isfinite(r.residual)) {
          ++nan;
          continue;
        }
        const scratch::Vec2 d = scratch::distortNormalized(r.point, S);
        const double true_res = std::hypot(d.x - x, d.y - y);
        if (std::abs(true_res - r.residual) > 1e-12 * (1 + true_res) || r.converged != (true_res <= 1e-12)) ++dishonest;
        const scratch::Vec2 d0 = scratch::distortNormalized({x, y}, S);
        if (true_res > std::hypot(d0.x - x, d0.y - y)) ++worse;  // never worse than the start point
        (r.converged ? conv : notconv)++;
      }
    CHECK(nan == 0, "no NaN / inf (%d)", nan);
    CHECK(dishonest == 0, "reported residual and converged flag match the recomputed residual (%d mismatches)", dishonest);
    CHECK(worse == 0, "the estimate is never worse than the start point (%d)", worse);
    CHECK(notconv > 0 && conv > 0, "both outcomes occur: %d converged, %d not converged", conv, notconv);
    bool c = true;
    Intrinsics KS{517.3, 516.5, 318.6, 255.3};
    KS.k1 = -2.5, KS.k2 = 4.0, KS.k3 = -3.0;
    int bad = 0, nc = 0;
    for (double x = -300; x <= 940; x += 20)
      for (double y = -300; y <= 780; y += 20) {
        const Eigen::Vector2d p = UndistortPixel(Eigen::Vector2d(x, y), KS, &c);
        bad += !p.allFinite();
        nc += !c;
      }
    CHECK(bad == 0, "UndistortPixel finite everywhere under strong distortion (%d non-converged reported)", nc);
  }

  std::printf("5. MatchFrames: zero vs non-zero distortion\n");
  {
    scratch::FrameFeatures fi, fj;
    scratch::PngImage di, dj;
    MakeFrames(fi, fj, di, dj);
    scratch::FrontendParams params;
    const Intrinsics Z{517.3, 516.5, 318.6, 255.3};
    const scratch::PairMatches pz = scratch::MatchFrames(fi, fj, di, dj, Z, params);
    const scratch::PairMatches pd = scratch::MatchFrames(fi, fj, di, dj, K, params);
    CHECK(pz.correspondences.size() == 60 && pd.correspondences.size() == 60, "60 correspondences each (%zu, %zu)",
          pz.correspondences.size(), pd.correspondences.size());
    // pre-change behaviour, written out: uv = keypoint pixel, depth at the truncated pixel, pinhole back-projection
    bool zero_same = true;
    int raw_depth_ok = 0, moved = 0, depth_differs_at_undist = 0, x_ok = 0, n3d = 0;
    for (const scratch::Correspondence &c : pz.correspondences) {
      const features::Keypoint &a = fi.keypoints[c.query], &b = fj.keypoints[c.train];
      const uint16_t dr = di.samples[size_t(int(a.y)) * 640 + int(a.x)];
      Eigen::Vector3d X = Eigen::Vector3d::Zero();
      if (dr > 0) {
        const double Zm = dr / params.depth_scale;
        X = Eigen::Vector3d((a.x - Z.cx) / Z.fx * Zm, (a.y - Z.cy) / Z.fy * Zm, Zm);
      }
      zero_same = zero_same && c.query == c.train && BitEqual(c.uv_i, Eigen::Vector2d(a.x, a.y)) &&
                  BitEqual(c.uv_j, Eigen::Vector2d(b.x, b.y)) && c.depth_raw_i == dr && c.has_3d == (dr > 0) &&
                  BitEqual(c.X_i, X);
    }
    CHECK(zero_same, "zero distortion: correspondences bit-identical to the pre-change computation");
    for (size_t k = 0; k < pd.correspondences.size(); ++k) {
      const scratch::Correspondence &c = pd.correspondences[k], &z = pz.correspondences[k];
      const features::Keypoint &a = fi.keypoints[c.query];
      const uint16_t dr = di.samples[size_t(int(a.y)) * 640 + int(a.x)];
      raw_depth_ok += c.depth_raw_i == dr && c.depth_raw_j == z.depth_raw_j && c.has_3d == z.has_3d;
      const Eigen::Vector2d u = UndistortPixel(Eigen::Vector2d(a.x, a.y), K);
      moved += (c.uv_i - z.uv_i).norm() > 1e-3 && BitEqual(c.uv_i, u);
      const int ux = int(u.x()), uy = int(u.y());
      if (ux >= 0 && uy >= 0 && ux < 640 && uy < 480 && (ux != int(a.x) || uy != int(a.y)))
        depth_differs_at_undist += di.samples[size_t(uy) * 640 + ux] != c.depth_raw_i;
      if (c.has_3d) {
        ++n3d;
        const double Zm = dr / params.depth_scale;
        const Eigen::Vector3d X((u.x() - K.cx) / K.fx * Zm, (u.y() - K.cy) / K.fy * Zm, Zm);
        x_ok += (c.X_i - X).norm() < 1e-12;
        // the 3D point projects (pinhole) onto the undistorted pixel
        x_ok -= (projectPoint(c.X_i, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), K) - u).norm() > 1e-9;
      }
    }
    CHECK(raw_depth_ok == 60, "distortion: depth read at the RAW truncated pixel (%d/60)", raw_depth_ok);
    CHECK(moved >= 55, "distortion: uv = UndistortPixel(raw) and differs from raw (%d/60; the principal point barely moves)", moved);
    CHECK(depth_differs_at_undist > 0, "the undistorted pixel would give a different depth for %d keypoints",
          depth_differs_at_undist);
    CHECK(n3d == 59 && x_ok == n3d, "distortion: X_i back-projected along the undistorted ray (%d/%d)", x_ok, n3d);
  }
  return scratch_test::Finish("test_distortion");
}
