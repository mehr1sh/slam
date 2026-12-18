// Keypoint depth sampling (detail::SampleKeypointDepth, the rule PrepareSlamFrame stores in SlamFrame::depth and BA's
// depth residual measures against) on synthetic depth images with known analytic depth.
//
// Phase 3 audit findings locked in here:
//   * On a slanted plane the truncated-pixel depth is biased by |grad Z| * frac(x) (up to one pixel of slope); the
//     bilinear sample is exact for a plane (bilinear interpolation reproduces affine functions).
//   * Validity is the truncated-pixel rule: invalid (0) centre or a 3x3 depth edge -> 0, unchanged by bilinear.
//   * If the 2x2 bilinear support straddles an invalid pixel, or (with the edge gate on, the default) a
//     discontinuity, the truncated value is kept. With depth_edge_m = 0 a discontinuity IS interpolated.
//   * Coordinates in (-1, 0) truncate to pixel 0 (int() rounds toward zero); keypoint detectors never produce them.
//   * The frontend (MatchFrames) still back-projects new points at the truncated pixel; SlamParams::
//     landmark_depth_bilinear switches tracking/landmark creation to this sample (Phase 3 experiment).

#include <cmath>
#include <cstdio>
#include <random>

#include "check.hpp"
#include "slam/slam/tracking.hpp"

using namespace scratch;

namespace {

constexpr double kScale = 5000.0;

PngImage MakeDepth(int w, int h, double (*z)(double, double)) {
  PngImage D;
  D.width = w, D.height = h, D.channels = 1, D.bit_depth = 16;
  D.samples.resize(size_t(w) * h);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const double v = z(x, y);
      D.samples[size_t(y) * w + x] = v > 0 ? uint16_t(std::lround(v * kScale)) : 0;
    }
  return D;
}

// 1 m + 2 mm/pixel in x + 1 mm/pixel in y: a strongly slanted plane (values exact in 0.2 mm PNG units).
double Plane(double x, double y) { return 1.0 + 0.002 * x + 0.001 * y; }
double Step(double x, double) { return x < 20 ? 1.0 : 1.5; }
double Sphere(double x, double y) { return 2.0 - std::sqrt(std::max(0.0, 1.0 - ((x - 32) * (x - 32) + (y - 32) * (y - 32)) * 1e-4)); }

}  // namespace

int main() {
  FrontendParams fp;
  fp.depth_scale = kScale;
  FrontendParams fp_edge = fp;
  fp_edge.depth_edge_m = 0.05;

  std::printf("1. slanted plane: bilinear exact, truncation biased by slope * frac\n");
  {
    const PngImage D = MakeDepth(64, 64, Plane);
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> U(2.0, 60.0);
    double max_bil = 0, max_trunc = 0, mean_trunc = 0;
    const int n = 2000;
    for (int i = 0; i < n; ++i) {
      const double x = U(rng), y = U(rng);
      const detail::DepthSample s = detail::SampleKeypointDepth(D, x, y, fp_edge);
      const double truth = Plane(x, y), trunc = Plane(int(x), int(y));
      max_bil = std::max(max_bil, std::abs(s.depth - truth));
      max_trunc = std::max(max_trunc, std::abs(trunc - truth));
      mean_trunc += (trunc - truth) / n;
      CHECK(i > 0 || std::abs(s.grad - 0.5 * std::hypot(0.004, 0.002)) < 1e-9, "gradient = |grad Z| (central differences)");
    }
    std::printf("    max |bilinear - truth| %.4f mm, max |truncated - truth| %.3f mm, truncated mean bias %.3f mm\n",
                1e3 * max_bil, 1e3 * max_trunc, 1e3 * mean_trunc);
    CHECK(max_bil < 1e-6, "bilinear sample reproduces the plane (< 1 um)");
    CHECK(max_trunc > 2e-3 && mean_trunc < -1e-3, "truncated sample is biased low by ~half a pixel of slope");
  }

  std::printf("2. integer pixel: identical to truncation\n");
  {
    const PngImage D = MakeDepth(64, 64, Plane);
    const detail::DepthSample s = detail::SampleKeypointDepth(D, 10.0, 20.0, fp);
    CHECK(std::abs(s.depth - Plane(10, 20)) < 1e-12, "depth at an integer location is the stored pixel");
  }

  std::printf("3. discontinuity: never interpolates across surfaces\n");
  {
    const PngImage D = MakeDepth(40, 40, Step);
    const detail::DepthSample near_edge_strict = detail::SampleKeypointDepth(D, 19.5, 10.3, fp_edge);
    CHECK(near_edge_strict.depth == 0.0, "3x3 depth-edge test rejects a keypoint next to a 0.5 m step");
    const detail::DepthSample no_gate = detail::SampleKeypointDepth(D, 19.5, 10.3, fp);
    // Documented behaviour (not a defect at defaults): with depth_edge_m = 0 the bilinear support is not tested for
    // discontinuities, so a keypoint on the step reads a mixture of the two surfaces. The SLAM/odometry default
    // (PipelineParams: depth_edge_m = 0.012) gates this; the mixture is then bounded by the gate (< 12 mm).
    CHECK(std::abs(no_gate.depth - 1.25) < 1e-9, "edge gate disabled: bilinear mixes the two surfaces (%.4f m)",
          no_gate.depth);
    const detail::DepthSample far = detail::SampleKeypointDepth(D, 5.7, 10.3, fp_edge);
    CHECK(far.depth == 1.0, "flat region away from the step: exact");
  }

  std::printf("4. invalid pixels\n");
  {
    PngImage D = MakeDepth(40, 40, Plane);
    D.samples[size_t(10) * 40 + 10] = 0;
    CHECK(detail::SampleKeypointDepth(D, 10.4, 10.4, fp).depth == 0.0, "invalid centre pixel -> no depth");
    const detail::DepthSample s = detail::SampleKeypointDepth(D, 9.6, 9.6, fp);
    CHECK(std::abs(s.depth - Plane(9, 9)) < 1e-12, "invalid pixel in the 2x2 support -> truncated value (%.5f)", s.depth);
    CHECK(detail::SampleKeypointDepth(D, 9.6, 9.6, fp_edge).depth == 0.0, "edge gate rejects an invalid 3x3 neighbour");
    CHECK(detail::SampleKeypointDepth(D, -1.5, 3, fp).depth == 0.0 && detail::SampleKeypointDepth(D, 40.2, 3, fp).depth == 0.0,
          "out of bounds -> no depth");
    CHECK(detail::SampleKeypointDepth(D, 39.5, 5.5, fp).depth > 0, "last column: truncated value (no 2x2 support)");
  }

  std::printf("5. curved surface: bilinear error << truncation error\n");
  {
    const PngImage D = MakeDepth(64, 64, Sphere);
    std::mt19937 rng(2);
    std::uniform_real_distribution<double> U(4.0, 60.0);
    double eb = 0, et = 0;
    for (int i = 0; i < 2000; ++i) {
      const double x = U(rng), y = U(rng);
      eb += std::pow(detail::SampleKeypointDepth(D, x, y, fp_edge).depth - Sphere(x, y), 2);
      et += std::pow(Sphere(int(x), int(y)) - Sphere(x, y), 2);
    }
    eb = std::sqrt(eb / 2000), et = std::sqrt(et / 2000);
    std::printf("    rms error: bilinear %.4f mm, truncated %.4f mm\n", 1e3 * eb, 1e3 * et);
    CHECK(eb < 0.5 * et, "bilinear at least halves the sampling error on a curved surface");
  }

  std::printf("6. noise: bilinear does not amplify per-pixel noise\n");
  {
    PngImage D = MakeDepth(64, 64, Plane);
    std::mt19937 rng(3);
    std::normal_distribution<double> N(0.0, 0.002 * kScale);
    for (auto &v : D.samples) v = uint16_t(std::lround(v + N(rng)));
    std::uniform_real_distribution<double> U(2.0, 60.0);
    double eb = 0, et = 0;
    for (int i = 0; i < 4000; ++i) {
      const double x = U(rng), y = U(rng);
      eb += std::pow(detail::SampleKeypointDepth(D, x, y, fp).depth - Plane(x, y), 2);
      et += std::pow(D.samples[size_t(int(y)) * 64 + int(x)] / kScale - Plane(x, y), 2);
    }
    eb = std::sqrt(eb / 4000), et = std::sqrt(et / 4000);
    std::printf("    rms error with 2 mm pixel noise: bilinear %.3f mm, truncated %.3f mm\n", 1e3 * eb, 1e3 * et);
    CHECK(eb <= et, "bilinear error <= truncated error under pixel noise");
  }

  return scratch_test::Finish("test_depth_sampling");
}
