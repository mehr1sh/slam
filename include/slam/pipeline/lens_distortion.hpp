#pragma once

// Brown-Conrady / OpenCV 5-parameter lens distortion (radial k1, k2, k3; tangential p1, p2),
// standard library only. Implemented in src/pipeline/lens_distortion.cpp (compiled into scratch_core).
//
// Model, on normalised camera coordinates (x, y) = ((u - cx) / fx, (v - cy) / fy):
//   r2 = x^2 + y^2,  radial = 1 + k1 r2 + k2 r2^2 + k3 r2^3
//   x_d = x radial + 2 p1 x y + p2 (r2 + 2 x^2)
//   y_d = y radial + p1 (r2 + 2 y^2) + 2 p2 x y
// "distort" maps an ideal (undistorted, pinhole) point to where the real lens images it;
// "undistort" inverts that map numerically (damped Newton, see undistortNormalized).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace scratch {

struct Vec2 {
  double x = 0.0, y = 0.0;
};

// Interleaved 8-bit image (row-major, `channels` samples per pixel).
struct Image {
  int width = 0, height = 0, channels = 0;
  std::vector<std::uint8_t> pixels;
  std::uint8_t at(int x, int y, int ch) const {
    return pixels[static_cast<std::size_t>((y * width + x) * channels + ch)];
  }
};

// Pinhole intrinsics in pixels.
struct Calibration {
  double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
  Vec2 normalize(Vec2 pixel) const { return {(pixel.x - cx) / fx, (pixel.y - cy) / fy}; }
};

// NOTE the member order k1, k2, k3, p1, p2 (brace-initialisation follows it). OpenCV / ROS order
// the same five numbers as k1, k2, p1, p2, k3.
struct DistortionCoefficients {
  double k1 = 0.0, k2 = 0.0, k3 = 0.0, p1 = 0.0, p2 = 0.0;
};

// d(distorted) / d(undistorted), normalised coordinates: [dxdx dxdy; dydx dydy].
struct DistortionJacobian {
  double dxdx = 0.0, dxdy = 0.0, dydx = 0.0, dydy = 0.0;
};

struct UndistortionResult {
  Vec2 point;              // the undistorted estimate (normalised or pixel, as the function says)
  bool converged = false;  // residual <= tolerance
  int iterations = 0;      // Newton iterations performed (0 = the start point already satisfied tolerance)
  double residual = 0.0;   // |distort(point) - input| (normalised units for undistortNormalized, pixels for undistortPixel)
};

Vec2 distortNormalized(Vec2 point, const DistortionCoefficients &coefficients);
DistortionJacobian distortionJacobian(Vec2 point, const DistortionCoefficients &coefficients);

// Damped Newton inversion of distortNormalized, starting at `distorted`. A Newton step is accepted only if
// it lowers the residual; otherwise it is halved (up to 30 times). The iteration stops when the residual is
// <= tolerance (converged = true), when no halving lowers the residual, on a singular Jacobian, or after
// maxIterations. The returned point is always the best (lowest-residual) estimate found and is finite.
// `tolerance` is in NORMALISED units. Throws std::invalid_argument on maxIterations < 0 or tolerance <= 0.
UndistortionResult undistortNormalized(Vec2 distorted, const DistortionCoefficients &coefficients,
                                       int maxIterations = 20, double tolerance = 1e-12);

Vec2 distortPixel(Vec2 undistortedPixel, const Calibration &calibration,
                  const DistortionCoefficients &coefficients);
// Pixel wrapper of undistortNormalized: `tolerance` is passed through unchanged, so it is in NORMALISED
// units (1e-9 normalised ~ 5e-7 px at f ~ 500 px); the reported `residual` is re-measured in PIXELS.
// `converged` is the normalised-space flag. Throws std::invalid_argument on invalid intrinsics.
UndistortionResult undistortPixel(Vec2 distortedPixel, const Calibration &calibration,
                                  const DistortionCoefficients &coefficients, int maxIterations = 20,
                                  double tolerance = 1e-9);

// Undistorted image with the SAME intrinsics: each output pixel is inverse-mapped through distortPixel and
// sampled bilinearly (0 outside the source). Throws std::invalid_argument on an invalid image/calibration.
Image undistortImage(const Image &distortedImage, const Calibration &calibration,
                     const DistortionCoefficients &coefficients);

}  // namespace scratch
