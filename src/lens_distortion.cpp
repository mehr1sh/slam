#include "scratch/lens_distortion.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace scratch {
namespace {

double bilinear(const Image& image, double x, double y, int channel) {
    if (x < 0.0 || y < 0.0 || x > image.width - 1.0 ||
        y > image.height - 1.0)
        return 0.0;

    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, image.width - 1);
    const int y1 = std::min(y0 + 1, image.height - 1);
    const double ax = x - x0;
    const double ay = y - y0;
    const double top = (1.0 - ax) * image.at(x0, y0, channel) +
                       ax * image.at(x1, y0, channel);
    const double bottom = (1.0 - ax) * image.at(x0, y1, channel) +
                          ax * image.at(x1, y1, channel);
    return (1.0 - ay) * top + ay * bottom;
}

void validateCalibration(const Calibration& calibration) {
    if (!std::isfinite(calibration.fx) || !std::isfinite(calibration.fy) ||
        !std::isfinite(calibration.cx) || !std::isfinite(calibration.cy) ||
        calibration.fx <= 0.0 || calibration.fy <= 0.0)
        throw std::invalid_argument("Lens distortion requires valid camera intrinsics");
}

}  // namespace

Vec2 distortNormalized(Vec2 point,
                       const DistortionCoefficients& coefficients) {
    const double x = point.x;
    const double y = point.y;
    const double r2 = x * x + y * y;
    const double r4 = r2 * r2;
    const double r6 = r4 * r2;
    const double radial = 1.0 + coefficients.k1 * r2 +
                          coefficients.k2 * r4 + coefficients.k3 * r6;
    return {
        x * radial + 2.0 * coefficients.p1 * x * y +
            coefficients.p2 * (r2 + 2.0 * x * x),
        y * radial + coefficients.p1 * (r2 + 2.0 * y * y) +
            2.0 * coefficients.p2 * x * y
    };
}

DistortionJacobian distortionJacobian(
    Vec2 point, const DistortionCoefficients& coefficients) {
    const double x = point.x;
    const double y = point.y;
    const double r2 = x * x + y * y;
    const double r4 = r2 * r2;
    const double radial = 1.0 + coefficients.k1 * r2 +
                          coefficients.k2 * r4 + coefficients.k3 * r4 * r2;
    const double radialSlope = coefficients.k1 + 2.0 * coefficients.k2 * r2 +
                               3.0 * coefficients.k3 * r4;
    const double drdx = 2.0 * x * radialSlope;
    const double drdy = 2.0 * y * radialSlope;

    return {
        radial + x * drdx + 2.0 * coefficients.p1 * y +
            6.0 * coefficients.p2 * x,
        x * drdy + 2.0 * coefficients.p1 * x +
            2.0 * coefficients.p2 * y,
        y * drdx + 2.0 * coefficients.p1 * x +
            2.0 * coefficients.p2 * y,
        radial + y * drdy + 6.0 * coefficients.p1 * y +
            2.0 * coefficients.p2 * x
    };
}

UndistortionResult undistortNormalized(
    Vec2 distorted, const DistortionCoefficients& coefficients,
    int maxIterations, double tolerance) {
    if (maxIterations < 0 || !std::isfinite(tolerance) || tolerance <= 0.0)
        throw std::invalid_argument("Invalid undistortion solver settings");

    Vec2 estimate = distorted;
    UndistortionResult result{estimate, false, 0, 0.0};
    for (int iteration = 0; iteration <= maxIterations; ++iteration) {
        const Vec2 predicted = distortNormalized(estimate, coefficients);
        const Vec2 error{predicted.x - distorted.x,
                         predicted.y - distorted.y};
        const double residual = std::hypot(error.x, error.y);
        result = {estimate, residual <= tolerance, iteration, residual};
        if (result.converged || iteration == maxIterations) return result;

        const DistortionJacobian jacobian =
            distortionJacobian(estimate, coefficients);
        const double determinant = jacobian.dxdx * jacobian.dydy -
                                   jacobian.dxdy * jacobian.dydx;
        if (!std::isfinite(determinant) || std::abs(determinant) < 1e-15)
            return result;

        const double stepX = (jacobian.dydy * error.x -
                              jacobian.dxdy * error.y) / determinant;
        const double stepY = (-jacobian.dydx * error.x +
                              jacobian.dxdx * error.y) / determinant;
        estimate.x -= stepX;
        estimate.y -= stepY;
        if (!std::isfinite(estimate.x) || !std::isfinite(estimate.y))
            return result;
    }
    return result;
}

Vec2 distortPixel(Vec2 undistortedPixel, const Calibration& calibration,
                  const DistortionCoefficients& coefficients) {
    validateCalibration(calibration);
    const Vec2 normalized = calibration.normalize(undistortedPixel);
    const Vec2 distorted = distortNormalized(normalized, coefficients);
    return {calibration.fx * distorted.x + calibration.cx,
            calibration.fy * distorted.y + calibration.cy};
}

UndistortionResult undistortPixel(
    Vec2 distortedPixel, const Calibration& calibration,
    const DistortionCoefficients& coefficients,
    int maxIterations, double tolerance) {
    validateCalibration(calibration);
    const Vec2 distorted = calibration.normalize(distortedPixel);
    UndistortionResult result = undistortNormalized(
        distorted, coefficients, maxIterations, tolerance);
    result.point = {calibration.fx * result.point.x + calibration.cx,
                    calibration.fy * result.point.y + calibration.cy};
    // Report residual in pixels rather than normalized camera units.
    const Vec2 redistorted = distortPixel(result.point, calibration, coefficients);
    result.residual = std::hypot(redistorted.x - distortedPixel.x,
                                 redistorted.y - distortedPixel.y);
    return result;
}

Image undistortImage(const Image& distortedImage,
                     const Calibration& calibration,
                     const DistortionCoefficients& coefficients) {
    validateCalibration(calibration);
    if (distortedImage.width <= 0 || distortedImage.height <= 0 ||
        distortedImage.channels <= 0 ||
        distortedImage.pixels.size() != static_cast<std::size_t>(
            distortedImage.width * distortedImage.height *
            distortedImage.channels))
        throw std::invalid_argument("Cannot undistort an invalid image");

    Image output;
    output.width = distortedImage.width;
    output.height = distortedImage.height;
    output.channels = distortedImage.channels;
    output.pixels.resize(distortedImage.pixels.size());

    for (int y = 0; y < output.height; ++y) {
        for (int x = 0; x < output.width; ++x) {
            const Vec2 source = distortPixel(
                {static_cast<double>(x), static_cast<double>(y)},
                calibration, coefficients);
            for (int channel = 0; channel < output.channels; ++channel) {
                const double value = bilinear(distortedImage, source.x,
                                              source.y, channel);
                output.pixels[static_cast<std::size_t>(
                    (y * output.width + x) * output.channels + channel)] =
                    static_cast<std::uint8_t>(std::clamp(
                        std::lround(value), 0L, 255L));
            }
        }
    }
    return output;
}

}  // namespace scratch
