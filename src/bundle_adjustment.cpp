#include "scratch/bundle_adjustment.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace scratch {
namespace {

using Vec6 = std::array<double, 6>;
using Block33 = std::array<double, 9>;
using Block63 = std::array<double, 18>;
using Block66 = std::array<double, 36>;

struct Observation {
    std::shared_ptr<Frame> frame;
    Landmark* landmark{nullptr};
    Vec2 pixel;
    int camera{-1};  // -1 is the fixed gauge camera.
    std::size_t point{0};
};

struct PointNormalBlock {
    Landmark* landmark{nullptr};
    Block33 V{};
    std::array<double, 3> gradient{};
    std::map<int, Block63> W;
};

struct ScaleGauge {
    bool active{false};
    int camera{-1};
    Vec3 fixedCenter;
    double baseline{0.0};
    double weight{0.0};
};

Mat3 skew(Vec3 value) {
    Mat3 result = Mat3::zero();
    result(0, 1) = -value.z; result(0, 2) = value.y;
    result(1, 0) = value.z;  result(1, 2) = -value.x;
    result(2, 0) = -value.y; result(2, 1) = value.x;
    return result;
}

Mat3 expSO3(Vec3 omega) {
    const double theta = norm(omega);
    const Mat3 K = skew(omega);
    if (theta < 1e-8)
        return Mat3::identity() + K + (K * K) * 0.5;
    const double a = std::sin(theta) / theta;
    const double b = (1.0 - std::cos(theta)) / (theta * theta);
    return Mat3::identity() + K * a + (K * K) * b;
}

bool invert3(const Block33& input, Block33& output) {
    Mat3 matrix = Mat3::zero();
    for (int i = 0; i < 9; ++i) matrix.v[i] = input[i];
    if (std::abs(determinant(matrix)) < 1e-18) return false;
    const Mat3 result = inverse(matrix);
    for (int i = 0; i < 9; ++i) output[i] = result.v[i];
    return true;
}

bool solveDense(Matrix matrix, std::vector<double> rhs, std::vector<double>& solution) {
    const std::size_t n = rhs.size();
    if (matrix.rows() != n || matrix.cols() != n) return false;
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < n; ++row)
            if (std::abs(matrix(row, column)) > std::abs(matrix(pivot, column))) pivot = row;
        if (std::abs(matrix(pivot, column)) < 1e-15) return false;
        if (pivot != column) {
            for (std::size_t j = column; j < n; ++j)
                std::swap(matrix(column, j), matrix(pivot, j));
            std::swap(rhs[column], rhs[pivot]);
        }
        for (std::size_t row = column + 1; row < n; ++row) {
            const double factor = matrix(row, column) / matrix(column, column);
            if (factor == 0.0) continue;
            matrix(row, column) = 0.0;
            for (std::size_t j = column + 1; j < n; ++j)
                matrix(row, j) -= factor * matrix(column, j);
            rhs[row] -= factor * rhs[column];
        }
    }
    solution.assign(n, 0.0);
    for (std::size_t reverse = 0; reverse < n; ++reverse) {
        const std::size_t row = n - 1 - reverse;
        double value = rhs[row];
        for (std::size_t j = row + 1; j < n; ++j) value -= matrix(row, j) * solution[j];
        solution[row] = value / matrix(row, row);
    }
    return true;
}

double reprojectionCost(const std::vector<Observation>& observations,
                        const Calibration& calibration) {
    double cost = 0.0;
    for (const auto& observation : observations) {
        const Vec3 camera = observation.frame->pose.R * observation.landmark->position +
                            observation.frame->pose.t;
        if (camera.z <= 1e-8 || !std::isfinite(camera.z))
            return std::numeric_limits<double>::infinity();
        const Vec2 predicted = calibration.project(camera);
        const double du = predicted.x - observation.pixel.x;
        const double dv = predicted.y - observation.pixel.y;
        cost += du * du + dv * dv;
    }
    return cost;
}

double scaleCost(const ScaleGauge& gauge,
                 const std::vector<std::shared_ptr<Frame>>& variableFrames) {
    if (!gauge.active) return 0.0;
    const double current = norm(variableFrames[static_cast<std::size_t>(gauge.camera)]->
                                    pose.cameraCenter() - gauge.fixedCenter);
    const double residual = current - gauge.baseline;
    return gauge.weight * residual * residual;
}

double squaredNorm(const std::vector<Vec6>& cameras,
                   const std::vector<std::array<double, 3>>& points) {
    double result = 0.0;
    for (const auto& block : cameras)
        for (double value : block) result += value * value;
    for (const auto& block : points)
        for (double value : block) result += value * value;
    return result;
}

}  // namespace

ObservationLinearization BundleAdjustment::linearize(
    const Pose& pose, Vec3 point, Vec2 observation) const {
    ObservationLinearization result;
    const Vec3 camera = pose.R * point + pose.t;
    if (camera.z <= 1e-8 || !std::isfinite(camera.z)) return result;

    const double inverseZ = 1.0 / camera.z;
    const double inverseZ2 = inverseZ * inverseZ;
    const Vec2 predicted = calibration_.project(camera);
    result.residual = {predicted.x - observation.x, predicted.y - observation.y};

    // D projection / D camera-coordinate point.
    const double projection[2][3] = {
        {calibration_.fx * inverseZ, 0.0, -calibration_.fx * camera.x * inverseZ2},
        {0.0, calibration_.fy * inverseZ, -calibration_.fy * camera.y * inverseZ2}};

    // A left perturbation gives Xc' = Exp(w) Xc + v and therefore
    // D Xc / D [w v] = [-[Xc]_x I].
    const double motion[3][6] = {
        {0.0, camera.z, -camera.y, 1.0, 0.0, 0.0},
        {-camera.z, 0.0, camera.x, 0.0, 1.0, 0.0},
        {camera.y, -camera.x, 0.0, 0.0, 0.0, 1.0}};
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 6; ++column)
            for (int k = 0; k < 3; ++k)
                result.cameraJacobian[static_cast<std::size_t>(row * 6 + column)] +=
                    projection[row][k] * motion[k][column];
        for (int column = 0; column < 3; ++column)
            for (int k = 0; k < 3; ++k)
                result.pointJacobian[static_cast<std::size_t>(row * 3 + column)] +=
                    projection[row][k] * pose.R(k, column);
    }
    result.valid = true;
    return result;
}

void BundleAdjustment::applyPoseIncrement(Pose& pose,
                                           const std::array<double, 6>& increment) {
    const Mat3 rotation = expSO3({increment[0], increment[1], increment[2]});
    pose.R = rotation * pose.R;
    pose.t = rotation * pose.t + Vec3{increment[3], increment[4], increment[5]};
}

BundleAdjustmentReport BundleAdjustment::optimize(
    Map& map, const std::vector<FrameId>& frameIds,
    const BundleAdjustmentOptions& options) const {
    BundleAdjustmentReport report;
    if (frameIds.size() < 2 || options.maximumIterations <= 0) return report;

    std::vector<std::shared_ptr<Frame>> selectedFrames;
    std::unordered_set<FrameId> selectedIds;
    for (FrameId id : frameIds) {
        auto frame = map.frame(id);
        if (frame && frame->hasPose && selectedIds.insert(id).second)
            selectedFrames.push_back(std::move(frame));
    }
    if (selectedFrames.size() < 2) return report;

    // The first selected camera fixes the six rigid-world gauge freedoms.
    const auto fixedFrame = selectedFrames.front();
    std::vector<std::shared_ptr<Frame>> variableFrames(selectedFrames.begin() + 1,
                                                        selectedFrames.end());
    std::unordered_map<FrameId, int> cameraIndex;
    cameraIndex[fixedFrame->id] = -1;
    for (std::size_t i = 0; i < variableFrames.size(); ++i)
        cameraIndex[variableFrames[i]->id] = static_cast<int>(i);

    std::vector<Landmark*> points;
    for (auto& [id, landmark] : map.landmarks()) {
        (void)id;
        if (!landmark.active) continue;
        std::size_t count = 0;
        for (const auto& [frameId, featureIndex] : landmark.observations) {
            const auto iterator = cameraIndex.find(frameId);
            if (iterator == cameraIndex.end()) continue;
            auto frame = map.frame(frameId);
            if (frame && featureIndex < frame->features.size()) ++count;
        }
        if (count >= 2) {
            points.push_back(&landmark);
        }
    }

    std::vector<Observation> observations;
    for (std::size_t point = 0; point < points.size(); ++point) {
        for (const auto& [frameId, featureIndex] : points[point]->observations) {
            const auto camera = cameraIndex.find(frameId);
            if (camera == cameraIndex.end()) continue;
            auto frame = map.frame(frameId);
            if (!frame || featureIndex >= frame->features.size()) continue;
            const Vec2 pixel = frame->features[featureIndex].pixel;
            if (!linearize(frame->pose, points[point]->position, pixel).valid) continue;
            observations.push_back({std::move(frame), points[point], pixel,
                                    camera->second, point});
        }
    }
    if (observations.empty() || points.empty()) return report;

    ScaleGauge scaleGauge;
    if (options.fixScale && options.scalePriorWeight > 0.0) {
        const Vec3 fixedCenter = fixedFrame->pose.cameraCenter();
        double largestBaseline = 0.0;
        int anchor = -1;
        for (std::size_t i = 0; i < variableFrames.size(); ++i) {
            const double baseline = norm(variableFrames[i]->pose.cameraCenter() - fixedCenter);
            if (baseline > largestBaseline) {
                largestBaseline = baseline;
                anchor = static_cast<int>(i);
            }
        }
        if (anchor >= 0 && largestBaseline > 1e-8)
            scaleGauge = {true, anchor, fixedCenter, largestBaseline,
                          options.scalePriorWeight};
    }

    report.observations = observations.size();
    report.cameras = selectedFrames.size();
    report.landmarks = points.size();
    report.initialCost = reprojectionCost(observations, calibration_);
    report.finalCost = report.initialCost;
    report.initialRmsPixels = std::sqrt(report.initialCost /
                                        (2.0 * report.observations));
    report.finalRmsPixels = report.initialRmsPixels;
    double totalCost = report.initialCost + scaleCost(scaleGauge, variableFrames);
    double damping = std::max(options.initialDamping, options.minimumDamping);

    const std::size_t cameraCount = variableFrames.size();
    for (int iteration = 0; iteration < options.maximumIterations; ++iteration) {
        ++report.attemptedIterations;
        std::vector<Block66> cameraHessian(cameraCount);
        std::vector<Vec6> cameraGradient(cameraCount);
        std::vector<PointNormalBlock> pointBlocks(points.size());
        for (std::size_t i = 0; i < points.size(); ++i) pointBlocks[i].landmark = points[i];

        for (const auto& observation : observations) {
            const auto linear = linearize(observation.frame->pose,
                                          observation.landmark->position,
                                          observation.pixel);
            if (!linear.valid) continue;
            auto& point = pointBlocks[observation.point];
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b)
                    for (int row = 0; row < 2; ++row)
                        point.V[static_cast<std::size_t>(a * 3 + b)] +=
                            linear.pointJacobian[static_cast<std::size_t>(row * 3 + a)] *
                            linear.pointJacobian[static_cast<std::size_t>(row * 3 + b)];
                for (int row = 0; row < 2; ++row)
                    point.gradient[static_cast<std::size_t>(a)] +=
                        linear.pointJacobian[static_cast<std::size_t>(row * 3 + a)] *
                        linear.residual[static_cast<std::size_t>(row)];
            }
            if (observation.camera < 0) continue;
            const std::size_t camera = static_cast<std::size_t>(observation.camera);
            auto& U = cameraHessian[camera];
            auto& gradient = cameraGradient[camera];
            auto& W = point.W[observation.camera];
            for (int a = 0; a < 6; ++a) {
                for (int b = 0; b < 6; ++b)
                    for (int row = 0; row < 2; ++row)
                        U[static_cast<std::size_t>(a * 6 + b)] +=
                            linear.cameraJacobian[static_cast<std::size_t>(row * 6 + a)] *
                            linear.cameraJacobian[static_cast<std::size_t>(row * 6 + b)];
                for (int row = 0; row < 2; ++row)
                    gradient[static_cast<std::size_t>(a)] +=
                        linear.cameraJacobian[static_cast<std::size_t>(row * 6 + a)] *
                        linear.residual[static_cast<std::size_t>(row)];
                for (int b = 0; b < 3; ++b)
                    for (int row = 0; row < 2; ++row)
                        W[static_cast<std::size_t>(a * 3 + b)] +=
                            linear.cameraJacobian[static_cast<std::size_t>(row * 6 + a)] *
                            linear.pointJacobian[static_cast<std::size_t>(row * 3 + b)];
            }
        }

        if (scaleGauge.active) {
            const auto& frame = variableFrames[static_cast<std::size_t>(scaleGauge.camera)];
            const Vec3 difference = frame->pose.cameraCenter() - scaleGauge.fixedCenter;
            const double baseline = norm(difference);
            if (baseline > 1e-12) {
                const Vec3 direction = difference / baseline;
                const Vec3 translatedJacobian = frame->pose.R * direction * -1.0;
                const double residual = baseline - scaleGauge.baseline;
                auto& U = cameraHessian[static_cast<std::size_t>(scaleGauge.camera)];
                auto& gradient = cameraGradient[static_cast<std::size_t>(scaleGauge.camera)];
                const double values[3]{translatedJacobian.x, translatedJacobian.y,
                                       translatedJacobian.z};
                for (int a = 0; a < 3; ++a) {
                    gradient[static_cast<std::size_t>(3 + a)] +=
                        scaleGauge.weight * values[a] * residual;
                    for (int b = 0; b < 3; ++b)
                        U[static_cast<std::size_t>((3 + a) * 6 + 3 + b)] +=
                            scaleGauge.weight * values[a] * values[b];
                }
            }
        }

        for (auto& U : cameraHessian)
            for (int diagonal = 0; diagonal < 6; ++diagonal)
                U[static_cast<std::size_t>(diagonal * 6 + diagonal)] += damping;
        for (auto& point : pointBlocks)
            for (int diagonal = 0; diagonal < 3; ++diagonal)
                point.V[static_cast<std::size_t>(diagonal * 3 + diagonal)] += damping;

        Matrix schur(cameraCount * 6, cameraCount * 6);
        std::vector<double> rhs(cameraCount * 6, 0.0);
        for (std::size_t camera = 0; camera < cameraCount; ++camera) {
            for (int a = 0; a < 6; ++a) {
                rhs[camera * 6 + static_cast<std::size_t>(a)] =
                    -cameraGradient[camera][static_cast<std::size_t>(a)];
                for (int b = 0; b < 6; ++b)
                    schur(camera * 6 + static_cast<std::size_t>(a),
                          camera * 6 + static_cast<std::size_t>(b)) +=
                        cameraHessian[camera][static_cast<std::size_t>(a * 6 + b)];
            }
        }

        std::vector<Block33> pointInverse(points.size());
        bool validSystem = true;
        for (std::size_t pointIndexValue = 0; pointIndexValue < pointBlocks.size();
             ++pointIndexValue) {
            auto& point = pointBlocks[pointIndexValue];
            if (!invert3(point.V, pointInverse[pointIndexValue])) {
                validSystem = false;
                break;
            }
            const auto& inverseV = pointInverse[pointIndexValue];
            for (const auto& [cameraA, Wa] : point.W) {
                for (int a = 0; a < 6; ++a) {
                    double correction = 0.0;
                    for (int p = 0; p < 3; ++p)
                        for (int q = 0; q < 3; ++q)
                            correction += Wa[static_cast<std::size_t>(a * 3 + p)] *
                                          inverseV[static_cast<std::size_t>(p * 3 + q)] *
                                          point.gradient[static_cast<std::size_t>(q)];
                    rhs[static_cast<std::size_t>(cameraA * 6 + a)] += correction;
                }
                for (const auto& [cameraB, Wb] : point.W)
                    for (int a = 0; a < 6; ++a)
                        for (int b = 0; b < 6; ++b) {
                            double correction = 0.0;
                            for (int p = 0; p < 3; ++p)
                                for (int q = 0; q < 3; ++q)
                                    correction += Wa[static_cast<std::size_t>(a * 3 + p)] *
                                                  inverseV[static_cast<std::size_t>(p * 3 + q)] *
                                                  Wb[static_cast<std::size_t>(b * 3 + q)];
                            schur(static_cast<std::size_t>(cameraA * 6 + a),
                                  static_cast<std::size_t>(cameraB * 6 + b)) -= correction;
                        }
            }
        }
        if (!validSystem) break;

        std::vector<double> cameraSolution;
        if (cameraCount > 0 && !solveDense(schur, rhs, cameraSolution)) break;
        std::vector<Vec6> cameraStep(cameraCount);
        for (std::size_t camera = 0; camera < cameraCount; ++camera)
            for (int i = 0; i < 6; ++i)
                cameraStep[camera][static_cast<std::size_t>(i)] =
                    cameraSolution[camera * 6 + static_cast<std::size_t>(i)];

        std::vector<std::array<double, 3>> pointStep(points.size());
        for (std::size_t point = 0; point < pointBlocks.size(); ++point) {
            std::array<double, 3> value = pointBlocks[point].gradient;
            for (const auto& [camera, W] : pointBlocks[point].W)
                for (int p = 0; p < 3; ++p)
                    for (int c = 0; c < 6; ++c)
                        value[static_cast<std::size_t>(p)] +=
                            W[static_cast<std::size_t>(c * 3 + p)] *
                            cameraStep[static_cast<std::size_t>(camera)][static_cast<std::size_t>(c)];
            for (int p = 0; p < 3; ++p)
                for (int q = 0; q < 3; ++q)
                    pointStep[point][static_cast<std::size_t>(p)] -=
                        pointInverse[point][static_cast<std::size_t>(p * 3 + q)] *
                        value[static_cast<std::size_t>(q)];
        }

        const double stepNorm = std::sqrt(squaredNorm(cameraStep, pointStep));
        std::vector<Pose> oldPoses;
        oldPoses.reserve(cameraCount);
        for (const auto& frame : variableFrames) oldPoses.push_back(frame->pose);
        std::vector<Vec3> oldPoints;
        oldPoints.reserve(points.size());
        for (const auto* point : points) oldPoints.push_back(point->position);

        for (std::size_t camera = 0; camera < cameraCount; ++camera)
            applyPoseIncrement(variableFrames[camera]->pose, cameraStep[camera]);
        for (std::size_t point = 0; point < points.size(); ++point)
            points[point]->position = points[point]->position +
                Vec3{pointStep[point][0], pointStep[point][1], pointStep[point][2]};

        const double newReprojectionCost = reprojectionCost(observations, calibration_);
        const double newTotalCost = newReprojectionCost + scaleCost(scaleGauge, variableFrames);
        if (std::isfinite(newTotalCost) && newTotalCost < totalCost) {
            const double relativeReduction = (totalCost - newTotalCost) /
                std::max(1.0, totalCost);
            totalCost = newTotalCost;
            report.finalCost = newReprojectionCost;
            report.finalRmsPixels = std::sqrt(newReprojectionCost /
                                              (2.0 * report.observations));
            ++report.acceptedIterations;
            damping = std::max(options.minimumDamping, damping * 0.3);
            if (relativeReduction < options.relativeCostTolerance ||
                stepNorm < options.stepTolerance) {
                report.converged = true;
                break;
            }
        } else {
            for (std::size_t camera = 0; camera < cameraCount; ++camera)
                variableFrames[camera]->pose = oldPoses[camera];
            for (std::size_t point = 0; point < points.size(); ++point)
                points[point]->position = oldPoints[point];
            damping = std::min(options.maximumDamping, damping * 10.0);
            if (damping >= options.maximumDamping) break;
        }
    }
    return report;
}

}  // namespace scratch
