// Checks of the mathematical core on synthetic data (no dataset needed): Lie-group maps, PnP, bundle
// adjustment, pose-graph optimisation and feature extraction/matching.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "slam/backend.hpp"
#include "slam/features.hpp"
#include "slam/frontend.hpp"
#include "slam/map.hpp"
#include "slam/pnp.hpp"
#include "slam/pose_graph.hpp"

using namespace slam;

namespace {

int failures = 0;

void Check(bool condition, const char *what) {
  std::printf("%s  %s\n", condition ? "ok  " : "FAIL", what);
  if (!condition) ++failures;
}

Camera TestCamera() {
  Camera camera;
  camera.fx = 520, camera.fy = 520, camera.cx = 320, camera.cy = 240;
  return camera;
}

Pose MakePose(double rx, double ry, double rz, double tx, double ty, double tz) {
  Pose T;
  T.R = ExpSO3(Eigen::Vector3d(rx, ry, rz));
  T.t = Eigen::Vector3d(tx, ty, tz);
  return T;
}

double PoseError(const Pose &A, const Pose &B) {
  return (A.t - B.t).norm() + RotationAngleDeg(A.R.transpose() * B.R) * M_PI / 180.0;
}

void TestLieGroups() {
  const Eigen::Vector3d phi(0.3, -0.2, 0.5);
  Check((LogSO3(ExpSO3(phi)) - phi).norm() < 1e-12, "SO(3): Log(Exp(phi)) = phi");
  Vector6d xi;
  xi << 0.1, -0.4, 0.2, 0.3, 0.1, -0.6;
  Check((LogSE3(ExpSE3(xi)) - xi).norm() < 1e-10, "SE(3): Log(Exp(xi)) = xi");
  const Eigen::Vector3d phi_pi = M_PI * Eigen::Vector3d(1, 2, 2).normalized();
  Check((ExpSO3(LogSO3(ExpSO3(phi_pi))) - ExpSO3(phi_pi)).norm() < 1e-9, "SO(3): Log near pi");
  const Camera camera = TestCamera();
  const Eigen::Vector3d X(0.3, -0.2, 2.0);
  Check((camera.BackProject(camera.Project(X), X.z()) - X).norm() < 1e-12, "camera: BackProject(Project(X)) = X");

  // TUM Freiburg 1 lens distortion: undistortion inverts the model over the whole 640x480 image.
  Camera fr1;
  fr1.fx = 517.3, fr1.fy = 516.5, fr1.cx = 318.6, fr1.cy = 255.3;
  fr1.k1 = 0.2624, fr1.k2 = -0.9531, fr1.p1 = -0.0054, fr1.p2 = 0.0026, fr1.k3 = 1.1633;
  double worst = 0, corner_shift = 0;
  for (int v = 0; v < 480; v += 16)
    for (int u = 0; u < 640; u += 16) {
      const Eigen::Vector2d observed(u, v), ideal = fr1.Undistort(observed);
      worst = std::max(worst, (fr1.Distort(ideal) - observed).norm());
      corner_shift = std::max(corner_shift, (ideal - observed).norm());
    }
  Check(worst < 1e-3, "camera: Distort(Undistort(uv)) = uv for Freiburg 1");
  Check(corner_shift > 10, "camera: Freiburg 1 distortion is far larger than the PnP threshold");
}

void TestPnP() {
  const Camera camera = TestCamera();
  const Pose truth = MakePose(0.05, -0.1, 0.02, 0.1, -0.05, 0.2);
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> lateral(-1.5, 1.5), depth(1.0, 4.0);
  std::normal_distribution<double> noise(0.0, 0.5);
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> uv;
  for (int k = 0; k < 200; ++k) {
    const Eigen::Vector3d P(lateral(rng), lateral(rng), depth(rng));
    Eigen::Vector2d pixel = camera.Project(truth.R * P + truth.t) + Eigen::Vector2d(noise(rng), noise(rng));
    if (k % 4 == 0) pixel += Eigen::Vector2d(40 + lateral(rng) * 20, -30);  // 25% outliers
    X.push_back(P);
    uv.push_back(pixel);
  }
  const PnPResult result = EstimatePosePnP(X, uv, camera, PnPParams{});
  Check(result.ok, "PnP: succeeds with 25% outliers");
  Check(PoseError(result.T, truth) < 0.01, "PnP: pose within 1 cm / 0.5 deg");
  Check(result.num_inliers >= 140 && result.num_inliers <= 150, "PnP: outliers rejected");
}

void TestBundleAdjustment() {
  // Three keyframes observing 60 points; keyframes 1 and 2 and the points are perturbed.
  const Camera camera = TestCamera();
  Config config;
  const Pose truth[3] = {Pose{}, MakePose(0, 0.05, 0, 0.2, 0, 0), MakePose(0.02, 0.1, 0, 0.4, 0.05, 0)};
  std::mt19937 rng(2);
  std::uniform_real_distribution<double> lateral(-1.0, 1.0), depth(1.5, 3.0), perturb(-0.03, 0.03);
  Map map;
  std::vector<Eigen::Vector3d> points;
  for (int k = 0; k < 60; ++k) points.emplace_back(lateral(rng), lateral(rng), depth(rng));
  for (int c = 0; c < 3; ++c) {
    Frame frame;
    for (const Eigen::Vector3d &P : points) {
      const Eigen::Vector3d Xc = Inverse(truth[c]).R * P + Inverse(truth[c]).t;
      const Eigen::Vector2d pixel = camera.Project(Xc);
      frame.keypoints.push_back({float(pixel.x()), float(pixel.y()), 0, 0});
      frame.descriptors.emplace_back();
      frame.depth.push_back(Xc.z());
    }
    Pose start = truth[c];
    if (c > 0) start.t += Eigen::Vector3d(perturb(rng), perturb(rng), perturb(rng));
    map.AddKeyFrame(frame, start);
  }
  for (size_t k = 0; k < points.size(); ++k) {
    const int id = map.AddMapPoint(points[k] + Eigen::Vector3d(perturb(rng), perturb(rng), perturb(rng)), 0);
    for (int c = 0; c < 3; ++c) map.AddObservation(id, c, int(k));
  }
  // Keypoint pixels are stored as float: compare against that precision.
  const BundleAdjustmentReport report = BundleAdjustment(map, {0, 1, 2}, camera, config);
  Check(report.ran && report.final_rms_px < 1e-2 && report.final_rms_px < report.initial_rms_px,
        "BA: reprojection error removed");
  Check(PoseError(map.keyframes[2].Twc, truth[2]) < 1e-3, "BA: keyframe pose recovered");
  Check(report.outliers_removed == 0, "BA: no inlier removed");
}

void TestPoseGraph() {
  // A square loop of 8 poses with drifting odometry and one loop edge back to the start.
  std::vector<Pose> truth;
  for (int k = 0; k < 8; ++k) truth.push_back(MakePose(0, 0, k * M_PI / 4, 2 * std::cos(k * M_PI / 4), 2 * std::sin(k * M_PI / 4), 0));
  std::vector<PoseGraphEdge> edges;
  std::vector<Pose> estimate{truth[0]};
  const Pose drift = MakePose(0, 0, 0.02, 0.03, 0, 0);
  for (int k = 1; k < 8; ++k) {
    PoseGraphEdge e;
    e.i = k - 1, e.j = k;
    e.T_ij = Compose(Compose(Inverse(truth[k - 1]), truth[k]), drift);
    e.information = EdgeInformation(0.01, 0.5);
    edges.push_back(e);
    estimate.push_back(Compose(estimate.back(), e.T_ij));
  }
  PoseGraphEdge loop;
  loop.i = 0, loop.j = 7;
  loop.T_ij = Compose(Inverse(truth[0]), truth[7]);
  loop.information = EdgeInformation(0.01, 0.5);
  loop.is_loop = true;
  edges.push_back(loop);
  const double before = PoseError(estimate[7], truth[7]);
  Check(OptimizePoseGraph(estimate, edges), "pose graph: optimisation lowers the cost");
  Check(PoseError(estimate[7], truth[7]) < 0.5 * before, "pose graph: loop closure reduces the drift");
}

void TestFeatures() {
  // A textured synthetic image and a copy shifted by (7, 4) pixels: matches must follow the shift.
  GrayImage a(320, 240), b(320, 240);
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> value(0, 255);
  std::vector<int> blocks(40 * 30);
  for (int &v : blocks) v = value(rng);
  for (int y = 0; y < 240; ++y)
    for (int x = 0; x < 320; ++x) a.at(x, y) = uint8_t(blocks[(y / 8) * 40 + x / 8]);
  for (int y = 0; y < 240; ++y)
    for (int x = 0; x < 320; ++x) b.at(x, y) = (x >= 7 && y >= 4) ? a.at(x - 7, y - 4) : 0;
  const FeatureParams params;
  const Features fa = ExtractFeatures(a, params), fb = ExtractFeatures(b, params);
  const std::vector<Match> matches = MatchDescriptors(fa.descriptors, fb.descriptors, 0.87);
  int consistent = 0;
  for (const Match &m : matches) {
    const double dx = fb.keypoints[m.train].x - fa.keypoints[m.query].x;
    const double dy = fb.keypoints[m.train].y - fa.keypoints[m.query].y;
    const double tolerance = 1.5 * std::pow(params.scale_factor, fa.keypoints[m.query].level);  // one level pixel
    consistent += std::abs(dx - 7) < tolerance && std::abs(dy - 4) < tolerance;
  }
  Check(fa.keypoints.size() > 300, "features: keypoints found");
  Check(matches.size() > 100 && consistent > 0.9 * matches.size(), "features: matches follow the image shift");
}

}  // namespace

void TestMapPointFusion() {
  // Loop fusion: point q (keyframes 1, 2) is the same landmark as p (keyframes 0, 1). After merging q into p,
  // keyframe 2 observes p, keyframe 1 keeps a single binding, q is bad and keyframes 0 and 2 become covisible.
  Map map;
  Frame frame;
  frame.keypoints.resize(2);
  frame.descriptors.resize(2);
  frame.depth.assign(2, 1.0);
  for (int k = 0; k < 3; ++k) map.AddKeyFrame(frame, Pose{});
  const int p = map.AddMapPoint(Eigen::Vector3d(0, 0, 1), 0), q = map.AddMapPoint(Eigen::Vector3d(0, 0, 1), 2);
  map.AddObservation(p, 0, 0), map.AddObservation(p, 1, 0), map.AddObservation(q, 2, 0), map.AddObservation(q, 1, 1);
  map.ReplaceMapPoint(q, p);
  Check(map.map_points[q].bad && map.map_points[p].observations.size() == 3 && map.keyframes[2].map_point[0] == p &&
            map.keyframes[1].map_point[1] == -1,
        "map: fused point keeps one binding per keyframe");
  Check(map.CovisibleKeyFrames(2, 1) == std::vector<int>({0, 1}), "map: fusion links the loop keyframes");
}

void TestLocalMapTracking() {
  // Keyframe 0 observes 120 points; the reference keyframe 1 only the first 40 (so 0 is covisible with 1). The
  // current frame sees all 120. Starting from the reference-only result with a 1 cm / 0.5 deg error, local-map
  // tracking must find the other 80 points by projection, match each to its own keypoint, and improve the pose.
  const Camera camera = TestCamera();
  Config config;
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> lateral(-1.0, 1.0), depth(2.0, 4.0);
  const Pose Twc[2] = {Pose{}, MakePose(0, 0.03, 0, 0.1, 0, 0)}, Twc_cur = MakePose(0.01, 0.06, 0, 0.2, 0.02, 0);
  std::vector<Eigen::Vector3d> points;
  std::vector<Descriptor> descriptors(120);
  for (int i = 0; i < 120; ++i) {
    points.emplace_back(lateral(rng), lateral(rng), depth(rng));
    for (int w = 0; w < 4; ++w) descriptors[i].bits[w] = (uint64_t(rng()) << 32) | rng();
  }
  auto make_frame = [&](const Pose &T, int count, bool perturb) {
    Frame frame;
    for (int i = 0; i < count; ++i) {
      const Eigen::Vector3d Xc = Inverse(T).R * points[i] + Inverse(T).t;
      const Eigen::Vector2d pixel = camera.Project(Xc);
      frame.keypoints.push_back({float(pixel.x()), float(pixel.y()), 0, 0});
      Descriptor d = descriptors[i];
      if (perturb)
        for (int b = 0; b < 5; ++b) d.bits[0] ^= uint64_t(1) << ((i + 7 * b) % 64);  // Hamming distance 5
      frame.descriptors.push_back(d);
      frame.depth.push_back(Xc.z());
    }
    return frame;
  };
  Map map;
  map.AddKeyFrame(make_frame(Twc[0], 120, false), Twc[0]);
  map.AddKeyFrame(make_frame(Twc[1], 40, false), Twc[1]);
  for (int i = 0; i < 120; ++i) {
    map.AddObservation(map.AddMapPoint(points[i], 0), 0, i);
    if (i < 40) map.AddObservation(i, 1, i);
  }
  const Frame frame = make_frame(Twc_cur, 120, true);
  TrackingResult tracking;
  tracking.ok = true;
  tracking.reference_keyframe = 1;
  for (int i = 0; i < 40; ++i) {
    tracking.inlier_pairs.emplace_back(i, i);
    tracking.inlier_points.push_back(Inverse(Twc[1]).R * points[i] + Inverse(Twc[1]).t);
  }
  const Pose truth = Compose(Inverse(Twc_cur), Twc[1]);  // T_cur_ref
  tracking.T_cur_ref = Compose(MakePose(0.005, -0.005, 0, 0.01, 0, 0), truth);
  const double before = PoseError(tracking.T_cur_ref, truth);
  TrackLocalMap(map, frame, camera, config, tracking);
  int correct = 0;
  for (const auto &[point, keypoint] : tracking.local_map_matches) correct += point == keypoint && point >= 40;
  Check(tracking.local_map_matches.size() == 80 && correct == 80, "local map: the 80 unmatched points are found");
  Check(PoseError(tracking.T_cur_ref, truth) < 0.1 * before, "local map: pose refined on the combined matches");
}

// Synthetic matches for EstimatePoseJoint: `near` points with depth (3D-2D) and `far` depth-less points (2D-2D).
void JointMatches(const Pose &truth, int near, int far, std::vector<Eigen::Vector3d> &X, std::vector<Eigen::Vector2d> &uv,
                  std::vector<Eigen::Vector3d> &rays, std::vector<Eigen::Vector2d> &uv_rays) {
  const Camera camera = TestCamera();
  std::mt19937 rng(21);
  std::uniform_real_distribution<double> lateral(-0.5, 0.5), near_z(1.0, 2.0), far_z(6.0, 20.0);
  for (int k = 0; k < near + far; ++k) {
    const double z = k < near ? near_z(rng) : far_z(rng);
    const Eigen::Vector3d P(lateral(rng) * z, lateral(rng) * z * 0.7, z);
    const Eigen::Vector2d pixel = camera.Project(truth.R * P + truth.t);
    if (k < near) X.push_back(P), uv.push_back(pixel);
    else rays.push_back(P / z), uv_rays.push_back(pixel);
  }
}

void TestJointPose() {
  // 4 depth points and 60 depth-less far points under rotation + translation (PnP alone needs >= 6 points).
  const Camera camera = TestCamera();
  const Pose truth = MakePose(0.02, -0.06, 0.01, 0.08, -0.01, 0.15);
  std::vector<Eigen::Vector3d> X, rays;
  std::vector<Eigen::Vector2d> uv, uv_rays;
  JointMatches(truth, 4, 60, X, uv, rays, uv_rays);
  const JointResult joint = EstimatePoseJoint(X, uv, rays, uv_rays, camera, PnPParams{}, Pose{});
  Check(joint.ok && !joint.translation_from_prior && joint.num_inliers_3d == 4 && joint.num_inliers_bearing == 60,
        "joint pose: 4 depth + 60 depth-less matches, all inliers");
  Check(PoseError(joint.T, truth) < 1e-6, "joint pose: exact pose from 4 depth points + bearings");

  // Pure rotation, no depth at all: t = 0 must not make the bearing terms singular.
  const Pose spin = MakePose(0.03, 0.08, -0.02, 0, 0, 0);
  X.clear(), uv.clear(), rays.clear(), uv_rays.clear();
  JointMatches(spin, 0, 60, X, uv, rays, uv_rays);
  const JointResult rotation = EstimatePoseJoint(X, uv, rays, uv_rays, camera, PnPParams{}, Pose{});
  Check(rotation.ok && rotation.translation_from_prior && IsFinite(rotation.T) &&
            RotationAngleDeg(rotation.T.R.transpose() * spin.R) < 1e-6 && rotation.T.t.norm() == 0,
        "joint pose: pure rotation from 60 bearings, no depth, finite");
}

void TestTriangulation() {
  // Keyframes 0.3 m apart; the second has no sensor depth. 60 points at 2-6 m triangulate; 20 points at 30 m
  // (parallax ~0.6 deg) and 10 points whose second-view pixel is 4 px off the epipolar line are rejected.
  const Camera camera = TestCamera();
  const Pose Twc[2] = {Pose{}, MakePose(0, 0.02, 0, 0.3, 0, 0)};
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> lateral(-0.5, 0.5), depth(2.0, 6.0);
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i < 90; ++i) {
    const double z = i < 60 || i >= 80 ? depth(rng) : 30.0;
    points.emplace_back(lateral(rng) * z / 2, lateral(rng) * z / 2, z);
  }
  std::vector<Descriptor> descriptors(points.size());
  for (Descriptor &d : descriptors)
    for (int w = 0; w < 4; ++w) d.bits[w] = (uint64_t(rng()) << 32) | rng();
  Map map;
  for (int v = 0; v < 2; ++v) {
    Frame frame;
    for (size_t i = 0; i < points.size(); ++i) {
      const Eigen::Vector3d Xc = Inverse(Twc[v]).R * points[i] + Inverse(Twc[v]).t;
      Eigen::Vector2d pixel = camera.Project(Xc);
      if (v == 1 && i >= 80) pixel.y() += 4.0;  // off the epipolar line (the baseline is along x)
      frame.keypoints.push_back({float(pixel.x()), float(pixel.y()), 0, 0});
      frame.descriptors.push_back(descriptors[i]);
      frame.depth.push_back(v == 0 ? Xc.z() : 0.0);
    }
    map.AddKeyFrame(frame, Twc[v]);
  }
  const Eigen::Vector3d X1 = Inverse(Twc[1]).R * points[7] + Inverse(Twc[1]).t;
  Eigen::Vector3d X;
  Check(TriangulatePoint(Pose{}, points[7] / points[7].z(), Inverse(Twc[1]), X1 / X1.z(), X) &&
            (X - points[7]).norm() < 1e-9,
        "triangulation: DLT recovers the point");
  const int created = TriangulateKeyFramePoints(map, 1, camera, Config());
  int correct = 0, rejected_kept = 0;
  for (size_t i = 0; i < points.size(); ++i) {
    const int point = map.keyframes[1].map_point[i];
    if (point < 0) continue;
    if (i >= 60) ++rejected_kept;
    else correct += (map.map_points[point].position - points[i]).norm() < 1e-3;
  }
  Check(created >= 55 && correct == created && rejected_kept == 0,
        "triangulation: valid points created; low-parallax and off-epipolar points rejected");
}

int main() {
  TestLieGroups();
  TestPnP();
  TestBundleAdjustment();
  TestPoseGraph();
  TestFeatures();
  TestMapPointFusion();
  TestLocalMapTracking();
  TestJointPose();
  TestTriangulation();
  std::printf("%d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
