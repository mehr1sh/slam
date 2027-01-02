#include "slam/frontend.hpp"

#include <algorithm>
#include <cmath>
#include <set>

#include <Eigen/Geometry>

#include "slam/backend.hpp"

namespace slam {

double SampleDepth(const PngImage &depth, double x, double y, const Camera &camera, const Config &config) {
  const int px = int(x), py = int(y);
  if (px < 1 || py < 1 || px + 1 >= depth.width || py + 1 >= depth.height) return 0;
  auto raw = [&](int u, int v) { return double(depth.samples[size_t(v) * depth.width + u]); };
  if (raw(px, py) == 0) return 0;

  // Reject depth discontinuities: every pixel of the 3x3 neighbourhood must be valid, and their range must not
  // exceed what sensor noise explains: max(depth_edge_m, 5 sigma_z), sigma_z from the axial noise model at the
  // nearest depth (the range of 9 noise samples exceeds 5 sigma with probability ~1%).
  double lo = 1e30, hi = 0;
  for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
      const double z = raw(px + dx, py + dy) / camera.depth_scale;
      if (z <= 0) return 0;
      lo = std::min(lo, z);
      hi = std::max(hi, z);
    }
  if (hi - lo >= std::max(config.depth_edge_m, 5.0 * DepthSigma(lo, config))) return 0;

  // Bilinear interpolation at the sub-pixel keypoint position (the 2x2 support lies inside the validated 3x3).
  const double ax = x - px, ay = y - py;
  return ((1 - ax) * (1 - ay) * raw(px, py) + ax * (1 - ay) * raw(px + 1, py) + (1 - ax) * ay * raw(px, py + 1) +
          ax * ay * raw(px + 1, py + 1)) /
         camera.depth_scale;
}

Frame MakeFrame(int index, double timestamp, const PngImage &rgb, const PngImage &depth, const Camera &camera,
                const Config &config) {
  Frame frame;
  frame.index = index;
  frame.timestamp = timestamp;
  Features features = ExtractFeatures(RgbToGray(rgb), config.features);
  frame.keypoints = std::move(features.keypoints);
  frame.descriptors = std::move(features.descriptors);
  frame.depth.resize(frame.keypoints.size());
  // Depth is read at the observed pixel (the depth image is registered to the raw RGB image); the keypoint is
  // then moved to its undistorted position, so that all geometry uses the pinhole model.
  for (size_t k = 0; k < frame.keypoints.size(); ++k) {
    Keypoint &kp = frame.keypoints[k];
    frame.depth[k] = SampleDepth(depth, kp.x, kp.y, camera, config);
    const Eigen::Vector2d ideal = camera.Undistort(Eigen::Vector2d(kp.x, kp.y));
    kp.x = float(ideal.x());
    kp.y = float(ideal.y());
  }
  return frame;
}

TrackingResult TrackAgainstKeyFrame(const Map &map, int reference, const Frame &frame, const Camera &camera,
                                    const Config &config) {
  TrackingResult result;
  result.reference_keyframe = reference;
  const KeyFrame &kf = map.keyframes.at(reference);
  const Pose Tcw = Inverse(kf.Twc);

  // 3D-2D correspondences: the 3D point (in the reference camera) is the keyframe's map point if the keypoint
  // has one, otherwise the keyframe's depth back-projected; the 2D point is the matched pixel in this frame.
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> uv;
  std::vector<std::pair<int, int>> pairs;
  std::set<int> used_points;
  for (const Match &m : MatchDescriptors(kf.frame.descriptors, frame.descriptors, config.match_ratio)) {
    const int point = kf.map_point[m.query];
    Eigen::Vector3d Xc;
    if (point >= 0 && used_points.insert(point).second) {
      Xc = Tcw.R * map.map_points[point].position + Tcw.t;
    } else if (kf.frame.depth[m.query] > 0) {
      Xc = camera.BackProject(kf.frame.Pixel(m.query), kf.frame.depth[m.query]);
    } else {
      continue;
    }
    if (!(Xc.z() > 0)) continue;
    X.push_back(Xc);
    uv.push_back(frame.Pixel(m.train));
    pairs.emplace_back(m.query, m.train);
  }
  result.correspondences = int(X.size());

  const PnPResult pnp = EstimatePosePnP(X, uv, camera, config.pnp);
  if (!pnp.ok) {
    result.reason = "PnP failed: " + pnp.reason;
    return result;
  }
  result.T_cur_ref = pnp.T;
  result.inliers = pnp.num_inliers;
  result.inlier_ratio = double(pnp.num_inliers) / double(X.size());
  for (size_t k = 0; k < X.size(); ++k)
    if (pnp.inlier[k]) result.inlier_pairs.push_back(pairs[k]), result.inlier_points.push_back(X[k]);
  if (result.inliers < config.track_min_inliers || result.inlier_ratio < config.track_min_inlier_ratio) {
    result.reason = "too few inliers";
    return result;
  }
  result.ok = true;
  return result;
}

void TrackLocalMap(const Map &map, const Frame &frame, const Camera &camera, const Config &config,
                   TrackingResult &tracking) {
  const int ref = tracking.reference_keyframe;
  const KeyFrame &kf = map.keyframes.at(ref);
  const Pose Tcw = Compose(tracking.T_cur_ref, Inverse(kf.Twc));  // X_cur = T_cur_ref Tcw_ref X_world
  const Eigen::Vector3d camera_centre = Inverse(Tcw).t;

  // Already matched: the keypoints and map points of the reference inliers. The worst descriptor distance among
  // them is the acceptance bound for a local-map match (no match may be worse than what PnP already verified).
  std::vector<bool> keypoint_used(frame.keypoints.size(), false);
  std::set<int> point_used;
  int max_distance = 0;
  for (const auto &[ref_keypoint, keypoint] : tracking.inlier_pairs) {
    keypoint_used[keypoint] = true;
    if (kf.map_point[ref_keypoint] >= 0) point_used.insert(kf.map_point[ref_keypoint]);
    max_distance = std::max(max_distance, HammingDistance(kf.frame.descriptors[ref_keypoint], frame.descriptors[keypoint]));
  }
  max_distance = std::max(max_distance, tracking.max_verified_distance);  // joint fallback: all its inliers

  // Local keyframes: the reference, the keyframes sharing map points with it, and the keyframes sharing with those.
  std::set<int> local = {ref};
  for (int k : map.CovisibleKeyFrames(ref, 1)) {
    local.insert(k);
    for (int k2 : map.CovisibleKeyFrames(k, 1)) local.insert(k2);
  }

  // Projection search. A point is searched only under viewing conditions its descriptor can match: in front of the
  // camera, seen within 60 degrees of the direction it was observed from, and at a distance within the scale range
  // of the feature pyramid. The window is twice the PnP inlier threshold at a keypoint's own pyramid level (the
  // keypoint position is that much less precise per level); PnP then applies the inlier threshold itself.
  const double max_scale = std::pow(config.features.scale_factor, config.features.pyramid_levels - 1);
  const double cos_max_angle = 0.5;
  std::vector<int> match_point(frame.keypoints.size(), -1), match_distance(frame.keypoints.size(), 257);
  std::set<int> searched;
  for (int k : local)
    for (int point : map.keyframes[k].map_point) {
      if (point < 0 || point_used.count(point) || !searched.insert(point).second) continue;
      const MapPoint &mp = map.map_points[point];
      const Eigen::Vector3d Xc = Tcw.R * mp.position + Tcw.t;
      if (!(Xc.z() > 0) || mp.observations.empty()) continue;
      const Observation &seen = mp.observations.back();  // most recent view: closest in viewpoint and time
      const Eigen::Vector3d ray_now = mp.position - camera_centre;
      const Eigen::Vector3d ray_then = mp.position - map.keyframes[seen.keyframe].Twc.t;
      const double distance_ratio = ray_now.norm() / ray_then.norm();
      if (ray_now.dot(ray_then) < cos_max_angle * ray_now.norm() * ray_then.norm() || distance_ratio > max_scale ||
          distance_ratio < 1.0 / max_scale)
        continue;
      const Eigen::Vector2d uv = camera.Project(Xc);
      const Descriptor &descriptor = map.keyframes[seen.keyframe].frame.descriptors[seen.keypoint];
      int best = 257, second = 257, best_keypoint = -1;
      for (size_t j = 0; j < frame.keypoints.size(); ++j) {
        const double window = 2.0 * config.pnp.inlier_threshold_px *
                              std::pow(config.features.scale_factor, frame.keypoints[j].level);
        if (keypoint_used[j] || (frame.Pixel(int(j)) - uv).squaredNorm() > window * window) continue;
        const int d = HammingDistance(descriptor, frame.descriptors[j]);
        if (d < best) second = best, best = d, best_keypoint = int(j);
        else if (d < second) second = d;
      }
      if (best_keypoint < 0 || best > max_distance || !(second > 256 || best < config.match_ratio * second)) continue;
      if (best < match_distance[best_keypoint]) match_distance[best_keypoint] = best, match_point[best_keypoint] = point;
    }

  // Refine the pose on the reference inliers (moved to world coordinates) plus the local-map matches.
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> uv;
  for (size_t k = 0; k < tracking.inlier_pairs.size(); ++k) {
    X.push_back(kf.Twc.R * tracking.inlier_points[k] + kf.Twc.t);
    uv.push_back(frame.Pixel(tracking.inlier_pairs[k].second));
  }
  const size_t num_reference = X.size();
  std::vector<std::pair<int, int>> candidates;
  for (size_t j = 0; j < match_point.size(); ++j)
    if (match_point[j] >= 0) {
      candidates.emplace_back(match_point[j], int(j));
      X.push_back(map.map_points[match_point[j]].position);
      uv.push_back(frame.Pixel(int(j)));
    }
  if (candidates.empty()) return;
  const PnPResult pnp = RefinePosePnP(X, uv, camera, config.pnp, Tcw);
  if (!pnp.ok) return;
  tracking.T_cur_ref = Compose(pnp.T, kf.Twc);
  tracking.local_map_matches.clear();
  for (size_t k = 0; k < candidates.size(); ++k)
    if (pnp.inlier[num_reference + k]) tracking.local_map_matches.push_back(candidates[k]);
}

bool GoodEnoughForKeyFrame(const TrackingResult &tracking, const Config &config) {
  return tracking.ok && tracking.inliers >= config.keyframe_min_inliers &&
         tracking.inlier_ratio >= config.keyframe_min_inlier_ratio;
}

bool NeedNewKeyFrame(const TrackingResult &tracking, int reference_inliers, int frames_since_keyframe,
                     const Config &config) {
  if (!GoodEnoughForKeyFrame(tracking, config)) return false;
  const Pose T_ref_cur = Inverse(tracking.T_cur_ref);
  const bool moved = T_ref_cur.t.norm() > config.keyframe_max_translation_m ||
                     RotationAngleDeg(T_ref_cur.R) > config.keyframe_max_rotation_deg;
  const bool weak = reference_inliers > 0 && tracking.inliers < config.keyframe_min_tracked_fraction * reference_inliers;
  const bool old = frames_since_keyframe >= config.keyframe_max_frames;
  return moved || weak || old;
}

TrackingResult TrackJoint(const Map &map, const Frame &source, const std::vector<int> *source_points,
                          const Pose &Twc_source, int reference, const Frame &frame, const Pose &Tcw_prior,
                          const Camera &camera, const Config &config) {
  TrackingResult result;
  result.reference_keyframe = reference;
  result.joint = true;
  const Pose Tcw_source = Inverse(Twc_source);

  // The 3D-2D set is chosen exactly as in TrackAgainstKeyFrame; every other match becomes a 2D-2D bearing.
  std::vector<Eigen::Vector3d> X, rays;
  std::vector<Eigen::Vector2d> uv, uv_rays;
  std::vector<Match> matches_3d, matches_2d;
  std::set<int> used_points;
  for (const Match &m : MatchDescriptors(source.descriptors, frame.descriptors, config.match_ratio)) {
    const int point = source_points ? (*source_points)[m.query] : -1;
    Eigen::Vector3d Xc(0, 0, -1);
    if (point >= 0 && used_points.insert(point).second)
      Xc = Tcw_source.R * map.map_points[point].position + Tcw_source.t;
    else if (source.depth[m.query] > 0)
      Xc = camera.BackProject(source.Pixel(m.query), source.depth[m.query]);
    if (Xc.z() > 0) {
      X.push_back(Xc), uv.push_back(frame.Pixel(m.train)), matches_3d.push_back(m);
    } else {
      const Eigen::Vector2d u1 = source.Pixel(m.query);
      rays.emplace_back((u1.x() - camera.cx) / camera.fx, (u1.y() - camera.cy) / camera.fy, 1.0);
      uv_rays.push_back(frame.Pixel(m.train)), matches_2d.push_back(m);
    }
  }
  result.correspondences = int(X.size() + rays.size());

  const JointResult joint =
      EstimatePoseJoint(X, uv, rays, uv_rays, camera, config.pnp, Compose(Tcw_prior, Twc_source));
  if (!joint.ok) {
    result.reason = "joint fallback failed: " + joint.reason;
    return result;
  }
  result.T_cur_ref = Compose(Compose(joint.T, Tcw_source), map.keyframes.at(reference).Twc);
  result.inliers = joint.num_inliers_3d + joint.num_inliers_bearing;
  result.inlier_ratio = double(result.inliers) / double(result.correspondences);
  auto distance = [&](const Match &m) { return HammingDistance(source.descriptors[m.query], frame.descriptors[m.train]); };
  for (size_t k = 0; k < X.size(); ++k) {
    if (!joint.inlier_3d[k]) continue;
    result.max_verified_distance = std::max(result.max_verified_distance, distance(matches_3d[k]));
    if (source_points) result.inlier_pairs.emplace_back(matches_3d[k].query, matches_3d[k].train), result.inlier_points.push_back(X[k]);
  }
  for (size_t k = 0; k < rays.size(); ++k)
    if (joint.inlier_bearing[k]) result.max_verified_distance = std::max(result.max_verified_distance, distance(matches_2d[k]));
  if (result.inliers < config.track_min_inliers || result.inlier_ratio < config.track_min_inlier_ratio) {
    result.reason = "joint fallback: too few inliers";
    return result;
  }
  result.ok = true;
  return result;
}

int TriangulateKeyFramePoints(Map &map, int keyframe, const Camera &camera, const Config &config) {
  constexpr int kMaxDepthKeypoints = 120, kMaxCandidates = 4;
  constexpr double kMinBaselineM = 0.10, kMaxEpipolarPx = 1.5, kMinDepthM = 0.5, kMaxDepthM = 40.0, kMaxErrorPx = 2.0;
  const double cos_min_parallax = std::cos(2.5 * M_PI / 180.0);
  const KeyFrame &kf = map.keyframes.at(keyframe);
  if (std::count_if(kf.frame.depth.begin(), kf.frame.depth.end(), [](double z) { return z > 0; }) >= kMaxDepthKeypoints)
    return 0;  // depth-rich keyframe: its sensor depth already provides the map points

  // Partner keyframes: covisible ones first, then the most recent; each at least kMinBaselineM away.
  std::vector<int> ordered = map.CovisibleKeyFrames(keyframe, 1);
  for (int k = keyframe - 1; k >= 0; --k)
    if (std::find(ordered.begin(), ordered.end(), k) == ordered.end()) ordered.push_back(k);
  std::vector<int> partners;
  for (int k : ordered)
    if (int(partners.size()) < kMaxCandidates && (map.keyframes[k].Twc.t - kf.Twc.t).norm() >= kMinBaselineM)
      partners.push_back(k);

  const Eigen::Matrix3d K_inv = (Eigen::Matrix3d() << 1 / camera.fx, 0, -camera.cx / camera.fx, 0, 1 / camera.fy,
                                 -camera.cy / camera.fy, 0, 0, 1).finished();
  auto ray = [&](const Frame &f, int k) { return Eigen::Vector3d(K_inv * f.Pixel(k).homogeneous()); };
  auto line_distance = [](const Eigen::Vector3d &l, const Eigen::Vector2d &p) {
    return std::abs(l.dot(p.homogeneous())) / std::max(l.head<2>().norm(), 1e-12);
  };
  int created = 0;
  for (int other : partners) {
    const KeyFrame &ok = map.keyframes[other];
    std::vector<int> mine, theirs;  // unmatched keypoints: depth-less ones of the new keyframe, any of the partner
    std::vector<Descriptor> mine_d, theirs_d;
    for (size_t k = 0; k < kf.frame.keypoints.size(); ++k)
      if (kf.map_point[k] < 0 && !(kf.frame.depth[k] > 0)) mine.push_back(int(k)), mine_d.push_back(kf.frame.descriptors[k]);
    for (size_t k = 0; k < ok.frame.keypoints.size(); ++k)
      if (ok.map_point[k] < 0) theirs.push_back(int(k)), theirs_d.push_back(ok.frame.descriptors[k]);
    if (mine.empty() || theirs.empty()) continue;

    // Fundamental matrix of the known relative pose (X_2 = R X_1 + t): F = K^-T [t]x R K^-1.
    const Pose Tcw1 = Inverse(kf.Twc), Tcw2 = Inverse(ok.Twc), T21 = Compose(Tcw2, kf.Twc);
    const Eigen::Matrix3d F = K_inv.transpose() * Skew(T21.t) * T21.R * K_inv;
    for (const Match &m : MatchDescriptors(mine_d, theirs_d, config.match_ratio)) {
      const int k1 = mine[m.query], k2 = theirs[m.train];
      const Eigen::Vector2d p1 = kf.frame.Pixel(k1), p2 = ok.frame.Pixel(k2);
      if (line_distance(F * p1.homogeneous(), p2) > kMaxEpipolarPx ||
          line_distance(F.transpose() * p2.homogeneous(), p1) > kMaxEpipolarPx)
        continue;
      Eigen::Vector3d X;
      if (!TriangulatePoint(Tcw1, ray(kf.frame, k1), Tcw2, ray(ok.frame, k2), X)) continue;
      const Eigen::Vector3d X1 = Tcw1.R * X + Tcw1.t, X2 = Tcw2.R * X + Tcw2.t;
      if (!(X1.z() >= kMinDepthM && X1.z() <= kMaxDepthM && X2.z() >= kMinDepthM && X2.z() <= kMaxDepthM)) continue;
      const Eigen::Vector3d r1 = X - kf.Twc.t, r2 = X - ok.Twc.t;
      if (r1.dot(r2) > cos_min_parallax * r1.norm() * r2.norm()) continue;
      if ((camera.Project(X1) - p1).norm() > kMaxErrorPx || (camera.Project(X2) - p2).norm() > kMaxErrorPx) continue;
      if (map.keyframes[keyframe].map_point[k1] >= 0 || map.keyframes[other].map_point[k2] >= 0) continue;
      const int point = map.AddMapPoint(X, keyframe);
      if (!map.AddObservation(point, keyframe, k1) || !map.AddObservation(point, other, k2)) {
        map.MarkMapPointBad(point);
        continue;
      }
      ++created;
    }
  }
  return created;
}

}  // namespace slam
