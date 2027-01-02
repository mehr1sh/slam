#include "slam/system.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>

#include "slam/backend.hpp"

namespace slam {

System::System(const Camera &camera, const Config &config, std::ostream &log)
    : camera_(camera), config_(config), log_(log), loop_closer_(config) {}

void System::AddTrajectoryEntry(const Frame &frame, int reference, const Pose &T_ref_cur, TrackingState state) {
  map_.trajectory.push_back({frame.index, frame.timestamp, reference, T_ref_cur, state});
  last_reference_ = reference;
  last_T_ref_cur_ = T_ref_cur;
}

void System::ProcessFrame(int index, double timestamp, const PngImage &rgb, const PngImage &depth) {
  const Frame frame = MakeFrame(index, timestamp, rgb, depth, camera_, config_);

  // The first frame with at least 5 keypoints with depth and 100 keypoints becomes keyframe 0 and defines the world
  // frame; earlier frames are lost (they cannot anchor a metric map).
  if (map_.keyframes.empty()) {
    if (std::count_if(frame.depth.begin(), frame.depth.end(), [](double z) { return z > 0; }) < 5 ||
        frame.keypoints.size() < 100) {
      map_.trajectory.push_back({index, timestamp, -1, Pose{}, TrackingState::kLost});
      log_ << "frame " << index << ": LOST (too few keypoints with depth for keyframe 0)\n";
      return;
    }
    reference_keyframe_ = map_.AddKeyFrame(frame, Pose{});
    loop_closer_.AddKeyFrame(map_.keyframes[reference_keyframe_]);
    keyframe_inliers_.push_back(0);
    AddTrajectoryEntry(frame, reference_keyframe_, Pose{}, TrackingState::kInitial);
    log_ << "frame " << index << ": keyframe 0 (world origin)\n";
    return;
  }

  TrackingResult tracking = TrackAgainstKeyFrame(map_, reference_keyframe_, frame, camera_, config_);

  // Weak or failed tracking: promote the last good frame to a keyframe and track against it instead.
  if (!GoodEnoughForKeyFrame(tracking, config_) && !lost_ && has_candidate_) {
    log_ << "frame " << index << ": tracking weak (" << tracking.inliers << " inliers); promoting frame "
         << candidate_frame_.index << " to a keyframe\n";
    const int id = CreateKeyFrame(candidate_frame_, candidate_tracking_);
    map_.trajectory[candidate_entry_].reference_keyframe = id;
    map_.trajectory[candidate_entry_].T_ref_cur = Pose{};
    has_candidate_ = false;
    reference_keyframe_ = id;
    frames_since_keyframe_ = int(map_.trajectory.size() - 1 - candidate_entry_);
    last_reference_ = id;
    last_T_ref_cur_ = Pose{};
    const TrackingResult retry = TrackAgainstKeyFrame(map_, id, frame, camera_, config_);
    if (retry.ok || !tracking.ok) tracking = retry;
  }

  // 3D-2D tracking failed: joint 3D-2D + 2D-2D fallback against the reference keyframe, then the last tracked frame.
  if (!tracking.ok) {
    const KeyFrame &ref = map_.keyframes[reference_keyframe_];
    const Pose Tcw_prior = Compose(velocity_, last_Tcw_);
    TrackingResult joint = TrackJoint(map_, ref.frame, &ref.map_point, ref.Twc, reference_keyframe_, frame, Tcw_prior,
                                      camera_, config_);
    if (!joint.ok && has_last_frame_) {
      joint = TrackJoint(map_, last_frame_, nullptr, Inverse(last_Tcw_), reference_keyframe_, frame, Tcw_prior,
                         camera_, config_);
      joint_last_frame_ += joint.ok;
    }
    if (joint.ok) tracking = joint, ++joint_frames_;
  }

  // Lost: try to relocalise against all keyframes; otherwise hold the last pose.
  if (!tracking.ok) {
    lost_ = true;
    has_candidate_ = false;
    has_last_frame_ = false;
    velocity_ = Pose{};
    if (const std::optional<VerifiedLoop> found = loop_closer_.Relocalise(map_, frame, camera_)) {
      lost_ = false;
      reference_keyframe_ = found->candidate;
      frames_since_keyframe_ = 0;
      AddTrajectoryEntry(frame, found->candidate, found->T_candidate_query, TrackingState::kRelocalised);
      log_ << "frame " << index << ": relocalised against keyframe " << found->candidate << "\n";
    } else {
      map_.trajectory.push_back({index, timestamp, last_reference_, last_T_ref_cur_, TrackingState::kLost});
      log_ << "frame " << index << ": LOST (" << tracking.reason << ")\n";
    }
    return;
  }

  lost_ = false;
  TrackLocalMap(map_, frame, camera_, config_, tracking);
  ++tracked_frames_;
  reference_inliers_total_ += tracking.inliers;
  local_map_inliers_total_ += long(tracking.local_map_matches.size());
  const Pose Tcw = Compose(tracking.T_cur_ref, Inverse(map_.keyframes[tracking.reference_keyframe].Twc));
  velocity_ = has_last_frame_ ? Compose(Tcw, Inverse(last_Tcw_)) : Pose{};
  last_Tcw_ = Tcw;
  last_frame_ = frame;
  has_last_frame_ = true;
  ++frames_since_keyframe_;
  const Pose T_ref_cur = Inverse(tracking.T_cur_ref);
  if (!NeedNewKeyFrame(tracking, keyframe_inliers_[tracking.reference_keyframe], frames_since_keyframe_, config_)) {
    AddTrajectoryEntry(frame, tracking.reference_keyframe, T_ref_cur, TrackingState::kTracked);
    if (GoodEnoughForKeyFrame(tracking, config_) && !tracking.joint) {
      has_candidate_ = true;
      candidate_frame_ = frame;
      candidate_tracking_ = tracking;
      candidate_entry_ = map_.trajectory.size() - 1;
    }
    return;
  }

  has_candidate_ = false;
  const int id = CreateKeyFrame(frame, tracking);
  AddTrajectoryEntry(frame, id, Pose{}, TrackingState::kTracked);
  reference_keyframe_ = id;
  frames_since_keyframe_ = 0;
}

int System::CreateKeyFrame(const Frame &frame, const TrackingResult &tracking) {
  const int ref = tracking.reference_keyframe;
  const Pose Twc_ref = map_.keyframes[ref].Twc;
  const int id = map_.AddKeyFrame(frame, Orthonormalize(Compose(Twc_ref, Inverse(tracking.T_cur_ref))));

  // Map points: an inlier whose reference keypoint already observes a point adds an observation to it;
  // otherwise a new point is created from the reference keyframe's depth, observed by both keyframes.
  for (size_t k = 0; k < tracking.inlier_pairs.size(); ++k) {
    const auto [ref_keypoint, keypoint] = tracking.inlier_pairs[k];
    const int existing = map_.keyframes[ref].map_point[ref_keypoint];
    if (existing >= 0) {
      map_.AddObservation(existing, id, keypoint);
      continue;
    }
    const int point = map_.AddMapPoint(Twc_ref.R * tracking.inlier_points[k] + Twc_ref.t, ref);
    if (!map_.AddObservation(point, ref, ref_keypoint) || !map_.AddObservation(point, id, keypoint))
      map_.MarkMapPointBad(point);
  }
  // Local-map matches extend the tracks of older map points into the new keyframe.
  for (const auto &[point, keypoint] : tracking.local_map_matches) map_.AddObservation(point, id, keypoint);
  // Depth-starved keyframes: map points for depth-less keypoints by triangulation with earlier keyframes.
  triangulated_total_ += TriangulateKeyFramePoints(map_, id, camera_, config_);
  loop_closer_.AddKeyFrame(map_.keyframes[id]);
  keyframe_inliers_.push_back(tracking.inliers);

  // Local bundle adjustment over the newest keyframes and every keyframe sharing map points with the new one (with
  // local-map tracking these can be older than the newest ones; they must move with it rather than stay fixed).
  std::vector<int> window = map_.CovisibleKeyFrames(id, 1);
  for (int k = std::max(0, id - config_.ba_window + 1); k <= id; ++k)
    if (std::find(window.begin(), window.end(), k) == window.end()) window.push_back(k);
  BundleAdjustment(map_, window, camera_, config_);

  // Odometry edge for the pose graph.
  PoseGraphEdge edge;
  edge.i = id - 1;
  edge.j = id;
  edge.T_ij = Compose(Inverse(map_.keyframes[id - 1].Twc), map_.keyframes[id].Twc);
  edge.information = EdgeInformation(config_.odometry_sigma_t_m, config_.odometry_sigma_r_deg);
  map_.odometry_edges.push_back(edge);

  if (loop_closer_.DetectAndCorrect(map_, id, camera_))
    log_ << "frame " << frame.index << ": loop closed, keyframe " << id << " -> keyframe "
         << map_.loop_edges.back().i << "\n";
  log_ << "frame " << frame.index << ": keyframe " << id << " (" << tracking.inliers << " inliers, "
       << map_.NumGoodMapPoints() << " map points)\n";
  return id;
}

void System::Finish() {
  if (map_.keyframes.size() < 2) return;
  std::vector<int> all;
  for (const KeyFrame &kf : map_.keyframes) all.push_back(kf.id);
  const BundleAdjustmentReport report = BundleAdjustment(map_, all, camera_, config_);
  log_ << "tracking: " << tracked_frames_ << " frames tracked, mean " << reference_inliers_total_ / std::max(1L, tracked_frames_)
       << " reference-keyframe inliers and " << local_map_inliers_total_ / std::max(1L, tracked_frames_)
       << " local-map inliers per frame; joint fallback " << joint_frames_ << " frames (" << joint_last_frame_
       << " against the last frame); " << triangulated_total_ << " points triangulated\n";
  log_ << "final bundle adjustment: " << report.iterations << " iterations, reprojection RMS "
       << report.initial_rms_px << " -> " << report.final_rms_px << " px\n";
}

namespace {

std::ofstream OpenForWriting(const std::string &path) {
  std::ofstream file(path);
  if (!file) throw std::runtime_error("cannot write " + path);
  return file;
}

void WriteTumPose(std::ofstream &file, double timestamp, const Pose &Twc) {
  const Eigen::Vector4d q = RotationToQuaternion(Twc.R);
  char line[256];
  std::snprintf(line, sizeof(line), "%.6f %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n", timestamp, Twc.t.x(), Twc.t.y(),
                Twc.t.z(), q.x(), q.y(), q.z(), q.w());
  file << line;
}

}  // namespace

void SaveTrajectory(const Map &map, const std::string &path) {
  std::ofstream file = OpenForWriting(path);
  file << "# timestamp tx ty tz qx qy qz qw (camera to world; lost frames are omitted)\n";
  for (const TrajectoryEntry &entry : map.trajectory)
    if (entry.state != TrackingState::kLost) WriteTumPose(file, entry.timestamp, map.FramePose(entry));
}

void SaveKeyFrameTrajectory(const Map &map, const std::string &path) {
  std::ofstream file = OpenForWriting(path);
  file << "# timestamp tx ty tz qx qy qz qw (keyframes, camera to world)\n";
  for (const KeyFrame &kf : map.keyframes) WriteTumPose(file, kf.frame.timestamp, kf.Twc);
}

void SaveMapPoints(const Map &map, const std::string &path) {
  std::ofstream file = OpenForWriting(path);
  file << "ply\nformat ascii 1.0\nelement vertex " << map.NumGoodMapPoints()
       << "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
  for (const MapPoint &p : map.map_points)
    if (!p.bad) file << p.position.x() << " " << p.position.y() << " " << p.position.z() << "\n";
}

}  // namespace slam
