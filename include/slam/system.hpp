#pragma once

// The SLAM system (book chapter 12): one call per RGB-D frame.
//
//   frame -> features + depth -> track against the reference keyframe (PnP) -> refine against the local map
//         -> lost? relocalise with place recognition
//         -> keyframe? add map points, local bundle adjustment, odometry edge, loop closing
// After the last frame, Finish() runs one bundle adjustment over all keyframes.

#include <ostream>
#include <string>

#include "slam/config.hpp"
#include "slam/frontend.hpp"
#include "slam/loop_closer.hpp"
#include "slam/map.hpp"

namespace slam {

class System {
 public:
  System(const Camera &camera, const Config &config, std::ostream &log);

  void ProcessFrame(int index, double timestamp, const PngImage &rgb, const PngImage &depth);
  void Finish();

  const Map &map() const { return map_; }

 private:
  int CreateKeyFrame(const Frame &frame, const TrackingResult &tracking);
  void AddTrajectoryEntry(const Frame &frame, int reference, const Pose &T_ref_cur, TrackingState state);

  Camera camera_;
  Config config_;
  std::ostream &log_;
  Map map_;
  LoopCloser loop_closer_;

  int reference_keyframe_ = -1;
  int frames_since_keyframe_ = 0;
  std::vector<int> keyframe_inliers_;  // tracking inliers of each keyframe when it was created
  long tracked_frames_ = 0, reference_inliers_total_ = 0, local_map_inliers_total_ = 0;  // for the final log line
  bool lost_ = false;
  int last_reference_ = -1;  // last known pose (reference keyframe and relative pose), held for lost frames
  Pose last_T_ref_cur_;

  // The last tracked frame that was good enough to become a keyframe but was not needed yet. If tracking against
  // the reference fails, it becomes a keyframe and the current frame is tracked again against it.
  bool has_candidate_ = false;
  Frame candidate_frame_;
  TrackingResult candidate_tracking_;
  size_t candidate_entry_ = 0;  // its index in the trajectory

  // Joint fallback state: the last tracked frame, its world-to-camera pose and the constant-velocity motion
  // (Tcw_last Tcw_before^-1) that predicts the next pose. has_last_frame_ is false after a lost frame.
  bool has_last_frame_ = false;
  Frame last_frame_;
  Pose last_Tcw_, velocity_;
  long joint_frames_ = 0, joint_last_frame_ = 0, triangulated_total_ = 0;  // for the final log line
};

// Outputs: trajectory of every frame and of the keyframes (TUM format: timestamp tx ty tz qx qy qz qw, camera to
// world) and the map points as a PLY point cloud.
void SaveTrajectory(const Map &map, const std::string &path);
void SaveKeyFrameTrajectory(const Map &map, const std::string &path);
void SaveMapPoints(const Map &map, const std::string &path);

}  // namespace slam
