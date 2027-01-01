#pragma once

// SLAM data structures (book chapter 12, adapted to RGB-D): Frame, KeyFrame, MapPoint and the Map.
//
//   * A Frame is one RGB-D image pair reduced to features: keypoints, descriptors and the depth (metres)
//     measured at each keypoint (0 = no valid depth).
//   * A KeyFrame is a Frame kept in the map with an optimised pose Twc (camera-to-world) and, per keypoint,
//     the id of the map point it observes (-1 = none).
//   * A MapPoint is a 3D landmark in world coordinates with the list of keyframe keypoints observing it.
//     Bindings are kept symmetric by the Map: point p has observation (k, i) <=> keyframes[k].map_point[i] == p.
//   * Every input frame gets a TrajectoryEntry storing its pose relative to a reference keyframe, so frame
//     poses follow keyframe corrections (bundle adjustment, loop closure) automatically.

#include <vector>

#include <Eigen/Core>

#include "slam/features.hpp"
#include "slam/geometry.hpp"
#include "slam/pose_graph.hpp"

namespace slam {

struct Frame {
  int index = 0;
  double timestamp = 0;
  std::vector<Keypoint> keypoints;
  std::vector<Descriptor> descriptors;
  std::vector<double> depth;  // metres per keypoint, 0 = no valid depth

  Eigen::Vector2d Pixel(int k) const { return Eigen::Vector2d(keypoints[k].x, keypoints[k].y); }
};

struct Observation {
  int keyframe = -1;
  int keypoint = -1;
};

struct KeyFrame {
  int id = -1;
  Frame frame;
  Pose Twc;                     // camera-to-world
  std::vector<int> map_point;   // per keypoint: observed map point id, -1 = none
};

struct MapPoint {
  int id = -1;
  Eigen::Vector3d position = Eigen::Vector3d::Zero();  // world coordinates
  std::vector<Observation> observations;                // at most one per keyframe
  int reference_keyframe = -1;  // the point moves rigidly with this keyframe when poses are corrected
  bool bad = false;             // removed (as an outlier or after merging); has no observations
};

enum class TrackingState { kInitial, kTracked, kRelocalised, kLost };

struct TrajectoryEntry {
  int frame_index = 0;
  double timestamp = 0;
  int reference_keyframe = -1;
  Pose T_ref_cur;  // pose of the frame in its reference keyframe: Twc = Twc_ref * T_ref_cur
  TrackingState state = TrackingState::kInitial;
};

class Map {
 public:
  std::vector<KeyFrame> keyframes;
  std::vector<MapPoint> map_points;
  std::vector<TrajectoryEntry> trajectory;  // one entry per input frame
  std::vector<PoseGraphEdge> odometry_edges, loop_edges;

  int AddKeyFrame(const Frame &frame, const Pose &Twc);
  int AddMapPoint(const Eigen::Vector3d &position, int reference_keyframe);
  // Binds keypoint `keypoint` of `keyframe` to `point`. False (no change) if the point is bad, the keypoint is
  // already bound or the keyframe already observes the point.
  bool AddObservation(int point, int keyframe, int keypoint);
  void RemoveObservation(int point, int keyframe);
  void MarkMapPointBad(int point);
  // Merges `from` into `into` (same landmark seen twice): `from`'s observations move to `into`, except where the
  // keyframe already observes `into`; `from` becomes bad.
  void ReplaceMapPoint(int from, int into);
  int NumGoodMapPoints() const;

  // Keyframes sharing at least `min_shared` map points with `keyframe`, most shared first.
  std::vector<int> CovisibleKeyFrames(int keyframe, int min_shared) const;

  // Replaces every keyframe pose (one per keyframe) and moves every map point rigidly with its reference keyframe.
  void ApplyKeyFrameCorrections(const std::vector<Pose> &new_Twc);

  Pose FramePose(const TrajectoryEntry &entry) const;
};

}  // namespace slam
