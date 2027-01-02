#pragma once

// Frontend (book chapters 6 and 12): turns an RGB-D image pair into a Frame and estimates its pose against a
// reference keyframe with 3D-2D PnP, using the keyframe's map points where they exist and its depth otherwise.

#include <string>
#include <utility>
#include <vector>

#include "slam/config.hpp"
#include "slam/map.hpp"
#include "slam/png.hpp"

namespace slam {

// Extracts features from the RGB image, reads the depth of every keypoint from the 16-bit depth image and
// undistorts the keypoint positions.
Frame MakeFrame(int index, double timestamp, const PngImage &rgb, const PngImage &depth, const Camera &camera,
                const Config &config);

// Depth (metres) at an observed pixel: 0 if the pixel has no depth or lies on a depth discontinuity, otherwise the
// bilinear interpolation of the four surrounding depth pixels.
double SampleDepth(const PngImage &depth, double x, double y, const Camera &camera, const Config &config);

struct TrackingResult {
  bool ok = false;
  std::string reason;
  int reference_keyframe = -1;
  Pose T_cur_ref;  // X_cur = R X_ref + t
  int correspondences = 0, inliers = 0;
  double inlier_ratio = 0;
  // Every inlier as (reference keypoint, current keypoint) and its 3D point in the reference camera.
  std::vector<std::pair<int, int>> inlier_pairs;
  std::vector<Eigen::Vector3d> inlier_points;
  // Local-map tracking inliers as (map point, current keypoint).
  std::vector<std::pair<int, int>> local_map_matches;
  // Joint fallback (TrackJoint) only: the pose came from EstimatePoseJoint; inliers counts its 3D-2D and 2D-2D
  // inliers, inlier_pairs holds only the 3D-2D ones, and max_verified_distance is the worst descriptor distance
  // among all its inliers (the local-map match bound; -1 = take it from inlier_pairs).
  bool joint = false;
  int max_verified_distance = -1;
};

TrackingResult TrackAgainstKeyFrame(const Map &map, int reference, const Frame &frame, const Camera &camera,
                                    const Config &config);

// Local-map tracking (after ORB-SLAM's TrackLocalMap), run on a successful reference-keyframe tracking result.
// The map points of the local keyframes (the reference, its covisible keyframes and theirs) that are not yet
// matched are projected with the tracked pose and matched by descriptor inside a small window around the
// projection. The pose is then refined on the reference inliers plus these matches with the same robust PnP
// refinement. The local-map inliers are kept in tracking.local_map_matches; the reference correspondences and the
// inlier counts used by the keyframe decision are left as they are. Without a valid refinement nothing changes.
void TrackLocalMap(const Map &map, const Frame &frame, const Camera &camera, const Config &config,
                   TrackingResult &tracking);

// Fallback when 3D-2D tracking has failed: EstimatePoseJoint between `source` and the current frame. 3D-2D matches
// are the source's map points (`source_points`, keyframes only; may be null) or its depth; every other match is a
// 2D-2D bearing. Twc_source is the source's pose and Tcw_prior the predicted pose of the current frame. The result
// is relative to keyframe `reference`; its inlier_pairs are filled only if the source is that keyframe.
TrackingResult TrackJoint(const Map &map, const Frame &source, const std::vector<int> *source_points,
                          const Pose &Twc_source, int reference, const Frame &frame, const Pose &Tcw_prior,
                          const Camera &camera, const Config &config);

// Depth-starved keyframes only (fewer than 120 keypoints with sensor depth): triangulates the keyframe's unmatched
// depth-less keypoints against up to 4 earlier keyframes at least 0.10 m away. A point is kept only if it passes
// all of: symmetric epipolar error <= 1.5 px, depth 0.5-40 m in both views, parallax >= 2.5 deg, reprojection
// <= 2 px in both views. Returns the number of map points created.
int TriangulateKeyFramePoints(Map &map, int keyframe, const Camera &camera, const Config &config);

// Keyframe decision: the tracking result must be good enough, and the camera must have moved enough, the tracked
// fraction dropped, or enough frames passed since the reference keyframe.
bool NeedNewKeyFrame(const TrackingResult &tracking, int reference_inliers, int frames_since_keyframe,
                     const Config &config);

// Quality bar a tracked frame must pass to be allowed to become a keyframe.
bool GoodEnoughForKeyFrame(const TrackingResult &tracking, const Config &config);

}  // namespace slam
