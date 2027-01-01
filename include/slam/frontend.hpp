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

// Keyframe decision: the tracking result must be good enough, and the camera must have moved enough, the tracked
// fraction dropped, or enough frames passed since the reference keyframe.
bool NeedNewKeyFrame(const TrackingResult &tracking, int reference_inliers, int frames_since_keyframe,
                     const Config &config);

// Quality bar a tracked frame must pass to be allowed to become a keyframe.
bool GoodEnoughForKeyFrame(const TrackingResult &tracking, const Config &config);

}  // namespace slam
