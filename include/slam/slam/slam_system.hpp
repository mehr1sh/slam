#pragma once

// Keyframe-based RGB-D SLAM driver (implemented in src/slam/slam_system.cpp).
//
// Conventions: Twc camera-to-world; the first keyframe is anchored at the identity pose (no ground truth is
// read: SlamInputFrame carries none, by type). Frames are loaded with LoadRgbdFiles. Output trajectory for
// every frame: Twc = Twc_kf(ref_kf, final optimised) * T_ref_c (Map::FrameTwc). Deterministic: fixed seeds,
// ordered containers. After all frames, an optional final LocalBundleAdjustment over all keyframes (enable_ba).

#include <map>
#include <ostream>
#include <string>
#include <vector>

#include "projection.hpp"
#include "slam/slam/bundle_adjustment.hpp"
#include "slam/slam/loop_closure.hpp"
#include "slam/slam/map.hpp"
#include "slam/slam/pose_graph.hpp"
#include "slam/slam/tracking.hpp"

namespace scratch {

struct SlamStats {
  int frames = 0, keyframes = 0, landmarks = 0, tracked = 0, lost = 0, relocalised = 0, ba_runs = 0,
      ba_iterations = 0, ba_outliers_removed = 0;
  int loop_candidates = 0, loops_accepted = 0, loops_rejected = 0, pose_graph_runs = 0, landmarks_fused = 0;
  double seconds_total = 0;
  std::map<std::string, double> stage_seconds;
};

// One input frame: index, timestamp (seconds; Bunny: frame index) and image paths. NO ground truth, by type.
struct SlamInputFrame {
  int index = 0;
  double timestamp = 0;
  std::string rgb_path, depth_path;
};

struct SlamResult {
  Map map;
  SlamStats stats;
  std::vector<LoopCandidateLog> loop_log;
  std::vector<BundleAdjustmentReport> ba_log;
  std::vector<PoseGraphReport> pg_log;
};

// Runs SLAM over the frames with intrinsics K (distortion handled through K); progress to *log if non-null.
SlamResult RunSlam(const std::vector<SlamInputFrame> &frames, const Intrinsics &K, const SlamParams &params,
                   std::ostream *log);

}  // namespace scratch
