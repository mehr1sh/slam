#pragma once

// SLAM parameters and per-frame tracking (tracking implemented in src/slam/tracking.cpp).
//
// Tracking of one frame: MatchFrames between the REFERENCE keyframe (its FrameFeatures / depth image) and the
// current frame. For each correspondence whose keyframe keypoint has a good landmark the PnP 3D point is
// Tcw_kf * landmark.Xw (map point refined by BA); otherwise the keyframe depth back-projection along the
// undistorted ray. Then RansacPnP + RefinePnP (+ inlier reselection) exactly as ProcessPair, with the pipeline
// parameters, giving T_{cur<-kf}; Twc_cur = Twc_kf * Inverse(T_{cur<-kf}). On failure the previous keyframe is
// tried, then the frame is LOST. While lost, every frame queries PlaceRecognition over all keyframes and runs
// VerifyCandidate on the top candidates; success -> kRelocalised with ref_kf = candidate. Lost frames record the
// last good pose with state kLost.
//
// Keyframe creation (policy below AND sufficient tracking quality): features, undistorted uv, depths; for each
// PnP inlier whose keyframe keypoint has landmark L -> AddObservation(L, new, kp); inliers without a landmark ->
// a new landmark from the reference keyframe's depth point (world) observed by both; then odometry edge
// (previous kf -> new kf), PlaceRecognition::Add, local BA over the newest ba_window keyframes, loop closure.
// Ground truth is never an input.

#include <string>
#include <utility>
#include <vector>

#include "pipeline.hpp"
#include "slam/slam/map.hpp"
#include "slam/slam/bundle_adjustment.hpp"
#include "slam/slam/loop_closure.hpp"
#include "slam/slam/place_recognition.hpp"
#include "slam/slam/pose_graph.hpp"

namespace scratch {

struct SlamParams {
  PipelineParams pipeline;  // same front end / RANSAC / refine as odometry (ApplyImprovedDefaults by default)
  BundleAdjustmentOptions ba;
  bool enable_ba = true;
  int ba_window = 8;  // local BA over the newest ba_window keyframes, rim fixed
  PoseGraphOptions pose_graph;
  LoopClosureOptions loop;
  bool enable_loop_closure = true;
  PlaceRecognitionOptions place;
  // keyframe policy
  int kf_min_inliers = 60;  // a frame may become a keyframe only if tracked with >= this many inliers
  double kf_min_inlier_ratio = 0.5;  // ... and inlier ratio >= this
  double kf_max_translation_m = 0.10, kf_max_rotation_deg = 10.0;  // motion vs the reference keyframe
  double kf_min_tracked_fraction = 0.6;  // new kf when inliers < fraction * reference kf's inliers at creation
  int kf_max_frames = 30;  // force a keyframe after this many frames (if quality allows)
  // tracking
  int track_min_inliers = 20;
  double track_min_inlier_ratio = 0.3;
  bool relocalise = true;
  int lost_retry_every = 1;
  // odometry-edge information (pose graph): diag(1/odom_sigma_t_m^2 x3, 1/odom_sigma_r_rad^2 x3)
  double odom_sigma_t_m = 0.01, odom_sigma_r_deg = 0.5;
  bool final_ba = true;  // one LocalBundleAdjustment over all keyframes after the last frame (if enable_ba)
  SlamParams() { ApplyImprovedDefaults(pipeline); }
};

// One input frame prepared for tracking: features (RAW keypoint pixels), UNDISTORTED uv per keypoint (exact
// copy of the raw pixel when K has no distortion), depth in metres per keypoint read at the RAW truncated pixel with
// the same validity / depth-edge rule as MatchFrames (0 = none), and the depth image.
struct SlamFrame {
  int index = 0;
  double timestamp = 0;
  FrameFeatures features;
  std::vector<Eigen::Vector2d> uv;
  std::vector<double> depth;
  std::vector<double> depth_grad;  // |grad Z| at the keypoint [m per pixel] from the depth image (central differences
                                   // over the validated 3x3 neighbourhood; 0 where depth is 0). No ground truth.
  std::vector<std::array<std::uint8_t, 3>> colour;  // RGB at the RAW truncated keypoint pixel (one per keypoint;
                                                    // (0,0,0) outside the image). Export only, never used by tracking.
  PngImage depth_image;
};
SlamFrame PrepareSlamFrame(int index, double timestamp, const RgbdFrame &frame, const Intrinsics &K,
                           const PipelineParams &pp);

struct TrackingResult {
  bool ok = false;  // PnP succeeded AND inliers >= track_min_inliers AND ratio >= track_min_inlier_ratio
  std::string reason;
  KeyframeId ref_kf = -1;
  Pose T_cur_ref;  // X_cur = R X_ref + t  (T_{cur<-kf})
  int matches = 0, pnp_inputs = 0, inliers = 0, from_landmarks = 0;
  double inlier_ratio = 0, rms_px = 0;
  std::vector<std::pair<int, int>> inlier_pairs;  // (keyframe kp, current kp)
  std::vector<Eigen::Vector3d> inlier_X_ref;      // the PnP 3D point (reference camera) of each inlier pair
};
// Tracks `cur` against keyframe `ref` as described above.
TrackingResult TrackAgainstKeyframe(const Map &map, KeyframeId ref, const SlamFrame &cur, const Intrinsics &K,
                                    const SlamParams &params);
// The keyframe policy: true if motion / tracked-fraction / frame-count triggers AND the quality gate holds.
// `ref_inliers_at_creation` is the reference keyframe's inlier count when it was created (0 for the first one).
bool ShouldPromoteKeyframe(const TrackingResult &t, int ref_inliers_at_creation, int frames_since_kf,
                           const SlamParams &params);

}  // namespace scratch
