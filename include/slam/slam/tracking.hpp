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
#include "slam/slam/trace.hpp"

namespace scratch {

struct SlamParams {
  PipelineParams pipeline;  // same front end / RANSAC / refine as odometry (ApplyImprovedDefaults by default)
  BundleAdjustmentOptions ba;
  bool enable_ba = true;
  SlamTrace *trace = nullptr;  // diagnostics only (trace.hpp); never changes the estimate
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
  // New 3-D points from tracking: false = truncated-pixel depth from MatchFrames (historical); true = the
  // keyframe's bilinear depth (Keyframe::depth, the value BA's depth residual measures against). Phase 3 experiment.
  bool landmark_depth_bilinear = false;
  bool final_ba = true;  // one LocalBundleAdjustment over all keyframes after the last frame (if enable_ba)
  SlamParams() {
    ApplyImprovedDefaults(pipeline);
    // PnP (2026-12 Phase 2 audit, tests/slam/test_pnp_degeneracy.cpp): iterate refine + re-select to a fixed
    // point, and reject a pose whose predicted 1-sigma uncertainty exceeds 2 cm / 1 deg (genuinely degenerate
    // structure such as collinear points; valid planar scenes stay far below these).
    pipeline.reselect_max_rounds = 10;
    pipeline.pnp_max_pose_std_t_m = 0.02;
    pipeline.pnp_max_pose_std_r_deg = 1.0;
  }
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
namespace detail {
// Depth (metres) and local depth slope at a raw keypoint location, as PrepareSlamFrame stores them: 0 if the
// truncated pixel is invalid / out of bounds or fails the 3x3 depth-edge test; bilinear over the 2x2 support when
// that support is valid and edge-free, otherwise the truncated-pixel value. grad = 0 where not computable.
struct DepthSample { double depth = 0.0, grad = 0.0; };
DepthSample SampleKeypointDepth(const PngImage &D, double x, double y, const FrontendParams &fp);
}  // namespace detail

SlamFrame PrepareSlamFrame(int index, double timestamp, const RgbdFrame &frame, const Intrinsics &K,
                           const PipelineParams &pp);

struct TrackingResult {
  bool ok = false;  // PnP succeeded AND inliers >= track_min_inliers AND ratio >= track_min_inlier_ratio
  std::string reason;
  KeyframeId ref_kf = -1;
  Pose T_cur_ref;  // X_cur = R X_ref + t  (T_{cur<-kf})
  int matches = 0, pnp_inputs = 0, inliers = 0, from_landmarks = 0;
  double inlier_ratio = 0, rms_px = 0;
  double pose_std_t_m = 0, pose_std_r_deg = 0;  // PnPEstimate's predicted sigma
  std::vector<std::pair<int, int>> inlier_pairs;  // (keyframe kp, current kp)
  std::vector<Eigen::Vector3d> inlier_X_ref;      // the PnP 3D point (reference camera) of each inlier pair
  TrackingDiagnostics diag;  // filled only when SlamParams::trace is set
};
// Tracks `cur` against keyframe `ref` as described above.
TrackingResult TrackAgainstKeyframe(const Map &map, KeyframeId ref, const SlamFrame &cur, const Intrinsics &K,
                                    const SlamParams &params);
// The keyframe policy: true if motion / tracked-fraction / frame-count triggers AND the quality gate holds.
// `ref_inliers_at_creation` is the reference keyframe's inlier count when it was created (0 for the first one).
bool ShouldPromoteKeyframe(const TrackingResult &t, int ref_inliers_at_creation, int frames_since_kf,
                           const SlamParams &params);

}  // namespace scratch
