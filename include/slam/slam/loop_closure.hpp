#pragma once

// Loop detection, geometric verification and correction (implemented in src/slam/loop_closure.cpp: a rewrite that
// follows the original file's verification / fusion skeleton; SE(3), not Sim(3) -- RGB-D has metric scale).
//
// Conventions: Twc camera-to-world; T_cand_query = Twc_cand^-1 * Twc_query (pose of the query in the candidate
// keyframe). Keypoint pixels are UNDISTORTED (q_uv, Keyframe::uv); depths are metres read at the raw pixel.
//
// Verification of a candidate: descriptor matching candidate <-> query, PnP RANSAC + refinement with the
// pipeline parameters (3D points from the candidate's landmarks / depths, 2D in the query), then
//   min_matches, min_inliers, min_inlier_ratio, max_rms_px;
//   independent check 1: median 3D-3D residual of the inliers using the query's CURRENT depth <= max_3d_median_m;
//   independent check 2: reverse PnP (query -> candidate) agrees within max_reverse_rot_deg / max_reverse_trans_m.

#include "slam/slam/trace.hpp"
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "frontend.hpp"
#include "pipeline.hpp"
#include "projection.hpp"
#include "slam/slam/bundle_adjustment.hpp"
#include "slam/slam/map.hpp"
#include "slam/slam/place_recognition.hpp"
#include "slam/slam/pose_graph.hpp"

namespace scratch {

struct LoopClosureOptions {
  bool enabled = true;
  int min_keyframes = 8;
  int temporal_exclusion_kf = 5;
  double temporal_exclusion_s = 3.0;
  int max_candidates = 3;
  double min_score_ratio = 0.5;  // candidate score >= ratio * best covisible-neighbour score (or min_score)
  double min_score = 0.015;
  int min_matches = 40;
  int min_inliers = 30;
  double min_inlier_ratio = 0.5;
  double max_rms_px = 2.0;
  double max_3d_median_m = 0.03;  // independent check 1: 3D-3D residual of inliers using CURRENT depth
  double max_reverse_rot_deg = 2.0, max_reverse_trans_m = 0.03;  // independent check 2: reverse PnP must agree
  int min_consistent_detections = 1;  // candidate group re-detected in N consecutive keyframes (1 = off)
  bool run_local_ba_after = true;
  // Ablation switches (defaults = full behaviour). With all three off an accepted loop only records its edge.
  bool apply_pose_graph = true;  // run OptimizePoseGraph and apply the keyframe corrections
  bool fuse_landmarks = true;    // FuseLoopLandmarks through the verified keypoint pairs
  // Loop-edge information (fixed, documented): diag(1/loop_sigma_t_m^2 x3, 1/loop_sigma_r_rad^2 x3) with
  // loop_sigma_r_rad = loop_sigma_r_deg * pi/180. The verified relative pose is a single PnP measurement, so it is
  // given a looser sigma than the odometry edges (SlamParams::odom_sigma_*); the pose graph also applies Huber.
  double loop_sigma_t_m = 0.02, loop_sigma_r_deg = 1.0;
  int ba_covisible_per_side = 4;
  SlamTrace *trace = nullptr;  // diagnostics only (trace.hpp); never changes the estimate  // local BA after a loop: query + candidate + this many covisible kfs of each
};

struct LoopCandidateLog {
  KeyframeId query = -1, candidate = -1;
  double score = 0;
  int matches = 0, inliers = 0;
  double inlier_ratio = 0, rms_px = 0, median_3d_m = 0, reverse_rot_deg = 0, reverse_trans_m = 0;
  bool accepted = false;
  std::string reason;
};

struct VerifiedLoop {
  KeyframeId query = -1, candidate = -1;
  Pose T_cand_query;  // Twc_cand^-1 * Twc_query, measured
  int inliers = 0;
  std::vector<std::pair<int, int>> kp_pairs;  // (candidate kp, query kp) inliers
};

// Geometric verification of one candidate (also used for relocalisation, with the query a frame that is not yet
// a keyframe: qf its features, q_uv its undistorted keypoint pixels, q_depth its raw-pixel depths in metres).
// Fills *log (if non-null) whatever the outcome.
std::optional<VerifiedLoop> VerifyCandidate(const Map &map, KeyframeId candidate, const FrameFeatures &qf,
                                            const std::vector<Eigen::Vector2d> &q_uv,
                                            const std::vector<double> &q_depth, const Intrinsics &K,
                                            const PipelineParams &pp, const LoopClosureOptions &opt,
                                            LoopCandidateLog *log);

// PnP exactly as ProcessPair's metric stage: RansacPnP (pp.pnp_ransac) -> RefinePnP on the RANSAC inliers
// (pp.refine_params, if pp.refine) -> optional inlier re-selection at pp.pnp_ransac.threshold_px and a second
// refinement (pp.reselect_inliers), "Insufficient refined support" below 6 inliers. T maps X (frame a) to the frame
// whose pixels are uv: X_b = R X_a + t.
struct PnPEstimate {
  bool ok = false;
  std::string reason;
  Pose T;
  std::vector<bool> mask;
  std::vector<double> residual_px;
  int inliers = 0;
  double rms_px = 0;  // over the final inliers
  int reselect_rounds = 0;  // refine + re-select rounds run
  // Predicted 1-sigma pose uncertainty (worst direction) from the Gauss-Newton information of the final inliers
  // with pixel sigma = max(rms_px, 0.5): translation [m] and rotation [deg]; +inf if the information is singular.
  double pose_std_t_m = 0, pose_std_r_deg = 0;
  bool poorly_constrained = false;  // pose_std above pp.pnp_max_pose_std_* (the pose is then rejected: ok=false)
};
// Predicted 1-sigma pose uncertainty of X_b = R X + t from the observations with use[k], pixel sigma sigma_px
// (left perturbation, worst eigen-direction of the translation and rotation blocks of (J^T J)^-1 sigma^2).
void PnPPoseStd(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                const std::vector<bool> &use, const Intrinsics &K, const Pose &T, double sigma_px, double *std_t_m,
                double *std_r_deg);
PnPEstimate EstimatePosePnP(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                            const Intrinsics &K, const PipelineParams &pp);

struct FusionReport {
  int pairs = 0, rejected_out_of_range = 0, observations_added = 0, landmarks_fused = 0;
  int rejected_conflict = 0;  // both landmarks observed by a common keyframe: left unfused
};
// Landmark fusion through a verified loop's kp_pairs (candidate kp, query kp). Every index is bounds-checked against
// the keyframes' keypoint counts (out-of-range pairs are skipped and counted). Per pair: both keypoints bound to
// different good landmarks -> the query-side landmark's observations are moved to the candidate-side (older)
// landmark, then the duplicate is marked bad (if any keyframe observes both landmarks the pair is skipped and
// counted in rejected_conflict, so no keypoint loses its binding); only one side bound -> the other keypoint observes it; neither bound -> nothing. Invalid keyframe ids
// (or query == candidate) -> nothing is done and every pair counts as rejected.
FusionReport FuseLoopLandmarks(Map &map, const VerifiedLoop &loop);

class LoopCloser {
 public:
  explicit LoopCloser(const LoopClosureOptions &options);
  // Called after each new keyframe. On acceptance: adds a loop edge (Map::loop_edges), runs OptimizePoseGraph over
  // all keyframes, applies the corrections (Map::ApplyKeyframeCorrections), fuses duplicate landmarks seen through
  // kp_pairs (bounds-checked; observations moved; the duplicate marked bad), then optionally runs
  // LocalBundleAdjustment around query and candidate. Returns true iff a loop was accepted.
  bool Process(Map &map, PlaceRecognition &place, KeyframeId newest, const Intrinsics &K, const PipelineParams &pp,
               const PoseGraphOptions &pg_options, const BundleAdjustmentOptions &ba_options,
               std::vector<LoopCandidateLog> *logs, PoseGraphReport *pg, BundleAdjustmentReport *ba);
  const FusionReport &last_fusion() const { return last_fusion_; }  // fusion of the last accepted loop

 private:
  FusionReport last_fusion_;
  LoopClosureOptions options_;
  std::vector<KeyframeId> consistent_;  // temporal-consistency bookkeeping (min_consistent_detections)
  int consistent_count_ = 0;
};

}  // namespace scratch
