#pragma once

// SLAM map: keyframes, landmarks and their observation bindings (implemented in src/slam/map.cpp).
//
// Conventions:
//   * Keyframe::Twc is camera-to-world (X_w = R X_c + t); Tcw = Inverse(Twc).
//   * Ids are dense and sequential from 0 and never reused (a removed entity is flagged `bad`, never erased).
//   * Bindings are symmetric: landmark L has Observation{kf, kp} <=> keyframe(kf).landmark[kp] == L.
//     A keyframe observes a landmark at most once, and a keypoint is bound to at most one landmark.
//   * Keyframe::uv holds UNDISTORTED pixels (pinhole K); Keyframe::depth is read at the RAW truncated pixel.
//   * A landmark is anchored to its reference keyframe ref_kf: when keyframe poses are corrected
//     (ApplyKeyframeCorrections) it moves rigidly with it, Xw' = Twc'_ref * Inverse(Twc_ref) * Xw.
//   * Every input frame has a FrameRecord; its pose is Twc = Twc(ref_kf) * T_ref_c (FrameTwc), so frame poses
//     follow keyframe corrections automatically.

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "common.hpp"
#include "features/types.hpp"
#include "frontend.hpp"
#include "png.hpp"
#include "slam/slam/pose_graph.hpp"

namespace scratch {

using KeyframeId = int;
using LandmarkId = int;

struct Observation {
  KeyframeId kf = -1;
  int kp = -1;  // keypoint index in that keyframe
};

struct Keyframe {
  KeyframeId id = -1;  // assigned by Map::AddKeyframe
  int frame_index = -1;
  double timestamp = 0;
  Pose Twc;                          // optimised world pose (camera-to-world)
  FrameFeatures features;            // raw keypoints/descriptors (ExtractFeatures; RAW pixel coordinates)
  std::vector<Eigen::Vector2d> uv;   // UNDISTORTED pixel of each keypoint (empty or one per keypoint)
  std::vector<double> depth;         // metres at the raw truncated pixel, 0 = none (empty or one per keypoint;
                                     // edge-rejected with FrontendParams::depth_edge_m)
  std::vector<double> depth_grad;    // |grad Z| [m/pixel] per keypoint (empty or one per keypoint); used by BA to
                                     // add the depth error caused by keypoint localisation noise to sigma_z
  std::vector<std::array<std::uint8_t, 3>> colour;  // RGB (PNG sample order R,G,B) at the RAW truncated keypoint
                                                    // pixel (empty or one per keypoint); reconstruction export only
  std::vector<LandmarkId> landmark;  // per keypoint, -1 = none (maintained by Map; must be empty or all -1 on Add)
  PngImage depth_image;              // 16-bit depth, kept for MatchFrames / ProcessPair-style use
  // place recognition: sorted by word id, L1-normalised tf-idf weights (filled by PlaceRecognition)
  std::vector<std::pair<int, float>> bow;
  bool bad = false;
};

struct Landmark {
  LandmarkId id = -1;
  Eigen::Vector3d Xw = Eigen::Vector3d::Zero();  // world position
  std::vector<Observation> obs;                  // sorted by kf, at most one per keyframe
  KeyframeId ref_kf = -1;                        // anchor keyframe (moves the landmark on pose corrections)
  features::BriefDescriptor descriptor;
  bool bad = false;  // a bad landmark has no observations
  int created_frame = -1;
};

enum class TrackState { kOk, kLost, kRelocalised, kInit };

struct FrameRecord {
  int frame_index = -1;
  double timestamp = 0;
  KeyframeId ref_kf = -1;
  Pose T_ref_c;  // Twc = Twc(ref_kf) * T_ref_c
  TrackState state = TrackState::kInit;
  int inliers = 0;
  bool is_keyframe = false;
  double pose_std_t_m = 0, pose_std_r_deg = 0;  // tracking PnP predicted sigma (0 if not tracked by PnP)
};

class Map {
 public:
  // Appends the keyframe and returns its id (= previous NumKeyframes()). `landmark` is resized to one -1 per
  // keypoint when empty. Throws std::invalid_argument if uv/depth/landmark sizes do not match the keypoints or
  // if `landmark` already holds a binding.
  KeyframeId AddKeyframe(Keyframe kf);
  // New landmark (no observations yet) anchored at keyframe `ref`. Throws std::out_of_range on an invalid ref.
  LandmarkId AddLandmark(const Eigen::Vector3d &Xw, KeyframeId ref, const features::BriefDescriptor &d, int frame);
  // Binds keypoint kp of keyframe kf to landmark L. Returns false (no change) on invalid ids / kp out of range,
  // a bad landmark or keyframe, if kf already observes L, or if kp is already bound to a landmark.
  bool AddObservation(LandmarkId L, KeyframeId kf, int kp);
  // Removes kf's observation of L (no-op if absent). If kf was L's reference keyframe, the reference moves to
  // the lowest remaining observer (unchanged when none remains).
  void RemoveObservation(LandmarkId L, KeyframeId kf);
  // Clears all bindings of L and flags it bad.
  void MarkLandmarkBad(LandmarkId L);

  // Bounds-checked accessors (std::out_of_range).
  Keyframe &kf(KeyframeId id);
  const Keyframe &kf(KeyframeId id) const;
  Landmark &lm(LandmarkId id);
  const Landmark &lm(LandmarkId id) const;

  int NumKeyframes() const;
  int NumLandmarks(bool good_only = true) const;

  // Other (non-bad) keyframes sharing >= min_shared good landmarks with `id`; sorted by shared count descending,
  // then id ascending (deterministic).
  std::vector<KeyframeId> CovisibleKeyframes(KeyframeId id, int min_shared) const;

  std::vector<FrameRecord> frames;  // every input frame, in order
  std::vector<PoseGraphEdge> odometry_edges, loop_edges;

  // Twc(ref_kf) * T_ref_c.
  Pose FrameTwc(const FrameRecord &f) const;

  // Sets every keyframe pose to new_Twc[id] (size must be NumKeyframes(), else std::invalid_argument) and moves
  // every landmark rigidly with its reference keyframe: Xw' = new_Twc[ref] * Inverse(old_Twc[ref]) * Xw.
  void ApplyKeyframeCorrections(const std::vector<Pose> &new_Twc);

  // Checks: ids equal indices; per-keyframe vector sizes; every binding symmetric and in range; observations
  // sorted with one per keyframe; bad landmarks unbound; ref_kf valid; landmark positions and poses finite;
  // frame records reference valid keyframes. On failure returns false and (if why) a description.
  bool CheckConsistency(std::string *why) const;

 private:
  std::vector<Keyframe> kfs_;
  std::vector<Landmark> lms_;
};

}  // namespace scratch
