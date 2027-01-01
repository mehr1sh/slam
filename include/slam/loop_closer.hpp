#pragma once

// Loop closing (book chapters 9 and 10).
//
//   1. Place recognition: a bag of binary words without a trained vocabulary. Each 256-bit descriptor is hashed
//      into 4 tables by 12 fixed, randomly chosen bits (locality-sensitive hashing); a keyframe becomes a tf-idf
//      vector over these words, and two keyframes are compared with the L1 score s = 1 - |v1 - v2|_1 / 2.
//   2. Geometric verification of a candidate keyframe: descriptor matching, PnP from the candidate's 3D points to
//      the query's pixels, inlier thresholds, and agreement of the inliers with the query's own depth.
//   3. Correction: a loop edge is added and the pose graph of all keyframes is optimised; map points move with
//      their reference keyframes. The candidate's map points are then fused into the query keyframe along the
//      verified inlier matches, so that bundle adjustment and covisibility also see the loop.
// The same verification relocalises a lost frame against the keyframe database.

#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "slam/config.hpp"
#include "slam/map.hpp"

namespace slam {

class PlaceRecognition {
 public:
  PlaceRecognition();
  void Add(const KeyFrame &keyframe);
  // Keyframes (not in `exclude`) with score >= min_score, best first, at most max_results.
  std::vector<std::pair<int, double>> Query(const Frame &frame, const std::vector<int> &exclude, int max_results,
                                            double min_score) const;

 private:
  std::vector<std::pair<int, double>> TermFrequencies(const Frame &frame) const;
  double Idf(int word) const;

  std::vector<std::vector<int>> bit_positions_;  // [table][bit]
  std::map<int, std::vector<int>> inverted_index_;  // word -> keyframes containing it
  std::map<int, std::vector<std::pair<int, double>>> keyframe_words_;  // keyframe -> term frequencies
};

struct VerifiedLoop {
  int candidate = -1;
  Pose T_candidate_query;  // pose of the query camera in the candidate keyframe
  int inliers = 0;
  std::vector<std::pair<int, int>> inlier_pairs;  // (candidate keypoint, query keypoint) of every PnP inlier
};

// Geometric verification of `frame` against keyframe `candidate`.
std::optional<VerifiedLoop> VerifyCandidate(const Map &map, int candidate, const Frame &frame, const Camera &camera,
                                            const Config &config);

class LoopCloser {
 public:
  explicit LoopCloser(const Config &config) : config_(config) {}

  void AddKeyFrame(const KeyFrame &keyframe) { database_.Add(keyframe); }

  // Searches a loop for the newest keyframe; on success corrects the map. Returns true if a loop was closed.
  bool DetectAndCorrect(Map &map, int newest, const Camera &camera);

  // Finds and verifies a keyframe for a frame whose tracking was lost.
  std::optional<VerifiedLoop> Relocalise(const Map &map, const Frame &frame, const Camera &camera) const;

 private:
  Config config_;
  PlaceRecognition database_;
};

}  // namespace slam
