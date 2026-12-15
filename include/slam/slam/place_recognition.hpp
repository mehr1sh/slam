#pragma once

// Data-independent appearance-based place recognition (implemented in src/slam/place_recognition.cpp).
// No trained vocabulary, no dataset-derived statistics beyond the running keyframe database.
//
//   * Bag of binary words via multi-table locality-sensitive hashing of the 256-bit BRIEF descriptor:
//     `tables` tables, each word = the concatenation of `bits` fixed bit positions, chosen once by a fixed-seed
//     std::mt19937 (seed + table) and stored. Word id = table * 2^bits + hash.
//   * Keyframe vector: tf-idf with the smoothed idf = log(1 + N / n_w) from the running database (N indexed
//     keyframes, n_w of them containing word w; see src/slam/place_recognition.cpp); L1-normalised; sorted by word id.
//   * Score = 1 - 0.5 * |v1 - v2|_1 (DBoW2 L1 score, in [0, 1]).
//   * Inverted index: std::map word -> sorted keyframe list (deterministic iteration).
// Only valid descriptors (FrameFeatures::descriptor_valid) are used.

#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "frontend.hpp"
#include "slam/slam/map.hpp"

namespace scratch {

struct PlaceRecognitionOptions {
  int tables = 4, bits = 12;
  uint32_t seed = 2024;
};

class PlaceRecognition {
 public:
  explicit PlaceRecognition(const PlaceRecognitionOptions &options);
  // Indexes the keyframe (by kf.id) into the database / inverted index.
  void Add(const Keyframe &kf);
  // Keyframes (not in `exclude`) with score >= min_score, at most max_results, sorted by score descending then
  // id ascending.
  std::vector<std::pair<KeyframeId, double>> Query(const FrameFeatures &f, const std::vector<KeyframeId> &exclude,
                                                   int max_results, double min_score) const;
  // tf-idf vector of a frame against the current database (sorted by word id, L1-normalised).
  std::vector<std::pair<int, float>> Vectorise(const FrameFeatures &f) const;

 private:
  PlaceRecognitionOptions options_;
  std::vector<std::vector<int>> bit_positions_;          // [table][bit]
  std::map<int, std::vector<KeyframeId>> inverted_;      // word -> sorted keyframe ids
  std::map<KeyframeId, std::vector<std::pair<int, float>>> vectors_;  // indexed keyframe vectors
  int num_keyframes_ = 0;
};

}  // namespace scratch
