#pragma once

// ORB-style features (book chapter 6): FAST corners on an image pyramid, ranked by the Harris response,
// oriented by the intensity centroid and described by rotated BRIEF. Matching is brute-force Hamming
// nearest neighbour with a ratio test and a mutual (cross) check.

#include <array>
#include <cstdint>
#include <vector>

#include "slam/png.hpp"

namespace slam {

// 8-bit single-channel image, row-major.
struct GrayImage {
  int width = 0, height = 0;
  std::vector<uint8_t> pixels;

  GrayImage() = default;
  GrayImage(int w, int h) : width(w), height(h), pixels(size_t(w) * h, 0) {}
  uint8_t at(int x, int y) const { return pixels[size_t(y) * width + x]; }
  uint8_t &at(int x, int y) { return pixels[size_t(y) * width + x]; }
  bool contains(int x, int y) const { return x >= 0 && y >= 0 && x < width && y < height; }
};

// 8-bit RGB(A) PNG -> grey (ITU-R BT.601 luma).
GrayImage RgbToGray(const PngImage &rgb);

struct Keypoint {
  float x = 0, y = 0;  // pixel position in the original (level-0) image
  float angle = 0;     // orientation in radians
  int level = 0;       // pyramid level it was detected on
};

// 256-bit binary descriptor.
struct Descriptor {
  std::array<uint64_t, 4> bits{};
  bool bit(int i) const { return (bits[i >> 6] >> (i & 63)) & 1u; }
  void set(int i) { bits[i >> 6] |= uint64_t(1) << (i & 63); }
};

int HammingDistance(const Descriptor &a, const Descriptor &b);

struct FeatureParams {
  int num_features = 1400;    // total over all pyramid levels
  int fast_threshold = 10;    // FAST-9 intensity threshold
  int pyramid_levels = 8;
  double scale_factor = 1.2;  // size ratio between consecutive levels
};

struct Features {
  std::vector<Keypoint> keypoints;
  std::vector<Descriptor> descriptors;  // one per keypoint
};

Features ExtractFeatures(const GrayImage &image, const FeatureParams &params);

struct Match {
  int query = -1;  // index in the first descriptor list
  int train = -1;  // index in the second descriptor list
  int distance = 0;
};

// Keeps a pair (i, j) only if j is the nearest neighbour of i with distance < ratio * second-nearest distance,
// and i is likewise the accepted nearest neighbour of j.
std::vector<Match> MatchDescriptors(const std::vector<Descriptor> &a, const std::vector<Descriptor> &b,
                                    double ratio);

}  // namespace slam
