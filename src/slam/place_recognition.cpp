// Data-independent bag-of-binary-words place recognition (see include/slam/slam/place_recognition.hpp).
//
// Implementation notes:
//   * vectors_ stores each keyframe's L1-normalised TERM FREQUENCIES (sorted by word id). The tf-idf weights
//     are formed at query time with the CURRENT database idf, so every score is computed with one consistent
//     idf (a frame queried against itself scores exactly 1 once it is indexed).
//   * idf: the contract's log(N / n_w) is zero for a word present in every keyframe and zero for every word
//     when N = 1, which makes vectors vanish. We use the smoothed form idf = log(1 + N / n_w) (n_w >= 1;
//     n_w = 0 -> log(1 + N), the word cannot match anyway). It is monotone in N / n_w like log(N / n_w).
#include "slam/slam/place_recognition.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace scratch {

PlaceRecognition::PlaceRecognition(const PlaceRecognitionOptions &options) : options_(options) {
  if (options_.tables < 1 || options_.bits < 1 || options_.bits > 20)
    throw std::invalid_argument("PlaceRecognition: tables >= 1 and 1 <= bits <= 20 required");
  bit_positions_.resize(options_.tables);
  for (int t = 0; t < options_.tables; ++t) {
    std::mt19937 rng(options_.seed + static_cast<uint32_t>(t));
    std::vector<int> pool(256);
    for (int i = 0; i < 256; ++i) pool[i] = i;
    // Partial Fisher-Yates with rng() % n (portable: avoids implementation-defined distributions).
    for (int b = 0; b < options_.bits; ++b) {
      const int j = b + static_cast<int>(rng() % static_cast<uint32_t>(256 - b));
      std::swap(pool[b], pool[j]);
      bit_positions_[t].push_back(pool[b]);
    }
  }
}

namespace {
using Sparse = std::vector<std::pair<int, double>>;

// L1-normalised term frequencies of the valid descriptors, sorted by word id.
Sparse TermFrequencies(const FrameFeatures &f, const std::vector<std::vector<int>> &pos, int bits) {
  std::map<int, int> counts;
  int total = 0;
  const size_t n = f.descriptors.size();
  for (size_t i = 0; i < n; ++i) {
    if (i >= f.descriptor_valid.size() || !f.descriptor_valid[i]) continue;
    const auto &d = f.descriptors[i];
    for (size_t t = 0; t < pos.size(); ++t) {
      int h = 0;
      for (int b = 0; b < bits; ++b) h |= static_cast<int>(d.bit(pos[t][b])) << b;
      ++counts[static_cast<int>(t) * (1 << bits) + h];
      ++total;
    }
  }
  Sparse tf;
  tf.reserve(counts.size());
  for (const auto &[w, c] : counts) tf.emplace_back(w, static_cast<double>(c) / total);
  return tf;
}
}  // namespace

static double Idf(int N, int n_w) { return std::log(1.0 + static_cast<double>(N) / std::max(n_w, 1)); }

void PlaceRecognition::Add(const Keyframe &kf) {
  if (vectors_.count(kf.id)) throw std::invalid_argument("PlaceRecognition::Add: keyframe already indexed");
  Sparse tf = TermFrequencies(kf.features, bit_positions_, options_.bits);
  std::vector<std::pair<int, float>> stored;
  stored.reserve(tf.size());
  for (const auto &[w, v] : tf) {
    stored.emplace_back(w, static_cast<float>(v));
    auto &list = inverted_[w];
    list.insert(std::upper_bound(list.begin(), list.end(), kf.id), kf.id);
  }
  vectors_[kf.id] = std::move(stored);
  ++num_keyframes_;
}

std::vector<std::pair<int, float>> PlaceRecognition::Vectorise(const FrameFeatures &f) const {
  const Sparse tf = TermFrequencies(f, bit_positions_, options_.bits);
  double z = 0;
  std::vector<double> w(tf.size());
  for (size_t i = 0; i < tf.size(); ++i) {
    const auto it = inverted_.find(tf[i].first);
    w[i] = tf[i].second * Idf(num_keyframes_, it == inverted_.end() ? 0 : static_cast<int>(it->second.size()));
    z += w[i];
  }
  std::vector<std::pair<int, float>> out;
  if (z <= 0) return out;
  out.reserve(tf.size());
  for (size_t i = 0; i < tf.size(); ++i) out.emplace_back(tf[i].first, static_cast<float>(w[i] / z));
  return out;
}

std::vector<std::pair<KeyframeId, double>> PlaceRecognition::Query(const FrameFeatures &f,
                                                                   const std::vector<KeyframeId> &exclude,
                                                                   int max_results, double min_score) const {
  std::vector<std::pair<KeyframeId, double>> result;
  if (num_keyframes_ == 0 || max_results <= 0) return result;
  const Sparse tf = TermFrequencies(f, bit_positions_, options_.bits);
  // Query tf-idf (only words present in the database can contribute; others still count in the norm).
  double zq = 0;
  std::vector<double> wq(tf.size());
  for (size_t i = 0; i < tf.size(); ++i) {
    const auto it = inverted_.find(tf[i].first);
    wq[i] = tf[i].second * Idf(num_keyframes_, it == inverted_.end() ? 0 : static_cast<int>(it->second.size()));
    zq += wq[i];
  }
  if (zq <= 0) return result;
  std::vector<KeyframeId> excl(exclude);
  std::sort(excl.begin(), excl.end());
  // Candidates: keyframes sharing at least one word (inverted index, ordered).
  std::map<KeyframeId, std::vector<std::pair<size_t, int>>> shared;  // kf -> (query word idx, word)
  for (size_t i = 0; i < tf.size(); ++i) {
    const auto it = inverted_.find(tf[i].first);
    if (it == inverted_.end()) continue;
    for (KeyframeId k : it->second)
      if (!std::binary_search(excl.begin(), excl.end(), k)) shared[k].emplace_back(i, tf[i].first);
  }
  for (const auto &[k, words] : shared) {
    const auto &v = vectors_.at(k);
    // Keyframe tf-idf normaliser.
    double zk = 0;
    for (const auto &[w, t] : v) zk += t * Idf(num_keyframes_, static_cast<int>(inverted_.at(w).size()));
    if (zk <= 0) continue;
    // For non-negative L1-normalised a, b: 1 - 0.5|a-b|_1 = sum_w min(a_w, b_w). Both lists sorted by word.
    double s = 0;
    size_t j = 0;
    for (const auto &[i, w] : words) {
      while (v[j].first < w) ++j;
      const double xk = v[j].second * Idf(num_keyframes_, static_cast<int>(inverted_.at(w).size()));
      s += std::min(wq[i] / zq, xk / zk);
    }
    s = std::clamp(s, 0.0, 1.0);
    if (s >= min_score) result.emplace_back(k, s);
  }
  std::sort(result.begin(), result.end(), [](const auto &a, const auto &b) {
    return a.second != b.second ? a.second > b.second : a.first < b.first;
  });
  if (static_cast<int>(result.size()) > max_results) result.resize(max_results);
  return result;
}

}  // namespace scratch
