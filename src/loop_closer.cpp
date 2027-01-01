#include "slam/loop_closer.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <set>

namespace slam {

namespace {

constexpr int kHashTables = 4;
constexpr int kHashBits = 12;
constexpr uint32_t kHashSeed = 2024;

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t m = v.size() / 2;
  return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------
// Place recognition

PlaceRecognition::PlaceRecognition() {
  // Each table hashes a descriptor by kHashBits bit positions drawn once without replacement (fixed seed).
  bit_positions_.resize(kHashTables);
  for (int t = 0; t < kHashTables; ++t) {
    std::mt19937 rng(kHashSeed + uint32_t(t));
    std::vector<int> pool(256);
    for (int i = 0; i < 256; ++i) pool[i] = i;
    for (int b = 0; b < kHashBits; ++b) {
      std::swap(pool[b], pool[b + int(rng() % uint32_t(256 - b))]);
      bit_positions_[t].push_back(pool[b]);
    }
  }
}

// L1-normalised word frequencies of a frame, sorted by word id. Word id = table * 2^bits + hash.
std::vector<std::pair<int, double>> PlaceRecognition::TermFrequencies(const Frame &frame) const {
  std::map<int, int> counts;
  int total = 0;
  for (const Descriptor &d : frame.descriptors)
    for (int t = 0; t < kHashTables; ++t) {
      int hash = 0;
      for (int b = 0; b < kHashBits; ++b) hash |= int(d.bit(bit_positions_[t][b])) << b;
      ++counts[t * (1 << kHashBits) + hash];
      ++total;
    }
  std::vector<std::pair<int, double>> tf;
  for (const auto &[word, count] : counts) tf.emplace_back(word, double(count) / total);
  return tf;
}

// Smoothed inverse document frequency log(1 + N / n_w) over the N indexed keyframes.
double PlaceRecognition::Idf(int word) const {
  const auto it = inverted_index_.find(word);
  const int n_w = it == inverted_index_.end() ? 1 : int(it->second.size());
  return std::log(1.0 + double(keyframe_words_.size()) / n_w);
}

void PlaceRecognition::Add(const KeyFrame &keyframe) {
  std::vector<std::pair<int, double>> tf = TermFrequencies(keyframe.frame);
  for (const auto &[word, f] : tf) inverted_index_[word].push_back(keyframe.id);
  keyframe_words_[keyframe.id] = std::move(tf);
}

std::vector<std::pair<int, double>> PlaceRecognition::Query(const Frame &frame, const std::vector<int> &exclude,
                                                            int max_results, double min_score) const {
  std::vector<std::pair<int, double>> results;
  if (keyframe_words_.empty()) return results;

  // tf-idf weights of the query, L1-normalised
  const std::vector<std::pair<int, double>> tf = TermFrequencies(frame);
  std::map<int, double> query;
  double query_norm = 0;
  for (const auto &[word, f] : tf) query_norm += query[word] = f * Idf(word);
  if (query_norm <= 0) return results;

  // candidates: keyframes sharing at least one word
  std::set<int> candidates;
  for (const auto &[word, f] : tf) {
    const auto it = inverted_index_.find(word);
    if (it != inverted_index_.end()) candidates.insert(it->second.begin(), it->second.end());
  }
  for (int id : exclude) candidates.erase(id);

  for (int id : candidates) {
    const std::vector<std::pair<int, double>> &words = keyframe_words_.at(id);
    double norm = 0;
    for (const auto &[word, f] : words) norm += f * Idf(word);
    // For L1-normalised non-negative vectors a, b: 1 - |a - b|_1 / 2 = sum_w min(a_w, b_w).
    double score = 0;
    for (const auto &[word, f] : words) {
      const auto q = query.find(word);
      if (q != query.end()) score += std::min(q->second / query_norm, f * Idf(word) / norm);
    }
    if (score >= min_score) results.emplace_back(id, score);
  }
  std::sort(results.begin(), results.end(), [](const auto &a, const auto &b) {
    return a.second != b.second ? a.second > b.second : a.first < b.first;
  });
  if (int(results.size()) > max_results) results.resize(max_results);
  return results;
}

// ---------------------------------------------------------------------------------------------------------
// Geometric verification

std::optional<VerifiedLoop> VerifyCandidate(const Map &map, int candidate, const Frame &frame, const Camera &camera,
                                            const Config &config) {
  const KeyFrame &kf = map.keyframes.at(candidate);
  const std::vector<Match> matches = MatchDescriptors(kf.frame.descriptors, frame.descriptors, config.match_ratio);
  if (int(matches.size()) < config.loop_min_matches) return std::nullopt;

  // 3D points in the candidate camera (map point, else candidate depth) -> pixels in the query frame
  const Pose Tcw = Inverse(kf.Twc);
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> uv;
  std::vector<int> query_keypoint, candidate_keypoint;
  std::set<int> used_points;
  for (const Match &m : matches) {
    const int point = kf.map_point[m.query];
    Eigen::Vector3d Xc;
    if (point >= 0) {
      if (!used_points.insert(point).second) continue;
      Xc = Tcw.R * map.map_points[point].position + Tcw.t;
    } else if (kf.frame.depth[m.query] > 0) {
      Xc = camera.BackProject(kf.frame.Pixel(m.query), kf.frame.depth[m.query]);
    } else {
      continue;
    }
    if (!(Xc.z() > 0)) continue;
    X.push_back(Xc);
    uv.push_back(frame.Pixel(m.train));
    query_keypoint.push_back(m.train);
    candidate_keypoint.push_back(m.query);
  }
  if (int(X.size()) < config.loop_min_inliers) return std::nullopt;

  const PnPResult pnp = EstimatePosePnP(X, uv, camera, config.pnp);  // T_query<-candidate
  if (!pnp.ok || pnp.num_inliers < config.loop_min_inliers ||
      double(pnp.num_inliers) / X.size() < config.loop_min_inlier_ratio || pnp.rms_px > config.loop_max_rms_px)
    return std::nullopt;

  // Independent check: the inlier points, moved into the query camera, must agree with the query's own depth.
  std::vector<double> distances;
  for (size_t k = 0; k < X.size(); ++k) {
    const double z = frame.depth[query_keypoint[k]];
    if (!pnp.inlier[k] || !(z > 0)) continue;
    const Eigen::Vector3d predicted = pnp.T.R * X[k] + pnp.T.t;
    distances.push_back((predicted - camera.BackProject(uv[k], z)).norm());
  }
  if (int(distances.size()) < std::max(6, config.loop_min_inliers / 2)) return std::nullopt;
  if (!(Median(distances) <= config.loop_max_depth_error_m)) return std::nullopt;

  VerifiedLoop loop;
  loop.candidate = candidate;
  loop.T_candidate_query = Inverse(pnp.T);
  loop.inliers = pnp.num_inliers;
  for (size_t k = 0; k < X.size(); ++k)
    if (pnp.inlier[k]) loop.inlier_pairs.emplace_back(candidate_keypoint[k], query_keypoint[k]);
  return loop;
}

// ---------------------------------------------------------------------------------------------------------
// Loop closing

bool LoopCloser::DetectAndCorrect(Map &map, int newest, const Camera &camera) {
  if (int(map.keyframes.size()) < config_.loop_min_keyframes) return false;
  const KeyFrame &query = map.keyframes[newest];

  // Score threshold relative to the most similar covisible keyframe, which is what a "same place" looks like now.
  const std::vector<std::pair<int, double>> scored =
      database_.Query(query.frame, {newest}, int(map.keyframes.size()), 0.0);
  const std::vector<int> covisible = map.CovisibleKeyFrames(newest, 1);
  const std::set<int> covisible_set(covisible.begin(), covisible.end());
  double best_covisible = 0;
  for (const auto &[id, score] : scored)
    if (covisible_set.count(id)) best_covisible = std::max(best_covisible, score);
  const double threshold = std::max(config_.loop_min_score, config_.loop_min_score_ratio * best_covisible);

  // Candidates: not covisible and not recent (in keyframes or in seconds); best scores first.
  std::optional<VerifiedLoop> best;
  int tried = 0;
  for (const auto &[id, score] : scored) {
    if (tried >= config_.loop_max_candidates) break;
    if (covisible_set.count(id) || newest - id <= config_.loop_exclude_recent_keyframes ||
        std::abs(map.keyframes[id].frame.timestamp - query.frame.timestamp) <= config_.loop_exclude_recent_seconds)
      continue;
    ++tried;
    if (score < threshold) continue;
    const std::optional<VerifiedLoop> loop = VerifyCandidate(map, id, query.frame, camera, config_);
    if (loop && (!best || loop->inliers > best->inliers)) best = loop;
  }
  if (!best) return false;

  PoseGraphEdge edge;
  edge.i = best->candidate;
  edge.j = newest;
  edge.T_ij = best->T_candidate_query;
  edge.information = EdgeInformation(config_.loop_sigma_t_m, config_.loop_sigma_r_deg);
  edge.is_loop = true;
  map.loop_edges.push_back(edge);

  // Odometry edges are re-measured from the current keyframe poses (already refined by bundle adjustment),
  // so that the pose graph only distributes the loop error.
  for (PoseGraphEdge &e : map.odometry_edges) e.T_ij = Compose(Inverse(map.keyframes[e.i].Twc), map.keyframes[e.j].Twc);
  std::vector<PoseGraphEdge> edges = map.odometry_edges;
  edges.insert(edges.end(), map.loop_edges.begin(), map.loop_edges.end());
  std::vector<Pose> Twc;
  for (const KeyFrame &kf : map.keyframes) Twc.push_back(kf.Twc);
  if (OptimizePoseGraph(Twc, edges)) map.ApplyKeyFrameCorrections(Twc);

  // Map point fusion: a verified inlier means the query keypoint sees the candidate's map point. Without this the
  // loop exists only in the pose graph, and the next bundle adjustment pulls the corrected keyframes back.
  for (const auto &[candidate_keypoint, query_keypoint] : best->inlier_pairs) {
    const int point = map.keyframes[best->candidate].map_point[candidate_keypoint];
    if (point < 0) continue;
    const int existing = map.keyframes[newest].map_point[query_keypoint];
    if (existing >= 0) map.ReplaceMapPoint(existing, point);
    else map.AddObservation(point, newest, query_keypoint);
  }
  return true;
}

std::optional<VerifiedLoop> LoopCloser::Relocalise(const Map &map, const Frame &frame, const Camera &camera) const {
  for (const auto &[id, score] : database_.Query(frame, {}, config_.loop_max_candidates, config_.loop_min_score))
    if (std::optional<VerifiedLoop> loop = VerifyCandidate(map, id, frame, camera, config_)) return loop;
  return std::nullopt;
}

}  // namespace slam
