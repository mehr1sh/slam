// Place recognition (slam/slam/place_recognition.hpp) on the real Bunny images.

#include <chrono>
#include <cmath>
#include <random>

#include "check.hpp"
#include "pipeline.hpp"
#include "slam/slam/place_recognition.hpp"

using namespace scratch;

namespace {
double L1Score(const std::vector<std::pair<int, float>> &a, const std::vector<std::pair<int, float>> &b) {
  double d = 0;
  size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    if (j == b.size() || (i < a.size() && a[i].first < b[j].first)) d += std::fabs(a[i++].second);
    else if (i == a.size() || b[j].first < a[i].first) d += std::fabs(b[j++].second);
    else d += std::fabs(a[i++].second - b[j++].second);
  }
  return 1.0 - 0.5 * d;
}
FrameFeatures RandomFeatures(int n, uint32_t seed) {
  std::mt19937_64 rng(seed);
  FrameFeatures f;
  for (int i = 0; i < n; ++i) {
    features::BriefDescriptor d;
    for (auto &w : d.bits) w = rng();
    f.descriptors.push_back(d);
    f.descriptor_valid.push_back(true);
  }
  return f;
}
}  // namespace

int main() {
  const std::string dir = (scratch_test::Repo() / "data" / "synthetic_bunny").string();
  PipelineParams params;
  ApplyImprovedDefaults(params);
  const int N = 36;
  std::vector<Keyframe> kfs(N);
  for (int k = 0; k < N; ++k) {
    RgbdFrame fr;
    std::string err;
    if (!LoadRgbdFrame(dir, k, fr, &err)) {
      std::printf("cannot load frame %d: %s\n", k, err.c_str());
      return 2;
    }
    kfs[k].id = k;
    kfs[k].frame_index = k;
    kfs[k].features = ExtractFeatures(fr.rgb, params.frontend);
  }
  std::printf("frame 0: %zu descriptors\n", kfs[0].features.descriptors.size());

  PlaceRecognition pr(PlaceRecognitionOptions{});
  for (auto &kf : kfs) pr.Add(kf);
  for (auto &kf : kfs) kf.bow = pr.Vectorise(kf.features);

  std::printf("1. self query\n");
  int self_top = 0;
  double min_self = 1;
  for (int k = 0; k < N; ++k) {
    const auto r = pr.Query(kfs[k].features, {}, 5, 0.0);
    if (!r.empty() && r[0].first == k) ++self_top;
    if (!r.empty()) min_self = std::min(min_self, r[0].second);
  }
  CHECK(self_top == N, "every frame retrieves itself as top (%d/%d)", self_top, N);
  CHECK(min_self > 1 - 1e-6, "self score = 1 (min %.12f)", min_self);

  std::printf("2. loop closure: query frame 35, excluding 30..35\n");
  {
    std::vector<KeyframeId> excl;
    for (int k = 30; k <= 35; ++k) excl.push_back(k);
    const auto r = pr.Query(kfs[35].features, excl, 10, 0.0);
    for (size_t i = 0; i < r.size(); ++i) std::printf("    rank %zu: kf %d score %.4f\n", i + 1, r[i].first, r[i].second);
    bool hit = false;
    for (size_t i = 0; i < std::min<size_t>(3, r.size()); ++i) hit |= r[i].first <= 2;
    CHECK(hit, "a frame in 0..2 ranks in the top 3");
    bool excluded = true;
    for (const auto &p : r) excluded &= p.first < 30;
    CHECK(excluded && r.size() == 10, "exclusion list and max_results honoured");
    for (size_t i = 1; i < r.size(); ++i)
      CHECK(r[i - 1].second > r[i].second || (r[i - 1].second == r[i].second && r[i - 1].first < r[i].first),
            "sorted by score desc, id asc (%zu)", i);
    const auto r2 = pr.Query(kfs[35].features, excl, 100, 0.2);
    bool above = true;
    for (const auto &p : r2) above &= p.second >= 0.2;
    CHECK(above, "min_score honoured (%zu results >= 0.2)", r2.size());
  }

  std::printf("3. determinism\n");
  {
    PlaceRecognition a(PlaceRecognitionOptions{}), b(PlaceRecognitionOptions{});
    for (auto &kf : kfs) a.Add(kf);
    for (auto &kf : kfs) b.Add(kf);
    bool same = true;
    for (int k = 0; k < N; k += 5) {
      const auto ra = a.Query(kfs[k].features, {}, 36, 0.0), rb = b.Query(kfs[k].features, {}, 36, 0.0),
                 rc = pr.Query(kfs[k].features, {}, 36, 0.0);
      same &= ra == rb && ra == rc;
      same &= a.Vectorise(kfs[k].features) == b.Vectorise(kfs[k].features);
    }
    CHECK(same, "independent instances give bit-identical scores and vectors");
  }

  std::printf("4. degenerate input\n");
  {
    PlaceRecognition empty_db(PlaceRecognitionOptions{});
    CHECK(empty_db.Query(kfs[0].features, {}, 5, 0.0).empty(), "empty database -> no results");
    FrameFeatures none;
    CHECK(pr.Query(none, {}, 5, 0.0).empty() && pr.Vectorise(none).empty(), "empty features -> no results");
    FrameFeatures invalid = kfs[0].features;
    invalid.descriptor_valid.assign(invalid.descriptors.size(), false);
    CHECK(pr.Query(invalid, {}, 5, 0.0).empty(), "only invalid descriptors -> no results");
    const auto r = pr.Query(RandomFeatures(500, 7), {}, 36, 0.0);
    double best = r.empty() ? 0 : r[0].second;
    std::printf("    random descriptors: %zu candidates, best %.4f (self-match level 1, frame 35->0 see above)\n",
                r.size(), best);
    CHECK(best < 0.15, "random descriptors score low");
    Keyframe e;
    e.id = 100;
    pr.Add(e);  // empty keyframe: indexed without crashing
    CHECK(pr.Query(kfs[1].features, {}, 1, 0.0)[0].first == 1, "empty keyframe added safely");
    bool threw = false;
    try {
      pr.Add(e);
    } catch (const std::exception &) {
      threw = true;
    }
    CHECK(threw, "duplicate keyframe id rejected");
  }

  std::printf("5. symmetry and range\n");
  {
    for (auto &kf : kfs) kf.bow = pr.Vectorise(kf.features);  // database grew (kf 100): refresh vectors
    bool sym = true, range = true, sorted = true, l1 = true;
    double max_asym = 0;
    for (int i = 0; i < N; ++i) {
      const auto &v = kfs[i].bow;
      double s = 0;
      for (size_t t = 0; t < v.size(); ++t) {
        s += v[t].second;
        if (t && v[t - 1].first >= v[t].first) sorted = false;
      }
      l1 &= std::fabs(s - 1) < 1e-5;
      for (int j = 0; j < N; ++j) {
        const double a = L1Score(kfs[i].bow, kfs[j].bow), b = L1Score(kfs[j].bow, kfs[i].bow);
        max_asym = std::max(max_asym, std::fabs(a - b));
        sym &= a == b;
        range &= a >= -1e-6 && a <= 1 + 1e-6;
      }
    }
    CHECK(sorted && l1, "kf.bow sorted by word id and L1-normalised");
    CHECK(sym, "score(a,b) == score(b,a) (max asym %.3g)", max_asym);
    CHECK(range, "scores in [0,1]");
    // Query score matches the explicit L1 formula on the vectors.
    const auto r = pr.Query(kfs[10].features, {}, 36, 0.0);
    double maxdiff = 0;
    for (const auto &[k, s] : r)
      if (k < N) maxdiff = std::max(maxdiff, std::fabs(s - L1Score(kfs[10].bow, kfs[k].bow)));
    CHECK(maxdiff < 1e-5, "Query score == 1 - 0.5|v1-v2|_1 (max diff %.2g)", maxdiff);
  }

  std::printf("6. timing (1400 descriptors)\n");
  {
    PlaceRecognition t(PlaceRecognitionOptions{});
    const int M = 50;
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < M; ++k) {
      Keyframe kf;
      kf.id = k;
      kf.features = RandomFeatures(1400, 100 + k);
      t.Add(kf);
    }
    auto t1 = std::chrono::steady_clock::now();
    const auto q = RandomFeatures(1400, 99999);
    for (int k = 0; k < 10; ++k) t.Query(q, {}, 5, 0.0);
    auto t2 = std::chrono::steady_clock::now();
    std::printf("    Add %.3f ms/kf, Query %.3f ms (db %d kfs)\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count() / M,
                std::chrono::duration<double, std::milli>(t2 - t1).count() / 10, M);
  }
  return scratch_test::Finish("test_place_recognition");
}
