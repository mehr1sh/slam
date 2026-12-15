// Loop-closure verification and fusion tests on the real Bunny images.
// The map comes from a SLAM run (RunSlam, loop closure OFF): keyframe poses are SLAM estimates, never ground truth.

#include <algorithm>
#include <fstream>
#include <cstdio>
#include <random>
#include <string>

#include "accumulate.hpp"
#include "check.hpp"
#include "slam/slam/loop_closure.hpp"
#include "slam/slam/slam_system.hpp"

using namespace scratch;

namespace {

std::vector<SlamInputFrame> BunnyFrames(const fs::path &ds) {
  std::vector<SlamInputFrame> v;
  for (int k = 0; k < 36; ++k) {
    char n[32];
    std::snprintf(n, sizeof(n), "%06d", k);
    v.push_back({k, double(k), (ds / (std::string(n) + ".png")).string(), (ds / (std::string(n) + "_depth.png")).string()});
  }
  return v;
}

KeyframeId KfOfFrame(const Map &m, int frame) {  // keyframe whose frame index is closest to `frame`
  KeyframeId best = -1;
  for (int k = 0; k < m.NumKeyframes(); ++k)
    if (best < 0 || std::abs(m.kf(k).frame_index - frame) < std::abs(m.kf(best).frame_index - frame)) best = k;
  return best;
}

void Print(const char *what, const LoopCandidateLog &l) {
  std::printf("    %s: cand %d matches %d inliers %d ratio %.3f rms %.3f px 3D %.4f m rev %.3f deg %.4f m -> %s (%s)\n",
              what, l.candidate, l.matches, l.inliers, l.inlier_ratio, l.rms_px, l.median_3d_m, l.reverse_rot_deg,
              l.reverse_trans_m, l.accepted ? "ACCEPTED" : "rejected", l.reason.c_str());
}

}  // namespace

int main() {
  const fs::path repo = scratch_test::Repo();
  const fs::path ds = repo / "data" / "synthetic_bunny";
  Intrinsics K{0, 0, 0, 0};
  {
    std::ifstream f(ds / "intrinsics.txt");
    double w, h;
    f >> w >> h >> K.fx >> K.fy >> K.cx >> K.cy;
  }
  SlamParams sp;
  sp.enable_loop_closure = false;
  const std::vector<SlamInputFrame> frames = BunnyFrames(ds);
  // map from frames 0..34 (frame 35 is the query, not in the map)
  const SlamResult res = RunSlam(std::vector<SlamInputFrame>(frames.begin(), frames.end() - 1), K, sp, nullptr);
  const Map &map = res.map;
  std::printf("map: %d keyframes, %d landmarks\n", map.NumKeyframes(), map.NumLandmarks());
  CHECK(map.NumKeyframes() >= 10, "SLAM map has >= 10 keyframes (%d)", map.NumKeyframes());

  RgbdFrame f35;
  std::string err;
  CHECK(LoadRgbdFrame(ds.string(), 35, f35, &err), "load frame 35 %s", err.c_str());
  const SlamFrame q = PrepareSlamFrame(35, 35.0, f35, K, sp.pipeline);
  LoopClosureOptions lo;  // defaults

  std::printf("\n[1] true revisit: frame 35 vs keyframe of frame 0\n");
  const KeyframeId k0 = KfOfFrame(map, 0);
  CHECK(map.kf(k0).frame_index == 0, "keyframe 0 is frame 0");
  LoopCandidateLog l1;
  const auto v1 = VerifyCandidate(map, k0, q.features, q.uv, q.depth, K, sp.pipeline, lo, &l1);
  Print("35 vs 0", l1);
  CHECK(v1.has_value() && l1.accepted, "true revisit 35 -> 0 accepted (recorded: %s)", l1.reason.c_str());
  if (v1) {
    CHECK(int(v1->kp_pairs.size()) == v1->inliers, "kp_pairs = inliers (%zu)", v1->kp_pairs.size());
    // relative pose vs the SLAM estimate of frame 35's neighbourhood: frame 35 is ~10 deg from frame 0
    const double ang = RotAngleDeg(v1->T_cand_query.R);
    CHECK(ang > 3 && ang < 20, "relative rotation 35 vs 0 plausible for one orbit step (%.2f deg)", ang);
  }

  std::printf("\n[2] wrong candidates must be rejected\n");
  LoopClosureOptions relaxed = lo;  // the geometric gates alone (match / inlier counts relaxed)
  relaxed.min_matches = 12;
  relaxed.min_inliers = 8;
  int opposite = 0;
  for (KeyframeId kw = 0; kw < map.NumKeyframes(); ++kw) {
    const int fr = map.kf(kw).frame_index;
    if (fr < 15 || fr > 21) continue;  // opposite side of the orbit (frames 17/18 +- 3)
    ++opposite;
    for (const LoopClosureOptions *o : {&lo, &relaxed}) {
      LoopCandidateLog l;
      const auto v = VerifyCandidate(map, kw, q.features, q.uv, q.depth, K, sp.pipeline, *o, &l);
      Print(("35 vs frame " + std::to_string(fr) + (o == &lo ? "" : " (relaxed counts)")).c_str(), l);
      CHECK(!v && !l.accepted && !l.reason.empty(), "opposite side kf %d (frame %d)%s rejected: %s", kw, fr,
            o == &lo ? "" : " relaxed", l.reason.c_str());
    }
  }
  CHECK(opposite >= 2, "%d opposite-side keyframes tested", opposite);
  {  // the reverse-PnP gate is live: the true pair with a tolerance below its measured disagreement
    LoopClosureOptions tight = lo;
    tight.max_reverse_rot_deg = l1.reverse_rot_deg * 0.5;
    tight.max_reverse_trans_m = l1.reverse_trans_m * 0.5;
    LoopCandidateLog l;
    const auto v = VerifyCandidate(map, k0, q.features, q.uv, q.depth, K, sp.pipeline, tight, &l);
    Print("true pair, reverse tolerance halved", l);
    CHECK(!v && l.reason.rfind("reverse PnP disagrees", 0) == 0, "reverse-PnP gate rejects: %s", l.reason.c_str());
  }
  {  // shuffled descriptors (deterministic permutation)
    FrameFeatures sf = q.features;
    std::mt19937 rng(7);
    std::shuffle(sf.descriptors.begin(), sf.descriptors.end(), rng);
    LoopCandidateLog l;
    const auto v = VerifyCandidate(map, k0, sf, q.uv, q.depth, K, sp.pipeline, lo, &l);
    Print("shuffled descriptors", l);
    CHECK(!v && !l.accepted && !l.reason.empty(), "shuffled descriptors rejected: %s", l.reason.c_str());
  }
  {  // corrupted descriptors (random bits)
    FrameFeatures cf = q.features;
    std::mt19937 rng(11);
    for (auto &d : cf.descriptors)
      for (uint64_t &w : d.bits) w = (uint64_t(rng()) << 32) | rng();
    LoopCandidateLog l;
    const auto v = VerifyCandidate(map, k0, cf, q.uv, q.depth, K, sp.pipeline, lo, &l);
    Print("random descriptors", l);
    CHECK(!v && !l.accepted && !l.reason.empty(), "random descriptors rejected: %s", l.reason.c_str());
  }
  {  // candidate with corrupted depth: depth image x1.3 and its landmarks pushed out along their rays x1.3
    Map bad = map;
    Keyframe &c = bad.kf(k0);
    for (auto &s : c.depth_image.samples) s = uint16_t(std::min(65535.0, s * 1.3));
    for (double &d : c.depth) d *= 1.3;
    const Pose Tcw = Inverse(c.Twc);
    for (int l = 0; l < bad.NumLandmarks(false); ++l) {
      Landmark &L = bad.lm(l);
      if (L.bad) continue;
      bool seen = false;
      for (const Observation &o : L.obs) seen |= o.kf == k0;
      if (!seen) continue;
      const Eigen::Vector3d Xc = Tcw.R * L.Xw + Tcw.t;
      L.Xw = c.Twc.R * (1.3 * Xc) + c.Twc.t;
    }
    LoopCandidateLog l;
    const auto v = VerifyCandidate(bad, k0, q.features, q.uv, q.depth, K, sp.pipeline, lo, &l);
    Print("corrupted candidate depth", l);
    CHECK(!v && !l.accepted && !l.reason.empty(), "corrupted candidate depth rejected: %s", l.reason.c_str());
  }
  {  // corrupted QUERY depth (random) -> the 3D-3D / reverse checks catch it
    std::vector<double> qd = q.depth;
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> u(300, 1500);
    for (double &d : qd)
      if (d > 0) d = u(rng) / 1000.0;
    LoopCandidateLog l;
    const auto v = VerifyCandidate(map, k0, q.features, q.uv, qd, K, sp.pipeline, lo, &l);
    Print("corrupted query depth", l);
    CHECK(!v && !l.accepted && !l.reason.empty(), "corrupted query depth rejected: %s", l.reason.c_str());
  }
  {  // invalid inputs
    LoopCandidateLog l;
    CHECK(!VerifyCandidate(map, -1, q.features, q.uv, q.depth, K, sp.pipeline, lo, &l) && !l.reason.empty(),
          "invalid candidate id rejected (%s)", l.reason.c_str());
    CHECK(!VerifyCandidate(map, map.NumKeyframes(), q.features, q.uv, q.depth, K, sp.pipeline, lo, &l),
          "out-of-range candidate id rejected (%s)", l.reason.c_str());
    std::vector<double> short_depth(q.depth.begin(), q.depth.end() - 1);
    CHECK(!VerifyCandidate(map, k0, q.features, q.uv, short_depth, K, sp.pipeline, lo, &l),
          "size-mismatched query depth rejected (%s)", l.reason.c_str());
  }

  std::printf("\n[3] fusion bounds safety\n");
  {
    Map m = map;
    const int lms_before = m.NumLandmarks(false), good_before = m.NumLandmarks();
    const KeyframeId last = m.NumKeyframes() - 1;
    const int nq = int(m.kf(last).features.keypoints.size()), nc = int(m.kf(k0).features.keypoints.size());
    VerifiedLoop bad;
    bad.query = last;
    bad.candidate = k0;
    bad.kp_pairs = {{-1, 0}, {0, -5}, {nc, 0}, {0, nq}, {1 << 30, 1 << 30}};
    const FusionReport fr = FuseLoopLandmarks(m, bad);
    CHECK(fr.rejected_out_of_range == 5 && fr.observations_added == 0 && fr.landmarks_fused == 0,
          "5 out-of-range pairs rejected (%d), nothing changed", fr.rejected_out_of_range);
    std::string why;
    CHECK(m.CheckConsistency(&why) && m.NumLandmarks(false) == lms_before && m.NumLandmarks() == good_before,
          "map consistent and unchanged %s", why.c_str());
    VerifiedLoop badkf = bad;
    badkf.kp_pairs = {{0, 0}};
    badkf.query = m.NumKeyframes() + 3;
    CHECK(FuseLoopLandmarks(m, badkf).rejected_out_of_range == 1, "invalid query keyframe id rejected");
    badkf.query = k0;
    CHECK(FuseLoopLandmarks(m, badkf).rejected_out_of_range == 1, "query == candidate rejected");

    // a real fusion: the verified 35-vs-0 pairs applied to the last keyframe of the map as a stand-in query is
    // not geometric; instead fuse two landmarks explicitly: bind-through kp pairs of keyframes 0 and last
    if (v1) {
      // find a pair (a in kf0 bound, b in last bound to a different landmark) by construction: pick the first
      // bound keypoints of each keyframe
      int a = -1, b = -1;
      for (int i = 0; i < nc && a < 0; ++i)
        if (m.kf(k0).landmark[i] >= 0) a = i;
      for (int i = 0; i < nq && b < 0; ++i) {
        const LandmarkId lb = m.kf(last).landmark[i];
        if (lb < 0) continue;
        bool shares = false;  // the duplicate must not be observed by kf0 already (else nothing moves)
        for (const Observation &o : m.lm(lb).obs) shares |= o.kf == k0;
        if (!shares && lb != m.kf(k0).landmark[a]) b = i;
      }
      CHECK(a >= 0 && b >= 0, "found bound keypoints for a fusion (%d, %d)", a, b);
      if (a >= 0 && b >= 0) {
        const LandmarkId keep = m.kf(k0).landmark[a], dup = m.kf(last).landmark[b];
        const size_t obs_keep = m.lm(keep).obs.size(), obs_dup = m.lm(dup).obs.size();
        VerifiedLoop good;
        good.query = last;
        good.candidate = k0;
        good.kp_pairs = {{a, b}};
        const FusionReport f2 = FuseLoopLandmarks(m, good);
        std::printf("    fused %d -> %d: obs %zu + %zu -> %zu\n", dup, keep, obs_keep, obs_dup, m.lm(keep).obs.size());
        CHECK(f2.landmarks_fused == 1 && m.lm(dup).bad && m.lm(dup).obs.empty(), "duplicate marked bad");
        CHECK(m.kf(last).landmark[b] == keep, "query keypoint now observes the kept landmark");
        CHECK(m.lm(keep).obs.size() > obs_keep && m.lm(keep).obs.size() <= obs_keep + obs_dup,
              "observations moved (%zu)", m.lm(keep).obs.size());
        CHECK(m.CheckConsistency(&why), "map consistent after fusion %s", why.c_str());
      }
    }

    // conflict: a keyframe X observes both the kept landmark and the duplicate (different keypoints) -> pair skipped
    {
      Map m2 = map;
      LandmarkId keep = -1, dup = -1;
      KeyframeId X = -1;
      int a = -1, b = -1, xkp = -1;
      for (int i = 0; i < nc && keep < 0; ++i) {
        const LandmarkId L = m2.kf(k0).landmark[i];
        if (L < 0 || m2.lm(L).bad) continue;
        for (const Observation &o : m2.lm(L).obs)
          if (o.kf != k0 && o.kf != last) X = o.kf;
        if (X >= 0) keep = L, a = i;
      }
      for (int i = 0; i < nq && keep >= 0 && dup < 0; ++i) {
        const LandmarkId L = m2.kf(last).landmark[i];
        if (L < 0 || L == keep || m2.lm(L).bad) continue;
        bool seen = false;
        for (const Observation &o : m2.lm(L).obs) seen |= o.kf == X || o.kf == k0;
        if (!seen) dup = L, b = i;
      }
      const std::vector<LandmarkId> &xl = keep >= 0 ? m2.kf(X).landmark : std::vector<LandmarkId>{};
      for (size_t i = 0; i < xl.size() && xkp < 0; ++i)
        if (xl[i] < 0) xkp = int(i);
      CHECK(keep >= 0 && dup >= 0 && xkp >= 0, "conflict setup found (keep %d, dup %d, X %d, kp %d)", keep, dup, X, xkp);
      if (keep >= 0 && dup >= 0 && xkp >= 0) {
        CHECK(m2.AddObservation(dup, X, xkp), "duplicate also observed by keyframe %d", X);
        const size_t ok = m2.lm(keep).obs.size(), od = m2.lm(dup).obs.size();
        VerifiedLoop c;
        c.query = last;
        c.candidate = k0;
        c.kp_pairs = {{a, b}};
        const FusionReport f3 = FuseLoopLandmarks(m2, c);
        CHECK(f3.rejected_conflict == 1 && f3.landmarks_fused == 0 && f3.observations_added == 0,
              "conflicting pair skipped (conflict %d, fused %d)", f3.rejected_conflict, f3.landmarks_fused);
        CHECK(!m2.lm(dup).bad && m2.lm(dup).obs.size() == od && m2.lm(keep).obs.size() == ok &&
                  m2.kf(X).landmark[size_t(xkp)] == dup && m2.kf(last).landmark[size_t(b)] == dup,
              "no binding lost");
        CHECK(m2.CheckConsistency(&why), "map consistent after skipped fusion %s", why.c_str());
      }
    }
  }
  return scratch_test::Finish("test_loop_closure");
}
