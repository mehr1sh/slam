// SLAM map bookkeeping (slam/slam/map.hpp).

#include <cmath>

#include "check.hpp"
#include "refine.hpp"
#include "slam/slam/map.hpp"
#include "slam/slam/se3.hpp"

using namespace scratch;

namespace {
Keyframe MakeKf(int n, int frame, const Pose &Twc) {
  Keyframe k;
  k.frame_index = frame;
  k.timestamp = frame * 0.1;
  k.Twc = Twc;
  k.features.keypoints.resize(n);
  k.features.descriptors.resize(n);
  k.uv.assign(n, Eigen::Vector2d(1, 2));
  k.depth.assign(n, 1.0);
  return k;
}
Pose P(double ax, double ay, double az, double tx, double ty, double tz) {
  return Pose{ExpSO3(Eigen::Vector3d(ax, ay, az)), Eigen::Vector3d(tx, ty, tz)};
}
}  // namespace

int main() {
  Map m;
  std::string why;

  std::printf("1. keyframes and landmarks\n");
  const KeyframeId k0 = m.AddKeyframe(MakeKf(10, 0, Pose{}));
  const KeyframeId k1 = m.AddKeyframe(MakeKf(10, 5, P(0, 0.1, 0, 0.2, 0, 0)));
  const KeyframeId k2 = m.AddKeyframe(MakeKf(10, 9, P(0.05, 0.2, 0, 0.4, 0, 0.1)));
  CHECK(k0 == 0 && k1 == 1 && k2 == 2 && m.NumKeyframes() == 3, "sequential keyframe ids");
  CHECK(m.kf(1).landmark.size() == 10 && m.kf(1).landmark[3] == -1, "landmark vector initialised to -1");
  bool threw = false;
  try {
    Keyframe bad = MakeKf(4, 1, Pose{});
    bad.uv.resize(3);
    m.AddKeyframe(bad);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw && m.NumKeyframes() == 3, "size mismatch rejected");
  features::BriefDescriptor d;
  std::vector<LandmarkId> L;
  for (int i = 0; i < 6; ++i) L.push_back(m.AddLandmark(Eigen::Vector3d(i * 0.1, 0.2, 1.5), i < 3 ? 0 : 1, d, i));
  CHECK(L[5] == 5 && m.NumLandmarks() == 6, "sequential landmark ids");
  threw = false;
  try {
    m.AddLandmark(Eigen::Vector3d::Zero(), 7, d, 0);
  } catch (const std::out_of_range &) {
    threw = true;
  }
  CHECK(threw, "landmark with an invalid reference keyframe rejected");

  std::printf("2. observations: symmetric bindings, duplicates rejected\n");
  int ok = 0;
  for (int i = 0; i < 6; ++i) ok += m.AddObservation(L[i], 0, i), ok += m.AddObservation(L[i], 1, i + 2);
  ok += m.AddObservation(L[0], 2, 0) + m.AddObservation(L[1], 2, 1) + m.AddObservation(L[2], 2, 2);
  CHECK(ok == 15, "15 observations added");
  CHECK(!m.AddObservation(L[0], 1, 9), "same keyframe observing the landmark twice rejected");
  CHECK(!m.AddObservation(L[4], 2, 0), "keypoint already bound rejected");
  CHECK(!m.AddObservation(L[4], 2, 10) && !m.AddObservation(L[4], 2, -1), "kp out of range rejected");
  CHECK(!m.AddObservation(99, 2, 5) && !m.AddObservation(L[4], 7, 5), "invalid ids rejected");
  CHECK(m.kf(1).landmark[4] == L[2] && m.lm(L[2]).obs.size() == 3 && m.lm(L[2]).obs[1].kf == 1 &&
            m.lm(L[2]).obs[1].kp == 4,
        "binding visible from both sides");
  // out-of-order insertion stays sorted
  m.AddObservation(L[5], 2, 7);
  CHECK(m.lm(L[5]).obs.size() == 3 && m.lm(L[5]).obs[0].kf == 0 && m.lm(L[5]).obs[2].kf == 2, "observations sorted by kf");
  CHECK(m.CheckConsistency(&why), "consistent (%s)", why.c_str());

  std::printf("3. covisibility\n");
  const std::vector<KeyframeId> c0 = m.CovisibleKeyframes(0, 1);
  CHECK(c0.size() == 2 && c0[0] == 1 && c0[1] == 2, "kf0: kf1 (6 shared) then kf2 (4 shared)");
  CHECK(m.CovisibleKeyframes(0, 5).size() == 1 && m.CovisibleKeyframes(0, 7).empty(), "min_shared threshold");
  const std::vector<KeyframeId> c2 = m.CovisibleKeyframes(2, 1);
  CHECK(c2.size() == 2 && c2[0] == 0 && c2[1] == 1, "ties broken by id (4 shared each)");

  std::printf("4. RemoveObservation / MarkLandmarkBad\n");
  m.RemoveObservation(L[3], 0);
  CHECK(m.kf(0).landmark[3] == -1 && m.lm(L[3]).obs.size() == 1, "observation removed on both sides");
  m.RemoveObservation(L[3], 0);  // no-op
  m.RemoveObservation(L[0], 0);
  CHECK(m.lm(L[0]).ref_kf == 1, "reference keyframe moves to the lowest remaining observer");
  m.MarkLandmarkBad(L[1]);
  CHECK(m.lm(L[1]).bad && m.lm(L[1]).obs.empty() && m.kf(0).landmark[1] == -1 && m.kf(1).landmark[3] == -1 &&
            m.kf(2).landmark[1] == -1,
        "bad landmark unbound everywhere");
  CHECK(m.NumLandmarks() == 5 && m.NumLandmarks(false) == 6, "good / all landmark counts");
  CHECK(!m.AddObservation(L[1], 0, 1), "a bad landmark cannot be observed");
  CHECK(m.AddObservation(L[3], 0, 1), "a freed keypoint can be re-bound");
  CHECK(m.CheckConsistency(&why), "consistent after edits (%s)", why.c_str());

  std::printf("5. ApplyKeyframeCorrections: landmarks move rigidly with their reference keyframe\n");
  {
    FrameRecord fr;
    fr.frame_index = 7, fr.ref_kf = 1, fr.T_ref_c = P(0.01, 0.02, 0, 0.03, 0, 0), fr.state = TrackState::kOk;
    m.frames.push_back(fr);
    std::vector<Pose> nw = {m.kf(0).Twc, m.kf(1).Twc, m.kf(2).Twc};
    nw[1] = Compose(P(0.02, -0.03, 0.1, 0.05, -0.02, 0.01), nw[1]);
    nw[2] = Compose(P(-0.1, 0.0, 0.2, 0.3, 0.1, -0.2), nw[2]);
    std::vector<Eigen::Vector3d> in_ref, before;
    std::vector<KeyframeId> ref;
    for (int i = 0; i < 6; ++i) {
      ref.push_back(m.lm(i).ref_kf);
      const Pose Tcw = Inverse(m.kf(ref[i]).Twc);
      in_ref.push_back(Tcw.R * m.lm(i).Xw + Tcw.t);
      before.push_back(m.lm(i).Xw);
    }
    const Pose frame_before_in_kf = Compose(Inverse(m.kf(1).Twc), m.FrameTwc(fr));
    m.ApplyKeyframeCorrections(nw);
    double cam_err = 0, rigid_err = 0;
    bool kf0_unmoved = true;
    for (int i = 0; i < 6; ++i) {
      const Pose Tcw = Inverse(m.kf(ref[i]).Twc);
      cam_err = std::max(cam_err, (Tcw.R * m.lm(i).Xw + Tcw.t - in_ref[i]).norm());
      if (ref[i] == 0) kf0_unmoved = kf0_unmoved && m.lm(i).Xw == before[i];
      for (int j = 0; j < 6; ++j)
        if (ref[i] == ref[j])
          rigid_err = std::max(rigid_err, std::abs((m.lm(i).Xw - m.lm(j).Xw).norm() - (before[i] - before[j]).norm()));
    }
    CHECK(cam_err < 1e-12, "position in the reference camera unchanged (%.3g)", cam_err);
    CHECK(rigid_err < 1e-12, "distances among landmarks of one reference keyframe preserved (%.3g)", rigid_err);
    CHECK(kf0_unmoved, "landmarks of the uncorrected keyframe 0 do not move (bit-identical)");
    CHECK((m.kf(2).Twc.t - nw[2].t).norm() == 0, "keyframe poses set");
    const Pose after_in_kf = Compose(Inverse(m.kf(1).Twc), m.FrameTwc(fr));
    CHECK((after_in_kf.t - frame_before_in_kf.t).norm() < 1e-12, "frame poses follow their reference keyframe");
    bool threw = false;
    try {
      m.ApplyKeyframeCorrections({Pose{}});
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw, "wrong number of poses rejected");
  }

  std::printf("6. CheckConsistency detects corruption\n");
  {
    Map c = m;
    c.kf(2).landmark[9] = L[4];  // one-sided binding
    CHECK(!c.CheckConsistency(&why), "one-sided keyframe binding: %s", why.c_str());
    Map c2 = m;
    c2.lm(L[2]).obs.push_back(Observation{1, 0});  // obs without back binding / unsorted
    CHECK(!c2.CheckConsistency(&why), "observation not bound back: %s", why.c_str());
    Map c3 = m;
    c3.lm(L[1]).obs.push_back(Observation{0, 1});
    c3.kf(0).landmark[1] = -1;
    CHECK(!c3.CheckConsistency(&why), "bad landmark with observations: %s", why.c_str());
    Map c4 = m;
    c4.frames.push_back(FrameRecord{});
    CHECK(!c4.CheckConsistency(&why), "frame record with invalid ref_kf: %s", why.c_str());
    Map c5 = m;
    c5.lm(L[0]).Xw.x() = NAN;
    CHECK(!c5.CheckConsistency(&why), "non-finite landmark: %s", why.c_str());
    Map c6 = m;
    PoseGraphEdge e;
    e.i = 0, e.j = 5;
    c6.loop_edges.push_back(e);
    CHECK(!c6.CheckConsistency(&why), "edge with invalid id: %s", why.c_str());
    CHECK(m.CheckConsistency(&why) && why.empty(), "original still consistent");
  }
  return scratch_test::Finish("test_map");
}
