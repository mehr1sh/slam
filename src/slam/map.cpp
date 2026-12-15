#include "slam/slam/map.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>

#include "accumulate.hpp"
#include "slam/slam/se3.hpp"

namespace scratch {

KeyframeId Map::AddKeyframe(Keyframe k) {
  const size_t n = k.features.keypoints.size();
  if (!k.uv.empty() && k.uv.size() != n) throw std::invalid_argument("Map::AddKeyframe: uv size != keypoints");
  if (!k.depth_grad.empty() && k.depth_grad.size() != n)
    throw std::invalid_argument("Map::AddKeyframe: depth_grad size != keypoints");
  if (!k.depth.empty() && k.depth.size() != n)
    throw std::invalid_argument("Map::AddKeyframe: depth size != keypoints");
  if (!k.colour.empty() && k.colour.size() != n)
    throw std::invalid_argument("Map::AddKeyframe: colour size != keypoints");
  if (k.landmark.empty()) k.landmark.assign(n, -1);
  if (k.landmark.size() != n) throw std::invalid_argument("Map::AddKeyframe: landmark size != keypoints");
  for (LandmarkId l : k.landmark)
    if (l != -1) throw std::invalid_argument("Map::AddKeyframe: bindings must be made with AddObservation");
  k.id = KeyframeId(kfs_.size());
  kfs_.push_back(std::move(k));
  return kfs_.back().id;
}

LandmarkId Map::AddLandmark(const Eigen::Vector3d &Xw, KeyframeId ref, const features::BriefDescriptor &d,
                            int frame) {
  if (ref < 0 || ref >= NumKeyframes()) throw std::out_of_range("Map::AddLandmark: invalid reference keyframe");
  Landmark l;
  l.id = LandmarkId(lms_.size());
  l.Xw = Xw;
  l.ref_kf = ref;
  l.descriptor = d;
  l.created_frame = frame;
  lms_.push_back(l);
  return l.id;
}

bool Map::AddObservation(LandmarkId L, KeyframeId k, int kp) {
  if (L < 0 || L >= int(lms_.size()) || k < 0 || k >= int(kfs_.size())) return false;
  Landmark &l = lms_[L];
  Keyframe &f = kfs_[k];
  if (l.bad || f.bad || kp < 0 || kp >= int(f.landmark.size())) return false;
  if (f.landmark[kp] != -1) return false;  // keypoint already bound
  auto it = std::lower_bound(l.obs.begin(), l.obs.end(), k,
                             [](const Observation &o, KeyframeId id) { return o.kf < id; });
  if (it != l.obs.end() && it->kf == k) return false;  // keyframe already observes L
  l.obs.insert(it, Observation{k, kp});
  f.landmark[kp] = L;
  return true;
}

void Map::RemoveObservation(LandmarkId L, KeyframeId k) {
  Landmark &l = lm(L);
  auto it = std::find_if(l.obs.begin(), l.obs.end(), [k](const Observation &o) { return o.kf == k; });
  if (it == l.obs.end()) return;
  kfs_.at(k).landmark.at(it->kp) = -1;
  l.obs.erase(it);
  if (l.ref_kf == k && !l.obs.empty()) l.ref_kf = l.obs.front().kf;
}

void Map::MarkLandmarkBad(LandmarkId L) {
  Landmark &l = lm(L);
  for (const Observation &o : l.obs) kfs_.at(o.kf).landmark.at(o.kp) = -1;
  l.obs.clear();
  l.bad = true;
}

Keyframe &Map::kf(KeyframeId id) { return kfs_.at(size_t(id)); }
const Keyframe &Map::kf(KeyframeId id) const { return kfs_.at(size_t(id)); }
Landmark &Map::lm(LandmarkId id) { return lms_.at(size_t(id)); }
const Landmark &Map::lm(LandmarkId id) const { return lms_.at(size_t(id)); }

int Map::NumKeyframes() const { return int(kfs_.size()); }
int Map::NumLandmarks(bool good_only) const {
  if (!good_only) return int(lms_.size());
  return int(std::count_if(lms_.begin(), lms_.end(), [](const Landmark &l) { return !l.bad; }));
}

std::vector<KeyframeId> Map::CovisibleKeyframes(KeyframeId id, int min_shared) const {
  const Keyframe &f = kf(id);
  std::map<KeyframeId, int> shared;  // ordered: deterministic
  for (LandmarkId L : f.landmark) {
    if (L < 0) continue;
    const Landmark &l = lms_.at(L);
    if (l.bad) continue;
    for (const Observation &o : l.obs)
      if (o.kf != id && !kfs_.at(o.kf).bad) ++shared[o.kf];
  }
  std::vector<std::pair<int, KeyframeId>> v;
  for (const auto &[k, n] : shared)
    if (n >= min_shared) v.emplace_back(n, k);
  std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  std::vector<KeyframeId> out;
  for (const auto &p : v) out.push_back(p.second);
  return out;
}

Pose Map::FrameTwc(const FrameRecord &f) const { return Compose(kf(f.ref_kf).Twc, f.T_ref_c); }

void Map::ApplyKeyframeCorrections(const std::vector<Pose> &new_Twc) {
  if (new_Twc.size() != kfs_.size())
    throw std::invalid_argument("Map::ApplyKeyframeCorrections: one pose per keyframe expected");
  // per keyframe: the rigid correction new * old^-1 (computed before any pose is overwritten)
  std::vector<Pose> delta(kfs_.size());
  for (size_t k = 0; k < kfs_.size(); ++k) delta[k] = Compose(new_Twc[k], Inverse(kfs_[k].Twc));
  for (Landmark &l : lms_) {
    if (l.ref_kf < 0 || l.ref_kf >= int(kfs_.size())) continue;
    const Pose &D = delta[size_t(l.ref_kf)];
    l.Xw = D.R * l.Xw + D.t;
  }
  for (size_t k = 0; k < kfs_.size(); ++k) kfs_[k].Twc = new_Twc[k];
}

bool Map::CheckConsistency(std::string *why) const {
  auto fail = [&](const std::string &s) {
    if (why) *why = s;
    return false;
  };
  for (size_t k = 0; k < kfs_.size(); ++k) {
    const Keyframe &f = kfs_[k];
    const size_t n = f.features.keypoints.size();
    if (f.id != int(k)) return fail("keyframe " + std::to_string(k) + ": id mismatch");
    if (f.landmark.size() != n) return fail("keyframe " + std::to_string(k) + ": landmark size");
    if (!f.uv.empty() && f.uv.size() != n) return fail("keyframe " + std::to_string(k) + ": uv size");
    if (!f.depth.empty() && f.depth.size() != n) return fail("keyframe " + std::to_string(k) + ": depth size");
    if (!f.colour.empty() && f.colour.size() != n) return fail("keyframe " + std::to_string(k) + ": colour size");
    if (!IsFinite(f.Twc)) return fail("keyframe " + std::to_string(k) + ": non-finite pose");
    for (size_t p = 0; p < n; ++p) {
      const LandmarkId L = f.landmark[p];
      if (L == -1) continue;
      if (L < 0 || L >= int(lms_.size()))
        return fail("keyframe " + std::to_string(k) + " kp " + std::to_string(p) + ": invalid landmark id");
      const Landmark &l = lms_[L];
      if (l.bad) return fail("keyframe " + std::to_string(k) + ": bound to bad landmark " + std::to_string(L));
      const bool back = std::any_of(l.obs.begin(), l.obs.end(),
                                    [&](const Observation &o) { return o.kf == int(k) && o.kp == int(p); });
      if (!back)
        return fail("keyframe " + std::to_string(k) + " kp " + std::to_string(p) + " -> landmark " +
                    std::to_string(L) + " has no matching observation");
    }
  }
  for (size_t i = 0; i < lms_.size(); ++i) {
    const Landmark &l = lms_[i];
    const std::string tag = "landmark " + std::to_string(i);
    if (l.id != int(i)) return fail(tag + ": id mismatch");
    if (l.ref_kf < 0 || l.ref_kf >= int(kfs_.size())) return fail(tag + ": invalid ref_kf");
    if (!l.Xw.allFinite()) return fail(tag + ": non-finite position");
    if (l.bad && !l.obs.empty()) return fail(tag + ": bad but still observed");
    for (size_t o = 0; o < l.obs.size(); ++o) {
      const Observation &ob = l.obs[o];
      if (ob.kf < 0 || ob.kf >= int(kfs_.size())) return fail(tag + ": observation with invalid keyframe");
      if (o > 0 && l.obs[o - 1].kf >= ob.kf) return fail(tag + ": observations not strictly sorted by keyframe");
      const Keyframe &f = kfs_[ob.kf];
      if (ob.kp < 0 || ob.kp >= int(f.landmark.size())) return fail(tag + ": observation kp out of range");
      if (f.landmark[ob.kp] != int(i))
        return fail(tag + ": keyframe " + std::to_string(ob.kf) + " kp " + std::to_string(ob.kp) +
                    " not bound back");
    }
  }
  for (size_t r = 0; r < frames.size(); ++r)
    if (frames[r].ref_kf < 0 || frames[r].ref_kf >= int(kfs_.size()))
      return fail("frame record " + std::to_string(r) + ": invalid ref_kf");
  for (const auto *edges : {&odometry_edges, &loop_edges})
    for (const PoseGraphEdge &g : *edges)
      if (g.i < 0 || g.j < 0 || g.i >= int(kfs_.size()) || g.j >= int(kfs_.size()))
        return fail("pose-graph edge with invalid keyframe id");
  if (why) why->clear();
  return true;
}

}  // namespace scratch
