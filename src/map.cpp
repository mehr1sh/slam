#include "slam/map.hpp"

#include <algorithm>
#include <map>

namespace slam {

int Map::AddKeyFrame(const Frame &frame, const Pose &Twc) {
  KeyFrame kf;
  kf.id = int(keyframes.size());
  kf.frame = frame;
  kf.Twc = Twc;
  kf.map_point.assign(frame.keypoints.size(), -1);
  keyframes.push_back(std::move(kf));
  return keyframes.back().id;
}

int Map::AddMapPoint(const Eigen::Vector3d &position, int reference_keyframe) {
  MapPoint p;
  p.id = int(map_points.size());
  p.position = position;
  p.reference_keyframe = reference_keyframe;
  map_points.push_back(p);
  return p.id;
}

bool Map::AddObservation(int point, int keyframe, int keypoint) {
  MapPoint &p = map_points.at(point);
  KeyFrame &kf = keyframes.at(keyframe);
  if (p.bad || keypoint < 0 || keypoint >= int(kf.map_point.size()) || kf.map_point[keypoint] != -1) return false;
  for (const Observation &o : p.observations)
    if (o.keyframe == keyframe) return false;
  p.observations.push_back({keyframe, keypoint});
  kf.map_point[keypoint] = point;
  return true;
}

void Map::RemoveObservation(int point, int keyframe) {
  MapPoint &p = map_points.at(point);
  for (size_t k = 0; k < p.observations.size(); ++k) {
    if (p.observations[k].keyframe != keyframe) continue;
    keyframes.at(keyframe).map_point.at(p.observations[k].keypoint) = -1;
    p.observations.erase(p.observations.begin() + long(k));
    if (p.reference_keyframe == keyframe && !p.observations.empty())
      p.reference_keyframe = p.observations.front().keyframe;
    return;
  }
}

void Map::MarkMapPointBad(int point) {
  MapPoint &p = map_points.at(point);
  for (const Observation &o : p.observations) keyframes.at(o.keyframe).map_point.at(o.keypoint) = -1;
  p.observations.clear();
  p.bad = true;
}

void Map::ReplaceMapPoint(int from, int into) {
  if (from == into || map_points.at(from).bad || map_points.at(into).bad) return;
  const std::vector<Observation> observations = map_points[from].observations;
  MarkMapPointBad(from);
  for (const Observation &o : observations) AddObservation(into, o.keyframe, o.keypoint);
}

int Map::NumGoodMapPoints() const {
  return int(std::count_if(map_points.begin(), map_points.end(), [](const MapPoint &p) { return !p.bad; }));
}

std::vector<int> Map::CovisibleKeyFrames(int keyframe, int min_shared) const {
  std::map<int, int> shared;  // keyframe -> number of shared points (ordered for deterministic ties)
  for (int point : keyframes.at(keyframe).map_point) {
    if (point < 0) continue;
    for (const Observation &o : map_points[point].observations)
      if (o.keyframe != keyframe) ++shared[o.keyframe];
  }
  std::vector<std::pair<int, int>> ranked;  // (count, keyframe)
  for (const auto &[kf, count] : shared)
    if (count >= min_shared) ranked.emplace_back(count, kf);
  std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  std::vector<int> result;
  for (const auto &r : ranked) result.push_back(r.second);
  return result;
}

void Map::ApplyKeyFrameCorrections(const std::vector<Pose> &new_Twc) {
  // correction of each keyframe: new * old^-1, applied to the points it anchors
  std::vector<Pose> correction(keyframes.size());
  for (size_t k = 0; k < keyframes.size(); ++k) correction[k] = Compose(new_Twc[k], Inverse(keyframes[k].Twc));
  for (MapPoint &p : map_points) {
    if (p.bad) continue;
    const Pose &C = correction[p.reference_keyframe];
    p.position = C.R * p.position + C.t;
  }
  for (size_t k = 0; k < keyframes.size(); ++k) keyframes[k].Twc = new_Twc[k];
}

Pose Map::FramePose(const TrajectoryEntry &entry) const {
  return Compose(keyframes.at(entry.reference_keyframe).Twc, entry.T_ref_cur);
}

}  // namespace slam
