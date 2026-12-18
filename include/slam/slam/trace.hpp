#pragma once

// Read-only diagnostic trace of a SLAM run, for offline visual inspection (tools/visual_inspection/).
// The estimator calls these hooks only when a trace is installed (SlamParams::trace / LoopClosureOptions::trace,
// both nullptr by default); a hook never changes estimator state, so outputs are identical with and without it.

#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace scratch {

class Map;
struct SlamFrame;
struct TrackingResult;
struct LoopCandidateLog;
using KeyframeId = int;

// One descriptor correspondence (reference keyframe kp `query` -> current-frame kp `train`) as tracking saw it.
struct TraceCorrespondence {
  int query = -1, train = -1;
  // 0 = no 3D point (no landmark, no valid reference depth): not a PnP input
  // 1 = PnP input from an existing landmark, 2 = PnP input back-projected from reference depth
  int source = 0;
  int pnp_index = -1;            // index into the PnP input arrays, -1 if not an input
  bool inlier = false;           // PnP RANSAC/refinement inlier (only meaningful for inputs)
  Eigen::Vector2d residual{0, 0};  // projection(T_cur_ref * X) - observed uv (pixels; only if PnP succeeded)
};

struct TrackingDiagnostics {
  bool filled = false;
  int raw_matches = 0;       // descriptor matches before the matcher's filters
  int filtered_matches = 0;  // after the filters (= correspondences)
  bool pnp_ok = false;
  std::vector<TraceCorrespondence> corr;
};

class SlamTrace {
 public:
  virtual ~SlamTrace() = default;
  // The final tracking result for a frame (after any fallback / retroactive-promotion retry).
  virtual void Tracking(const Map &, const SlamFrame &, const TrackingResult &) {}
  // A verified (accepted or rejected) loop / relocalisation candidate. pairs = (candidate kp, query kp) of the
  // PnP inputs, mask = forward PnP inliers (empty if verification stopped before PnP).
  virtual void LoopCandidate(const Map &, KeyframeId /*query*/, KeyframeId /*candidate*/,
                             const std::vector<std::pair<int, int>> & /*pairs*/, const std::vector<bool> & /*mask*/,
                             const LoopCandidateLog &) {}
  // A map snapshot around an optimisation: stage = "ba_before" / "ba_after" (local or final BA) or
  // "loop_before" / "loop_after_pgo" / "loop_after_fusion" / "loop_after_ba". window = optimised keyframes.
  virtual void MapStage(const Map &, const std::string & /*stage*/, const std::vector<KeyframeId> & /*window*/) {}
};

}  // namespace scratch
