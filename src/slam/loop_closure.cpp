// Loop detection, geometric verification and correction for the RGB-D SLAM system.
//
// Rewrite of an earlier loop-closure implementation (the pre-rewrite version is in Git history, commit 7576fae). The original's skeleton is
// kept -- candidate keyframes -> descriptor matching -> 2D-3D pairs from the candidate's landmarks -> PnP RANSAC with
// inlier / inlier-ratio thresholds -> correction -> landmark fusion -> optional BA -- with these changes:
//   * candidates come from PlaceRecognition (bag of binary words), not brute force over every keyframe; temporal
//     neighbours (keyframe ids AND timestamps) and covisible keyframes of the query are excluded;
//   * SE(3), not Sim(3): RGB-D depth makes scale observable. The verified PnP pose becomes a loop EDGE and the whole
//     keyframe graph is optimised (OptimizePoseGraph), instead of overwriting the current pose after a correction
//     (the original wrote the PnP pose AFTER optimizeLoop, discarding the correction and leaving a discontinuity);
//   * two independent checks (3D-3D residual with the query's own depth; reverse PnP) and optional temporal
//     consistency guard against single false positives;
//   * every keypoint index from kp_pairs is bounds-checked on BOTH keyframes (the original indexed
//     current->landmarkIds without a check), fusion moves observations through Map (bindings stay symmetric; the
//     duplicate is marked bad, never erased with dangling ids);
//   * no id/count mixing: temporal exclusion compares keyframe ids with keyframe ids and seconds with seconds.

#include "slam/slam/loop_closure.hpp"
#include "slam/slam/bundle_adjustment.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>

#include "accumulate.hpp"
#include "ransac.hpp"
#include "refine.hpp"
#include "slam/slam/se3.hpp"

namespace scratch {

namespace {

double MedianOf(std::vector<double> v) {
  if (v.empty()) return std::numeric_limits<double>::infinity();
  std::sort(v.begin(), v.end());
  const size_t m = v.size() / 2;
  return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

Eigen::Vector2d KeyframeUv(const Keyframe &k, int kp) {
  if (!k.uv.empty()) return k.uv[size_t(kp)];
  return Eigen::Vector2d(k.features.keypoints[size_t(kp)].x, k.features.keypoints[size_t(kp)].y);
}

Eigen::Vector3d BackProject(const Eigen::Vector2d &uv, double z, const Intrinsics &K) {
  return Eigen::Vector3d((uv.x() - K.cx) / K.fx * z, (uv.y() - K.cy) / K.fy * z, z);
}

std::string Fmt(double v) {
  std::ostringstream o;
  o.precision(4);
  o << v;
  return o.str();
}

}  // namespace

PnPEstimate EstimatePosePnP(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                            const Intrinsics &K, const PipelineParams &pp) {
  PnPEstimate e;
  const RansacPnPResult p = RansacPnP(X, uv, K, pp.pnp_ransac);
  if (!p.ok) {
    e.reason = p.reason.empty() ? "RANSAC PnP failed" : p.reason;
    return e;
  }
  e.ok = true;
  e.T.R = p.R;
  e.T.t = p.t;
  e.mask = p.inlier_mask;
  e.residual_px = p.residual_px;
  bool refined = false;
  auto residuals = [&] {
    for (size_t k = 0; k < X.size(); ++k) {
      double z;
      const Eigen::Vector2d q = projectPoint(X[k], e.T.R, e.T.t, K, &z);
      e.residual_px[k] = z > 0 ? (q - uv[k]).norm() : std::numeric_limits<double>::infinity();
    }
  };
  if (pp.refine) {
    const RefineResult f = RefinePnP(X, uv, p.inlier_mask, K, p.R, p.t, pp.refine_params);
    if (f.ok) {
      refined = true;
      e.T.R = f.R;
      e.T.t = f.t;
      residuals();
    }
  }
  if (pp.reselect_inliers && refined) {
    for (size_t i = 0; i < e.mask.size(); ++i) e.mask[i] = e.residual_px[i] < pp.pnp_ransac.threshold_px;
    const int rounds = std::max(1, pp.reselect_max_rounds);
    for (int round = 0; round < rounds; ++round) {
      ++e.reselect_rounds;
      const RefineResult f = RefinePnP(X, uv, e.mask, K, e.T.R, e.T.t, pp.refine_params);
      if (f.ok) {
        e.T.R = f.R;
        e.T.t = f.t;
      }
      residuals();
      std::vector<bool> next(e.mask.size());
      for (size_t i = 0; i < e.mask.size(); ++i) next[i] = e.residual_px[i] < pp.pnp_ransac.threshold_px;
      const bool stable = next == e.mask;
      e.mask = std::move(next);
      if (stable || !f.ok) break;
    }
  }
  e.inliers = 0;
  double sq = 0;
  for (size_t i = 0; i < e.mask.size(); ++i)
    if (e.mask[i]) ++e.inliers, sq += e.residual_px[i] * e.residual_px[i];
  e.rms_px = e.inliers ? std::sqrt(sq / e.inliers) : 0;
  if (pp.reselect_inliers && refined && e.inliers < 6) {
    e.ok = false;
    e.reason = "Insufficient refined support";
  }
  if (e.ok && !IsFinite(e.T)) {
    e.ok = false;
    e.reason = "non-finite pose";
  }
  if (e.ok) {
    PnPPoseStd(X, uv, e.mask, K, e.T, std::max(e.rms_px, 0.5), &e.pose_std_t_m, &e.pose_std_r_deg);
    if ((pp.pnp_max_pose_std_t_m > 0 && !(e.pose_std_t_m <= pp.pnp_max_pose_std_t_m)) ||
        (pp.pnp_max_pose_std_r_deg > 0 && !(e.pose_std_r_deg <= pp.pnp_max_pose_std_r_deg))) {
      e.ok = false;
      e.poorly_constrained = true;
      e.reason = "poorly constrained pose (predicted sigma " + std::to_string(1e3 * e.pose_std_t_m) + " mm, " +
                 std::to_string(e.pose_std_r_deg) + " deg)";
    }
  }
  return e;
}

void PnPPoseStd(const std::vector<Eigen::Vector3d> &X, const std::vector<Eigen::Vector2d> &uv,
                const std::vector<bool> &use, const Intrinsics &K, const Pose &T, double sigma_px, double *std_t_m,
                double *std_r_deg) {
  Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
  for (size_t k = 0; k < X.size(); ++k) {
    if (k >= use.size() || !use[k]) continue;
    const detail::BaObservationLinearisation l = detail::LineariseObservation(T, X[k], uv[k], 0, 0, K, 1.0);
    if (!l.J_cam_px.allFinite()) continue;
    H += l.J_cam_px.transpose() * l.J_cam_px;
  }
  *std_t_m = *std_r_deg = std::numeric_limits<double>::infinity();
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(H);
  if (es.info() != Eigen::Success || !(es.eigenvalues()(0) > 1e-12 * std::max(es.eigenvalues()(5), 1e-300))) return;
  const Eigen::Matrix<double, 6, 6> C = sigma_px * sigma_px * H.inverse();
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> et(C.topLeftCorner<3, 3>()), er(C.bottomRightCorner<3, 3>());
  *std_t_m = std::sqrt(std::max(0.0, et.eigenvalues()(2)));
  *std_r_deg = std::sqrt(std::max(0.0, er.eigenvalues()(2))) * 180.0 / M_PI;
}

std::optional<VerifiedLoop> VerifyCandidate(const Map &map, KeyframeId candidate, const FrameFeatures &qf,
                                            const std::vector<Eigen::Vector2d> &q_uv,
                                            const std::vector<double> &q_depth, const Intrinsics &K,
                                            const PipelineParams &pp, const LoopClosureOptions &opt,
                                            LoopCandidateLog *log) {
  LoopCandidateLog local;
  LoopCandidateLog &L = log ? *log : local;
  L.candidate = candidate;
  L.accepted = false;
  std::vector<std::pair<int, int>> tr_pairs;  // diagnostics only (opt.trace)
  std::vector<bool> tr_mask;
  auto reject = [&](const std::string &why) {
    L.reason = why;
    if (opt.trace) opt.trace->LoopCandidate(map, L.query, candidate, tr_pairs, tr_mask, L);
    return std::nullopt;
  };
  if (candidate < 0 || candidate >= map.NumKeyframes()) return reject("invalid candidate id");
  const Keyframe &c = map.kf(candidate);
  if (c.bad) return reject("candidate keyframe is bad");
  const size_t nq = qf.keypoints.size();
  if (q_uv.size() != nq || q_depth.size() != nq) return reject("query uv/depth size mismatch");
  if (c.depth_image.width <= 0 || c.depth_image.height <= 0 ||
      c.depth_image.samples.size() != size_t(c.depth_image.width) * c.depth_image.height)
    return reject("candidate has no depth image");
  if (c.features.keypoints.empty() || nq == 0) return reject("no features");

  // Descriptor matching candidate (frame i) <-> query (frame j). The query's own depth is not used by MatchFrames
  // (only depth_raw_j, ignored here); a zero image of the candidate's size keeps its lookups in bounds.
  PngImage no_depth;
  no_depth.width = c.depth_image.width, no_depth.height = c.depth_image.height;
  no_depth.channels = 1, no_depth.bit_depth = 16;
  no_depth.samples.assign(c.depth_image.samples.size(), 0);
  for (const features::Keypoint &k : qf.keypoints)
    if (!(k.x >= 0 && k.y >= 0 && int(k.x) < no_depth.width && int(k.y) < no_depth.height))
      return reject("query keypoint outside the candidate image size");
  const PairMatches pm = MatchFrames(c.features, qf, c.depth_image, no_depth, K, pp.frontend);
  L.matches = int(pm.correspondences.size());
  if (L.matches < opt.min_matches) return reject("too few descriptor matches (" + std::to_string(L.matches) + ")");

  // 2D-3D: candidate landmark (in candidate camera) if bound and good, else candidate depth back-projection.
  const Pose Tcw_c = Inverse(c.Twc);
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> uv;
  std::vector<std::pair<int, int>> pair;  // (cand kp, query kp)
  std::set<int> used_q, used_lm;
  for (const Correspondence &m : pm.correspondences) {
    if (m.query < 0 || size_t(m.query) >= c.features.keypoints.size() || m.train < 0 || size_t(m.train) >= nq)
      continue;
    if (!used_q.insert(m.train).second) continue;
    Eigen::Vector3d Xc;
    const LandmarkId lid = c.landmark.empty() ? -1 : c.landmark[size_t(m.query)];
    if (lid >= 0 && lid < map.NumLandmarks(false) && !map.lm(lid).bad) {
      if (!used_lm.insert(lid).second) continue;
      Xc = Tcw_c.R * map.lm(lid).Xw + Tcw_c.t;
    } else if (m.has_3d) {
      Xc = m.X_i;
    } else {
      continue;
    }
    if (!(Xc.z() > 0) || !Xc.allFinite()) continue;
    X.push_back(Xc);
    uv.push_back(q_uv[size_t(m.train)]);
    pair.emplace_back(m.query, m.train);
  }
  if (opt.trace) tr_pairs = pair;
  if (int(X.size()) < std::max(opt.min_inliers, 6))
    return reject("too few 2D-3D correspondences (" + std::to_string(X.size()) + ")");

  const PnPEstimate fwd = EstimatePosePnP(X, uv, K, pp);  // T_{query<-cand}
  if (opt.trace) tr_mask = fwd.mask;
  L.inliers = fwd.inliers;
  L.inlier_ratio = X.empty() ? 0 : double(fwd.inliers) / double(X.size());
  L.rms_px = fwd.rms_px;
  if (!fwd.ok) return reject("PnP failed: " + fwd.reason);
  if (fwd.inliers < opt.min_inliers) return reject("too few PnP inliers (" + std::to_string(fwd.inliers) + ")");
  if (L.inlier_ratio < opt.min_inlier_ratio) return reject("inlier ratio too low (" + Fmt(L.inlier_ratio) + ")");
  if (fwd.rms_px > opt.max_rms_px) return reject("inlier rms too high (" + Fmt(fwd.rms_px) + " px)");

  // Independent check 1: inlier 3D points mapped into the query camera vs the query's OWN depth.
  std::vector<double> d3;
  for (size_t k = 0; k < X.size(); ++k) {
    if (!fwd.mask[k]) continue;
    const double z = q_depth[size_t(pair[k].second)];
    if (!(z > 0)) continue;
    d3.push_back((fwd.T.R * X[k] + fwd.T.t - BackProject(q_uv[size_t(pair[k].second)], z, K)).norm());
  }
  const int min_3d = std::max(6, opt.min_inliers / 2);
  if (int(d3.size()) < min_3d) {
    L.median_3d_m = std::numeric_limits<double>::infinity();
    return reject("too few inliers with query depth for the 3D check (" + std::to_string(d3.size()) + ")");
  }
  L.median_3d_m = MedianOf(d3);
  if (!(L.median_3d_m <= opt.max_3d_median_m)) return reject("3D-3D median too high (" + Fmt(L.median_3d_m) + " m)");

  // Independent check 2: reverse PnP, 3D from the QUERY depth -> candidate pixels, over every pair with query depth
  // (its own RANSAC; not restricted to the forward inliers). Must agree with the forward pose.
  std::vector<Eigen::Vector3d> Xr;
  std::vector<Eigen::Vector2d> uvr;
  for (size_t k = 0; k < pair.size(); ++k) {
    const double z = q_depth[size_t(pair[k].second)];
    if (!(z > 0)) continue;
    Xr.push_back(BackProject(q_uv[size_t(pair[k].second)], z, K));
    uvr.push_back(KeyframeUv(c, pair[k].first));
  }
  if (int(Xr.size()) < 6) {
    L.reverse_rot_deg = L.reverse_trans_m = std::numeric_limits<double>::infinity();
    return reject("too few correspondences for reverse PnP");
  }
  const PnPEstimate rev = EstimatePosePnP(Xr, uvr, K, pp);  // T_{cand<-query}
  if (!rev.ok) {
    L.reverse_rot_deg = L.reverse_trans_m = std::numeric_limits<double>::infinity();
    return reject("reverse PnP failed: " + rev.reason);
  }
  const Pose T_cq = Inverse(fwd.T);
  L.reverse_rot_deg = RotErrDeg(T_cq.R, rev.T.R);
  L.reverse_trans_m = (T_cq.t - rev.T.t).norm();
  if (!(L.reverse_rot_deg <= opt.max_reverse_rot_deg) || !(L.reverse_trans_m <= opt.max_reverse_trans_m))
    return reject("reverse PnP disagrees (" + Fmt(L.reverse_rot_deg) + " deg, " + Fmt(L.reverse_trans_m) + " m)");

  VerifiedLoop v;
  v.query = L.query;
  v.candidate = candidate;
  v.T_cand_query = T_cq;
  v.inliers = fwd.inliers;
  for (size_t k = 0; k < pair.size(); ++k)
    if (fwd.mask[k]) v.kp_pairs.push_back(pair[k]);
  L.accepted = true;
  L.reason = "accepted";
  if (opt.trace) opt.trace->LoopCandidate(map, L.query, candidate, tr_pairs, tr_mask, L);
  return v;
}

FusionReport FuseLoopLandmarks(Map &map, const VerifiedLoop &loop) {
  FusionReport r;
  r.pairs = int(loop.kp_pairs.size());
  const int nk = map.NumKeyframes();
  if (loop.candidate < 0 || loop.candidate >= nk || loop.query < 0 || loop.query >= nk ||
      loop.candidate == loop.query) {
    r.rejected_out_of_range = r.pairs;
    return r;
  }
  for (const auto &[a, b] : loop.kp_pairs) {
    const Keyframe &c = map.kf(loop.candidate);
    const Keyframe &q = map.kf(loop.query);
    if (a < 0 || b < 0 || size_t(a) >= c.landmark.size() || size_t(b) >= q.landmark.size() ||
        size_t(a) >= c.features.keypoints.size() || size_t(b) >= q.features.keypoints.size()) {
      ++r.rejected_out_of_range;
      continue;
    }
    LandmarkId lc = c.landmark[size_t(a)], lq = q.landmark[size_t(b)];
    if (lc >= 0 && map.lm(lc).bad) lc = -1;
    if (lq >= 0 && map.lm(lq).bad) lq = -1;
    if (lc >= 0 && lq >= 0) {
      if (lc == lq) continue;
      // A keyframe observing both landmarks on different keypoints cannot keep both bindings after a merge (at
      // most one observation per keyframe): the pair is left unfused so no keypoint loses its landmark.
      bool conflict = false;
      for (const Observation &oq : map.lm(lq).obs)
        for (const Observation &oc : map.lm(lc).obs) conflict |= oq.kf == oc.kf;
      if (conflict) {
        ++r.rejected_conflict;
        continue;
      }
      // move every observation of the duplicate (query side) to the older candidate-side landmark
      const std::vector<Observation> obs = map.lm(lq).obs;
      for (const Observation &o : obs) {
        map.RemoveObservation(lq, o.kf);
        if (map.AddObservation(lc, o.kf, o.kp)) ++r.observations_added;
      }
      map.MarkLandmarkBad(lq);
      ++r.landmarks_fused;
    } else if (lc >= 0) {
      if (map.AddObservation(lc, loop.query, b)) ++r.observations_added;
    } else if (lq >= 0) {
      if (map.AddObservation(lq, loop.candidate, a)) ++r.observations_added;
    }
    // neither keypoint bound: nothing to fuse (landmarks are only created by tracking from 2-view depth)
  }
  return r;
}

LoopCloser::LoopCloser(const LoopClosureOptions &options) : options_(options) {}

bool LoopCloser::Process(Map &map, PlaceRecognition &place, KeyframeId newest, const Intrinsics &K,
                         const PipelineParams &pp, const PoseGraphOptions &pg_options,
                         const BundleAdjustmentOptions &ba_options, std::vector<LoopCandidateLog> *logs,
                         PoseGraphReport *pg, BundleAdjustmentReport *ba) {
  if (!options_.enabled || newest < 0 || newest >= map.NumKeyframes()) return false;
  if (map.NumKeyframes() < options_.min_keyframes) return false;
  const Keyframe &q = map.kf(newest);
  if (q.bad) return false;

  // Retrieval: all scores against the database (the newest keyframe itself excluded).
  const std::vector<std::pair<KeyframeId, double>> all =
      place.Query(q.features, {newest}, map.NumKeyframes(), 0.0);
  const std::vector<KeyframeId> cov = map.CovisibleKeyframes(newest, 1);
  const std::set<KeyframeId> covset(cov.begin(), cov.end());
  double best_cov = 0;
  for (const auto &[id, sc] : all)
    if (covset.count(id)) best_cov = std::max(best_cov, sc);
  const double threshold = std::max(options_.min_score, options_.min_score_ratio * best_cov);

  // Exclusions: temporal neighbours (within temporal_exclusion_kf keyframe ids, OR within temporal_exclusion_s
  // seconds -- each criterion excludes on its own), covisible keyframes, bad keyframes.
  std::vector<std::pair<KeyframeId, double>> cands;
  for (const auto &[id, sc] : all) {
    if (id == newest || map.kf(id).bad || covset.count(id)) continue;
    if (std::abs(id - newest) <= options_.temporal_exclusion_kf) continue;
    if (std::abs(map.kf(id).timestamp - q.timestamp) <= options_.temporal_exclusion_s) continue;
    cands.emplace_back(id, sc);
    if (int(cands.size()) >= options_.max_candidates) break;
  }

  std::optional<VerifiedLoop> best;
  for (const auto &[id, sc] : cands) {
    LoopCandidateLog lg;
    lg.query = newest;
    lg.candidate = id;
    lg.score = sc;
    if (sc < threshold) {
      lg.reason = "score below threshold (" + Fmt(sc) + " < " + Fmt(threshold) + ")";
    } else {
      std::optional<VerifiedLoop> v =
          VerifyCandidate(map, id, q.features, q.uv, q.depth, K, pp, options_, &lg);
      lg.query = newest;
      lg.score = sc;
      if (v && (!best || v->inliers > best->inliers)) best = v;
    }
    if (logs) logs->push_back(lg);
  }
  if (logs && best)  // only the selected candidate counts as accepted
    for (size_t k = logs->size() - cands.size(); k < logs->size(); ++k)
      if ((*logs)[k].accepted && (*logs)[k].candidate != best->candidate) {
        (*logs)[k].accepted = false;
        (*logs)[k].reason = "verified, not selected (fewer inliers than keyframe " + std::to_string(best->candidate) + ")";
      }
  if (!best) {
    consistent_.clear();
    consistent_count_ = 0;
    return false;
  }
  best->query = newest;

  // Temporal consistency (min_consistent_detections > 1): the candidate's group (candidate + covisible keyframes)
  // must overlap the previous detection's group in consecutive keyframes.
  std::vector<KeyframeId> group = map.CovisibleKeyframes(best->candidate, 1);
  group.push_back(best->candidate);
  std::sort(group.begin(), group.end());
  bool overlaps = false;
  for (KeyframeId g : group)
    if (std::binary_search(consistent_.begin(), consistent_.end(), g)) overlaps = true;
  consistent_count_ = overlaps ? consistent_count_ + 1 : 1;
  consistent_ = group;
  if (consistent_count_ < options_.min_consistent_detections) {
    if (logs)
      for (auto it = logs->rbegin(); it != logs->rend(); ++it)
        if (it->query == newest && it->candidate == best->candidate && it->accepted) {
          it->accepted = false;
          it->reason = "verified, awaiting temporal consistency (" + std::to_string(consistent_count_) + "/" +
                       std::to_string(options_.min_consistent_detections) + ")";
          break;
        }
    return false;
  }
  consistent_.clear();
  consistent_count_ = 0;

  // Loop edge (candidate -> query) with the verified relative pose and the fixed loop information.
  PoseGraphEdge e;
  e.i = best->candidate;
  e.j = newest;
  e.T_ij = best->T_cand_query;
  e.information = DefaultOdometryInformation(options_.loop_sigma_t_m, options_.loop_sigma_r_deg * M_PI / 180.0);
  e.type = EdgeType::kLoop;
  map.loop_edges.push_back(e);

  // Pose graph over all keyframes: odometry edges + every loop edge.
  std::vector<Pose> Twc(size_t(map.NumKeyframes()));
  for (int k = 0; k < map.NumKeyframes(); ++k) Twc[size_t(k)] = map.kf(k).Twc;
  // Odometry edges are re-measured from the CURRENT keyframe poses (after every local BA so far): a relative pose
  // frozen at keyframe creation would make the pose graph pull back against later BA refinements.
  for (PoseGraphEdge &oe : map.odometry_edges)
    if (oe.i >= 0 && oe.j >= 0 && oe.i < map.NumKeyframes() && oe.j < map.NumKeyframes())
      oe.T_ij = Compose(Inverse(map.kf(oe.i).Twc), map.kf(oe.j).Twc);
  const std::vector<KeyframeId> loop_pair{best->candidate, newest};
  if (options_.trace) options_.trace->MapStage(map, "loop_before", loop_pair);
  std::vector<PoseGraphEdge> edges = map.odometry_edges;
  edges.insert(edges.end(), map.loop_edges.begin(), map.loop_edges.end());
  if (options_.apply_pose_graph) {
    const PoseGraphReport rep = OptimizePoseGraph(Twc, edges, pg_options);
    if (pg) *pg = rep;
    if (rep.ran) map.ApplyKeyframeCorrections(Twc);
  }

  if (options_.trace) options_.trace->MapStage(map, "loop_after_pgo", loop_pair);
  last_fusion_ = options_.fuse_landmarks ? FuseLoopLandmarks(map, *best) : FusionReport{};
  if (options_.trace) options_.trace->MapStage(map, "loop_after_fusion", loop_pair);

  if (options_.run_local_ba_after) {
    std::set<KeyframeId> win{best->candidate, newest};
    for (KeyframeId side : {best->candidate, newest}) {
      const std::vector<KeyframeId> cv = map.CovisibleKeyframes(side, 1);
      for (size_t k = 0; k < cv.size() && int(k) < options_.ba_covisible_per_side; ++k) win.insert(cv[k]);
    }
    const BundleAdjustmentReport br =
        LocalBundleAdjustment(map, std::vector<KeyframeId>(win.begin(), win.end()), {0}, K, ba_options);  // keyframe 0 = map anchor, never moved
    if (ba) *ba = br;
  }
  if (options_.trace) options_.trace->MapStage(map, "loop_after_ba", loop_pair);
  return true;
}

}  // namespace scratch
