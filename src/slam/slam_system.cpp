// Keyframe-based RGB-D SLAM driver (see slam/slam/slam_system.hpp and slam/slam/tracking.hpp).
// Ground truth is never an input: SlamInputFrame carries only an index, a timestamp and the two image paths.

#include "slam/slam/slam_system.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>

#include "accumulate.hpp"
#include "slam/slam/place_recognition.hpp"
#include "slam/slam/se3.hpp"

namespace scratch {

namespace {

using Clock = std::chrono::steady_clock;

struct StageTimer {
  SlamStats &stats;
  std::string name;
  Clock::time_point t0 = Clock::now();
  ~StageTimer() { stats.stage_seconds[name] += std::chrono::duration<double>(Clock::now() - t0).count(); }
};

}  // namespace

SlamResult RunSlam(const std::vector<SlamInputFrame> &frames, const Intrinsics &K, const SlamParams &params,
                   std::ostream *log) {
  const Clock::time_point t_start = Clock::now();
  SlamResult res;
  Map &map = res.map;
  SlamStats &st = res.stats;
  PlaceRecognition place(params.place);
  LoopClosureOptions loop_options = params.loop;
  loop_options.run_local_ba_after = params.loop.run_local_ba_after && params.enable_ba;  // --no-ba: no BA at all
  LoopCloser closer(loop_options);
  std::vector<int> kf_inliers;  // inliers of each keyframe at its creation (0 for the first)
  KeyframeId ref = -1;
  int frames_since_kf = 0;
  bool lost = false;
  int lost_count = 0;
  KeyframeId last_ref = -1;  // last good pose, held while lost
  Pose last_T_ref_c;
  const Eigen::Matrix<double, 6, 6> odom_info =
      DefaultOdometryInformation(params.odom_sigma_t_m, params.odom_sigma_r_deg * M_PI / 180.0);

  // every BA keeps keyframe 0 (the identity anchor) fixed
  auto run_local_ba = [&](const std::vector<KeyframeId> &window) {
    StageTimer tm{st, "local_ba"};
    if (params.trace) params.trace->MapStage(map, "ba_before", window);
    const BundleAdjustmentReport br = LocalBundleAdjustment(map, window, {0}, K, params.ba);
    if (params.trace) params.trace->MapStage(map, "ba_after", window);
    res.ba_log.push_back(br);
    if (br.ran) {
      ++st.ba_runs;
      st.ba_iterations += br.iterations;
      st.ba_outliers_removed += br.outliers_removed;
    }
  };

  // Creates a keyframe from a tracked frame (t.ok, quality gate passed): landmark association, place recognition,
  // local BA, odometry edge, loop closure. Returns its id.
  auto create_keyframe = [&](SlamFrame &&f, const TrackingResult &t) -> KeyframeId {
    const KeyframeId tref = t.ref_kf;
    KeyframeId id;
    {
      StageTimer tm{st, "keyframe"};
      Keyframe k;
      k.frame_index = f.index;
      k.timestamp = f.timestamp;
      k.Twc = Orthonormalize(Compose(map.kf(tref).Twc, Inverse(t.T_cur_ref)));
      k.features = std::move(f.features);
      k.uv = std::move(f.uv);
      k.depth = std::move(f.depth);
      k.depth_grad = std::move(f.depth_grad);
      k.colour = std::move(f.colour);
      k.depth_image = std::move(f.depth_image);
      k.bow = place.Vectorise(k.features);
      id = map.AddKeyframe(std::move(k));
      const Pose Twc_ref = map.kf(tref).Twc;
      for (size_t p = 0; p < t.inlier_pairs.size(); ++p) {
        const auto [a, b] = t.inlier_pairs[p];
        const LandmarkId L = map.kf(tref).landmark[size_t(a)];
        if (L >= 0 && !map.lm(L).bad) {
          map.AddObservation(L, id, b);
          continue;
        }
        const Eigen::Vector3d Xw = Twc_ref.R * t.inlier_X_ref[p] + Twc_ref.t;
        const LandmarkId nl = map.AddLandmark(Xw, tref, map.kf(tref).features.descriptors[size_t(a)], f.index);
        const bool o1 = map.AddObservation(nl, tref, a);
        const bool o2 = map.AddObservation(nl, id, b);
        if (!(o1 && o2)) map.MarkLandmarkBad(nl);  // a landmark needs both views
      }
      place.Add(map.kf(id));
      kf_inliers.push_back(t.inliers);
    }
    if (params.enable_ba) {
      std::vector<KeyframeId> window;
      for (KeyframeId w = id; w >= 0 && int(window.size()) < std::max(1, params.ba_window); --w)
        if (!map.kf(w).bad) window.insert(window.begin(), w);
      run_local_ba(window);
    }
    {
      PoseGraphEdge e;
      e.i = id - 1;
      e.j = id;
      e.T_ij = Compose(Inverse(map.kf(id - 1).Twc), map.kf(id).Twc);
      e.information = odom_info;
      e.type = EdgeType::kOdometry;
      map.odometry_edges.push_back(e);
    }
    if (params.enable_loop_closure) {
      StageTimer tm{st, "loop_closure"};
      const size_t before = res.loop_log.size();
      PoseGraphReport pg;
      BundleAdjustmentReport ba;
      const bool accepted = closer.Process(map, place, id, K, params.pipeline, params.pose_graph, params.ba,
                                           &res.loop_log, &pg, &ba);
      for (size_t k = before; k < res.loop_log.size(); ++k) {
        ++st.loop_candidates;
        if (!res.loop_log[k].accepted) ++st.loops_rejected;
      }
      if (accepted) {
        ++st.loops_accepted;
        if (pg.ran) ++st.pose_graph_runs;
        res.pg_log.push_back(pg);
        st.landmarks_fused += closer.last_fusion().landmarks_fused;
        if (ba.ran) {
          res.ba_log.push_back(ba);
          ++st.ba_runs;
          st.ba_iterations += ba.iterations;
          st.ba_outliers_removed += ba.outliers_removed;
        }
        if (log)
          *log << "frame " << f.index << ": LOOP keyframe " << id << " -> " << map.loop_edges.back().i
               << " (pose graph cost " << pg.initial_cost << " -> " << pg.final_cost << ")\n";
      }
    }
    if (log)
      *log << "frame " << f.index << ": keyframe " << id << " (" << t.inliers << " inliers, ref " << tref
           << ", landmarks " << map.NumLandmarks() << ")\n";
    return id;
  };

  // The last well-tracked frame that was not promoted (passes the keyframe quality gate): promoted retroactively
  // when the next frame cannot be tracked against the current reference, then that frame is tracked again.
  struct Pending {
    bool valid = false;
    SlamFrame frame;
    TrackingResult track;
    size_t record = 0;  // index in map.frames
  } pending;

  for (const SlamInputFrame &in : frames) {
    RgbdFrame rgbd;
    std::string err;
    {
      StageTimer tm{st, "load"};
      if (!LoadRgbdFiles(in.rgb_path, in.depth_path, rgbd, &err))
        throw std::runtime_error("RunSlam: frame " + std::to_string(in.index) + ": " + err);
    }
    SlamFrame f;
    {
      StageTimer tm{st, "features"};
      f = PrepareSlamFrame(in.index, in.timestamp, rgbd, K, params.pipeline);
    }
    ++st.frames;
    FrameRecord rec;
    rec.frame_index = in.index;
    rec.timestamp = in.timestamp;

    // ---- first frame: keyframe 0 anchored at the identity ----
    if (map.NumKeyframes() == 0) {
      Keyframe k;
      k.frame_index = in.index;
      k.timestamp = in.timestamp;
      k.features = std::move(f.features);
      k.uv = std::move(f.uv);
      k.depth = std::move(f.depth);
      k.depth_grad = std::move(f.depth_grad);
      k.colour = std::move(f.colour);
      k.depth_image = std::move(f.depth_image);
      k.bow = place.Vectorise(k.features);
      ref = map.AddKeyframe(std::move(k));
      place.Add(map.kf(ref));
      kf_inliers.push_back(0);
      rec.ref_kf = ref;
      rec.state = TrackState::kInit;
      rec.is_keyframe = true;
      map.frames.push_back(rec);
      last_ref = ref, last_T_ref_c = Pose{};
      if (log) *log << "frame " << in.index << ": keyframe 0 (identity)\n";
      continue;
    }

    // ---- tracking ----
    TrackingResult t;
    bool tracked = false;
    auto track_all = [&] {
      StageTimer tm{st, "tracking"};
      t = TrackAgainstKeyframe(map, ref, f, K, params);
      tracked = t.ok;
      if (!tracked && !lost) {
        // fallback: the keyframe created before the reference
        for (KeyframeId p = ref - 1; p >= 0; --p) {
          if (map.kf(p).bad) continue;
          TrackingResult t2 = TrackAgainstKeyframe(map, p, f, K, params);
          if (t2.ok) t = std::move(t2), tracked = true;
          break;
        }
      }
    };
    track_all();
    const bool weak = !tracked || t.inliers < params.kf_min_inliers || t.inlier_ratio < params.kf_min_inlier_ratio;
    if (weak && !lost && pending.valid) {
      const TrackingResult t_before = t;
      const bool tracked_before = tracked;
      // retroactive promotion of the last good frame, then track against it
      if (log) *log << "frame " << in.index << ": tracking weak (" << t.reason << ", " << t.inliers << " inliers); promoting frame "
                    << pending.frame.index << "\n";
      const KeyframeId pid = create_keyframe(std::move(pending.frame), pending.track);
      FrameRecord &pr = map.frames[pending.record];
      pr.ref_kf = pid;
      pr.T_ref_c = Pose{};
      pr.is_keyframe = true;
      pending.valid = false;
      ref = pid;
      frames_since_kf = int(map.frames.size()) - 1 - int(pending.record);
      last_ref = pid, last_T_ref_c = Pose{};
      track_all();
      if (!tracked && tracked_before) t = t_before, tracked = true;  // keep the original (weak but valid) result
    }
    if (params.trace) params.trace->Tracking(map, f, t);
    bool relocalised = false;
    if (tracked) {
      lost = false;
      lost_count = 0;
    } else {
      lost = true;
      pending.valid = false;
      if (params.relocalise && lost_count % std::max(1, params.lost_retry_every) == 0) {
        StageTimer tm{st, "relocalisation"};
        const auto cands = place.Query(f.features, {}, params.loop.max_candidates, params.loop.min_score);
        for (const auto &[cid, score] : cands) {
          LoopCandidateLog lg;
          lg.query = -1;
          lg.score = score;
          const auto v =
              VerifyCandidate(map, cid, f.features, f.uv, f.depth, K, params.pipeline, params.loop, &lg);
          lg.reason = "relocalisation frame " + std::to_string(in.index) + ": " + lg.reason;
          res.loop_log.push_back(lg);
          if (v) {
            relocalised = true;
            lost = false;
            lost_count = 0;
            ref = cid;
            rec.ref_kf = cid;
            rec.T_ref_c = v->T_cand_query;
            rec.inliers = v->inliers;
            rec.state = TrackState::kRelocalised;
            break;
          }
        }
      }
      if (lost) ++lost_count;
    }

    if (relocalised) {
      ++st.relocalised;
      frames_since_kf = 0;
      last_ref = rec.ref_kf, last_T_ref_c = rec.T_ref_c;
      map.frames.push_back(rec);
      if (log) *log << "frame " << in.index << ": relocalised against keyframe " << rec.ref_kf << "\n";
      continue;
    }
    if (!tracked) {
      ++st.lost;
      rec.ref_kf = last_ref;
      rec.T_ref_c = last_T_ref_c;
      rec.state = TrackState::kLost;
      rec.inliers = t.inliers;
      rec.pose_std_t_m = t.pose_std_t_m;
      rec.pose_std_r_deg = t.pose_std_r_deg;
      map.frames.push_back(rec);
      if (log) *log << "frame " << in.index << ": LOST (" << t.reason << ")\n";
      continue;
    }

    ++st.tracked;
    ++frames_since_kf;
    rec.state = TrackState::kOk;
    rec.inliers = t.inliers;
    rec.pose_std_t_m = t.pose_std_t_m;
    rec.pose_std_r_deg = t.pose_std_r_deg;
    const KeyframeId tref = t.ref_kf;
    const Pose T_ref_c = Inverse(t.T_cur_ref);
    if (!ShouldPromoteKeyframe(t, kf_inliers[size_t(tref)], frames_since_kf, params)) {
      rec.ref_kf = tref;
      rec.T_ref_c = T_ref_c;
      map.frames.push_back(rec);
      last_ref = tref, last_T_ref_c = T_ref_c;
      if (log)
        *log << "frame " << in.index << ": tracked against keyframe " << tref << " (" << t.inliers << "/"
             << t.pnp_inputs << " inliers, " << t.from_landmarks << " from landmarks)\n";
      if (t.inliers >= params.kf_min_inliers && t.inlier_ratio >= params.kf_min_inlier_ratio) {
        pending.valid = true;
        pending.frame = std::move(f);
        pending.track = t;
        pending.record = map.frames.size() - 1;
      }
      continue;
    }

    // ---- new keyframe ----
    pending.valid = false;
    const KeyframeId id = create_keyframe(std::move(f), t);
    rec.ref_kf = id;
    rec.T_ref_c = Pose{};
    rec.is_keyframe = true;
    map.frames.push_back(rec);
    ref = id;
    last_ref = id, last_T_ref_c = Pose{};
    frames_since_kf = 0;
  }

  if (params.enable_ba && params.final_ba && map.NumKeyframes() >= 2) {
    // the program-wide note "final BA" of the contract: all good keyframes; the gauge (lowest id per component)
    // is fixed by LocalBundleAdjustment.
    std::vector<KeyframeId> all;
    for (KeyframeId k = 0; k < map.NumKeyframes(); ++k)
      if (!map.kf(k).bad) all.push_back(k);
    StageTimer tm{st, "final_ba"};
    if (params.trace) params.trace->MapStage(map, "final_ba_before", all);
    const BundleAdjustmentReport br = LocalBundleAdjustment(map, all, {0}, K, params.ba);
    if (params.trace) params.trace->MapStage(map, "final_ba_after", all);
    res.ba_log.push_back(br);
    if (br.ran) {
      ++st.ba_runs;
      st.ba_iterations += br.iterations;
      st.ba_outliers_removed += br.outliers_removed;
    }
  }
  st.keyframes = map.NumKeyframes();
  st.landmarks = map.NumLandmarks(true);
  st.seconds_total = std::chrono::duration<double>(Clock::now() - t_start).count();
  return res;
}

}  // namespace scratch
