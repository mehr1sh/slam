// SLAM result files (see slam/slam/slam_output.hpp). Fixed-precision text so that identical results give identical
// bytes; timings appear only in slam_summary.json ("seconds_total", "stage_seconds").

#include "slam/slam/slam_output.hpp"

#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

#include "common.hpp"

namespace scratch {

namespace {

std::string Num(double v, int prec = 9) {
  if (!std::isfinite(v)) return std::isnan(v) ? "nan" : (v > 0 ? "inf" : "-inf");
  char b[64];
  std::snprintf(b, sizeof(b), "%.*f", prec, v);
  return b;
}

std::string TumLine(double ts, const Pose &T) {
  const Eigen::Vector4d q = RToQuat(T.R);
  return Num(ts, 6) + " " + Num(T.t.x()) + " " + Num(T.t.y()) + " " + Num(T.t.z()) + " " + Num(q.x()) + " " +
         Num(q.y()) + " " + Num(q.z()) + " " + Num(q.w());
}

const char *StateName(TrackState s) {
  switch (s) {
    case TrackState::kOk: return "ok";
    case TrackState::kLost: return "lost";
    case TrackState::kRelocalised: return "relocalised";
    case TrackState::kInit: return "init";
  }
  return "?";
}

std::string CsvText(std::string s) {  // reasons may contain commas
  for (char &c : s)
    if (c == ',' || c == '\n') c = ';';
  return s;
}

std::ofstream Open(const std::filesystem::path &p) {
  std::ofstream f(p);
  if (!f) throw std::runtime_error("cannot write " + p.string());
  return f;
}

}  // namespace

void WriteSparseReconstruction(const Map &m, const std::filesystem::path &out_dir) {
  std::filesystem::create_directories(out_dir);
  // colour of landmark L: its observation in ref_kf (else its lowest observing keyframe; grey 128 if the keyframe
  // has no colour vector)
  auto colour_of = [&](const Landmark &L) -> std::array<std::uint8_t, 3> {
    const Observation *o = nullptr;
    for (const Observation &ob : L.obs)
      if (ob.kf == L.ref_kf) o = &ob;
    if (!o && !L.obs.empty()) o = &L.obs.front();
    if (!o) return {128, 128, 128};
    const Keyframe &k = m.kf(o->kf);
    if (size_t(o->kp) >= k.colour.size()) return {128, 128, 128};
    return k.colour[size_t(o->kp)];
  };
  {
    auto f = Open(out_dir / "sparse_landmarks.ply");
    f << "ply\nformat ascii 1.0\ncomment scratch SLAM sparse map: good landmarks sorted by id; colour = RGB at the "
         "landmark's reference-keyframe keypoint (raw truncated pixel)\nelement vertex "
      << m.NumLandmarks(true)
      << "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
         "property uchar blue\nproperty int landmark_id\nproperty int n_obs\nend_header\n";
    for (int l = 0; l < m.NumLandmarks(false); ++l) {
      const Landmark &L = m.lm(l);
      if (L.bad) continue;
      const auto c = colour_of(L);
      f << Num(L.Xw.x(), 6) << " " << Num(L.Xw.y(), 6) << " " << Num(L.Xw.z(), 6) << " " << int(c[0]) << " "
        << int(c[1]) << " " << int(c[2]) << " " << L.id << " " << L.obs.size() << "\n";
    }
  }
  {
    auto f = Open(out_dir / "observations.csv");
    f << "landmark_id,keyframe_id,frame_index,keypoint,u_undist,v_undist,depth_m\n";
    for (int l = 0; l < m.NumLandmarks(false); ++l) {
      const Landmark &L = m.lm(l);
      if (L.bad) continue;
      for (const Observation &ob : L.obs) {  // sorted by keyframe id (Map invariant)
        const Keyframe &k = m.kf(ob.kf);
        const size_t kp = size_t(ob.kp);
        const Eigen::Vector2d uv =
            kp < k.uv.size() ? k.uv[kp]
                             : Eigen::Vector2d(k.features.keypoints[kp].x, k.features.keypoints[kp].y);
        const double z = kp < k.depth.size() ? k.depth[kp] : 0.0;
        f << L.id << "," << ob.kf << "," << k.frame_index << "," << ob.kp << "," << Num(uv.x(), 4) << ","
          << Num(uv.y(), 4) << "," << Num(z, 6) << "\n";
      }
    }
  }
  {
    auto f = Open(out_dir / "cameras.csv");
    f << "keyframe_id,frame_index,timestamp,tx,ty,tz,qx,qy,qz,qw\n";
    for (int k = 0; k < m.NumKeyframes(); ++k) {
      const Keyframe &K = m.kf(k);
      const Eigen::Vector4d q = RToQuat(K.Twc.R);
      f << K.id << "," << K.frame_index << "," << Num(K.timestamp, 6) << "," << Num(K.Twc.t.x()) << ","
        << Num(K.Twc.t.y()) << "," << Num(K.Twc.t.z()) << "," << Num(q.x()) << "," << Num(q.y()) << ","
        << Num(q.z()) << "," << Num(q.w()) << "\n";
    }
  }
  {
    auto f = Open(out_dir / "cameras.ply");
    f << "ply\nformat ascii 1.0\ncomment keyframe camera centres (T_wc translation), sorted by keyframe id\n"
         "element vertex "
      << m.NumKeyframes() << "\nproperty float x\nproperty float y\nproperty float z\nproperty int keyframe_id\n"
                             "property int frame_index\nend_header\n";
    for (int k = 0; k < m.NumKeyframes(); ++k) {
      const Keyframe &K = m.kf(k);
      f << Num(K.Twc.t.x(), 6) << " " << Num(K.Twc.t.y(), 6) << " " << Num(K.Twc.t.z(), 6) << " " << K.id << " "
        << K.frame_index << "\n";
    }
  }
}

void WriteSlamOutputs(const SlamResult &r, const std::filesystem::path &out_dir) {
  std::filesystem::create_directories(out_dir);
  const Map &m = r.map;
  {
    auto f = Open(out_dir / "trajectory.txt");
    f << "# timestamp tx ty tz qx qy qz qw  (T_wc, every input frame; first keyframe = identity)\n";
    for (const FrameRecord &fr : m.frames) f << TumLine(fr.timestamp, m.FrameTwc(fr)) << "\n";
  }
  {
    auto f = Open(out_dir / "trajectory_states.csv");
    f << "frame,timestamp,state,ref_kf,is_keyframe,inliers,pose_std_t_mm,pose_std_r_deg\n";
    for (const FrameRecord &fr : m.frames)
      f << fr.frame_index << "," << Num(fr.timestamp, 6) << "," << StateName(fr.state) << "," << fr.ref_kf << ","
        << int(fr.is_keyframe) << "," << fr.inliers << "," << Num(1e3 * fr.pose_std_t_m, 4) << ","
        << Num(fr.pose_std_r_deg, 5) << "\n";
  }
  {
    auto f = Open(out_dir / "keyframes.txt");
    f << "# timestamp tx ty tz qx qy qz qw  (keyframe T_wc)\n";
    for (int k = 0; k < m.NumKeyframes(); ++k) f << TumLine(m.kf(k).timestamp, m.kf(k).Twc) << "\n";
  }
  {
    auto f = Open(out_dir / "landmarks.ply");
    f << "ply\nformat ascii 1.0\nelement vertex " << m.NumLandmarks(true)
      << "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
    for (int l = 0; l < m.NumLandmarks(false); ++l)
      if (!m.lm(l).bad)
        f << Num(m.lm(l).Xw.x(), 6) << " " << Num(m.lm(l).Xw.y(), 6) << " " << Num(m.lm(l).Xw.z(), 6) << "\n";
  }
  {
    auto f = Open(out_dir / "loops.csv");
    f << "query,candidate,score,matches,inliers,inlier_ratio,rms_px,median_3d_m,reverse_rot_deg,reverse_trans_m,"
         "accepted,reason\n";
    for (const LoopCandidateLog &l : r.loop_log)
      f << l.query << "," << l.candidate << "," << Num(l.score, 6) << "," << l.matches << "," << l.inliers << ","
        << Num(l.inlier_ratio, 4) << "," << Num(l.rms_px, 4) << "," << Num(l.median_3d_m, 5) << ","
        << Num(l.reverse_rot_deg, 4) << "," << Num(l.reverse_trans_m, 5) << "," << int(l.accepted) << ","
        << CsvText(l.reason) << "\n";
  }
  {
    auto f = Open(out_dir / "ba_log.csv");
    f << "run,ran,converged,keyframes_optimised,keyframes_fixed,landmarks,observations,depth_residuals,iterations,"
         "accepted_iterations,rejected_steps,outliers_removed,components,initial_cost,final_cost,initial_rms_px,"
         "final_rms_px,reason,initial_chi2_px,final_chi2_px,initial_chi2_depth,final_chi2_depth,initial_n_depth,"
         "final_n_depth,depth_outliers_removed\n";
    for (size_t k = 0; k < r.ba_log.size(); ++k) {
      const BundleAdjustmentReport &b = r.ba_log[k];
      f << k << "," << int(b.ran) << "," << int(b.converged) << "," << b.keyframes_optimised << ","
        << b.keyframes_fixed << "," << b.landmarks << "," << b.observations << "," << b.depth_residuals << ","
        << b.iterations << "," << b.accepted_iterations << "," << b.rejected_steps << "," << b.outliers_removed
        << "," << b.components << "," << Num(b.initial_cost, 6) << "," << Num(b.final_cost, 6) << ","
        << Num(b.initial_rms_px, 5) << "," << Num(b.final_rms_px, 5) << "," << CsvText(b.reason) << ","
        << Num(b.initial_chi2_px, 6) << "," << Num(b.final_chi2_px, 6) << "," << Num(b.initial_chi2_depth, 6) << ","
        << Num(b.final_chi2_depth, 6) << "," << b.initial_n_depth << "," << b.final_n_depth << "," << b.depth_outliers_removed << "\n";
    }
  }
  {
    auto f = Open(out_dir / "pose_graph_log.csv");
    f << "run,ran,converged,nodes,edges,iterations,initial_cost,final_cost,initial_max_loop_residual,"
         "final_max_loop_residual,reason\n";
    for (size_t k = 0; k < r.pg_log.size(); ++k) {
      const PoseGraphReport &p = r.pg_log[k];
      f << k << "," << int(p.ran) << "," << int(p.converged) << "," << p.nodes << "," << p.edges << ","
        << p.iterations << "," << Num(p.initial_cost, 6) << "," << Num(p.final_cost, 6) << ","
        << Num(p.initial_max_loop_residual, 6) << "," << Num(p.final_max_loop_residual, 6) << "," << CsvText(p.reason)
        << "\n";
    }
  }
  WriteSparseReconstruction(m, out_dir);
  {
    const SlamStats &s = r.stats;
    auto f = Open(out_dir / "slam_summary.json");
    f << "{\n";
    auto kv = [&](const char *k, double v, bool last = false) {
      f << "  \"" << k << "\": " << (std::isfinite(v) ? Num(v, std::floor(v) == v ? 0 : 6) : "null")
        << (last ? "\n" : ",\n");
    };
    kv("frames", s.frames), kv("keyframes", s.keyframes), kv("landmarks", s.landmarks), kv("tracked", s.tracked);
    kv("lost", s.lost), kv("relocalised", s.relocalised), kv("ba_runs", s.ba_runs);
    kv("ba_iterations", s.ba_iterations), kv("ba_outliers_removed", s.ba_outliers_removed);
    kv("loop_candidates", s.loop_candidates), kv("loops_accepted", s.loops_accepted);
    kv("loops_rejected", s.loops_rejected), kv("pose_graph_runs", s.pose_graph_runs);
    kv("landmarks_fused", s.landmarks_fused);
    f << "  \"seconds_total\": " << Num(s.seconds_total, 6) << ",\n  \"stage_seconds\": {";
    bool first = true;
    for (const auto &[k, v] : s.stage_seconds) {
      f << (first ? "\n" : ",\n") << "    \"" << k << "\": " << Num(v, 6);
      first = false;
    }
    f << (first ? "}\n" : "\n  }\n") << "}\n";
  }
}

}  // namespace scratch
