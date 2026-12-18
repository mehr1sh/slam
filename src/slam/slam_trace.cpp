// File writer for the read-only SLAM diagnostic trace (trace.hpp). CSV files in one directory; consumed by the
// offline renderers in tools/visual_inspection/. Writes only what the estimator already computed.
#include "slam/slam/slam_trace_writer.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <stdexcept>

#include "slam/slam/loop_closure.hpp"
#include "slam/slam/map.hpp"
#include "slam/slam/tracking.hpp"

namespace scratch {
namespace {

class FileSlamTrace final : public SlamTrace {
 public:
  explicit FileSlamTrace(const std::string &dir) {
    std::filesystem::create_directories(dir);
    auto open = [&](std::ofstream &f, const char *name, const char *header) {
      f.open(std::filesystem::path(dir) / name);
      if (!f) throw std::runtime_error(std::string("trace: cannot write ") + name);
      f << std::setprecision(9) << header << "\n";
    };
    open(kp_, "keypoints.csv", "frame,kp,x,y,angle,score,depth");
    open(tr_, "tracking.csv",
         "frame,timestamp,ref_kf,ref_frame,ok,reason,raw_matches,filtered_matches,pnp_inputs,inliers,from_landmarks,"
         "rms_px,pnp_ok");
    open(co_, "correspondences.csv", "frame,ref_frame,ref_kp,cur_kp,source,inlier,res_u,res_v");
    open(lc_, "loop_candidates.csv",
         "id,query_kf,query_frame,cand_kf,cand_frame,accepted,score,matches,inliers,inlier_ratio,rms_px,"
         "median_3d_m,reverse_rot_deg,reverse_trans_m,reason");
    open(lp_, "loop_pairs.csv", "id,cand_kp,query_kp,inlier");
    open(st_, "stages.csv", "id,stage,window");
    open(sk_, "stage_keyframes.csv", "id,kf,frame,bad,r00,r01,r02,r10,r11,r12,r20,r21,r22,tx,ty,tz");
    open(sl_, "stage_landmarks.csv", "id,lm,x,y,z,nobs");
    open(so_, "stage_obs.csv", "id,lm,kf,kp");
  }

  void Tracking(const Map &map, const SlamFrame &f, const TrackingResult &t) override {
    if (t.ref_kf >= 0 && t.ref_kf < map.NumKeyframes()) {
      const Keyframe &r = map.kf(t.ref_kf);
      WriteKeypoints(r.frame_index, r.features.keypoints, r.depth);
    }
    WriteKeypoints(f.index, f.features.keypoints, f.depth);
    const int ref_frame = t.ref_kf >= 0 && t.ref_kf < map.NumKeyframes() ? map.kf(t.ref_kf).frame_index : -1;
    std::string reason = t.reason;
    for (char &c : reason)
      if (c == ',') c = ';';
    tr_ << f.index << ',' << f.timestamp << ',' << t.ref_kf << ',' << ref_frame << ',' << t.ok << ',' << reason << ','
        << t.diag.raw_matches << ',' << t.diag.filtered_matches << ',' << t.pnp_inputs << ',' << t.inliers << ','
        << t.from_landmarks << ',' << t.rms_px << ',' << t.diag.pnp_ok << '\n';
    for (const TraceCorrespondence &c : t.diag.corr)
      co_ << f.index << ',' << ref_frame << ',' << c.query << ',' << c.train << ',' << c.source << ',' << c.inlier
          << ',' << c.residual.x() << ',' << c.residual.y() << '\n';
  }

  void LoopCandidate(const Map &map, KeyframeId query, KeyframeId cand, const std::vector<std::pair<int, int>> &pairs,
                     const std::vector<bool> &mask, const LoopCandidateLog &L) override {
    const int id = n_loop_++;
    auto fr = [&](KeyframeId k) { return k >= 0 && k < map.NumKeyframes() ? map.kf(k).frame_index : -1; };
    std::string reason = L.reason;
    for (char &c : reason)
      if (c == ',') c = ';';
    lc_ << id << ',' << query << ',' << fr(query) << ',' << cand << ',' << fr(cand) << ',' << L.accepted << ','
        << L.score << ',' << L.matches << ',' << L.inliers << ',' << L.inlier_ratio << ',' << L.rms_px << ','
        << L.median_3d_m << ',' << L.reverse_rot_deg << ',' << L.reverse_trans_m << ',' << reason << '\n';
    for (size_t k = 0; k < pairs.size(); ++k)
      lp_ << id << ',' << pairs[k].first << ',' << pairs[k].second << ',' << (k < mask.size() && mask[k]) << '\n';
    // the candidate keyframe's keypoints (the query keyframe's were written when it was tracked)
    if (cand >= 0 && cand < map.NumKeyframes())
      WriteKeypoints(map.kf(cand).frame_index, map.kf(cand).features.keypoints, map.kf(cand).depth);
  }

  void MapStage(const Map &map, const std::string &stage, const std::vector<KeyframeId> &window) override {
    const int id = n_stage_++;
    st_ << id << ',' << stage << ',';
    for (size_t k = 0; k < window.size(); ++k) st_ << (k ? ";" : "") << window[k];
    st_ << '\n';
    for (KeyframeId k = 0; k < map.NumKeyframes(); ++k) {
      const Keyframe &kf = map.kf(k);
      const Pose &T = kf.Twc;
      sk_ << id << ',' << k << ',' << kf.frame_index << ',' << kf.bad;
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) sk_ << ',' << T.R(r, c);
      sk_ << ',' << T.t.x() << ',' << T.t.y() << ',' << T.t.z() << '\n';
    }
    // BA stages: landmarks observed by the window (with all their observations); loop / final stages: every landmark.
    const bool local = stage == "ba_before" || stage == "ba_after";
    std::set<LandmarkId> lms;
    if (local) {
      for (KeyframeId k : window)
        if (k >= 0 && k < map.NumKeyframes())
          for (LandmarkId l : map.kf(k).landmark)
            if (l >= 0) lms.insert(l);
    } else {
      for (LandmarkId l = 0; l < map.NumLandmarks(false); ++l) lms.insert(l);
    }
    const bool with_obs = local || stage == "final_ba_before" || stage == "final_ba_after" ||
                          stage == "loop_before" || stage == "loop_after_fusion";
    for (LandmarkId l : lms) {
      const Landmark &L = map.lm(l);
      if (L.bad) continue;
      sl_ << id << ',' << l << ',' << L.Xw.x() << ',' << L.Xw.y() << ',' << L.Xw.z() << ',' << L.obs.size() << '\n';
      if (with_obs)
        for (const Observation &o : L.obs) so_ << id << ',' << l << ',' << o.kf << ',' << o.kp << '\n';
    }
  }

 private:
  void WriteKeypoints(int frame, const std::vector<features::Keypoint> &kps, const std::vector<double> &depth) {
    if (!written_.insert(frame).second) return;
    for (size_t k = 0; k < kps.size(); ++k)
      kp_ << frame << ',' << k << ',' << kps[k].x << ',' << kps[k].y << ',' << kps[k].angle << ',' << kps[k].score
          << ',' << (k < depth.size() ? depth[k] : 0.0) << '\n';
  }

  std::ofstream kp_, tr_, co_, lc_, lp_, st_, sk_, sl_, so_;
  std::set<int> written_;
  int n_loop_ = 0, n_stage_ = 0;
};

}  // namespace

std::unique_ptr<SlamTrace> MakeFileSlamTrace(const std::string &dir) { return std::make_unique<FileSlamTrace>(dir); }

}  // namespace scratch
