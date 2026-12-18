// scratch_pipeline: the complete, self-contained scratch pipeline over the
// synthetic Bunny sequence -- RGB-D PNGs in, a 36-pose trajectory out.
// Standard library + Eigen + the project-owned feature modules only.
//
// Usage: scratch_pipeline [--repo DIR] [--frames N] [--fast-threshold T]
//                         [--pyramid-levels L] [--out DIR]
//                         [--pnp-iterations I] [--pnp-threshold PX] [--seed S]
//                         [--no-refine]
//   --pyramid-levels L  8 = the reference ORB's pyramid structure, scale 1.2
//   (default); 1 = single scale
//   --no-refine         keep the linear RANSAC pose (no nonlinear
//   reprojection-error refinement)
//   --out DIR           output directory (default
//   results/runs/pipeline;
//                       relative paths are relative to the repository root)
// Output (generated, gitignored): results/runs/pipeline/ (or --out)
//   pairs.csv                      one row per pair (counts, inliers, poses,
//   errors) trajectory.csv / trajectory.txt   36 poses T_wc (CSV with errors;
//   TUM format) correspondences/pair_<i>_<j>.csv  every filtered match with
//   depth, 3D point,
//                                     essential and PnP inlier flags, residual
//   keypoints/frame_<k>.csv        every detected keypoint (original x, y; FAST
//   score; angle;
//                                  pyramid level, x scale, level x, y; 256-bit
//                                  descriptor in hex)
//   summary.txt                    the summary printed at the end
//
// Integration options (branch integration/teammate; all opt-in, defaults unchanged):
//   --stage2-frontend   the Stage-1/2 front end of main: PipelineParams{} + FAST per-cell fallback 30/7
//   --fast-cell C / --fast-min-threshold T2   FAST per-cell fallback (0 = off)
//   --no-harris / --feature-budget N (0 = 500 per level) / --no-mutual-ratio / --ratio R /
//   --depth-edge-m M (0 = off) / --huber-delta PX (0 = least squares) / --no-reselect
//                       switch one component of the improved defaults (ablations)
//   --pose-gate         the Stage-2 pose-validity gate (validity.hpp): only accepted poses are accumulated,
//                       pose_validity.csv is written, pairs.csv pnp_ok = accepted (off by default here)
//   --gate-min-distinct-locations N / --gate-min-coverage-cells N / --gate-min-inlier-ratio R
//   --ranked-matcher / --match-mutual / --match-mutual-location-aware / --match-ratio R /
//   --match-max-level-diff N / --match-rank / --match-same-location-radius PX / --export-match-details
//                       features::MatchRanked (Stage 3, ported from main; replaces the matcher, incl. mutual_ratio);
//                       writes matcher.csv, optionally matches/pair_<i>_<j>.csv, and four trailing correspondence
//                       columns (second_distance, ratio, mutual, rank)
//   --distortion k1,k2,p1,p2,k3   lens distortion (OpenCV/ROS order; default none). TUM fr1 RGB (interpretation
//                       of the dataset page's d0..d4): 0.2624,-0.9531,-0.0054,0.0026,1.1633
//   --tum-frames CSV --tum-sequence DIR --intrinsics fx,fy,cx,cy   (all three together)
//                       a TUM RGB-D sequence instead of the Bunny: frames, RGB / depth files and ground truth
//                       T_wc from a frames.csv written by tum_trajectory_eval (paths relative to DIR); depth =
//                       raw / 5000; the CSV is copied to <out>/frames.csv and the command line to command.txt
//
// SLAM mode (keyframe RGB-D SLAM: scratch_slam library; default mode is odometry, whose outputs are unchanged):
//   --mode odometry|slam  (default odometry)
//   --dataset-dir DIR     Bunny-format directory (NNNNNN.png / NNNNNN_depth.png / intrinsics.txt; default
//                         <repo>/data/synthetic_bunny); slam mode reads ONLY the images and intrinsics.txt (frames
//                         are counted from the image files; timestamp = frame index) -- never groundtruth.txt
//   with --tum-frames/--tum-sequence/--intrinsics, slam mode reads only the frame, t_rgb (if present), rgb and depth
//   columns of frames.csv (gt_* columns are never parsed) and does not copy the CSV.
//   --out DIR (slam default results/runs/slam; results/benchmarks is refused) -- trajectory.txt, keyframes.txt,
//   trajectory_states.csv, landmarks.ply, loops.csv, ba_log.csv, pose_graph_log.csv, slam_summary.json, command.txt
//   --distortion applies in both modes; the front end / PnP flags above set SlamParams::pipeline.
//   --no-ba --no-final-ba --no-loop-closure --no-relocalise
//   --slam-ba-window N --slam-ba-iterations N --slam-ba-huber-px PX --slam-ba-no-depth --slam-ba-no-depth-gradient-noise
//   --slam-ba-depth-sigma C (sigma_z = C z^2) --slam-ba-sigma-px PX
//   --slam-ba-depth-model quadratic|kinect (axial depth-noise model) --slam-ba-depth-outlier-chi2 X (0 = off)
//   --trace-dir DIR  diagnostic CSV trace (tracking correspondences, loop candidates, BA/loop map snapshots)
//   --slam-landmark-depth-bilinear (new points use the keyframe's bilinear depth)
//   --slam-loop-no-pose-graph --slam-loop-no-fusion --slam-loop-no-ba-after (loop-closure ablations)
//   --slam-pnp-reselect-rounds N --slam-pnp-max-std-t M --slam-pnp-max-std-r-deg DEG (PnP; 0 = no pose-std test)
//   --slam-kf-max-translation M --slam-kf-max-rotation DEG --slam-kf-min-inliers N --slam-kf-min-inlier-ratio R
//   --slam-kf-min-tracked-fraction F --slam-kf-max-frames N --slam-track-min-inliers N
//   --slam-track-min-inlier-ratio R --slam-odom-sigma-t M --slam-odom-sigma-r-deg DEG
//   --slam-loop-min-keyframes N --slam-loop-temporal-kf N --slam-loop-temporal-s S --slam-loop-max-candidates N
//   --slam-loop-min-score S --slam-loop-min-score-ratio R --slam-loop-min-matches N --slam-loop-min-inliers N
//   --slam-loop-min-inlier-ratio R --slam-loop-max-rms-px PX --slam-loop-max-3d-median M
//   --slam-loop-max-reverse-rot-deg DEG --slam-loop-max-reverse-trans M --slam-loop-consistency N
//   --slam-loop-sigma-t M --slam-loop-sigma-r-deg DEG --slam-pg-iterations N --slam-pg-huber H

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <functional>

#include "accumulate.hpp"
#include "common.hpp"
#include "pipeline.hpp"
#include "slam/slam/slam_output.hpp"
#include "slam/slam/slam_system.hpp"
#include "slam/slam/slam_trace_writer.hpp"

using namespace scratch;

namespace {

std::string F(double v, int p = 4) {
  if (!std::isfinite(v))
    return "";
  std::ostringstream o;
  o << std::fixed << std::setprecision(p) << v;
  return o.str();
}
double DirErrDeg(const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
  if (a.norm() == 0 || b.norm() == 0)
    return NAN;
  return std::acos(std::clamp(a.normalized().dot(b.normalized()), -1.0, 1.0)) *
         180.0 / M_PI;
}
struct Stat {
  double mean = NAN, median = NAN, max = NAN;
};
Stat Stats(std::vector<double> v) {
  Stat s;
  v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
  if (v.empty())
    return s;
  std::sort(v.begin(), v.end());
  double sum = 0;
  for (double x : v)
    sum += x;
  s.mean = sum / v.size();
  s.median = v.size() % 2 ? v[v.size() / 2]
                          : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
  s.max = v.back();
  return s;
}

// --slam-* / --no-ba / ... flags (slam mode). Returns false if s is not one of them.
// --trace-dir: diagnostic trace for offline visual inspection (does not change the estimate).
std::string g_trace_dir;

bool ParseSlamFlag(const std::string &s, const std::function<std::string()> &next, SlamParams &sp) {
  auto I = [&] { return std::stoi(next()); };
  auto D = [&] { return std::stod(next()); };
  if (s == "--trace-dir") g_trace_dir = next();
  else if (s == "--slam-landmark-depth-bilinear") sp.landmark_depth_bilinear = true;
  else if (s == "--no-ba") sp.enable_ba = false;
  else if (s == "--no-final-ba") sp.final_ba = false;
  else if (s == "--no-loop-closure") sp.enable_loop_closure = false, sp.loop.enabled = false;
  else if (s == "--no-relocalise") sp.relocalise = false;
  else if (s == "--slam-ba-window") sp.ba_window = I();
  else if (s == "--slam-ba-iterations") sp.ba.max_iterations = I();
  else if (s == "--slam-ba-huber-px") sp.ba.huber_px = D();
  else if (s == "--slam-ba-no-depth") sp.ba.use_depth = false;
  else if (s == "--slam-ba-no-depth-gradient-noise") sp.ba.depth_gradient_noise = false;
  else if (s == "--slam-ba-depth-sigma") sp.ba.depth_sigma_coeff = D();
  else if (s == "--slam-ba-sigma-px") sp.ba.sigma_px = D();
  else if (s == "--slam-ba-depth-model") {
    const std::string m = next();
    if (m == "quadratic") sp.ba.depth_noise_model = DepthNoiseModel::kQuadratic;
    else if (m == "kinect") sp.ba.depth_noise_model = DepthNoiseModel::kKinectAxial;
    else throw std::invalid_argument("--slam-ba-depth-model: expected quadratic or kinect");
  }
  else if (s == "--slam-ba-depth-outlier-chi2") sp.ba.depth_outlier_chi2 = D();
  else if (s == "--slam-loop-no-pose-graph") sp.loop.apply_pose_graph = false;
  else if (s == "--slam-loop-no-fusion") sp.loop.fuse_landmarks = false;
  else if (s == "--slam-loop-no-ba-after") sp.loop.run_local_ba_after = false;
  else if (s == "--slam-pnp-reselect-rounds") sp.pipeline.reselect_max_rounds = I();
  else if (s == "--slam-pnp-max-std-t") sp.pipeline.pnp_max_pose_std_t_m = D();
  else if (s == "--slam-pnp-max-std-r-deg") sp.pipeline.pnp_max_pose_std_r_deg = D();
  else if (s == "--slam-kf-max-translation") sp.kf_max_translation_m = D();
  else if (s == "--slam-kf-max-rotation") sp.kf_max_rotation_deg = D();
  else if (s == "--slam-kf-min-inliers") sp.kf_min_inliers = I();
  else if (s == "--slam-kf-min-inlier-ratio") sp.kf_min_inlier_ratio = D();
  else if (s == "--slam-kf-min-tracked-fraction") sp.kf_min_tracked_fraction = D();
  else if (s == "--slam-kf-max-frames") sp.kf_max_frames = I();
  else if (s == "--slam-track-min-inliers") sp.track_min_inliers = I();
  else if (s == "--slam-track-min-inlier-ratio") sp.track_min_inlier_ratio = D();
  else if (s == "--slam-odom-sigma-t") sp.odom_sigma_t_m = D();
  else if (s == "--slam-odom-sigma-r-deg") sp.odom_sigma_r_deg = D();
  else if (s == "--slam-loop-min-keyframes") sp.loop.min_keyframes = I();
  else if (s == "--slam-loop-temporal-kf") sp.loop.temporal_exclusion_kf = I();
  else if (s == "--slam-loop-temporal-s") sp.loop.temporal_exclusion_s = D();
  else if (s == "--slam-loop-max-candidates") sp.loop.max_candidates = I();
  else if (s == "--slam-loop-min-score") sp.loop.min_score = D();
  else if (s == "--slam-loop-min-score-ratio") sp.loop.min_score_ratio = D();
  else if (s == "--slam-loop-min-matches") sp.loop.min_matches = I();
  else if (s == "--slam-loop-min-inliers") sp.loop.min_inliers = I();
  else if (s == "--slam-loop-min-inlier-ratio") sp.loop.min_inlier_ratio = D();
  else if (s == "--slam-loop-max-rms-px") sp.loop.max_rms_px = D();
  else if (s == "--slam-loop-max-3d-median") sp.loop.max_3d_median_m = D();
  else if (s == "--slam-loop-max-reverse-rot-deg") sp.loop.max_reverse_rot_deg = D();
  else if (s == "--slam-loop-max-reverse-trans") sp.loop.max_reverse_trans_m = D();
  else if (s == "--slam-loop-consistency") sp.loop.min_consistent_detections = I();
  else if (s == "--slam-loop-sigma-t") sp.loop.loop_sigma_t_m = D();
  else if (s == "--slam-loop-sigma-r-deg") sp.loop.loop_sigma_r_deg = D();
  else if (s == "--slam-pg-iterations") sp.pose_graph.max_iterations = I();
  else if (s == "--slam-pg-huber") sp.pose_graph.huber_loop = D();
  else return false;
  return true;
}

// Splits one CSV line (no quoting, as written by tum_trajectory_eval).
std::vector<std::string> SplitCsv(const std::string &line) {
  std::vector<std::string> r;
  std::stringstream ss(line);
  std::string cell;
  while (std::getline(ss, cell, ',')) r.push_back(cell);
  if (!line.empty() && line.back() == ',') r.push_back("");
  return r;
}

bool ParseDistortionArg(const std::string &arg, Intrinsics &K) {
  double d[5];
  char tail = 0;
  if (std::sscanf(arg.c_str(), "%lf,%lf,%lf,%lf,%lf%c", &d[0], &d[1], &d[2], &d[3], &d[4], &tail) != 5)
    return false;
  for (double v : d)
    if (!std::isfinite(v)) return false;
  K.k1 = d[0], K.k2 = d[1], K.p1 = d[2], K.p2 = d[3], K.k3 = d[4];
  return true;
}

// --mode slam. Reads only images, intrinsics and (TUM) the frame/t_rgb/rgb/depth columns: no ground truth.
int RunSlamMain(int argc, char **argv, const fs::path &repo, const fs::path &dataset_dir_arg, fs::path tum_frames,
                fs::path tum_sequence, const std::string &intrinsics_arg, const std::string &distortion_arg,
                const fs::path &out_arg, int max_frames, SlamParams sp) {
  Intrinsics K{0, 0, 0, 0};
  std::vector<SlamInputFrame> frames;
  const bool tum = !tum_frames.empty() || !tum_sequence.empty() || !intrinsics_arg.empty();
  if (!tum) {
    fs::path ds = dataset_dir_arg.empty() ? repo / "data" / "synthetic_bunny" : dataset_dir_arg;
    if (ds.is_relative()) ds = fs::absolute(ds);
    std::ifstream f(ds / "intrinsics.txt");
    double w, h;
    if (!(f >> w >> h >> K.fx >> K.fy >> K.cx >> K.cy)) {
      std::cerr << "cannot read " << (ds / "intrinsics.txt") << "\n";
      return 2;
    }
    for (int k = 0;; ++k) {  // same naming as LoadRgbdFrame: NNNNNN.png / NNNNNN_depth.png
      char name[32];
      std::snprintf(name, sizeof(name), "%06d", k);
      const fs::path rgb = ds / (std::string(name) + ".png"), depth = ds / (std::string(name) + "_depth.png");
      if (!fs::exists(rgb) || !fs::exists(depth)) break;
      frames.push_back({k, double(k), rgb.string(), depth.string()});
    }
  } else {
    if (tum_frames.empty() || tum_sequence.empty() || intrinsics_arg.empty()) {
      std::cerr << "--tum-frames, --tum-sequence and --intrinsics go together\n";
      return 2;
    }
    if (std::sscanf(intrinsics_arg.c_str(), "%lf,%lf,%lf,%lf", &K.fx, &K.fy, &K.cx, &K.cy) != 4) {
      std::cerr << "--intrinsics: expected fx,fy,cx,cy\n";
      return 2;
    }
    if (tum_frames.is_relative()) tum_frames = repo / tum_frames;
    if (tum_sequence.is_relative()) tum_sequence = repo / tum_sequence;
    std::ifstream f(tum_frames);
    std::string line;
    if (!f || !std::getline(f, line)) {
      std::cerr << "cannot read " << tum_frames << "\n";
      return 2;
    }
    const std::vector<std::string> head = SplitCsv(line);
    int c_frame = -1, c_t = -1, c_rgb = -1, c_depth = -1;
    for (int c = 0; c < int(head.size()); ++c) {
      if (head[c] == "frame") c_frame = c;
      else if (head[c] == "t_rgb") c_t = c;
      else if (head[c] == "rgb") c_rgb = c;
      else if (head[c] == "depth") c_depth = c;
    }
    if (c_frame < 0 || c_rgb < 0 || c_depth < 0) {
      std::cerr << tum_frames << ": needs frame, rgb and depth columns\n";
      return 2;
    }
    try {
      while (std::getline(f, line)) {
        if (line.empty()) continue;
        const std::vector<std::string> r = SplitCsv(line);
        SlamInputFrame in;
        in.index = std::stoi(r.at(size_t(c_frame)));
        if (in.index != int(frames.size())) throw std::runtime_error("frame column is not 0, 1, 2, ...");
        in.timestamp = c_t >= 0 ? std::stod(r.at(size_t(c_t))) : double(in.index);
        in.rgb_path = (tum_sequence / r.at(size_t(c_rgb))).string();
        in.depth_path = (tum_sequence / r.at(size_t(c_depth))).string();
        frames.push_back(in);
      }
    } catch (const std::exception &e) {
      std::cerr << tum_frames << ": " << e.what() << "\n";
      return 2;
    }
  }
  if (!distortion_arg.empty() && !ParseDistortionArg(distortion_arg, K)) {
    std::cerr << "--distortion: expected 5 finite numbers k1,k2,p1,p2,k3\n";
    return 2;
  }
  if (max_frames > 0 && int(frames.size()) > max_frames) frames.resize(size_t(max_frames));  // --frames 1 -> error below
  if (frames.size() < 2) {
    std::cerr << "slam: fewer than 2 frames\n";
    return 2;
  }
  const fs::path out = out_arg.empty() ? repo / "results" / "runs" / "slam"
                                       : (out_arg.is_absolute() ? out_arg : repo / out_arg);
  const fs::path bench = fs::weakly_canonical(repo / "results" / "benchmarks");
  const fs::path outc = fs::weakly_canonical(out);
  if (std::mismatch(bench.begin(), bench.end(), outc.begin(), outc.end()).first == bench.end()) {
    std::cerr << "slam: refusing to write inside results/benchmarks (" << out << ")\n";
    return 2;
  }
  std::cout << "scratch pipeline (slam): " << frames.size() << " frames, BA " << (sp.enable_ba ? "on" : "off")
            << " (window " << sp.ba_window << "), loop closure " << (sp.enable_loop_closure ? "on" : "off")
            << (K.HasDistortion() ? ", distortion on" : "") << "\n";
  SlamResult res;
  try {
    SlamParams spt = sp;
    std::unique_ptr<SlamTrace> trace;
    if (!g_trace_dir.empty()) {
      trace = MakeFileSlamTrace(g_trace_dir);
      spt.trace = spt.loop.trace = trace.get();
    }
    res = RunSlam(frames, K, spt, &std::cout);
  } catch (const std::exception &e) {
    std::cerr << "slam: " << e.what() << "\n";
    return 1;
  }
  WriteSlamOutputs(res, out);
  {
    std::ofstream cmd(out / "command.txt");
    for (int a = 0; a < argc; ++a) cmd << (a ? " " : "") << argv[a];
    cmd << "\n";
  }
  const SlamStats &st = res.stats;
  std::cout << "slam: frames " << st.frames << ", keyframes " << st.keyframes << ", landmarks " << st.landmarks
            << ", tracked " << st.tracked << ", lost " << st.lost << ", relocalised " << st.relocalised
            << ", BA runs " << st.ba_runs << ", loop candidates " << st.loop_candidates << ", loops accepted "
            << st.loops_accepted << ", fused " << st.landmarks_fused << ", " << st.seconds_total << " s\n"
            << "outputs: " << out << "\n";
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  PipelineParams params;
  // Improved frontend/robust PnP is the CLI default; --legacy reproduces old
  // ablations.
  ApplyImprovedDefaults(params);
  fs::path repo, out_arg;
  int max_frames = 0;
  fs::path tum_frames, tum_sequence;
  std::string intrinsics_arg;
  std::string distortion_arg; // --distortion k1,k2,p1,p2,k3 (empty = no distortion)
  bool export_match_details = false;
  std::string mode = "odometry";
  fs::path dataset_dir;
  SlamParams slam_params;
  bool slam_only_flag = false, odometry_only_flag = false;
  std::string current_flag;
  try {
  for (int a = 1; a < argc; ++a) {
    const std::string s = argv[a];
    current_flag = s;
    auto next = [&] {
      return a + 1 < argc ? std::string(argv[++a]) : std::string();
    };
    if (s == "--legacy")
      params = PipelineParams{};
    else if (s == "--repo")
      repo = next();
    else if (s == "--frames")
      max_frames = std::stoi(next());
    else if (s == "--fast-threshold")
      params.frontend.fast.threshold = std::stoi(next());
    else if (s == "--pyramid-levels")
      params.frontend.pyramid.levels = std::stoi(next());
    else if (s == "--out")
      out_arg = next();
    else if (s == "--pnp-iterations")
      params.pnp_ransac.iterations = std::stoi(next());
    else if (s == "--pnp-threshold")
      params.pnp_ransac.threshold_px = std::stod(next());
    else if (s == "--seed")
      params.pnp_ransac.seed = uint32_t(std::stoul(next()));
    else if (s == "--no-refine")
      params.refine = false;
    else if (s == "--stage2-frontend")
      ApplyStage2Frontend(params);
    else if (s == "--fast-cell")
      params.frontend.fast.cell_size = std::stoi(next());
    else if (s == "--fast-min-threshold")
      params.frontend.fast.min_threshold = std::stoi(next());
    else if (s == "--no-harris")
      params.frontend.selection.harris = false;
    else if (s == "--feature-budget")
      params.frontend.selection.total_features = std::stoi(next());
    else if (s == "--no-mutual-ratio")
      params.frontend.mutual_ratio = false;
    else if (s == "--ratio")
      params.frontend.ratio = std::stod(next());
    else if (s == "--depth-edge-m")
      params.frontend.depth_edge_m = std::stod(next());
    else if (s == "--huber-delta")
      params.refine_params.huber_delta_px = std::stod(next());
    else if (s == "--no-reselect")
      params.reselect_inliers = false;
    else if (s == "--ranked-matcher")
      params.frontend.ranked_matcher = true;
    else if (s == "--match-mutual")
      params.frontend.ranked_matcher = params.frontend.matcher.mutual = true;
    else if (s == "--match-mutual-location-aware")
      params.frontend.ranked_matcher = params.frontend.matcher.mutual = params.frontend.matcher.mutual_location_aware = true;
    else if (s == "--match-ratio")
      params.frontend.ranked_matcher = true, params.frontend.matcher.ratio = std::stod(next());
    else if (s == "--match-max-level-diff")
      params.frontend.ranked_matcher = true, params.frontend.matcher.max_level_diff = std::stoi(next());
    else if (s == "--match-rank")
      params.frontend.ranked_matcher = params.frontend.matcher.rank = true;
    else if (s == "--match-same-location-radius")
      params.frontend.ranked_matcher = true, params.frontend.matcher.same_location_radius_px = std::stof(next());
    else if (s == "--export-match-details")
      export_match_details = true;
    else if (s == "--pose-gate")
      params.validity.enabled = true;
    else if (s == "--gate-min-distinct-locations")
      params.validity.min_distinct_locations = std::stoi(next());
    else if (s == "--gate-min-coverage-cells")
      params.validity.min_coverage_cells = std::stoi(next());
    else if (s == "--gate-min-inlier-ratio")
      params.validity.min_inlier_ratio = std::stod(next());
    else if (s == "--tum-frames")
      tum_frames = next();
    else if (s == "--tum-sequence")
      tum_sequence = next();
    else if (s == "--intrinsics")
      intrinsics_arg = next();
    else if (s == "--distortion")
      distortion_arg = next();
    else if (s == "--mode")
      mode = next();
    else if (s == "--dataset-dir")
      dataset_dir = next();
    else if (ParseSlamFlag(s, next, slam_params))
      slam_only_flag = true;
    else {
      std::cerr << "unknown option " << s << "\n";
      return 2;
    }
    if (s == "--export-match-details" || s == "--pose-gate") odometry_only_flag = true;
  }
  } catch (const std::exception &e) {  // std::stoi / std::stod on a bad or missing value
    std::cerr << "bad or missing value for " << current_flag << " (" << e.what() << ")\n";
    return 2;
  }
  if (repo.empty())
    repo = FindRepo(fs::current_path());
  if (repo.empty())
    repo = FindRepo(fs::path(argv[0]).parent_path());
  if (repo.empty()) {
    std::cerr << "cannot find the repository root; pass --repo DIR\n";
    return 2;
  }
  if (mode == "slam" && odometry_only_flag)
    std::cerr << "warning: --export-match-details / --pose-gate apply to odometry mode only (ignored)\n";
  if (mode == "odometry" && slam_only_flag)
    std::cerr << "warning: --slam-* / --no-ba / --no-loop-closure / ... apply to --mode slam only (ignored)\n";
  if (mode == "slam") {
    // the same front end / RANSAC / refinement flags as odometry; the SLAM-only PnP fields (SlamParams defaults or
    // --slam-pnp-* flags) are kept
    const PipelineParams slam_only = slam_params.pipeline;
    slam_params.pipeline = params;
    slam_params.pipeline.reselect_max_rounds = slam_only.reselect_max_rounds;
    slam_params.pipeline.pnp_max_pose_std_t_m = slam_only.pnp_max_pose_std_t_m;
    slam_params.pipeline.pnp_max_pose_std_r_deg = slam_only.pnp_max_pose_std_r_deg;
    return RunSlamMain(argc, argv, repo, dataset_dir, tum_frames, tum_sequence, intrinsics_arg, distortion_arg,
                       out_arg, max_frames, slam_params);
  }
  if (mode != "odometry") {
    std::cerr << "--mode: expected odometry or slam\n";
    return 2;
  }
  const fs::path ds = dataset_dir.empty() ? repo / "data" / "synthetic_bunny" : fs::absolute(dataset_dir);
  const bool tum = !tum_frames.empty() || !tum_sequence.empty() || !intrinsics_arg.empty();
  Intrinsics K;
  std::vector<Pose> Twc_gt;
  std::vector<std::pair<std::string, std::string>> tum_files; // (rgb, depth) per frame
  if (!tum) {
    std::ifstream f(ds / "intrinsics.txt");
    double w, h;
    f >> w >> h >> K.fx >> K.fy >> K.cx >> K.cy;
    Twc_gt = ReadGroundtruthTwc(ds / "groundtruth.txt");
  } else {
    if (tum_frames.empty() || tum_sequence.empty() || intrinsics_arg.empty()) {
      std::cerr << "--tum-frames, --tum-sequence and --intrinsics go together\n";
      return 2;
    }
    if (std::sscanf(intrinsics_arg.c_str(), "%lf,%lf,%lf,%lf", &K.fx, &K.fy, &K.cx, &K.cy) != 4) {
      std::cerr << "--intrinsics: expected fx,fy,cx,cy\n";
      return 2;
    }
    if (tum_frames.is_relative()) tum_frames = repo / tum_frames;
    if (tum_sequence.is_relative()) tum_sequence = repo / tum_sequence;
    Csv fr;
    if (!fr.load(tum_frames)) {
      std::cerr << "cannot read " << tum_frames << "\n";
      return 2;
    }
    try {
      for (size_t r = 0; r < fr.rows.size(); ++r) {
        if (fr.i(r, "frame") != int(r)) throw std::runtime_error("frames.csv: frame column is not 0, 1, 2, ...");
        Pose p;
        p.R = QuatToR(fr.d(r, "gt_qx"), fr.d(r, "gt_qy"), fr.d(r, "gt_qz"), fr.d(r, "gt_qw"));
        p.t = Vector3d(fr.d(r, "gt_x"), fr.d(r, "gt_y"), fr.d(r, "gt_z"));
        Twc_gt.push_back(p);
        tum_files.emplace_back((tum_sequence / fr.rows[r].at(fr.col.at("rgb"))).string(),
                               (tum_sequence / fr.rows[r].at(fr.col.at("depth"))).string());
      }
    } catch (const std::exception &e) {
      std::cerr << tum_frames << ": " << e.what() << "\n";
      return 2;
    }
    if (Twc_gt.size() < 2) {
      std::cerr << tum_frames << ": fewer than 2 frames\n";
      return 2;
    }
  }
  // --distortion k1,k2,p1,p2,k3: Brown-Conrady coefficients in OpenCV / ROS plumb_bob order, stored into K
  // after the intrinsics are read (geometry then runs in undistorted pixel space; depth is still read at the
  // raw pixel). For TUM freiburg1 the dataset page (cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
  // lists RGB d0..d4 = 0.2624 -0.9531 -0.0054 0.0026 1.1633 (fx 517.3 fy 516.5 cx 318.6 cy 255.3) WITHOUT
  // stating their order; we INTERPRET d0..d4 as k1 k2 p1 p2 k3 (the ROS/OpenCV order -- the calibration came
  // from a ROS bag). The depth images are pre-registered to the raw RGB pixel grid and the depth correction
  // factor 1.035 is already applied to the published data (not applied again here).
  if (!distortion_arg.empty()) {
    double d[5];
    char tail = 0;
    if (std::sscanf(distortion_arg.c_str(), "%lf,%lf,%lf,%lf,%lf%c", &d[0], &d[1], &d[2], &d[3], &d[4], &tail) !=
            5 ||
        !std::isfinite(d[0]) || !std::isfinite(d[1]) || !std::isfinite(d[2]) || !std::isfinite(d[3]) ||
        !std::isfinite(d[4])) {
      std::cerr << "--distortion: expected 5 finite numbers k1,k2,p1,p2,k3\n";
      return 2;
    }
    K.k1 = d[0], K.k2 = d[1], K.p1 = d[2], K.p2 = d[3], K.k3 = d[4];
  }
  auto load_frame = [&](int k, RgbdFrame &frame, std::string *e) {
    return tum ? LoadRgbdFiles(tum_files[k].first, tum_files[k].second, frame, e)
               : LoadRgbdFrame(ds.string(), k, frame, e);
  };
  int N = int(Twc_gt.size());
  if (max_frames > 1)
    N = std::min(N, max_frames);

  std::cout << "scratch pipeline: pyramid " << params.frontend.pyramid.levels
            << " level(s) x " << params.frontend.pyramid.scale_factor
            << ", FAST threshold " << params.frontend.fast.threshold
            << ", strongest " << params.frontend.fast.max_keypoints
            << " per level, match filter max(2 d_min, "
            << params.frontend.match_floor << "); PnP RANSAC "
            << params.pnp_ransac.iterations << " it, "
            << params.pnp_ransac.threshold_px << " px, seed "
            << params.pnp_ransac.seed
            << (params.refine ? " + LM refinement" : " (no refinement)")
            << "; essential RANSAC " << params.essential_ransac.iterations
            << " it, " << params.essential_ransac.threshold_px << " px\n";

  // ---- per pair ----
  const fs::path out = out_arg.empty()
                           ? repo / "results" / "runs" / "pipeline"
                           : (out_arg.is_absolute() ? out_arg : repo / out_arg);
  fs::create_directories(out / "correspondences");
  fs::create_directories(out / "keypoints");
  if (tum) {
    fs::copy_file(tum_frames, out / "frames.csv", fs::copy_options::overwrite_existing);
    std::ofstream cmd(out / "command.txt");
    for (int a = 0; a < argc; ++a)
      cmd << (a ? " " : "") << argv[a];
    cmd << "\n";
  }
  auto write_keypoints =
      [&](int frame,
          const FrameFeatures &ff) { // every detected keypoint of a frame
        char name[48];
        std::snprintf(name, sizeof(name), "frame_%06d.csv", frame);
        std::ofstream f(out / "keypoints" / name);
        f << "index,x,y,score,angle_deg,level,scale,level_x,level_y,descriptor_"
             "hex\n";
        for (size_t k = 0; k < ff.keypoints.size(); ++k) {
          f << k << "," << F(ff.keypoints[k].x, 3) << ","
            << F(ff.keypoints[k].y, 3) << "," << ff.keypoints[k].score << ","
            << F(ff.keypoints[k].angle * 180.0 / M_PI, 3) << "," << ff.level[k]
            << "," << F(ff.scale[k], 6) << "," << ff.level_x[k] << ","
            << ff.level_y[k] << ",";
          char hex[17];
          for (uint64_t w :
               ff.descriptors[k].bits) { // 256 bits, word 0 first, each word
                                         // most significant digit first
            std::snprintf(hex, sizeof(hex), "%016llx",
                          static_cast<unsigned long long>(w));
            f << hex;
          }
          f << "\n";
        }
      };
  std::vector<PairResult> pairs;
  RgbdFrame prev_frame, cur_frame;
  FrameFeatures prev_feat, cur_feat;
  std::string err;
  if (!load_frame(0, prev_frame, &err)) {
    std::cerr << err << "\n";
    return 1;
  }
  prev_feat = ExtractFeatures(prev_frame.rgb, params.frontend);
  write_keypoints(0, prev_feat);
  const std::vector<int> frame0_levels = prev_feat.per_level_count;
  for (int i = 0; i + 1 < N; ++i) {
    if (!load_frame(i + 1, cur_frame, &err)) {
      std::cerr << err << "\n";
      return 1;
    }
    cur_feat = ExtractFeatures(cur_frame.rgb, params.frontend);
    write_keypoints(i + 1, cur_feat);
    pairs.push_back(ProcessPair(i, i + 1, prev_feat, cur_feat, prev_frame,
                                cur_frame, K, params));
    std::swap(prev_frame, cur_frame);
    std::swap(prev_feat, cur_feat);
  }

  // ---- trajectory: T_wc[0] = T_gt[0], T_wc[i+1] = T_wc[i] * T_{i+1<-i}^-1
  // (failed pair: previous pose held) ----
  // (accumulate.hpp; with --pose-gate a gate-rejected pair holds the previous pose too)
  const bool gate = params.validity.enabled;
  const bool ranked = params.frontend.ranked_matcher;
  std::vector<RelativeStep> steps(pairs.size());
  for (size_t k = 0; k < pairs.size(); ++k) {
    steps[k].accepted = pairs[k].pose_accepted;
    steps[k].held_source = pairs[k].pnp_ok ? "held_previous_pose_pair_rejected" : "held_previous_pose_pair_failed";
    steps[k].T.R = pairs[k].R;
    steps[k].T.t = pairs[k].t;
  }
  const AccumulatedTrajectory acc = AccumulateTrajectory(Twc_gt[0], steps);
  const std::vector<Pose> &Twc = acc.Twc;
  const std::vector<std::string> &source = acc.source;

  // ---- errors vs ground truth ----
  std::vector<double> rot_err(pairs.size(), NAN), trans_err(pairs.size(), NAN),
      e_rot(pairs.size(), NAN), e_dir(pairs.size(), NAN),
      lin_rot_err(pairs.size(), NAN), lin_trans_err(pairs.size(), NAN),
      returned_rot_err(pairs.size(), NAN), returned_trans_err(pairs.size(), NAN);
  // (evaluation only: computed after every decision above)
  for (size_t k = 0; k < pairs.size(); ++k) {
    const Pose G = Compose(Inverse(Twc_gt[k + 1]), Twc_gt[k]); // T_{k+1<-k}
    if (pairs[k].pnp_ok) {
      returned_rot_err[k] = RotErrDeg(G.R, pairs[k].R);
      returned_trans_err[k] = (G.t - pairs[k].t).norm();
    }
    if (pairs[k].pose_accepted) {
      rot_err[k] = RotErrDeg(G.R, pairs[k].R);
      trans_err[k] = (G.t - pairs[k].t).norm();
      lin_rot_err[k] = RotErrDeg(G.R, pairs[k].R_linear);
      lin_trans_err[k] = (G.t - pairs[k].t_linear).norm();
    }
    if (pairs[k].essential_ok) {
      e_rot[k] = RotErrDeg(G.R, pairs[k].R_essential);
      e_dir[k] = DirErrDeg(G.t, pairs[k].t_essential_dir);
    }
  }
  std::vector<double> abs_t(N), abs_r(N);
  for (int k = 0; k < N; ++k) {
    abs_t[k] = (Twc_gt[k].t - Twc[k].t).norm();
    abs_r[k] = RotErrDeg(Twc_gt[k].R, Twc[k].R);
  }

  // ---- outputs ----
  {
    std::ofstream f(out / "pairs.csv");
    f << "pair,frame_i,frame_j,keypoints_i,keypoints_j,raw_matches,filtered_"
         "matches,d_min,correspondences_3d2d,"
         "pnp_ok,pnp_inliers,pnp_best_sample_inliers,reproj_inlier_mean_px,"
         "reproj_inlier_median_px,"
         "reproj_inlier_max_px,reproj_all_median_px,rot_err_deg,trans_err_m,tx,"
         "ty,tz,"
         "r00,r01,r02,r10,r11,r12,r20,r21,r22,est_rotation_deg,"
         "essential_ok,essential_inliers,essential_in_front,essential_rot_err_"
         "deg,essential_t_dir_err_deg,"
         "pnp_vs_essential_rot_deg,refined,refine_iterations,linear_rot_err_"
         "deg,linear_trans_err_m,"
         "linear_reproj_inlier_mean_px,linear_reproj_inlier_median_px,linear_"
         "reproj_inlier_max_px,"
         "refine_rms_initial_px,refine_rms_final_px\n";
    for (size_t k = 0; k < pairs.size(); ++k) {
      const PairResult &p = pairs[k];
      f << k << "," << p.i << "," << p.j << "," << p.keypoints_i << ","
        << p.keypoints_j << "," << p.raw_matches << "," << p.filtered_matches
        << "," << p.d_min << "," << p.pnp_index.size() << "," << int(p.pose_accepted)
        << "," << p.pnp_inliers << "," << p.pnp_best_sample_inliers << ","
        << F(p.reproj_inlier_mean) << "," << F(p.reproj_inlier_median) << ","
        << F(p.reproj_inlier_max) << "," << F(p.reproj_all_median) << ","
        << F(rot_err[k], 6) << "," << F(trans_err[k], 6) << "," << F(p.t.x(), 9)
        << "," << F(p.t.y(), 9) << "," << F(p.t.z(), 9) << ",";
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          f << F(p.R(a, b), 9) << ",";
      f << F(RotAngleDeg(p.R), 6) << "," << int(p.essential_ok) << ","
        << p.essential_inliers << "," << p.essential_in_front << ","
        << F(e_rot[k], 6) << "," << F(e_dir[k], 6) << ","
        << (p.pnp_ok && p.essential_ok ? F(RotErrDeg(p.R, p.R_essential), 6)
                                       : "")
        << "," << int(p.refined) << "," << p.refine_iterations << ","
        << F(lin_rot_err[k], 6) << "," << F(lin_trans_err[k], 6) << ","
        << F(p.linear_reproj_inlier_mean) << ","
        << F(p.linear_reproj_inlier_median) << ","
        << F(p.linear_reproj_inlier_max) << "," << F(p.refine_rms_initial_px)
        << "," << F(p.refine_rms_final_px) << "\n";
      std::ofstream c(
          out / "correspondences" /
          ("pair_" + std::to_string(p.i) + "_" + std::to_string(p.j) + ".csv"));
      c << "match,query,train,hamming,level_i,level_j,u_i,v_i,u_j,v_j,depth_"
           "raw_i,depth_raw_j,X_i,Y_i,Z_i,"
           "essential_inlier,pnp_used,pnp_inlier,pnp_residual_px"
        << (ranked ? ",second_distance,ratio,mutual,rank" : "") << "\n";
      std::vector<int> pnp_of(p.correspondences.size(), -1);
      for (size_t q = 0; q < p.pnp_index.size(); ++q)
        pnp_of[p.pnp_index[q]] = int(q);
      for (size_t m = 0; m < p.correspondences.size(); ++m) {
        const Correspondence &cc = p.correspondences[m];
        const int q = pnp_of[m];
        c << m << "," << cc.query << "," << cc.train << "," << cc.hamming << ","
          << cc.level_i << "," << cc.level_j << "," << cc.uv_i.x() << ","
          << cc.uv_i.y() << "," << cc.uv_j.x() << "," << cc.uv_j.y() << ","
          << cc.depth_raw_i << "," << cc.depth_raw_j << ",";
        if (cc.has_3d)
          c << F(cc.X_i.x(), 6) << "," << F(cc.X_i.y(), 6) << ","
            << F(cc.X_i.z(), 6) << ",";
        else
          c << ",,,";
        c << (m < p.essential_mask.size() ? int(p.essential_mask[m]) : 0) << ","
          << int(q >= 0) << "," << (q >= 0 && p.pnp_ok ? int(p.pnp_mask[q]) : 0)
          << "," << (q >= 0 && p.pnp_ok ? F(p.pnp_residual_px[q], 4) : "");
        if (ranked)
          c << "," << (cc.has_second ? std::to_string(cc.second_distance) : "") << "," << F(cc.ratio, 6) << ","
            << int(cc.mutual) << "," << cc.rank;
        c << "\n";
      }
    }
  }
  {
    std::ofstream f(out / "trajectory.csv"), t(out / "trajectory.txt");
    const std::string refine_txt =
        params.refine ? " + LM reprojection refinement" : "";
    f << "# frontend: Harris=" << params.frontend.selection.harris
      << " total_budget=" << params.frontend.selection.total_features
      << " mutual_ratio=" << params.frontend.mutual_ratio
      << " depth_edge_m=" << params.frontend.depth_edge_m
      << " Huber_delta_px=" << params.refine_params.huber_delta_px
      << " reselect_inliers=" << params.reselect_inliers << "\n";
    f << "# Scratch pipeline trajectory, T_wc (camera -> world); FAST + "
         "rotated BRIEF + Hamming + "
         "RANSAC(linear PnP)"
      << refine_txt << ", all project-owned\n"
      << "# note: Scratch pipeline: " << params.frontend.pyramid.levels
      << "-level pyramid, project-owned FAST "
      << "(threshold " << params.frontend.fast.threshold
      << ") + rotated BRIEF + Hamming matching + RANSAC ("
      << params.pnp_ransac.iterations << " it, "
      << params.pnp_ransac.threshold_px << " px) around the scratch linear PnP"
      << refine_txt << "; essential matrix as a diagnostic\n"
      << "# hud_note: own features + RANSAC + linear PnP"
      << (params.refine ? " + refinement" : "") << "\n"
      << "# accumulation: T_wc[0] = T_gt[0], T_wc[i+1] = T_wc[i] * "
         "T_{i+1<-i}^-1 ("
      << (gate ? "solver-failed or gate-rejected pair" : "failed pair") << ": previous pose held)\n"
      << "frame,tx,ty,tz,r00,r01,r02,r10,r11,r12,r20,r21,r22,qx,qy,qz,qw,"
         "rotation_error_deg,translation_error_m,"
         "pnp_inliers,pose_source\n";
    t << "# Scratch pipeline trajectory (FAST + rotated BRIEF + Hamming + "
         "RANSAC linear PnP"
      << refine_txt << ")\n"
      << "# timestamp tx ty tz qx qy qz qw  (T_wc: camera -> world)\n";
    for (int k = 0; k < N; ++k) {
      const Eigen::Vector4d q = RToQuat(Twc[k].R);
      f << k << "," << F(Twc[k].t.x(), 9) << "," << F(Twc[k].t.y(), 9) << ","
        << F(Twc[k].t.z(), 9);
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          f << "," << F(Twc[k].R(a, b), 9);
      f << "," << F(q(0), 9) << "," << F(q(1), 9) << "," << F(q(2), 9) << ","
        << F(q(3), 9) << "," << F(abs_r[k], 6) << "," << F(abs_t[k], 9) << ","
        << (k ? std::to_string(pairs[k - 1].pnp_inliers) : "") << ","
        << source[k] << "\n";
      t << std::fixed << std::setprecision(6) << double(k) << " "
        << Twc[k].t.x() << " " << Twc[k].t.y() << " " << Twc[k].t.z() << " "
        << q(0) << " " << q(1) << " " << q(2) << " " << q(3) << "\n";
    }
  }

  if (ranked) { // ---- ranked matcher: counters per pair, optional per-match details ----
    std::ofstream f(out / "matcher.csv");
    f << "pair,frame_i,frame_j,queries,trains,invalid_query,invalid_train,raw,removed_distance,removed_mutual,"
         "removed_ratio,removed_level,kept,d_min,d_max\n";
    for (size_t k = 0; k < pairs.size(); ++k) {
      const features::MatchCounters &mc = pairs[k].match_counters;
      f << k << "," << pairs[k].i << "," << pairs[k].j << "," << mc.queries << "," << mc.trains << ","
        << mc.invalid_query << "," << mc.invalid_train << "," << mc.raw << "," << mc.removed_distance << ","
        << mc.removed_mutual << "," << mc.removed_ratio << "," << mc.removed_level << "," << mc.kept << ","
        << mc.d_min << "," << mc.d_max << "\n";
    }
    if (export_match_details) {
      fs::create_directories(out / "matches");
      for (const PairResult &p : pairs) {
        std::ofstream m(out / "matches" / ("pair_" + std::to_string(p.i) + "_" + std::to_string(p.j) + ".csv"));
        m << "query,train,distance,second_distance,second_train,ratio,mutual,mutual_location,level_query,"
             "level_train,fate,rank\n";
        for (const features::RankedMatch &r : p.match_details)
          m << r.query << "," << r.train << "," << r.distance << ","
            << (r.has_second ? std::to_string(r.second_distance) : "") << ","
            << (r.has_second ? std::to_string(r.second_train) : "") << "," << F(r.ratio(), 6) << "," << int(r.mutual)
            << "," << int(r.mutual_location) << "," << r.level_query << "," << r.level_train << ","
            << features::MatchFateName(r.fate) << "," << r.rank << "\n";
      }
    }
  }

  if (gate) { // ---- pose-validity gate, per pair ----
    std::ofstream f(out / "pose_validity.csv");
    f << "pair,frame_i,frame_j,status,solver_ok,accepted,pnp_inputs,inlier_rows,distinct_src,distinct_dst,"
         "distinct_loc_src,distinct_loc_dst,inlier_ratio,cells_src,cells_dst,reproj_median_px,reproj_p90_px,"
         "orthogonality_error,det_error,reason,returned_rot_err_deg,returned_trans_err_m\n";
    for (size_t k = 0; k < pairs.size(); ++k) {
      const PairResult &p = pairs[k];
      const PoseValidity &v = p.validity;
      std::string reason = v.reason;
      for (char &c : reason)
        if (c == ',') c = ' ';
      char oe[32] = "", de[32] = "";
      if (std::isfinite(v.orthogonality_error)) std::snprintf(oe, sizeof(oe), "%.3e", v.orthogonality_error);
      if (std::isfinite(v.det_error)) std::snprintf(de, sizeof(de), "%.3e", v.det_error);
      f << k << "," << p.i << "," << p.j << "," << PoseStatusName(v.status) << "," << int(p.pnp_ok) << ","
        << int(p.pose_accepted) << "," << v.pnp_inputs << "," << v.inlier_rows << "," << v.distinct_src << ","
        << v.distinct_dst << "," << v.distinct_loc_src << "," << v.distinct_loc_dst << "," << F(v.inlier_ratio, 6)
        << "," << v.cells_src << "," << v.cells_dst << "," << F(v.reproj_median_px, 4) << ","
        << F(v.reproj_p90_px, 4) << "," << oe << "," << de << "," << reason << "," << F(returned_rot_err[k], 6)
        << "," << F(returned_trans_err[k], 6) << "\n";
    }
  }

  // ---- summary ----
  std::vector<double> kp, filt, c3, inl, rep;
  int failed = 0, e_failed = 0;
  for (const auto &p : pairs) {
    kp.push_back(p.keypoints_i);
    filt.push_back(p.filtered_matches);
    c3.push_back(double(p.pnp_index.size()));
    if (p.pnp_ok)
      inl.push_back(p.pnp_inliers), rep.push_back(p.reproj_inlier_mean);
    failed += !p.pnp_ok;
    e_failed += !p.essential_ok;
  }
  kp.push_back(pairs.back().keypoints_j);
  const Stat sr = Stats(std::vector<double>(rot_err.begin(), rot_err.end())),
             st =
                 Stats(std::vector<double>(trans_err.begin(), trans_err.end())),
             lr = Stats(lin_rot_err), lt = Stats(lin_trans_err);
  std::vector<double> lin_rep;
  for (const auto &p : pairs)
    if (p.pnp_ok)
      lin_rep.push_back(p.linear_reproj_inlier_mean);
  std::vector<double> er, ed;
  for (size_t k = 0; k < pairs.size(); ++k)
    if (pairs[k].essential_ok)
      er.push_back(e_rot[k]), ed.push_back(e_dir[k]);
  size_t worst = 0;
  for (size_t k = 1; k < pairs.size(); ++k)
    if (rot_err[k] > rot_err[worst] || (std::isnan(rot_err[worst]) && std::isfinite(rot_err[k])))
      worst = k;
  std::ostringstream o;
  o << "========================================\n"
    << "SCRATCH PIPELINE -- FULL SEQUENCE\n"
    << "========================================\n"
    << "Pairs: " << pairs.size() << " attempted, " << pairs.size() - failed
    << " solved by RANSAC PnP, " << failed << " failed (previous pose held)\n";
  if (gate) {
    int accepted = 0, rejected = 0;
    std::string list;
    for (const auto &p : pairs) {
      accepted += p.pose_accepted;
      if (p.validity.status == PoseStatus::kRejected) {
        ++rejected;
        list += (list.empty() ? "" : ", ") + std::to_string(p.i) + "->" + std::to_string(p.j);
      }
    }
    o << "Pose-validity gate: " << accepted << " accepted, " << rejected << " rejected (previous pose held), "
      << failed << " solver-failed" << (list.empty() ? "" : "; rejected pairs: " + list) << " (pose_validity.csv)\n";
  }
  o << "Poses: " << N << "\n\n"
    << "Pyramid: " << params.frontend.pyramid.levels
    << " level(s); frame 0 keypoints per level:";
  {
    int tot = 0;
    for (int c : frame0_levels)
      o << " " << c, tot += c;
    o << " (total " << tot << ")\n";
  }
  o << "Front end (per frame / pair, mean): keypoints " << F(Stats(kp).mean, 1)
    << ", filtered matches " << F(Stats(filt).mean, 1)
    << ", 3D->2D correspondences " << F(Stats(c3).mean, 1) << "\n"
    << "RANSAC PnP inliers (mean / min): " << F(Stats(inl).mean, 1) << " / "
    << F(*std::min_element(inl.begin(), inl.end()), 0)
    << "; inlier reprojection error mean " << F(Stats(rep).mean, 2) << " px\n\n"
    << "Per-pair PnP error vs ground truth:\n"
    << "  rotation    mean " << F(sr.mean, 3) << " deg, median "
    << F(sr.median, 3) << " deg, max " << F(sr.max, 3) << " deg (pair " << worst
    << "->" << worst + 1 << ")\n"
    << "  translation mean " << F(st.mean, 4) << " m, median "
    << F(st.median, 4) << " m, max " << F(st.max, 4) << " m\n";
  if (params.refine)
    o << "  before refinement (linear RANSAC pose): rotation mean "
      << F(lr.mean, 3) << " deg, median " << F(lr.median, 3) << " deg, max "
      << F(lr.max, 3) << " deg; translation mean " << F(lt.mean, 4)
      << " m; inlier reprojection error mean " << F(Stats(lin_rep).mean, 2)
      << " px\n";
  o << "Per-pair essential-matrix estimate (scale-free, diagnostic): "
    << pairs.size() - e_failed << " solved;\n"
    << "  rotation error mean " << F(Stats(er).mean, 3) << " deg, median "
    << F(Stats(er).median, 3) << " deg; translation-direction error median "
    << F(Stats(ed).median, 2) << " deg\n\n"
    << "Trajectory (frame " << N - 1 << "): position error "
    << F(abs_t[N - 1], 4) << " m, rotation error " << F(abs_r[N - 1], 3)
    << " deg\n\n"
    << "Pair 0->1: " << pairs[0].keypoints_i << "/" << pairs[0].keypoints_j
    << " keypoints, " << pairs[0].filtered_matches << " filtered matches, "
    << pairs[0].pnp_index.size() << " 3D->2D, " << pairs[0].pnp_inliers
    << " RANSAC inliers; rotation error " << F(rot_err[0], 3)
    << " deg, translation error " << F(trans_err[0], 4)
    << " m, inlier reprojection mean/median/max "
    << F(pairs[0].reproj_inlier_mean, 2) << "/"
    << F(pairs[0].reproj_inlier_median, 2) << "/"
    << F(pairs[0].reproj_inlier_max, 2) << " px"
    << (params.refine ? " (linear: " + F(lin_rot_err[0], 3) + " deg, " +
                            F(lin_trans_err[0], 4) + " m, " +
                            F(pairs[0].linear_reproj_inlier_mean, 2) + " px)"
                      : std::string())
    << "\n"
    << "========================================\n";
  std::cout << "\npair   kp_i kp_j filt 3d2d inl  rot_err  trans_err  reproj  "
               "| E: inl rot_err t_dir_err\n";
  for (size_t k = 0; k < pairs.size(); ++k) {
    const PairResult &p = pairs[k];
    std::cout << std::setw(2) << p.i << "->" << std::left << std::setw(3) << p.j
              << std::right << std::setw(5) << p.keypoints_i << std::setw(5)
              << p.keypoints_j << std::setw(5) << p.filtered_matches
              << std::setw(5) << p.pnp_index.size() << std::setw(4)
              << p.pnp_inliers << std::setw(9) << F(rot_err[k], 3)
              << std::setw(11) << F(trans_err[k], 4) << std::setw(8)
              << F(p.reproj_inlier_mean, 2) << "  |" << std::setw(6)
              << p.essential_inliers << std::setw(8) << F(e_rot[k], 2)
              << std::setw(10) << F(e_dir[k], 1)
              << (p.pnp_ok ? "" : "  PnP FAILED: " + p.pnp_reason)
              << (p.pnp_ok && !p.pose_accepted ? "  REJECTED: " + p.validity.reason : "") << "\n";
  }
  std::cout << "\n" << o.str();
  std::ofstream(out / "summary.txt") << o.str();
  std::cout << "wrote "
            << (out.lexically_relative(repo).empty()
                    ? out
                    : out.lexically_relative(repo))
                   .string()
            << "/{pairs.csv,trajectory.csv,trajectory.txt,correspondences/"
               ",keypoints/,summary.txt}\n";
  return failed == int(pairs.size()) ? 1 : 0;
}
