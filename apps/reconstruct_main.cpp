// scratch_reconstruct: dense RGB-D reconstruction from images + an existing trajectory (scratch_recon library).
// Reconstruction only: it never estimates or modifies poses.
//
// Usage:
//   scratch_reconstruct --poses TRAJ.txt --pose-source slam|odometry|gt
//                       ( --tum-frames frames.csv --tum-sequence DIR --intrinsics fx,fy,cx,cy
//                       | --dataset-dir DIR )                       (Bunny convention: NNNNNN.png / NNNNNN_depth.png,
//                                                                    intrinsics.txt; timestamp = frame index)
//                       [--distortion k1,k2,p1,p2,k3] [--voxel-size M=0.01] [--depth-min M=0.3] [--depth-max M=3.0]
//                       [--frame-stride N=1] [--pixel-stride N=1] [--min-frames N=2] [--depth-edge-m M=0.02]
//                       [--depth-scale S=5000] [--uniform-weights] --out DIR
//   --poses: TUM trajectory "ts tx ty tz qx qy qz qw", T_wc. Frames are associated by timestamp (|dt| <= 1e-4 s);
//   frames without a pose are skipped and counted. From frames.csv only the frame, t_rgb, rgb and depth columns
//   are read (gt_* columns are never parsed).
//   --pose-source is REQUIRED and recorded in the PLY header and the JSON summary. 'gt' (ground-truth poses) is an
//   EVALUATION REFERENCE: outputs are then named dense_gt_eval_reference.ply / recon_summary_gt_eval_reference.json.
//   Outputs: <out>/dense.ply (binary_little_endian: x y z float, red green blue uchar, n_frames uint),
//   <out>/recon_summary.json. Writing inside results/benchmarks/tum_freiburg1_xyz{,_slam} is refused.

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "common.hpp"
#include "slam/recon/dense_fusion.hpp"

namespace fs = std::filesystem;
using namespace scratch;
using namespace scratch::recon;

namespace {

std::vector<std::string> SplitCsv(const std::string &line) {
  std::vector<std::string> r;
  std::stringstream ss(line);
  std::string cell;
  while (std::getline(ss, cell, ',')) r.push_back(cell);
  if (!line.empty() && line.back() == ',') r.push_back("");
  return r;
}

std::string JsonStr(const std::string &s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (c == '\n') { o += "\\n"; continue; }
    o += c;
  }
  return o + "\"";
}

std::string Num(double v) {
  char b[64];
  std::snprintf(b, sizeof(b), "%.9g", v);
  return b;
}

bool ProtectedOutput(const fs::path &out) {
  const fs::path c = fs::weakly_canonical(fs::absolute(out));
  std::vector<std::string> parts;
  for (const auto &p : c) parts.push_back(p.string());
  for (size_t i = 0; i + 2 < parts.size(); ++i)
    if (parts[i] == "results" && parts[i + 1] == "benchmarks" &&
        (parts[i + 2] == "tum_freiburg1_xyz" || parts[i + 2] == "tum_freiburg1_xyz_slam"))
      return true;
  return false;
}

int Usage() {
  std::cerr << "usage: scratch_reconstruct --poses TRAJ --pose-source slam|odometry|gt (--tum-frames CSV --tum-sequence"
               " DIR --intrinsics fx,fy,cx,cy | --dataset-dir DIR) [--distortion k1,k2,p1,p2,k3] [--voxel-size M]"
               " [--depth-min M] [--depth-max M] [--frame-stride N] [--pixel-stride N] [--min-frames N]"
               " [--depth-edge-m M] [--depth-scale S] [--uniform-weights] --out DIR\n";
  return 2;
}

}  // namespace

int main(int argc, char **argv) {
  std::string poses, source, tum_frames, tum_seq, intr, dataset, distortion, out;
  FusionOptions opt;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string s = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(s + ": missing value");
        return argv[++i];
      };
      if (s == "--poses") poses = next();
      else if (s == "--pose-source") source = next();
      else if (s == "--tum-frames") tum_frames = next();
      else if (s == "--tum-sequence") tum_seq = next();
      else if (s == "--intrinsics") intr = next();
      else if (s == "--dataset-dir") dataset = next();
      else if (s == "--distortion") distortion = next();
      else if (s == "--voxel-size") opt.voxel_size_m = std::stod(next());
      else if (s == "--depth-min") opt.depth_min_m = std::stod(next());
      else if (s == "--depth-max") opt.depth_max_m = std::stod(next());
      else if (s == "--frame-stride") opt.frame_stride = std::stoi(next());
      else if (s == "--pixel-stride") opt.pixel_stride = std::stoi(next());
      else if (s == "--min-frames") opt.min_frames_per_voxel = std::stoi(next());
      else if (s == "--depth-edge-m") opt.depth_edge_m = std::stod(next());
      else if (s == "--depth-scale") opt.depth_scale = std::stod(next());
      else if (s == "--uniform-weights") opt.weighting = Weighting::kUniform;
      else if (s == "--out") out = next();
      else if (s == "-h" || s == "--help") return Usage();
      else throw std::runtime_error("unknown argument " + s);
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return Usage();
  }
  if (poses.empty() || out.empty()) return Usage();
  if (source != "slam" && source != "odometry" && source != "gt") {
    std::cerr << "--pose-source is required: slam, odometry or gt\n";
    return 2;
  }
  const bool gt = source == "gt";
  // Ground-truth poses must never produce an unlabelled cloud: a poses file named like a dataset ground-truth file
  // (groundtruth*.txt, as in TUM and data/synthetic_bunny) is accepted only with --pose-source gt.
  if (!gt && fs::path(poses).filename().string().rfind("groundtruth", 0) == 0) {
    std::cerr << "poses file " << poses << " looks like ground truth; use --pose-source gt (evaluation reference)\n";
    return 2;
  }
  if (ProtectedOutput(out)) {
    std::cerr << "refusing to write inside results/benchmarks/tum_freiburg1_xyz{,_slam} (" << out << ")\n";
    return 2;
  }
  const bool tum = !tum_frames.empty() || !tum_seq.empty() || !intr.empty();
  if (tum == !dataset.empty()) {
    std::cerr << "give either --tum-frames/--tum-sequence/--intrinsics or --dataset-dir\n";
    return 2;
  }
  Intrinsics K{0, 0, 0, 0};
  std::vector<FusionInputFrame> frames;  // pose filled below
  std::vector<double> stamps;
  if (tum) {
    if (tum_frames.empty() || tum_seq.empty() || intr.empty()) {
      std::cerr << "--tum-frames, --tum-sequence and --intrinsics go together\n";
      return 2;
    }
    if (std::sscanf(intr.c_str(), "%lf,%lf,%lf,%lf", &K.fx, &K.fy, &K.cx, &K.cy) != 4) {
      std::cerr << "--intrinsics: expected fx,fy,cx,cy\n";
      return 2;
    }
    std::ifstream f(tum_frames);
    std::string line;
    if (!f || !std::getline(f, line)) {
      std::cerr << "cannot read " << tum_frames << "\n";
      return 2;
    }
    const auto head = SplitCsv(line);
    int cf = -1, ct = -1, cr = -1, cd = -1;
    for (int c = 0; c < int(head.size()); ++c) {
      if (head[size_t(c)] == "frame") cf = c;
      else if (head[size_t(c)] == "t_rgb") ct = c;
      else if (head[size_t(c)] == "rgb") cr = c;
      else if (head[size_t(c)] == "depth") cd = c;
    }
    if (cf < 0 || ct < 0 || cr < 0 || cd < 0) {
      std::cerr << tum_frames << ": needs frame, t_rgb, rgb and depth columns\n";
      return 2;
    }
    try {
      while (std::getline(f, line)) {
        if (line.empty()) continue;
        const auto r = SplitCsv(line);
        FusionInputFrame in;
        in.frame_id = std::stoi(r.at(size_t(cf)));
        in.timestamp = std::stod(r.at(size_t(ct)));
        in.rgb_path = (fs::path(tum_seq) / r.at(size_t(cr))).string();
        in.depth_path = (fs::path(tum_seq) / r.at(size_t(cd))).string();
        frames.push_back(in);
      }
    } catch (const std::exception &e) {
      std::cerr << tum_frames << ": " << e.what() << "\n";
      return 2;
    }
  } else {
    std::ifstream f(fs::path(dataset) / "intrinsics.txt");
    double w, h;
    if (!(f >> w >> h >> K.fx >> K.fy >> K.cx >> K.cy)) {
      std::cerr << "cannot read " << (fs::path(dataset) / "intrinsics.txt") << "\n";
      return 2;
    }
    for (int k = 0;; ++k) {
      char name[32];
      std::snprintf(name, sizeof(name), "%06d", k);
      const fs::path rgb = fs::path(dataset) / (std::string(name) + ".png"),
                     depth = fs::path(dataset) / (std::string(name) + "_depth.png");
      if (!fs::exists(rgb) || !fs::exists(depth)) break;
      FusionInputFrame in;
      in.frame_id = k, in.timestamp = k, in.rgb_path = rgb.string(), in.depth_path = depth.string();
      frames.push_back(in);
    }
  }
  if (!distortion.empty()) {
    double d[5];
    char tail = 0;
    if (std::sscanf(distortion.c_str(), "%lf,%lf,%lf,%lf,%lf%c", &d[0], &d[1], &d[2], &d[3], &d[4], &tail) != 5) {
      std::cerr << "--distortion: expected k1,k2,p1,p2,k3\n";
      return 2;
    }
    K.k1 = d[0], K.k2 = d[1], K.p1 = d[2], K.p2 = d[3], K.k3 = d[4];
  }
  std::vector<std::pair<double, Pose>> traj;
  try {
    traj = ReadTumTrajectory(poses);
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 2;
  }
  std::vector<FusionInputFrame> used;
  long long no_pose = 0;
  for (FusionInputFrame in : frames) {
    const int k = AssociatePose(traj, in.timestamp, 1e-4);
    if (k < 0) {
      ++no_pose;
      continue;
    }
    in.Twc = traj[size_t(k)].second;
    used.push_back(in);
  }
  std::cout << "scratch_reconstruct: " << frames.size() << " frames, " << used.size() << " with a pose ("
            << no_pose << " skipped: no pose within 1e-4 s), pose source " << source
            << (gt ? " [EVALUATION REFERENCE: ground-truth poses]" : "") << "\n";
  if (used.empty()) {
    std::cerr << "no frame has a pose\n";
    return 1;
  }
  FusionStats st;
  std::vector<FusedPoint> pts;
  try {
    pts = FuseSequence(used, K, opt, &st);
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  fs::create_directories(out);
  const std::string tag = gt ? "_gt_eval_reference" : "";
  const fs::path ply = fs::path(out) / ("dense" + tag + ".ply"), js = fs::path(out) / ("recon_summary" + tag + ".json");
  std::vector<std::string> comments = {
      "scratch_reconstruct voxel point fusion",
      std::string("pose_source ") + source + (gt ? " (EVALUATION REFERENCE: built from ground-truth poses)" : ""),
      "poses " + poses, "frame T_wc camera-to-world; units metres",
      "voxel_size_m " + Num(opt.voxel_size_m) + " min_frames_per_voxel " + std::to_string(opt.min_frames_per_voxel)};
  try {
    WriteDensePly(ply.string(), pts, comments);
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  std::ofstream j(js);
  j << "{\n  \"pose_source\": " << JsonStr(source) << ",\n  \"evaluation_reference\": " << (gt ? "true" : "false")
    << ",\n  \"poses\": " << JsonStr(poses) << ",\n  \"output_ply\": " << JsonStr(ply.filename().string())
    << ",\n  \"input\": " << JsonStr(tum ? tum_frames : dataset) << ",\n  \"intrinsics\": [" << Num(K.fx) << ", "
    << Num(K.fy) << ", " << Num(K.cx) << ", " << Num(K.cy) << "],\n  \"distortion\": [" << Num(K.k1) << ", "
    << Num(K.k2) << ", " << Num(K.p1) << ", " << Num(K.p2) << ", " << Num(K.k3) << "],\n  \"options\": {\"voxel_size_m\": "
    << Num(opt.voxel_size_m) << ", \"depth_min_m\": " << Num(opt.depth_min_m) << ", \"depth_max_m\": "
    << Num(opt.depth_max_m) << ", \"frame_stride\": " << opt.frame_stride << ", \"pixel_stride\": " << opt.pixel_stride
    << ", \"depth_edge_m\": " << Num(opt.depth_edge_m) << ", \"min_frames_per_voxel\": " << opt.min_frames_per_voxel
    << ", \"depth_scale\": " << Num(opt.depth_scale) << ", \"weighting\": \""
    << (opt.weighting == Weighting::kUniform ? "uniform" : "inverse_variance_sigma_z_0.0012z2") << "\"},\n"
    << "  \"frames_listed\": " << frames.size() << ",\n  \"frames_without_pose\": " << no_pose
    << ",\n  \"frames_with_pose\": " << used.size() << ",\n  \"frames_skipped_stride\": " << st.frames_skipped_stride
    << ",\n  \"frames_used\": " << st.frames_used << ",\n  \"frames_duplicate\": " << st.frames_duplicate
    << ",\n  \"pixels_considered\": " << st.pixels_considered << ",\n  \"pixels_fused\": " << st.pixels_fused
    << ",\n  \"rejected_invalid_depth\": " << st.rejected_invalid_depth << ",\n  \"rejected_out_of_range\": "
    << st.rejected_out_of_range << ",\n  \"rejected_depth_edge\": " << st.rejected_depth_edge
    << ",\n  \"rejected_undistort\": " << st.rejected_undistort << ",\n  \"frame_voxel_samples\": " << st.frame_samples
    << ",\n  \"voxels_before_filter\": " << st.voxels_before_filter << ",\n  \"voxels_after_filter\": "
    << st.voxels_after_filter << ",\n  \"points\": " << pts.size() << ",\n  \"seconds\": " << Num(st.seconds)
    << ",\n  \"peak_memory_bytes_estimate\": " << Num(st.peak_memory_bytes_estimate) << "\n}\n";
  std::cout << "frames used " << st.frames_used << ", pixels considered " << st.pixels_considered << ", fused "
            << st.pixels_fused << " (rejected: invalid " << st.rejected_invalid_depth << ", range "
            << st.rejected_out_of_range << ", edge " << st.rejected_depth_edge << ", undistort "
            << st.rejected_undistort << "), voxels " << st.voxels_before_filter << " -> " << st.voxels_after_filter
            << ", " << Num(st.seconds) << " s, ~" << Num(st.peak_memory_bytes_estimate / 1048576.0) << " MiB\n"
            << "wrote " << ply << " and " << js << "\n";
  return 0;
}
