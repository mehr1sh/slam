// End-to-end SLAM tests on the Bunny: RunSlam sanity, determinism, ground-truth independence of the CLI
// (scratch_pipeline --mode slam), zero-distortion bypass and the --no-ba --no-loop-closure configuration.
// scratch_pipeline is expected next to this test executable (same build directory).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

#include "check.hpp"
#include "slam/slam/slam_system.hpp"

using namespace scratch;

namespace {

std::vector<SlamInputFrame> BunnyFrames(const fs::path &ds, int n = 36) {
  std::vector<SlamInputFrame> v;
  for (int k = 0; k < n; ++k) {
    char b[32];
    std::snprintf(b, sizeof(b), "%06d", k);
    v.push_back({k, double(k), (ds / (std::string(b) + ".png")).string(), (ds / (std::string(b) + "_depth.png")).string()});
  }
  return v;
}

std::string ReadFile(const fs::path &p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream o;
  o << f.rdbuf();
  return o.str();
}

bool SameStats(const SlamStats &a, const SlamStats &b) {  // everything except timings
  return a.frames == b.frames && a.keyframes == b.keyframes && a.landmarks == b.landmarks && a.tracked == b.tracked &&
         a.lost == b.lost && a.relocalised == b.relocalised && a.ba_runs == b.ba_runs &&
         a.ba_iterations == b.ba_iterations && a.ba_outliers_removed == b.ba_outliers_removed &&
         a.loop_candidates == b.loop_candidates && a.loops_accepted == b.loops_accepted &&
         a.loops_rejected == b.loops_rejected && a.pose_graph_runs == b.pose_graph_runs &&
         a.landmarks_fused == b.landmarks_fused;
}

int Run(const fs::path &exe, const std::string &args, const fs::path &log) {
  const std::string cmd = "'" + exe.string() + "' " + args + " > '" + log.string() + "' 2>&1";
  const int rc = std::system(cmd.c_str());
  return WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
}

}  // namespace

int main(int, char **argv) {
  const fs::path repo = scratch_test::Repo();
  const fs::path ds = repo / "data" / "synthetic_bunny";
  const fs::path exe = fs::absolute(fs::path(argv[0])).parent_path() / "scratch_pipeline";
  Intrinsics K{0, 0, 0, 0};
  {
    std::ifstream f(ds / "intrinsics.txt");
    double w, h;
    f >> w >> h >> K.fx >> K.fy >> K.cx >> K.cy;
  }
  const std::vector<SlamInputFrame> frames = BunnyFrames(ds);

  std::printf("[0] PrepareSlamFrame: depth slope used by the BA depth-noise model\n");
  {
    // Bunny frame 0 RGB with a synthetic slanted-plane depth Z = 0.5 + 0.001 x + 0.0005 y [m]:
    // |grad Z| = sqrt(0.001^2 + 0.0005^2) = 1.118e-3 m per pixel everywhere (up to 16-bit quantisation).
    RgbdFrame fr;
    std::string err;
    CHECK(LoadRgbdFrame(ds.string(), 0, fr, &err), "load frame 0: %s", err.c_str());
    PngImage &D = fr.depth;
    for (int y = 0; y < D.height; ++y)
      for (int x = 0; x < D.width; ++x)
        D.samples[size_t(y) * D.width + x] = uint16_t(std::lround((0.5 + 0.001 * x + 0.0005 * y) * 5000.0));
    PipelineParams pp;
    ApplyImprovedDefaults(pp);
    const SlamFrame f = PrepareSlamFrame(0, 0.0, fr, K, pp);
    int with_depth = 0, bad = 0;
    double worst = 0;
    for (size_t k = 0; k < f.depth.size(); ++k) {
      if (f.depth[k] <= 0) continue;
      ++with_depth;
      const double e = std::abs(f.depth_grad[k] - std::hypot(0.001, 0.0005));
      worst = std::max(worst, e);
      if (e > 1e-4) ++bad;
    }
    CHECK(f.depth_grad.size() == f.depth.size(), "depth_grad has one entry per keypoint");
    CHECK(with_depth > 100 && bad == 0, "slope recovered at %d keypoints with depth (worst error %.2e m/px)", with_depth,
          worst);
  }

  std::printf("[1] RunSlam on the Bunny\n");
  const SlamParams sp;
  const SlamResult r1 = RunSlam(frames, K, sp, nullptr);
  const SlamStats &s = r1.stats;
  std::printf("    frames %d keyframes %d landmarks %d tracked %d lost %d reloc %d BA %d loops %d/%d fused %d (%.1f s)\n",
              s.frames, s.keyframes, s.landmarks, s.tracked, s.lost, s.relocalised, s.ba_runs, s.loops_accepted,
              s.loop_candidates, s.landmarks_fused, s.seconds_total);
  CHECK(r1.map.frames.size() == 36, "36 frame records (%zu)", r1.map.frames.size());
  CHECK(s.keyframes >= 2 && s.keyframes == r1.map.NumKeyframes(), "keyframes >= 2 (%d)", s.keyframes);
  CHECK(s.landmarks > 0 && s.landmarks == r1.map.NumLandmarks(), "landmarks > 0 (%d)", s.landmarks);
  const Pose T0 = r1.map.kf(0).Twc;
  CHECK(T0.R == Eigen::Matrix3d::Identity() && T0.t == Eigen::Vector3d::Zero(), "first keyframe is the identity");
  CHECK(s.frames == 36 && s.tracked + s.lost + s.relocalised + 1 == s.frames,
        "frames = 1 init + tracked + lost + relocalised (%d + %d + %d)", s.tracked, s.lost, s.relocalised);
  int kf_records = 0;
  for (const FrameRecord &f : r1.map.frames) kf_records += f.is_keyframe;
  CHECK(kf_records == s.keyframes, "keyframe flags match (%d)", kf_records);
  CHECK(s.loops_accepted == int(r1.map.loop_edges.size()) &&
            int(r1.map.odometry_edges.size()) == s.keyframes - 1,
        "edges: %zu odometry, %zu loop", r1.map.odometry_edges.size(), r1.map.loop_edges.size());
  CHECK(s.loops_accepted + s.loops_rejected == s.loop_candidates, "loop counts consistent");
  std::string why;
  CHECK(r1.map.CheckConsistency(&why), "Map::CheckConsistency %s", why.c_str());
  bool finite = true;
  for (const FrameRecord &f : r1.map.frames) {
    const Pose T = r1.map.FrameTwc(f);
    finite = finite && T.R.allFinite() && T.t.allFinite();
  }
  CHECK(finite, "all poses finite");

  std::printf("[2] determinism\n");
  const SlamResult r2 = RunSlam(frames, K, sp, nullptr);
  bool same = r2.map.frames.size() == r1.map.frames.size();
  for (size_t k = 0; same && k < r1.map.frames.size(); ++k) {
    const Pose a = r1.map.FrameTwc(r1.map.frames[k]), b = r2.map.FrameTwc(r2.map.frames[k]);
    same = std::memcmp(a.R.data(), b.R.data(), sizeof(double) * 9) == 0 &&
           std::memcmp(a.t.data(), b.t.data(), sizeof(double) * 3) == 0;
  }
  CHECK(same, "two runs give bitwise identical trajectories");
  CHECK(SameStats(r1.stats, r2.stats), "two runs give identical stats");

  std::printf("[2b] diagnostic trace (trace.hpp) is read-only\n");
  {
    struct Counting : SlamTrace {
      int tracking = 0, loop = 0, stages = 0, corr = 0;
      void Tracking(const Map &, const SlamFrame &, const TrackingResult &t) override {
        ++tracking;
        corr += int(t.diag.corr.size());
      }
      void LoopCandidate(const Map &, KeyframeId, KeyframeId, const std::vector<std::pair<int, int>> &,
                         const std::vector<bool> &, const LoopCandidateLog &) override { ++loop; }
      void MapStage(const Map &, const std::string &, const std::vector<KeyframeId> &) override { ++stages; }
    } tr;
    SlamParams pt = sp;
    pt.trace = pt.loop.trace = &tr;
    const SlamResult rt = RunSlam(frames, K, pt, nullptr);
    bool same_t = rt.map.frames.size() == r1.map.frames.size();
    for (size_t k = 0; same_t && k < r1.map.frames.size(); ++k) {
      const Pose a = r1.map.FrameTwc(r1.map.frames[k]), b = rt.map.FrameTwc(rt.map.frames[k]);
      same_t = std::memcmp(a.R.data(), b.R.data(), sizeof(double) * 9) == 0 &&
               std::memcmp(a.t.data(), b.t.data(), sizeof(double) * 3) == 0;
    }
    CHECK(same_t && SameStats(r1.stats, rt.stats), "trajectory and stats bitwise identical with a trace installed");
    CHECK(tr.tracking == int(frames.size()) - 1 && tr.corr > 0, "one tracking record per tracked frame (%d), %d correspondences",
          tr.tracking, tr.corr);
    // every local / final BA call emits a before/after pair; every accepted loop emits four stages (its BA is inside)
    CHECK(tr.stages % 2 == 0 && tr.stages >= 4 * r1.stats.loops_accepted + 2 && tr.loop == r1.stats.loop_candidates,
          "map stages (%d) paired and cover every accepted loop; every loop candidate traced (%d)", tr.stages, tr.loop);
  }

  std::printf("[3] ground-truth independence (scratch_pipeline --mode slam)\n");
  CHECK(fs::exists(exe), "scratch_pipeline found at %s", exe.c_str());
  const fs::path tmp = fs::temp_directory_path() / ("slam_gt_test_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  const fs::path nogt = tmp / "bunny_nogt", badgt = tmp / "bunny_badgt";
  fs::create_directories(nogt);
  for (const auto &e : fs::directory_iterator(ds))
    if (e.path().filename() != "groundtruth.txt") fs::copy_file(e.path(), nogt / e.path().filename());
  fs::copy(nogt, badgt);
  {
    std::ofstream g(badgt / "groundtruth.txt");
    g << "garbage not a pose\n1 2 3\nnan nan nan nan nan nan nan nan\n";
  }
  const std::string base = "--mode slam --repo '" + repo.string() + "' ";
  const int rc_o = Run(exe, base + "--out '" + (tmp / "out_orig").string() + "'", tmp / "orig.log");
  const int rc_n = Run(exe, base + "--dataset-dir '" + nogt.string() + "' --out '" + (tmp / "out_nogt").string() + "'",
                       tmp / "nogt.log");
  const int rc_b = Run(exe, base + "--dataset-dir '" + badgt.string() + "' --out '" + (tmp / "out_badgt").string() + "'",
                       tmp / "badgt.log");
  CHECK(rc_o == 0 && rc_n == 0 && rc_b == 0, "three runs succeed (%d %d %d)", rc_o, rc_n, rc_b);
  const std::string t_orig = ReadFile(tmp / "out_orig" / "trajectory.txt");
  CHECK(!t_orig.empty() && std::count(t_orig.begin(), t_orig.end(), '\n') == 37, "trajectory.txt has 36 poses");
  CHECK(t_orig == ReadFile(tmp / "out_nogt" / "trajectory.txt"), "no groundtruth.txt -> identical trajectory.txt");
  CHECK(t_orig == ReadFile(tmp / "out_badgt" / "trajectory.txt"), "garbage groundtruth.txt -> identical trajectory.txt");
  CHECK(ReadFile(tmp / "out_orig" / "keyframes.txt") == ReadFile(tmp / "out_nogt" / "keyframes.txt"),
        "keyframes.txt identical too");
  {
    // the CLI result equals the in-process RunSlam result (same defaults)
    std::ostringstream o;
    char b[256];
    for (const FrameRecord &f : r1.map.frames) {
      const Pose T = r1.map.FrameTwc(f);
      const Eigen::Vector4d qv = RToQuat(T.R);
      std::snprintf(b, sizeof(b), "%.6f %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n", f.timestamp, T.t.x(), T.t.y(), T.t.z(),
                    qv.x(), qv.y(), qv.z(), qv.w());
      o << b;
    }
    CHECK(t_orig.substr(t_orig.find('\n') + 1) == o.str(), "CLI trajectory equals in-process RunSlam");
  }

  // TUM-style frames.csv (fake timestamps, Bunny images): gt_* columns present / removed / corrupted
  const int nt = 8;
  auto write_csv = [&](const fs::path &p, int variant) {
    std::ofstream c(p);
    c << "frame,t_rgb,rgb,depth" << (variant == 1 ? "" : ",gt_x,gt_y,gt_z,gt_qx,gt_qy,gt_qz,gt_qw") << "\n";
    for (int k = 0; k < nt; ++k) {
      char n[32], t[32];
      std::snprintf(n, sizeof(n), "%06d", k);
      std::snprintf(t, sizeof(t), "%.6f", 1305031102.175304 + 0.033 * k);
      c << k << "," << t << "," << n << ".png," << n << "_depth.png";
      if (variant == 0) c << "," << 0.1 * k << ",0.2,0.3,0,0,0,1";
      if (variant == 2) c << ",xx,NaN,,inf,-,1e999,garbage";
      c << "\n";
    }
  };
  write_csv(tmp / "frames_gt.csv", 0);
  write_csv(tmp / "frames_nogt.csv", 1);
  write_csv(tmp / "frames_badgt.csv", 2);
  char intr[128];
  std::snprintf(intr, sizeof(intr), "%.17g,%.17g,%.17g,%.17g", K.fx, K.fy, K.cx, K.cy);
  std::string tum_traj[3];
  const char *names[3] = {"gt", "nogt", "badgt"};
  int rcs[3];
  for (int v = 0; v < 3; ++v) {
    rcs[v] = Run(exe, base + "--tum-frames '" + (tmp / ("frames_" + std::string(names[v]) + ".csv")).string() +
                          "' --tum-sequence '" + nogt.string() + "' --intrinsics " + intr + " --out '" +
                          (tmp / ("tum_" + std::string(names[v]))).string() + "'",
                 tmp / ("tum_" + std::string(names[v]) + ".log"));
    tum_traj[v] = ReadFile(tmp / ("tum_" + std::string(names[v])) / "trajectory.txt");
  }
  CHECK(rcs[0] == 0 && rcs[1] == 0 && rcs[2] == 0, "TUM-style runs succeed (%d %d %d)", rcs[0], rcs[1], rcs[2]);
  CHECK(!tum_traj[0].empty() && std::count(tum_traj[0].begin(), tum_traj[0].end(), '\n') == nt + 1,
        "TUM-style trajectory has %d poses", nt);
  CHECK(tum_traj[0].find("1305031102.175304 ") != std::string::npos, "TUM-style timestamps come from t_rgb");
  CHECK(tum_traj[0] == tum_traj[1], "gt_* columns removed -> identical trajectory");
  CHECK(tum_traj[0] == tum_traj[2], "gt_* columns corrupted -> identical trajectory");

  std::printf("[4] zero distortion == --distortion 0,0,0,0,0\n");
  const int rc_z = Run(exe, base + "--distortion 0,0,0,0,0 --out '" + (tmp / "out_zero").string() + "'", tmp / "zero.log");
  CHECK(rc_z == 0 && t_orig == ReadFile(tmp / "out_zero" / "trajectory.txt"),
        "SLAM trajectory bitwise identical with explicit zero distortion");
  CHECK(ReadFile(tmp / "out_orig" / "landmarks.ply") == ReadFile(tmp / "out_zero" / "landmarks.ply"),
        "landmarks identical with explicit zero distortion");

  std::printf("[5] --no-ba --no-loop-closure\n");
  const int rc_nb = Run(exe, base + "--no-ba --no-loop-closure --out '" + (tmp / "out_noba").string() + "'", tmp / "noba.log");
  const std::string t_nb = ReadFile(tmp / "out_noba" / "trajectory.txt");
  const std::string sum = ReadFile(tmp / "out_noba" / "slam_summary.json");
  CHECK(rc_nb == 0 && std::count(t_nb.begin(), t_nb.end(), '\n') == 37, "runs and writes 36 poses");
  CHECK(sum.find("\"ba_runs\": 0,") != std::string::npos && sum.find("\"loop_candidates\": 0,") != std::string::npos &&
            sum.find("\"loops_accepted\": 0,") != std::string::npos,
        "no BA run and no loop candidate in slam_summary.json");
  {
    SlamParams p2;
    p2.enable_ba = false;
    p2.enable_loop_closure = false;
    const SlamResult r3 = RunSlam(frames, K, p2, nullptr);
    CHECK(r3.stats.ba_runs == 0 && r3.ba_log.empty() && r3.loop_log.empty() && r3.map.loop_edges.empty() &&
              r3.map.CheckConsistency(&why),
          "in-process: no BA, no loops, consistent map (%d keyframes)", r3.stats.keyframes);
  }
  // refuse writing into results/benchmarks
  const int rc_bench =
      Run(exe, base + "--frames 3 --out results/benchmarks/should_not_exist", tmp / "bench.log");
  CHECK(rc_bench == 2 && !fs::exists(repo / "results" / "benchmarks" / "should_not_exist"),
        "--out inside results/benchmarks refused (rc %d)", rc_bench);

  fs::remove_all(tmp);
  return scratch_test::Finish("test_slam_system");
}
