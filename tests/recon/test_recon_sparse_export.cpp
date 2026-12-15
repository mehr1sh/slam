// Sparse reconstruction export (WriteSparseReconstruction, slam/slam/slam_output.hpp): sparse_landmarks.ply ids /
// colours / observation counts consistent with the Map; observations.csv, cameras.csv, cameras.ply; Map colour
// validation; PrepareSlamFrame samples the colour at the raw truncated keypoint pixel.

#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <unistd.h>

#include "check.hpp"
#include "refine.hpp"
#include "slam/slam/slam_output.hpp"
#include "slam/slam/tracking.hpp"

using namespace scratch;

namespace {
Keyframe MakeKf(int n, int frame, const Pose &Twc) {
  Keyframe k;
  k.frame_index = frame;
  k.timestamp = frame * 0.5;
  k.Twc = Twc;
  k.features.keypoints.resize(n);
  k.features.descriptors.resize(n);
  for (int i = 0; i < n; ++i) {
    k.features.keypoints[size_t(i)].x = float(10 + i);
    k.features.keypoints[size_t(i)].y = float(20 + i);
    k.uv.emplace_back(10.25 + i, 20.5 + i);
    k.depth.push_back(1.0 + 0.1 * i);
    k.colour.push_back({std::uint8_t(frame), std::uint8_t(i), std::uint8_t(200 + i)});
  }
  return k;
}
std::vector<std::string> Lines(const std::filesystem::path &p) {
  std::ifstream f(p);
  std::vector<std::string> v;
  std::string l;
  while (std::getline(f, l)) v.push_back(l);
  return v;
}
}  // namespace

int main() {
  std::printf("1. Map validates the colour vector\n");
  {
    Map m;
    Keyframe k = MakeKf(4, 0, Pose{});
    k.colour.resize(3);
    bool threw = false;
    try {
      m.AddKeyframe(k);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw, "colour size != keypoints rejected");
    Keyframe e = MakeKf(4, 0, Pose{});
    e.colour.clear();
    CHECK(m.AddKeyframe(e) == 0, "empty colour accepted");
  }

  std::printf("2. sparse export consistent with the Map\n");
  Map m;
  m.AddKeyframe(MakeKf(5, 0, Pose{}));
  m.AddKeyframe(MakeKf(5, 7, Pose{ExpSO3(Eigen::Vector3d(0, 0.1, 0)), Eigen::Vector3d(0.3, 0, 0)}));
  features::BriefDescriptor d;
  const LandmarkId a = m.AddLandmark(Eigen::Vector3d(0.1, 0.2, 1.5), 0, d, 0);
  const LandmarkId b = m.AddLandmark(Eigen::Vector3d(-0.1, 0.0, 2.0), 1, d, 7);  // ref kf 1
  const LandmarkId c = m.AddLandmark(Eigen::Vector3d(0.0, 0.0, 3.0), 0, d, 0);   // will be bad
  m.AddObservation(a, 0, 1), m.AddObservation(a, 1, 3);
  m.AddObservation(b, 0, 2), m.AddObservation(b, 1, 4);
  m.AddObservation(c, 0, 0);
  m.MarkLandmarkBad(c);
  const LandmarkId e = m.AddLandmark(Eigen::Vector3d(1, 1, 1), 1, d, 7);
  m.AddObservation(e, 1, 0);
  std::string why;
  CHECK(m.CheckConsistency(&why), "map consistent %s", why.c_str());
  const auto dir = std::filesystem::temp_directory_path() / ("scratch_sparse_test_" + std::to_string(getpid()));
  WriteSparseReconstruction(m, dir);
  const auto ply = Lines(dir / "sparse_landmarks.ply");
  size_t h = 0;
  while (h < ply.size() && ply[h] != "end_header") ++h;
  CHECK(std::find(ply.begin(), ply.end(), "element vertex 3") != ply.end(), "3 good landmarks in the header");
  CHECK(ply.size() == h + 4, "3 vertex rows");
  const char *expect[3] = {"0.100000 0.200000 1.500000 0 1 201 0 2",     // a: ref kf 0, kp 1 -> colour (0,1,201)
                           "-0.100000 0.000000 2.000000 7 4 204 1 2",    // b: ref kf 1 (frame 7), kp 4
                           "1.000000 1.000000 1.000000 7 0 200 3 1"};    // e: id 3, bad id 2 skipped
  for (int i = 0; i < 3 && h + 1 + i < ply.size(); ++i)
    CHECK(ply[h + 1 + size_t(i)] == expect[i], "row %d: '%s'", i, ply[h + 1 + size_t(i)].c_str());
  const auto obs = Lines(dir / "observations.csv");
  CHECK(obs.size() == 6 && obs[0] == "landmark_id,keyframe_id,frame_index,keypoint,u_undist,v_undist,depth_m",
        "observations.csv: header + 5 observations");
  CHECK(obs.size() > 2 && obs[1] == "0,0,0,1,11.2500,21.5000,1.100000" && obs[2] == "0,1,7,3,13.2500,23.5000,1.300000",
        "observation rows carry undistorted uv and depth");
  const auto cams = Lines(dir / "cameras.csv");
  CHECK(cams.size() == 3 && cams[1].rfind("0,0,0.000000,0.000000000,0.000000000,0.000000000,", 0) == 0 &&
            cams[2].rfind("1,7,3.500000,0.300000000,", 0) == 0,
        "cameras.csv: one row per keyframe with T_wc");
  const auto cply = Lines(dir / "cameras.ply");
  CHECK(cply.size() >= 2 && cply[cply.size() - 1] == "0.300000 0.000000 0.000000 1 7", "cameras.ply camera centres");
  std::string first;
  {
    std::ifstream f(dir / "sparse_landmarks.ply");
    first.assign(std::istreambuf_iterator<char>(f), {});
  }
  WriteSparseReconstruction(m, dir);
  {
    std::ifstream f(dir / "sparse_landmarks.ply");
    CHECK(first == std::string(std::istreambuf_iterator<char>(f), {}), "deterministic (byte-identical rewrite)");
  }
  std::filesystem::remove_all(dir);

  std::printf("3. PrepareSlamFrame samples the colour at the raw truncated keypoint pixel\n");
  {
    const auto repo = scratch_test::Repo();
    RgbdFrame fr;
    std::string err;
    CHECK(LoadRgbdFrame((repo / "data" / "synthetic_bunny").string(), 0, fr, &err), "Bunny frame 0 loads %s", err.c_str());
    PipelineParams pp;
    ApplyImprovedDefaults(pp);
    const SlamFrame f = PrepareSlamFrame(0, 0, fr, Intrinsics{520.9, 521, 325.1, 249.7}, pp);
    int bad = 0;
    for (size_t k = 0; k < f.features.keypoints.size(); ++k) {
      const int x = int(f.features.keypoints[k].x), y = int(f.features.keypoints[k].y);
      const size_t o = (size_t(y) * fr.rgb.width + x) * size_t(fr.rgb.channels);
      bad += !(f.colour[k][0] == fr.rgb.samples[o] && f.colour[k][1] == fr.rgb.samples[o + 1] &&
               f.colour[k][2] == fr.rgb.samples[o + 2]);
    }
    CHECK(f.colour.size() == f.features.keypoints.size() && !f.colour.empty() && bad == 0,
          "%zu keypoints, colour = samples[0..2] at (int x, int y) (%d mismatches)", f.colour.size(), bad);
  }
  return scratch_test::Finish("test_recon_sparse_export");
}
