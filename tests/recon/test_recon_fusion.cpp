// Dense RGB-D voxel fusion (slam/recon/dense_fusion.hpp): transforms, back-projection (with and without lens
// distortion, raw-pixel depth lookup), colour association, voxel fusion (averaging, per-frame dedupe, support
// filter), pixel rejection counts, deterministic PLY export, trajectory association.

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <tuple>
#include <unistd.h>

#include "check.hpp"
#include "refine.hpp"
#include "slam/recon/dense_fusion.hpp"

using namespace scratch;
using namespace scratch::recon;

namespace {

PngImage Depth(int w, int h, double z) {
  PngImage d;
  d.width = w, d.height = h, d.channels = 1, d.bit_depth = 16;
  d.samples.assign(size_t(w) * h, std::uint16_t(std::lround(z * 5000)));
  return d;
}
PngImage Rgb(int w, int h) {
  PngImage c;
  c.width = w, c.height = h, c.channels = 3, c.bit_depth = 8;
  c.samples.assign(size_t(w) * h * 3, 0);
  for (int v = 0; v < h; ++v)
    for (int u = 0; u < w; ++u) {
      const size_t o = (size_t(v) * w + u) * 3;
      c.samples[o] = std::uint16_t(u * 4 % 256), c.samples[o + 1] = std::uint16_t(v * 4 % 256), c.samples[o + 2] = 77;
    }
  return c;
}
void SetDepth(PngImage &d, int u, int v, double z) { d.samples[size_t(v) * d.width + u] = std::uint16_t(std::lround(z * 5000)); }
void SetRgb(PngImage &c, int u, int v, int r, int g, int b) {
  const size_t o = (size_t(v) * c.width + u) * 3;
  c.samples[o] = std::uint16_t(r), c.samples[o + 1] = std::uint16_t(g), c.samples[o + 2] = std::uint16_t(b);
}
std::string Slurp(const std::filesystem::path &p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), {});
}

}  // namespace

int main() {
  const Intrinsics K{50, 50, 32, 24};
  Intrinsics Kd = K;
  Kd.k1 = 0.08, Kd.k2 = -0.03, Kd.p1 = 0.001, Kd.p2 = -0.0015, Kd.k3 = 0.01;

  std::printf("1. coordinate transforms (T_wc camera -> world)\n");
  {
    Pose Twc{ExpSO3(Eigen::Vector3d(0, 0, M_PI / 2)), Eigen::Vector3d(1, 2, 3)};
    const Eigen::Vector3d Xw = CameraToWorld(Twc, Eigen::Vector3d(1, 0, 2));
    CHECK((Xw - Eigen::Vector3d(1, 3, 5)).norm() < 1e-12, "Rz(90) (1,0,2) + (1,2,3) = (1,3,5)");
    const CellKey c = CellOf(Eigen::Vector3d(-0.001, 0.0, 0.0199), 0.01);
    CHECK(c.x == -1 && c.y == 0 && c.z == 1, "cell index = floor(x / voxel) (negative -> -1)");
  }

  std::printf("2. depth back-projection\n");
  {
    Eigen::Vector3d X;
    CHECK(BackProjectPixel(42, 14, 2.0, K, &X) && (X - Eigen::Vector3d(0.4, -0.4, 2.0)).norm() < 1e-12,
          "pinhole: ((u-cx)/fx z, (v-cy)/fy z, z)");
    double maxerr = 0, maxdiff = 0;
    for (int v = 0; v < 48; v += 7)
      for (int u = 0; u < 64; u += 9) {
        Eigen::Vector3d Xd, Xp;
        if (!BackProjectPixel(u, v, 1.5, Kd, &Xd)) continue;
        BackProjectPixel(u, v, 1.5, K, &Xp);
        const Eigen::Vector2d raw = projectPointDistorted(Xd, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), Kd);
        maxerr = std::max(maxerr, (raw - Eigen::Vector2d(u, v)).norm());
        maxdiff = std::max(maxdiff, (Xd - Xp).norm());
        CHECK(std::abs(Xd.z() - 1.5) < 1e-15, "distorted (%d,%d): z equals the raw depth", u, v);
      }
    CHECK(maxerr < 1e-6, "distorted: re-projecting the point through the lens gives back the raw pixel (max %.2e px)",
          maxerr);
    CHECK(maxdiff > 1e-3, "distorted ray differs from the pinhole ray (max %.4f m)", maxdiff);
    // raw-pixel depth lookup inside the fusion: only raw pixel (50, 40) has depth (and colour 10,20,30)
    PngImage D = Depth(64, 48, 0), C = Rgb(64, 48);
    SetDepth(D, 50, 40, 1.2);
    SetRgb(C, 50, 40, 10, 20, 30);
    FusionOptions o;
    o.min_frames_per_voxel = 1, o.depth_edge_m = 0, o.voxel_size_m = 0.001;
    VoxelFusion f(Kd, o);
    const Pose Twc{ExpSO3(Eigen::Vector3d(0.1, -0.2, 0.3)), Eigen::Vector3d(0.5, 0, -1)};
    f.Integrate(C, D, Twc, 0);
    const auto P = f.Extract();
    Eigen::Vector3d Xc;
    BackProjectPixel(50, 40, 1.2, Kd, &Xc);
    const Eigen::Vector3d Xw = Twc.R * Xc + Twc.t;
    CHECK(P.size() == 1 && (P[0].position.cast<double>() - Xw).norm() < 1e-6,
          "single raw pixel -> one world point on the undistorted ray at the raw depth");
    CHECK(P.size() == 1 && P[0].rgb[0] == 10 && P[0].rgb[1] == 20 && P[0].rgb[2] == 30, "colour read at the same raw pixel");
  }

  std::printf("3. colour association (synthetic RGB pattern)\n");
  {
    FusionOptions o;
    o.min_frames_per_voxel = 1, o.voxel_size_m = 0.001, o.depth_edge_m = 0;
    VoxelFusion f(K, o);
    f.Integrate(Rgb(64, 48), Depth(64, 48, 1.0), Pose{}, 0);
    const auto P = f.Extract();
    int bad = 0;
    for (const FusedPoint &p : P) {
      const Eigen::Vector2d uv = projectPoint(p.position.cast<double>(), Eigen::Matrix3d::Identity(),
                                              Eigen::Vector3d::Zero(), K);
      const int u = int(std::lround(uv.x())), v = int(std::lround(uv.y()));
      bad += !(p.rgb[0] == u * 4 % 256 && p.rgb[1] == v * 4 % 256 && p.rgb[2] == 77);
    }
    CHECK(P.size() == 64 * 48 && bad == 0, "every pixel -> own voxel; colour = pattern at its pixel (%zu points, %d bad)",
          P.size(), bad);
  }

  std::printf("4. voxel fusion: one point per voxel, averaging, per-frame dedupe, support filter\n");
  {
    FusionOptions o;  // defaults: voxel 0.01, min_frames 2, inverse-variance weights
    o.depth_edge_m = 0;
    {
      VoxelFusion f(K, o);
      CHECK(f.Integrate(Rgb(64, 48), Depth(64, 48, 1.0), Pose{}, 0), "frame 0 integrated");
      CHECK(!f.Integrate(Rgb(64, 48), Depth(64, 48, 1.0), Pose{}, 0), "frame 0 again rejected as duplicate");
      const auto P = f.Extract();
      CHECK(P.empty() && f.stats().voxels_before_filter > 0 && f.stats().frames_duplicate == 1,
            "one frame (even integrated twice) never satisfies min_frames=2 (%lld voxels, 0 kept)",
            f.stats().voxels_before_filter);
    }
    {
      VoxelFusion f(K, o);
      f.Integrate(Rgb(64, 48), Depth(64, 48, 1.0), Pose{}, 0);
      f.Integrate(Rgb(64, 48), Depth(64, 48, 1.0), Pose{}, 1);
      const auto P = f.Extract();
      std::set<std::tuple<long, long, long>> cells;
      bool all2 = true, onplane = true;
      for (const auto &p : P) {
        const CellKey c = CellOf(p.position.cast<double>(), 0.01);
        cells.insert({c.x, c.y, c.z});
        all2 = all2 && p.n_frames == 2;
        onplane = onplane && std::abs(p.position.z() - 1.0f) < 1e-6f;
      }
      CHECK(!P.empty() && cells.size() == P.size() && long(P.size()) == f.stats().voxels_before_filter,
            "two frames seeing the same plane -> one point per voxel (%zu)", P.size());
      CHECK(all2 && onplane, "every voxel supported by 2 distinct frames; points on the plane z = 1");
    }
    // averaging: one pixel per frame, same raw pixel, different depths / colours
    for (int wmode = 0; wmode < 2; ++wmode) {
      FusionOptions a;
      a.depth_edge_m = 0, a.voxel_size_m = 0.05;
      a.weighting = wmode ? Weighting::kUniform : Weighting::kInverseVariance;
      VoxelFusion f(K, a);
      PngImage D1 = Depth(64, 48, 0), D2 = Depth(64, 48, 0), C1 = Rgb(64, 48), C2 = Rgb(64, 48);
      SetDepth(D1, 32, 24, 1.000), SetRgb(C1, 32, 24, 10, 100, 200);
      SetDepth(D2, 32, 24, 1.004), SetRgb(C2, 32, 24, 20, 110, 101);
      // frame 1 also has a second pixel in the same voxel: its sample is the MEAN of its two pixels
      SetDepth(D2, 33, 24, 1.004), SetRgb(C2, 33, 24, 40, 110, 101);
      f.Integrate(C1, D1, Pose{}, 0);
      f.Integrate(C2, D2, Pose{}, 1);
      const auto P = f.Extract();
      const Eigen::Vector3d p1(0, 0, 1.0), p2(0.5 * (0 + 1.0 / 50 * 1.004), 0, 1.004);
      double w1 = 1, w2 = 1;
      if (!wmode) w1 = 1 / std::pow(0.0012 * 1.0, 2), w2 = 1 / std::pow(0.0012 * 1.004 * 1.004, 2);
      const Eigen::Vector3d expect = (w1 * p1 + w2 * p2) / (w1 + w2);
      CHECK(P.size() == 1 && P[0].n_frames == 2 && (P[0].position.cast<double>() - expect).norm() < 1e-6,
            "%s weights: position = weighted mean of the per-frame means (err %.2e)", wmode ? "uniform" : "1/sigma_z^2",
            P.size() == 1 ? (P[0].position.cast<double>() - expect).norm() : -1.0);
      // colours: frame 0 (10,100,200); frame 1 mean (30,110,101) -> (20,105,150.5 -> 151)
      CHECK(P.size() == 1 && P[0].rgb[0] == 20 && P[0].rgb[1] == 105 && P[0].rgb[2] == 151,
            "colour = mean of per-frame mean colours (%d,%d,%d)", P.empty() ? -1 : P[0].rgb[0], P.empty() ? -1 : P[0].rgb[1],
            P.empty() ? -1 : P[0].rgb[2]);
    }
  }

  std::printf("5. pixel rejection: invalid depth, out of range, depth edge\n");
  {
    FusionOptions o;
    o.min_frames_per_voxel = 1;  // depth_edge_m 0.02, range [0.3, 3]
    VoxelFusion f(Intrinsics{10, 10, 5, 5}, o);
    PngImage D = Depth(10, 10, 1.0);
    SetDepth(D, 5, 5, 0.0);  // invalid; its 8 neighbours become edge pixels (a zero in the 3x3)
    SetDepth(D, 2, 2, 0.1);  // out of range; its 8 neighbours see a 0.9 m step
    f.Integrate(Rgb(10, 10), D, Pose{}, 0);
    const FusionStats &s = f.stats();
    CHECK(s.pixels_considered == 100 && s.rejected_invalid_depth == 1 && s.rejected_out_of_range == 1,
          "considered 100, invalid 1, out of range 1 (got %lld, %lld, %lld)", s.pixels_considered,
          s.rejected_invalid_depth, s.rejected_out_of_range);
    CHECK(s.rejected_depth_edge == 36 + 8 + 8 && s.pixels_fused == 100 - 2 - 52,
          "depth edge 52 (36 border + 8 + 8), fused 46 (got %lld, %lld)", s.rejected_depth_edge, s.pixels_fused);
    FusionOptions far = o;
    far.depth_max_m = 0.9;
    VoxelFusion g(Intrinsics{10, 10, 5, 5}, far);
    g.Integrate(Rgb(10, 10), Depth(10, 10, 1.0), Pose{}, 0);
    CHECK(g.stats().rejected_out_of_range == 100 && g.Extract().empty(), "depth > depth_max rejected");
    FusionOptions st = o;
    st.pixel_stride = 2, st.depth_edge_m = 0;
    VoxelFusion h(Intrinsics{10, 10, 5, 5}, st);
    h.Integrate(Rgb(10, 10), Depth(10, 10, 1.0), Pose{}, 0);
    CHECK(h.stats().pixels_considered == 25, "pixel stride 2 -> 25 of 100 pixels");
  }

  std::printf("6. deterministic export\n");
  {
    const auto dir = std::filesystem::temp_directory_path() / ("scratch_recon_test_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    std::string bytes[2];
    for (int r = 0; r < 2; ++r) {
      FusionOptions o;
      VoxelFusion f(Kd, o);
      for (int k = 0; k < 3; ++k)
        f.Integrate(Rgb(64, 48), Depth(64, 48, 1.0 + 0.01 * k),
                    Pose{ExpSO3(Eigen::Vector3d(0, 0.02 * k, 0)), Eigen::Vector3d(0.01 * k, 0, 0)}, k);
      const auto P = f.Extract();
      const auto p = dir / ("dense" + std::to_string(r) + ".ply");
      WriteDensePly(p.string(), P, {"test"});
      bytes[r] = Slurp(p);
      if (r == 0) CHECK(!P.empty(), "%zu fused points", P.size());
    }
    CHECK(!bytes[0].empty() && bytes[0] == bytes[1], "two runs give byte-identical PLYs (%zu bytes)", bytes[0].size());
    CHECK(bytes[0].find("format binary_little_endian 1.0\ncomment test\n") != std::string::npos &&
              bytes[0].find("property uint n_frames\nend_header\n") != std::string::npos,
          "binary_little_endian header with x y z / red green blue / n_frames");
    const size_t hdr = bytes[0].find("end_header\n") + 11;
    CHECK((bytes[0].size() - hdr) % 19 == 0, "19 bytes per vertex");
    std::filesystem::remove_all(dir);
  }

  std::printf("7. trajectory association\n");
  {
    std::vector<std::pair<double, Pose>> traj = {{1.0, Pose{}}, {2.0, Pose{}}, {2.00005, Pose{}}};
    CHECK(AssociatePose(traj, 1.00009) == 0 && AssociatePose(traj, 1.0002) == -1, "tolerance 1e-4 s");
    CHECK(AssociatePose(traj, 2.00004) == 2 && AssociatePose(traj, 1.99999) == 1, "nearest timestamp wins");
  }
  return scratch_test::Finish("test_recon_fusion");
}
