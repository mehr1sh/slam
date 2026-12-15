// Evaluation-only cloud comparison (slam/recon/cloud_compare.hpp): exact distances on a shifted copy, against
// brute force, precision / recall / F at thresholds, truncation at max_dist, PLY reading (ascii and binary),
// transforms, mesh sampling determinism.

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <unistd.h>

#include "check.hpp"
#include "slam/recon/cloud_compare.hpp"

using namespace scratch::recon;

int main() {
  std::printf("1. shifted copy -> exact distances\n");
  std::vector<Eigen::Vector3d> A, B;
  for (int i = 0; i < 20; ++i)
    for (int j = 0; j < 20; ++j) A.emplace_back(0.1 * i, 0.1 * j, 0.0);
  for (const auto &p : A) B.push_back(p + Eigen::Vector3d(0, 0, 0.003));
  {
    const CompareResult r = CompareClouds(A, B, {0.002, 0.005}, 0.1, 0.05);
    CHECK(std::abs(r.accuracy.mean - 0.003) < 1e-12 && std::abs(r.accuracy.max - 0.003) < 1e-12 &&
              std::abs(r.completeness.median - 0.003) < 1e-12 && std::abs(r.completeness.rmse - 0.003) < 1e-12,
          "every distance is exactly 3 mm (mean %.12f)", r.accuracy.mean);
    CHECK(std::abs(r.chamfer_sum - 0.006) < 1e-12 && std::abs(r.chamfer_half - 0.003) < 1e-12, "Chamfer 6 mm (half 3 mm)");
    CHECK(r.prf[0].precision == 0 && r.prf[0].recall == 0 && r.prf[0].fscore == 0, "t = 2 mm: P = R = F = 0");
    CHECK(r.prf[1].precision == 1 && r.prf[1].recall == 1 && r.prf[1].fscore == 1, "t = 5 mm: P = R = F = 1");
    CHECK(r.accuracy.truncated == 0 && r.voxels_a == 400 && r.voxels_both == 400 && r.voxel_iou == 1,
          "no truncation; 400 occupied voxels, all shared");
  }

  std::printf("2. random clouds against brute force\n");
  {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> U(-1, 1);
    std::vector<Eigen::Vector3d> P, Q;
    for (int i = 0; i < 3000; ++i) P.emplace_back(U(rng), U(rng), 0.2 * U(rng));
    for (int i = 0; i < 500; ++i) Q.emplace_back(1.5 * U(rng), 1.5 * U(rng), U(rng));
    size_t tr = 0;
    const auto d = NearestDistances(Q, P, 0, 0, &tr);
    const auto d2 = NearestDistances(Q, P, 0, 0.05, &tr);  // small cells: many shells
    double maxerr = 0, maxerr2 = 0;
    for (size_t q = 0; q < Q.size(); ++q) {
      double best = 1e30;
      for (const auto &p : P) best = std::min(best, (p - Q[q]).norm());
      maxerr = std::max(maxerr, std::abs(best - d[q]));
      maxerr2 = std::max(maxerr2, std::abs(best - d2[q]));
    }
    CHECK(maxerr == 0 && maxerr2 == 0 && tr == 0, "grid search equals brute force exactly (auto cell and 5 cm cells)");
  }

  std::printf("3. truncation at max_dist\n");
  {
    std::vector<Eigen::Vector3d> Bf = B;
    for (int k = 0; k < 10; ++k) Bf.push_back(Eigen::Vector3d(5 + k, 0, 0));  // 10 far outliers in B
    const CompareResult r = CompareClouds(A, Bf, {0.005}, 0.1, 0);
    CHECK(r.completeness.truncated == 10 && std::abs(r.completeness.max - 0.1) < 1e-15,
          "10 far points truncated to max_dist (%zu)", r.completeness.truncated);
    const double mean = (400 * 0.003 + 10 * 0.1) / 410;
    CHECK(std::abs(r.completeness.mean - mean) < 1e-12 && std::abs(r.prf[0].recall - 400.0 / 410) < 1e-12,
          "truncated distances enter the mean as max_dist; recall 400/410");
    CHECK(r.accuracy.truncated == 0, "A -> B not truncated");
    size_t tr = 0;
    const auto d = NearestDistances({Eigen::Vector3d(0, 0, 0)}, {Eigen::Vector3d(0.2, 0, 0)}, 0.1, 0, &tr);
    CHECK(tr == 1 && d[0] == 0.1, "a single point beyond max_dist is truncated");
    const auto e = NearestDistances({Eigen::Vector3d(0, 0, 0)}, {Eigen::Vector3d(0.2, 0, 0)}, 0, 0, &tr);
    CHECK(tr == 0 && std::abs(e[0] - 0.2) < 1e-15, "max_dist 0: no truncation");
  }

  const auto dir = std::filesystem::temp_directory_path() / ("scratch_cc_test_" + std::to_string(getpid()));
  std::filesystem::create_directories(dir);
  std::printf("4. PLY reading, transforms\n");
  {
    {
      std::ofstream f(dir / "a.ply");
      f << "ply\nformat ascii 1.0\ncomment x\nelement vertex 3\nproperty double x\nproperty double y\nproperty double z\n"
           "property uchar red\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
           "0 0 0 1\n1 0 0 2\n0 1 0 3\n3 0 1 2\n";
    }
    {
      std::ofstream f(dir / "b.ply", std::ios::binary);
      f << "ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty uchar r\n"
           "property float y\nproperty float z\nend_header\n";
      const float v[6] = {1.5f, 2.5f, 3.5f, -1, -2, -3};
      const unsigned char c = 9;
      f.write(reinterpret_cast<const char *>(&v[0]), 4), f.write(reinterpret_cast<const char *>(&c), 1);
      f.write(reinterpret_cast<const char *>(&v[1]), 8);
      f.write(reinterpret_cast<const char *>(&v[3]), 4), f.write(reinterpret_cast<const char *>(&c), 1);
      f.write(reinterpret_cast<const char *>(&v[4]), 8);
    }
    const PlyData a = ReadPly((dir / "a.ply").string()), b = ReadPly((dir / "b.ply").string());
    CHECK(a.vertices.size() == 3 && a.triangles.size() == 1 && a.vertices[1] == Eigen::Vector3d(1, 0, 0),
          "ascii PLY with double xyz and a face");
    CHECK(b.vertices.size() == 2 && b.vertices[0] == Eigen::Vector3d(1.5, 2.5, 3.5) &&
              b.vertices[1] == Eigen::Vector3d(-1, -2, -3),
          "binary_little_endian PLY with float xyz and an interleaved uchar");
    {
      std::ofstream f(dir / "t1.txt");
      f << "# rotate 90 deg about z, scale 2, shift\nsim3 2 0 0 0.7071067811865476 0.7071067811865476 1 2 3\n";
    }
    {
      std::ofstream f(dir / "t2.txt");
      f << "0 -2 0 1\n2 0 0 2\n0 0 2 3\n0 0 0 1\n";
    }
    const Sim3 T1 = ReadTransform((dir / "t1.txt").string()), T2 = ReadTransform((dir / "t2.txt").string());
    const Eigen::Vector3d x(1, 0, 0);
    CHECK((T1.Apply(x) - Eigen::Vector3d(1, 4, 3)).norm() < 1e-12, "sim3: 2 Rz(90) (1,0,0) + (1,2,3) = (1,4,3)");
    CHECK((T2.Apply(x) - T1.Apply(x)).norm() < 1e-12 && std::abs(T2.s - 2) < 1e-12, "4x4 equivalent, scale 2");
  }

  std::printf("5. mesh sampling\n");
  {
    PlyData m;
    m.vertices = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {3, 0, 1}, {0, 1, 1}};
    m.triangles = {{0, 1, 2}, {0, 2, 3}, {4, 5, 6}};  // areas 0.5, 0.5, 1.5
    const auto s1 = SampleMesh(m, 20000, 42), s2 = SampleMesh(m, 20000, 42), s3 = SampleMesh(m, 20000, 43);
    CHECK(s1 == s2 && s1 != s3, "same seed -> identical samples; different seed -> different");
    size_t top = 0;
    bool inside = true;
    for (const auto &p : s1) {
      if (p.z() > 0.5) {
        ++top;
        inside = inside && p.x() >= -1e-12 && p.y() >= -1e-12 && p.x() / 3 + p.y() <= 1 + 1e-12;
      } else {
        inside = inside && p.x() >= -1e-12 && p.x() <= 1 + 1e-12 && p.y() >= -1e-12 && p.y() <= 1 + 1e-12;
      }
    }
    const double frac = double(top) / s1.size();
    CHECK(std::abs(frac - 0.6) < 0.015 && inside, "area-proportional (top triangle %.3f, expected 0.6); all on faces",
          frac);
  }
  std::filesystem::remove_all(dir);
  return scratch_test::Finish("test_cloud_compare");
}
