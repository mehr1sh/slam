#pragma once

// EVALUATION-ONLY point-cloud comparison (library scratch_cloud_eval, used by scratch_cloud_compare and tests;
// never linked into scratch_core / scratch_slam / scratch_recon).
//
//   accuracy     = distances A -> B (each point of A to its nearest point of B)
//   completeness = distances B -> A
//   Chamfer      = mean(A->B) + mean(B->A)   (also reported: 0.5 * (mean + mean))
//   precision(t) = fraction of A->B distances <= t;  recall(t) = fraction of B->A distances <= t;
//   F(t) = 2 P R / (P + R) (0 if P + R == 0).
// Nearest neighbours are EXACT: points are bucketed in a uniform grid of cell size c; the search visits cubic
// shells of cells at Chebyshev cell distance r = 0, 1, 2, ... around the query's cell. Every point outside the
// visited shells is at least r * c away, so the search stops as soon as best <= r * c (certified minimum), or
// when r * c > max_dist: then the distance is TRUNCATED to max_dist (if no point within max_dist was found)
// and counted. max_dist <= 0 means no truncation (search until certified).
// Percentiles: median = mean of the two middle values for even n; p90 = nearest rank (sorted[ceil(0.9 n) - 1]).

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace scratch::recon {

struct PlyData {
  std::vector<Eigen::Vector3d> vertices;
  std::vector<std::array<int, 3>> triangles;  // faces (polygons fan-triangulated)
};
// ASCII or binary_little_endian PLY; vertex x/y/z may be float or double (any other vertex properties are
// skipped by size); an optional "face" element with a list property is read as polygons. Throws std::runtime_error.
PlyData ReadPly(const std::string &path);

// N points uniformly by area on the triangles, std::mt19937_64(seed) with a portable [0,1) mapping (53 bits).
std::vector<Eigen::Vector3d> SampleMesh(const PlyData &mesh, size_t n, std::uint64_t seed);

// X' = s R X + t
struct Sim3 {
  double s = 1;
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  Eigen::Vector3d Apply(const Eigen::Vector3d &X) const { return s * (R * X) + t; }
};
// File: 16 numbers (4x4 row-major, last row 0 0 0 1; the 3x3 block is used as s*R with s = cbrt(det)) or
// "sim3 s qx qy qz qw tx ty tz". '#' comments allowed. Throws std::runtime_error.
Sim3 ReadTransform(const std::string &path);

struct Box {
  Eigen::Vector3d lo, hi;
  bool Contains(const Eigen::Vector3d &p) const {
    return (p.array() >= lo.array()).all() && (p.array() <= hi.array()).all();
  }
};

struct DistanceStats {
  size_t n = 0, truncated = 0;
  double mean = 0, median = 0, rmse = 0, p90 = 0, max = 0;
};
DistanceStats Summarise(std::vector<double> d, size_t truncated);

// Exact nearest-neighbour distance from each query to `points` (see header comment). cell <= 0: automatic.
// *truncated receives the number of truncated distances.
std::vector<double> NearestDistances(const std::vector<Eigen::Vector3d> &queries,
                                     const std::vector<Eigen::Vector3d> &points, double max_dist, double cell,
                                     size_t *truncated);

struct PRF {
  double threshold, precision, recall, fscore;
};
struct CompareResult {
  size_t n_a = 0, n_b = 0;
  DistanceStats accuracy, completeness;
  double chamfer_sum = 0, chamfer_half = 0;
  std::vector<PRF> prf;
  Box bbox_a, bbox_b;
  double voxel_size = 0;
  size_t voxels_a = 0, voxels_b = 0, voxels_both = 0;
  double voxel_iou = 0, voxel_b_covered_by_a = 0, voxel_a_in_b = 0;
};
CompareResult CompareClouds(const std::vector<Eigen::Vector3d> &A, const std::vector<Eigen::Vector3d> &B,
                            const std::vector<double> &thresholds, double max_dist, double voxel_size);
std::string ToJson(const CompareResult &r, const std::string &extra_fields_json);  // extra: "\"k\": v,\n" lines

}  // namespace scratch::recon
