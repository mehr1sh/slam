#pragma once

// Dense RGB-D reconstruction by voxel point fusion (implemented in src/recon/dense_fusion.cpp).
//
// SEPARATE MODULE (library scratch_recon). It consumes images and ALREADY-ESTIMATED poses; it is never called by
// tracking / pose estimation and never feeds anything back into them.
//
// Conventions (same as the SLAM design contract):
//   * Twc is camera-to-world: X_w = R X_c + t.
//   * Pixel (u, v) of the depth image stores the depth at that integer RAW (distorted) pixel; TUM depth is
//     registered 1:1 to the raw RGB grid, so colour is read at the same raw pixel. The 3D point uses the
//     UNDISTORTED pixel ray: (uu, vu) = UndistortPixel((u, v), K) (exact copy when K has no distortion),
//     X_c = ((uu - cx) / fx * z, (vu - cy) / fy * z, z), z = raw value / depth_scale.
//
// Method: voxel point fusion with support filtering (not a TSDF). Why: a TSDF needs truncation/ray-casting and a
// surface extractor (marching cubes) to produce output, and its result depends on the truncation band and on
// carving free space, which with drifting estimated poses tends to erode thin structure; it is more code to get
// right. The point fusion keeps every measurement's 3D location, averages it per voxel, and filters outliers by
// multi-view SUPPORT, which is all that the evaluation (point-cloud accuracy / completeness) needs.
//   Cell of a world point X: floor(X / voxel_size) per axis (three int64).
//   Per frame: every accepted pixel is put in a per-frame staging cell; at the end of the frame each touched
//   cell receives ONE sample from this frame = the plain mean of the frame's pixels in that cell (position and
//   colour), with weight w = 1 / sigma_z(z_mean)^2, sigma_z = 0.0012 z^2 (quadratic Kinect-style axial noise
//   model; inverse-variance weighting), or w = 1 (Weighting::kUniform). So a frame that sees a voxel with many
//   pixels cannot outvote other frames, and one frame alone can never satisfy min_frames_per_voxel >= 2.
//   Per voxel: sum(w X), sum(colour) (unweighted), sum(w), n_frames (distinct frames), last_frame (a frame id
//   integrated twice is rejected as a duplicate).
//   Output: voxels with n_frames >= min_frames_per_voxel; point = sum(w X) / sum(w), colour = mean colour
//   (rounded), sorted by cell key (lexicographic x, y, z) -> deterministic.
// Pixel rejection reasons (counted): depth 0 (invalid), outside [depth_min_m, depth_max_m], depth edge (3x3
// neighbourhood has a zero or a range > depth_edge_m; image-border pixels count as edge; disabled when
// depth_edge_m <= 0), undistortion not converged.

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

#include "common.hpp"
#include "png.hpp"
#include "projection.hpp"

namespace scratch::recon {

enum class Weighting { kInverseVariance, kUniform };

struct FusionOptions {
  double voxel_size_m = 0.01;
  double depth_min_m = 0.3, depth_max_m = 3.0;
  int frame_stride = 1;  // use frames 0, s, 2s, ... of the input list
  int pixel_stride = 1;  // use pixels with u % s == 0 and v % s == 0
  double depth_edge_m = 0.02;
  int min_frames_per_voxel = 2;
  Weighting weighting = Weighting::kInverseVariance;
  double depth_scale = 5000.0;  // depth PNG value = metres * depth_scale
};

struct FusionStats {
  long long frames_input = 0, frames_used = 0, frames_skipped_stride = 0, frames_duplicate = 0;
  long long pixels_considered = 0, pixels_fused = 0;
  long long rejected_invalid_depth = 0, rejected_out_of_range = 0, rejected_depth_edge = 0,
            rejected_undistort = 0;
  long long frame_samples = 0;  // (frame, voxel) samples added
  long long voxels_before_filter = 0, voxels_after_filter = 0;
  double seconds = 0;
  // estimate: voxel hash map (entries * (sizeof(Voxel) + key + ~2 pointers bucket/node overhead)) + largest
  // per-frame staging map + ray table + output vector
  double peak_memory_bytes_estimate = 0;
};

struct FusedPoint {
  Eigen::Vector3f position;
  std::array<std::uint8_t, 3> rgb;
  std::uint32_t n_frames;
};

struct CellKey {
  std::int64_t x, y, z;
  bool operator==(const CellKey &o) const { return x == o.x && y == o.y && z == o.z; }
  bool operator<(const CellKey &o) const { return x != o.x ? x < o.x : (y != o.y ? y < o.y : z < o.z); }
};
struct CellKeyHash {
  size_t operator()(const CellKey &k) const;
};
CellKey CellOf(const Eigen::Vector3d &Xw, double voxel_size);

// Camera point of raw pixel (u, v) with depth z (metres) along the undistorted ray (see conventions above).
// Returns false if undistortion did not converge.
bool BackProjectPixel(int u, int v, double z, const Intrinsics &K, Eigen::Vector3d *Xc);
// X_w = Twc.R X_c + Twc.t
inline Eigen::Vector3d CameraToWorld(const Pose &Twc, const Eigen::Vector3d &Xc) { return Twc.R * Xc + Twc.t; }

class VoxelFusion {
 public:
  VoxelFusion(const Intrinsics &K, const FusionOptions &opt);
  // Integrates one frame (rgb: 8-bit, >= 3 channels, same size as depth; depth: 16-bit, 1 channel) at pose Twc.
  // frame_id identifies the frame for per-frame dedupe (integrating the same id again is rejected: false).
  // Throws std::invalid_argument on bad image formats.
  bool Integrate(const PngImage &rgb, const PngImage &depth, const Pose &Twc, int frame_id);
  std::vector<FusedPoint> Extract();  // support filter, sorted by cell key; fills stats voxels_* fields
  const FusionStats &stats() const { return stats_; }
  FusionStats &stats() { return stats_; }

 private:
  struct Voxel {
    Eigen::Vector3d wsum_pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d sum_rgb = Eigen::Vector3d::Zero();
    double wsum = 0;
    std::uint32_t n_frames = 0;
    int last_frame = -1;
  };
  struct Stage {
    Eigen::Vector3d sum_pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d sum_rgb = Eigen::Vector3d::Zero();
    double sum_z = 0;
    int n = 0;
  };
  void BuildRays(int width, int height);
  Intrinsics K_;
  FusionOptions opt_;
  FusionStats stats_;
  std::unordered_map<CellKey, Voxel, CellKeyHash> voxels_;
  std::vector<int> seen_frames_;  // sorted
  int ray_w_ = -1, ray_h_ = -1;
  std::vector<Eigen::Vector2d> rays_;  // normalised undistorted (x/z, y/z) per raw pixel
  std::vector<std::uint8_t> ray_ok_;
  size_t max_stage_ = 0;
};

// One input frame for FuseSequence.
struct FusionInputFrame {
  int frame_id = 0;
  double timestamp = 0;
  std::string rgb_path, depth_path;
  Pose Twc;
};
// Loads (LoadRgbdFiles) and integrates every frame_stride-th frame, then extracts. Throws std::runtime_error on
// an unreadable frame.
std::vector<FusedPoint> FuseSequence(const std::vector<FusionInputFrame> &frames, const Intrinsics &K,
                                     const FusionOptions &opt, FusionStats *stats);

// binary_little_endian PLY: x y z (float), red green blue (uchar), n_frames (uint). Each comment line is written
// as "comment <text>". Throws std::runtime_error if the file cannot be written.
void WriteDensePly(const std::string &path, const std::vector<FusedPoint> &points,
                   const std::vector<std::string> &comments);

// TUM trajectory "timestamp tx ty tz qx qy qz qw" (T_wc; '#' lines skipped), sorted by timestamp on return.
// Throws std::runtime_error on a malformed line.
std::vector<std::pair<double, Pose>> ReadTumTrajectory(const std::string &path);
// Index of the pose whose timestamp is nearest to t if |dt| <= tol, else -1 (traj sorted by timestamp).
int AssociatePose(const std::vector<std::pair<double, Pose>> &traj, double t, double tol = 1e-4);

}  // namespace scratch::recon
