// Dense RGB-D voxel point fusion (see slam/recon/dense_fusion.hpp).

#include "slam/recon/dense_fusion.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "frontend.hpp"

namespace scratch::recon {

size_t CellKeyHash::operator()(const CellKey &k) const {
  std::uint64_t h = std::uint64_t(k.x) * 0x9E3779B97F4A7C15ull;
  h ^= std::uint64_t(k.y) * 0xC2B2AE3D27D4EB4Full + (h << 6) + (h >> 2);
  h ^= std::uint64_t(k.z) * 0x165667B19E3779F9ull + (h << 6) + (h >> 2);
  return size_t(h);
}

CellKey CellOf(const Eigen::Vector3d &X, double vs) {
  return CellKey{std::int64_t(std::floor(X.x() / vs)), std::int64_t(std::floor(X.y() / vs)),
                 std::int64_t(std::floor(X.z() / vs))};
}

bool BackProjectPixel(int u, int v, double z, const Intrinsics &K, Eigen::Vector3d *Xc) {
  Eigen::Vector2d uv(u, v);
  if (K.HasDistortion()) {
    bool conv = true;
    uv = UndistortPixel(uv, K, &conv);
    if (!conv || !uv.allFinite()) return false;
  }
  *Xc = Eigen::Vector3d((uv.x() - K.cx) / K.fx * z, (uv.y() - K.cy) / K.fy * z, z);
  return true;
}

VoxelFusion::VoxelFusion(const Intrinsics &K, const FusionOptions &opt) : K_(K), opt_(opt) {
  if (!(opt.voxel_size_m > 0)) throw std::invalid_argument("VoxelFusion: voxel_size_m must be > 0");
  if (opt.pixel_stride < 1 || opt.frame_stride < 1) throw std::invalid_argument("VoxelFusion: strides must be >= 1");
  if (!(opt.depth_scale > 0)) throw std::invalid_argument("VoxelFusion: depth_scale must be > 0");
}

void VoxelFusion::BuildRays(int w, int h) {
  if (w == ray_w_ && h == ray_h_) return;
  ray_w_ = w, ray_h_ = h;
  rays_.assign(size_t(w) * h, Eigen::Vector2d::Zero());
  ray_ok_.assign(size_t(w) * h, 0);
  for (int v = 0; v < h; ++v)
    for (int u = 0; u < w; ++u) {
      Eigen::Vector3d X;
      if (BackProjectPixel(u, v, 1.0, K_, &X)) {
        rays_[size_t(v) * w + u] = X.head<2>();
        ray_ok_[size_t(v) * w + u] = 1;
      }
    }
}

bool VoxelFusion::Integrate(const PngImage &rgb, const PngImage &depth, const Pose &Twc, int frame_id) {
  if (depth.bit_depth != 16 || depth.channels != 1) throw std::invalid_argument("VoxelFusion: depth must be 16-bit, 1 channel");
  if (rgb.bit_depth != 8 || rgb.channels < 3) throw std::invalid_argument("VoxelFusion: rgb must be 8-bit, >= 3 channels");
  if (rgb.width != depth.width || rgb.height != depth.height)
    throw std::invalid_argument("VoxelFusion: rgb and depth sizes differ");
  ++stats_.frames_input;
  auto it = std::lower_bound(seen_frames_.begin(), seen_frames_.end(), frame_id);
  if (it != seen_frames_.end() && *it == frame_id) {
    ++stats_.frames_duplicate;
    return false;
  }
  seen_frames_.insert(it, frame_id);
  ++stats_.frames_used;
  const int W = depth.width, H = depth.height;
  BuildRays(W, H);
  const double vs = opt_.voxel_size_m, sc = opt_.depth_scale;
  auto D = [&](int u, int v) { return depth.samples[size_t(v) * W + u]; };
  std::unordered_map<CellKey, Stage, CellKeyHash> stage;
  std::vector<CellKey> order;  // first-touch order (deterministic; the per-voxel sums do not depend on it anyway)
  for (int v = 0; v < H; v += opt_.pixel_stride)
    for (int u = 0; u < W; u += opt_.pixel_stride) {
      ++stats_.pixels_considered;
      const std::uint16_t raw = D(u, v);
      if (raw == 0) {
        ++stats_.rejected_invalid_depth;
        continue;
      }
      const double z = raw / sc;
      if (z < opt_.depth_min_m || z > opt_.depth_max_m) {
        ++stats_.rejected_out_of_range;
        continue;
      }
      if (opt_.depth_edge_m > 0) {
        bool edge = u < 1 || v < 1 || u >= W - 1 || v >= H - 1;
        if (!edge) {
          std::uint16_t lo = 0xFFFF, hi = 0;
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              const std::uint16_t d = D(u + dx, v + dy);
              lo = std::min(lo, d), hi = std::max(hi, d);
            }
          edge = lo == 0 || (hi - lo) / sc > opt_.depth_edge_m;
        }
        if (edge) {
          ++stats_.rejected_depth_edge;
          continue;
        }
      }
      const size_t p = size_t(v) * W + u;
      if (!ray_ok_[p]) {
        ++stats_.rejected_undistort;
        continue;
      }
      const Eigen::Vector3d Xw = CameraToWorld(Twc, Eigen::Vector3d(rays_[p].x() * z, rays_[p].y() * z, z));
      const CellKey key = CellOf(Xw, vs);
      auto [sit, inserted] = stage.try_emplace(key);
      if (inserted) order.push_back(key);
      Stage &s = sit->second;
      s.sum_pos += Xw;
      const size_t o = p * size_t(rgb.channels);
      s.sum_rgb += Eigen::Vector3d(rgb.samples[o], rgb.samples[o + 1], rgb.samples[o + 2]);
      s.sum_z += z;
      ++s.n;
      ++stats_.pixels_fused;
    }
  max_stage_ = std::max(max_stage_, stage.size());
  for (const CellKey &key : order) {
    const Stage &s = stage.at(key);
    const double zm = s.sum_z / s.n;
    double w = 1.0;
    if (opt_.weighting == Weighting::kInverseVariance) {
      const double sigma = 0.0012 * zm * zm;
      w = 1.0 / (sigma * sigma);
    }
    Voxel &vx = voxels_[key];
    if (vx.last_frame == frame_id) continue;  // cannot happen (staged per frame); kept as an invariant guard
    vx.wsum_pos += w * (s.sum_pos / s.n);
    vx.sum_rgb += s.sum_rgb / s.n;
    vx.wsum += w;
    ++vx.n_frames;
    vx.last_frame = frame_id;
    ++stats_.frame_samples;
  }
  return true;
}

std::vector<FusedPoint> VoxelFusion::Extract() {
  std::vector<std::pair<CellKey, const Voxel *>> keep;
  for (const auto &[k, v] : voxels_)
    if (int(v.n_frames) >= opt_.min_frames_per_voxel) keep.emplace_back(k, &v);
  std::sort(keep.begin(), keep.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  std::vector<FusedPoint> out;
  out.reserve(keep.size());
  for (const auto &[k, v] : keep) {
    FusedPoint p;
    p.position = (v->wsum_pos / v->wsum).cast<float>();
    for (int c = 0; c < 3; ++c)
      p.rgb[size_t(c)] = std::uint8_t(std::clamp(std::lround(v->sum_rgb[c] / v->n_frames), 0L, 255L));
    p.n_frames = v->n_frames;
    out.push_back(p);
  }
  stats_.voxels_before_filter = (long long)voxels_.size();
  stats_.voxels_after_filter = (long long)out.size();
  const double node = sizeof(CellKey) + sizeof(Voxel) + 2 * sizeof(void *);
  const double est = voxels_.size() * node + voxels_.bucket_count() * sizeof(void *) +
                     max_stage_ * (sizeof(CellKey) * 2 + sizeof(Stage) + 3 * sizeof(void *)) +
                     rays_.size() * (sizeof(Eigen::Vector2d) + 1) + out.size() * sizeof(FusedPoint) +
                     keep.size() * sizeof(keep[0]);
  stats_.peak_memory_bytes_estimate = std::max(stats_.peak_memory_bytes_estimate, est);
  return out;
}

std::vector<FusedPoint> FuseSequence(const std::vector<FusionInputFrame> &frames, const Intrinsics &K,
                                     const FusionOptions &opt, FusionStats *stats) {
  const auto t0 = std::chrono::steady_clock::now();
  VoxelFusion fusion(K, opt);
  long long skipped = 0;
  for (size_t i = 0; i < frames.size(); ++i) {
    if (i % size_t(opt.frame_stride) != 0) {
      ++skipped;
      continue;
    }
    RgbdFrame f;
    std::string err;
    if (!LoadRgbdFiles(frames[i].rgb_path, frames[i].depth_path, f, &err))
      throw std::runtime_error("FuseSequence: frame " + std::to_string(frames[i].frame_id) + ": " + err);
    fusion.Integrate(f.rgb, f.depth, frames[i].Twc, frames[i].frame_id);
  }
  std::vector<FusedPoint> out = fusion.Extract();
  if (stats) {
    *stats = fusion.stats();
    stats->frames_skipped_stride = skipped;
    stats->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  return out;
}

void WriteDensePly(const std::string &path, const std::vector<FusedPoint> &points,
                   const std::vector<std::string> &comments) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f << "ply\nformat binary_little_endian 1.0\n";
  for (const std::string &c : comments) {
    std::string s = c;
    std::replace(s.begin(), s.end(), '\n', ' ');
    f << "comment " << s << "\n";
  }
  f << "element vertex " << points.size()
    << "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
       "property uchar blue\nproperty uint n_frames\nend_header\n";
  const std::uint16_t probe = 1;
  const bool little = *reinterpret_cast<const std::uint8_t *>(&probe) == 1;
  auto put = [&](const void *p, size_t n) {
    char b[8];
    std::memcpy(b, p, n);
    if (!little) std::reverse(b, b + n);
    f.write(b, std::streamsize(n));
  };
  for (const FusedPoint &p : points) {
    for (int c = 0; c < 3; ++c) put(&p.position[c], 4);
    f.write(reinterpret_cast<const char *>(p.rgb.data()), 3);
    put(&p.n_frames, 4);
  }
  if (!f) throw std::runtime_error("error writing " + path);
}

std::vector<std::pair<double, Pose>> ReadTumTrajectory(const std::string &path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<std::pair<double, Pose>> out;
  std::string line;
  int n = 0;
  while (std::getline(f, line)) {
    ++n;
    const size_t s = line.find_first_not_of(" \t\r");
    if (s == std::string::npos || line[s] == '#') continue;
    std::istringstream is(line);
    double ts, tx, ty, tz, qx, qy, qz, qw;
    if (!(is >> ts >> tx >> ty >> tz >> qx >> qy >> qz >> qw))
      throw std::runtime_error(path + ":" + std::to_string(n) + ": expected 'ts tx ty tz qx qy qz qw'");
    const double qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    if (!(qn > 0) || !std::isfinite(qn)) throw std::runtime_error(path + ":" + std::to_string(n) + ": bad quaternion");
    Pose T;
    T.R = QuatToR(qx / qn, qy / qn, qz / qn, qw / qn);
    T.t = Eigen::Vector3d(tx, ty, tz);
    out.emplace_back(ts, T);
  }
  std::stable_sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  return out;
}

int AssociatePose(const std::vector<std::pair<double, Pose>> &traj, double t, double tol) {
  auto it = std::lower_bound(traj.begin(), traj.end(), t, [](const auto &a, double v) { return a.first < v; });
  int best = -1;
  double bd = tol;
  for (auto c : {it, it == traj.begin() ? traj.end() : it - 1}) {
    if (c == traj.end()) continue;
    const double d = std::abs(c->first - t);
    if (d <= bd + 1e-12 && (best < 0 || d < bd)) best = int(c - traj.begin()), bd = d;
  }
  return best;
}

}  // namespace scratch::recon
