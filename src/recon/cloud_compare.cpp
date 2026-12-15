// Evaluation-only point-cloud comparison (see slam/recon/cloud_compare.hpp).

#include "slam/recon/cloud_compare.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include <Eigen/Geometry>

namespace scratch::recon {

namespace {

using Key = std::array<std::int64_t, 3>;
struct KeyHash {
  size_t operator()(const Key &k) const {
    std::uint64_t h = std::uint64_t(k[0]) * 0x9E3779B97F4A7C15ull;
    h ^= std::uint64_t(k[1]) * 0xC2B2AE3D27D4EB4Full + (h << 6) + (h >> 2);
    h ^= std::uint64_t(k[2]) * 0x165667B19E3779F9ull + (h << 6) + (h >> 2);
    return size_t(h);
  }
};
Key KeyOf(const Eigen::Vector3d &p, double c) {
  return {std::int64_t(std::floor(p.x() / c)), std::int64_t(std::floor(p.y() / c)), std::int64_t(std::floor(p.z() / c))};
}

int TypeSize(const std::string &t) {
  if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
  if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
  if (t == "int" || t == "uint" || t == "float" || t == "int32" || t == "uint32" || t == "float32") return 4;
  if (t == "double" || t == "float64") return 8;
  throw std::runtime_error("PLY: unsupported type " + t);
}
double ReadBin(const char *p, const std::string &t) {
  if (t == "float" || t == "float32") { float v; std::memcpy(&v, p, 4); return v; }
  if (t == "double" || t == "float64") { double v; std::memcpy(&v, p, 8); return v; }
  if (t == "char" || t == "int8") return double(*reinterpret_cast<const std::int8_t *>(p));
  if (t == "uchar" || t == "uint8") return double(*reinterpret_cast<const std::uint8_t *>(p));
  if (t == "short" || t == "int16") { std::int16_t v; std::memcpy(&v, p, 2); return v; }
  if (t == "ushort" || t == "uint16") { std::uint16_t v; std::memcpy(&v, p, 2); return v; }
  if (t == "int" || t == "int32") { std::int32_t v; std::memcpy(&v, p, 4); return v; }
  std::uint32_t v; std::memcpy(&v, p, 4); return v;
}

struct Prop {
  std::string name, type, count_type;  // count_type non-empty: list
};
struct Element {
  std::string name;
  size_t count = 0;
  std::vector<Prop> props;
};

std::string Fmt(double v) {
  if (!std::isfinite(v)) return "null";
  char b[64];
  std::snprintf(b, sizeof(b), "%.9g", v);
  return b;
}

}  // namespace

PlyData ReadPly(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::string line;
  std::getline(f, line);
  if (line.rfind("ply", 0) != 0) throw std::runtime_error(path + ": not a PLY file");
  std::string format;
  std::vector<Element> els;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::istringstream is(line);
    std::string w;
    is >> w;
    if (w == "format") is >> format;
    else if (w == "element") { Element e; is >> e.name >> e.count; els.push_back(e); }
    else if (w == "property") {
      if (els.empty()) throw std::runtime_error(path + ": property before element");
      Prop p;
      std::string t;
      is >> t;
      if (t == "list") is >> p.count_type >> p.type >> p.name;
      else p.type = t, is >> p.name;
      els.back().props.push_back(p);
    } else if (w == "end_header") break;
  }
  const bool ascii = format == "ascii";
  if (!ascii && format != "binary_little_endian") throw std::runtime_error(path + ": unsupported PLY format " + format);
  const std::uint16_t probe = 1;
  if (!ascii && *reinterpret_cast<const std::uint8_t *>(&probe) != 1)
    throw std::runtime_error("ReadPly: big-endian host not supported");
  PlyData out;
  for (const Element &e : els) {
    const bool is_vertex = e.name == "vertex", is_face = e.name == "face";
    int ix = -1, iy = -1, iz = -1, ilist = -1;
    for (int k = 0; k < int(e.props.size()); ++k) {
      if (e.props[k].name == "x") ix = k;
      if (e.props[k].name == "y") iy = k;
      if (e.props[k].name == "z") iz = k;
      if (!e.props[k].count_type.empty() && (e.props[k].name == "vertex_indices" || e.props[k].name == "vertex_index"))
        ilist = k;
    }
    if (is_vertex && (ix < 0 || iy < 0 || iz < 0)) throw std::runtime_error(path + ": vertex without x/y/z");
    for (size_t i = 0; i < e.count; ++i) {
      std::vector<double> vals(e.props.size(), 0.0);
      std::vector<long long> poly;
      std::istringstream is;
      if (ascii) {
        if (!std::getline(f, line)) throw std::runtime_error(path + ": truncated");
        is.str(line);
      }
      for (int k = 0; k < int(e.props.size()); ++k) {
        const Prop &p = e.props[size_t(k)];
        if (p.count_type.empty()) {
          if (ascii) { if (!(is >> vals[size_t(k)])) throw std::runtime_error(path + ": bad ascii row"); }
          else {
            char b[8];
            const int s = TypeSize(p.type);
            if (!f.read(b, s)) throw std::runtime_error(path + ": truncated");
            vals[size_t(k)] = ReadBin(b, p.type);
          }
        } else {
          double cnt;
          char b[8];
          if (ascii) { if (!(is >> cnt)) throw std::runtime_error(path + ": bad ascii row"); }
          else {
            if (!f.read(b, TypeSize(p.count_type))) throw std::runtime_error(path + ": truncated");
            cnt = ReadBin(b, p.count_type);
          }
          for (long long j = 0; j < (long long)cnt; ++j) {
            double v;
            if (ascii) { if (!(is >> v)) throw std::runtime_error(path + ": bad ascii row"); }
            else {
              if (!f.read(b, TypeSize(p.type))) throw std::runtime_error(path + ": truncated");
              v = ReadBin(b, p.type);
            }
            if (k == ilist) poly.push_back((long long)v);
          }
        }
      }
      if (is_vertex) out.vertices.emplace_back(vals[size_t(ix)], vals[size_t(iy)], vals[size_t(iz)]);
      if (is_face)
        for (size_t j = 2; j < poly.size(); ++j)
          out.triangles.push_back({int(poly[0]), int(poly[j - 1]), int(poly[j])});
    }
  }
  for (const auto &t : out.triangles)
    for (int v : t)
      if (v < 0 || size_t(v) >= out.vertices.size()) throw std::runtime_error(path + ": face index out of range");
  return out;
}

std::vector<Eigen::Vector3d> SampleMesh(const PlyData &m, size_t n, std::uint64_t seed) {
  std::vector<double> cum;
  cum.reserve(m.triangles.size());
  double total = 0;
  for (const auto &t : m.triangles) {
    const Eigen::Vector3d &a = m.vertices[size_t(t[0])], &b = m.vertices[size_t(t[1])], &c = m.vertices[size_t(t[2])];
    total += 0.5 * (b - a).cross(c - a).norm();
    cum.push_back(total);
  }
  std::vector<Eigen::Vector3d> out;
  if (!(total > 0) || n == 0) return out;
  std::mt19937_64 rng(seed);
  auto U = [&] { return double(rng() >> 11) * (1.0 / 9007199254740992.0); };  // [0, 1), 53 bits
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const double r = U() * total;
    size_t k = size_t(std::upper_bound(cum.begin(), cum.end(), r) - cum.begin());
    if (k >= cum.size()) k = cum.size() - 1;
    const auto &t = m.triangles[k];
    double u = U(), v = U();
    if (u + v > 1) u = 1 - u, v = 1 - v;
    const Eigen::Vector3d &a = m.vertices[size_t(t[0])], &b = m.vertices[size_t(t[1])], &c = m.vertices[size_t(t[2])];
    out.push_back(a + u * (b - a) + v * (c - a));
  }
  return out;
}

Sim3 ReadTransform(const std::string &path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<std::string> tok;
  std::string line, w;
  while (std::getline(f, line)) {
    const size_t h = line.find('#');
    if (h != std::string::npos) line.resize(h);
    std::istringstream is(line);
    while (is >> w) tok.push_back(w);
  }
  Sim3 T;
  auto num = [&](size_t i) {
    try { return std::stod(tok.at(i)); } catch (...) { throw std::runtime_error(path + ": bad number"); }
  };
  if (!tok.empty() && tok[0] == "sim3") {
    if (tok.size() != 9) throw std::runtime_error(path + ": expected 'sim3 s qx qy qz qw tx ty tz'");
    T.s = num(1);
    Eigen::Quaterniond q(num(5), num(2), num(3), num(4));
    if (!(q.norm() > 0)) throw std::runtime_error(path + ": zero quaternion");
    T.R = q.normalized().toRotationMatrix();
    T.t = Eigen::Vector3d(num(6), num(7), num(8));
  } else {
    if (tok.size() != 16) throw std::runtime_error(path + ": expected 16 numbers (4x4) or a sim3 line");
    Eigen::Matrix4d M;
    for (int i = 0; i < 16; ++i) M(i / 4, i % 4) = num(size_t(i));
    if (std::abs(M(3, 0)) + std::abs(M(3, 1)) + std::abs(M(3, 2)) + std::abs(M(3, 3) - 1) > 1e-9)
      throw std::runtime_error(path + ": last row must be 0 0 0 1");
    const Eigen::Matrix3d A = M.topLeftCorner<3, 3>();
    const double det = A.determinant();
    if (!(det > 0)) throw std::runtime_error(path + ": 3x3 block must have positive determinant");
    T.s = std::cbrt(det);
    T.R = A / T.s;
    T.t = M.topRightCorner<3, 1>();
  }
  return T;
}

DistanceStats Summarise(std::vector<double> d, size_t truncated) {
  DistanceStats s;
  s.n = d.size();
  s.truncated = truncated;
  if (d.empty()) {
    s.mean = s.median = s.rmse = s.p90 = s.max = std::numeric_limits<double>::quiet_NaN();
    return s;
  }
  std::sort(d.begin(), d.end());
  double sum = 0, sq = 0;
  for (double v : d) sum += v, sq += v * v;
  const size_t n = d.size();
  s.mean = sum / n;
  s.rmse = std::sqrt(sq / n);
  s.median = n % 2 ? d[n / 2] : 0.5 * (d[n / 2 - 1] + d[n / 2]);
  s.p90 = d[size_t(std::ceil(0.9 * n)) - 1];
  s.max = d.back();
  return s;
}

std::vector<double> NearestDistances(const std::vector<Eigen::Vector3d> &Q, const std::vector<Eigen::Vector3d> &P,
                                     double max_dist, double cell, size_t *truncated) {
  std::vector<double> out(Q.size(), std::numeric_limits<double>::infinity());
  size_t trunc = 0;
  if (P.empty()) {
    if (max_dist > 0) std::fill(out.begin(), out.end(), max_dist), trunc = Q.size();
    if (truncated) *truncated = trunc;
    return out;
  }
  Eigen::Vector3d lo = P[0], hi = P[0];
  for (const auto &p : P) lo = lo.cwiseMin(p), hi = hi.cwiseMax(p);
  if (!(cell > 0)) {
    const Eigen::Vector3d ext = (hi - lo).cwiseMax(1e-9);
    // about 2 points per occupied cell for a surface-like cloud: c ~ extent / sqrt(N / 2) along the two largest axes
    double a = ext.maxCoeff(), b = ext.sum() - ext.maxCoeff() - ext.minCoeff();
    cell = std::sqrt(a * std::max(b, 1e-9) / std::max<double>(1, double(P.size()) / 2));
    if (max_dist > 0) cell = std::max(cell, max_dist / 32);
    cell = std::max(cell, 1e-6);
  }
  std::vector<std::pair<Key, size_t>> order(P.size());
  for (size_t i = 0; i < P.size(); ++i) order[i] = {KeyOf(P[i], cell), i};
  std::sort(order.begin(), order.end());
  std::unordered_map<Key, std::pair<size_t, size_t>, KeyHash> grid;
  for (size_t i = 0; i < order.size();) {
    size_t j = i;
    while (j < order.size() && order[j].first == order[i].first) ++j;
    grid[order[i].first] = {i, j};
    i = j;
  }
  const Key kmin = KeyOf(lo, cell), kmax = KeyOf(hi, cell);
  for (size_t q = 0; q < Q.size(); ++q) {
    const Eigen::Vector3d &x = Q[q];
    const Key k = KeyOf(x, cell);
    std::int64_t rmax = 0;
    for (int a = 0; a < 3; ++a) rmax = std::max({rmax, kmax[size_t(a)] - k[size_t(a)], k[size_t(a)] - kmin[size_t(a)]});
    double best2 = std::numeric_limits<double>::infinity();
    for (std::int64_t r = 0; r <= rmax; ++r) {
      // shell cells (Chebyshev distance r), clamped to the occupied grid's bounding box
      const std::int64_t x0 = std::max(-r, kmin[0] - k[0]), x1 = std::min(r, kmax[0] - k[0]);
      const std::int64_t y0 = std::max(-r, kmin[1] - k[1]), y1 = std::min(r, kmax[1] - k[1]);
      const std::int64_t z0 = std::max(-r, kmin[2] - k[2]), z1 = std::min(r, kmax[2] - k[2]);
      auto visit = [&](std::int64_t dx, std::int64_t dy, std::int64_t dz) {
        auto it = grid.find(Key{k[0] + dx, k[1] + dy, k[2] + dz});
        if (it == grid.end()) return;
        for (size_t j = it->second.first; j < it->second.second; ++j)
          best2 = std::min(best2, (P[order[j].second] - x).squaredNorm());
      };
      for (std::int64_t dx = x0; dx <= x1; ++dx)
        for (std::int64_t dy = y0; dy <= y1; ++dy) {
          if (std::abs(dx) == r || std::abs(dy) == r) {
            for (std::int64_t dz = z0; dz <= z1; ++dz) visit(dx, dy, dz);
          } else {
            if (-r >= z0) visit(dx, dy, -r);
            if (r != 0 && r <= z1) visit(dx, dy, r);
          }
        }
      // every unvisited point lies outside the cube of cells k +- r: farther than the query's distance to the
      // cube's boundary (>= r * cell)
      double bound = std::numeric_limits<double>::infinity();
      for (int a = 0; a < 3; ++a) {
        const double lo_face = double(k[size_t(a)] - r) * cell, hi_face = double(k[size_t(a)] + r + 1) * cell;
        bound = std::min({bound, x[a] - lo_face, hi_face - x[a]});
      }
      bound = std::max(bound - 1e-9 * cell, 0.0);  // guard against floor() rounding at cell faces
      if (best2 <= bound * bound) break;
      if (max_dist > 0 && bound >= max_dist) break;  // nothing within max_dist remains unvisited
    }
    double d = std::sqrt(best2);
    if (max_dist > 0 && !(d <= max_dist)) d = max_dist, ++trunc;
    out[q] = d;
  }
  if (truncated) *truncated = trunc;
  return out;
}

CompareResult CompareClouds(const std::vector<Eigen::Vector3d> &A, const std::vector<Eigen::Vector3d> &B,
                            const std::vector<double> &thresholds, double max_dist, double voxel_size) {
  CompareResult r;
  r.n_a = A.size(), r.n_b = B.size();
  size_t ta = 0, tb = 0;
  const std::vector<double> dab = NearestDistances(A, B, max_dist, 0, &ta);
  const std::vector<double> dba = NearestDistances(B, A, max_dist, 0, &tb);
  r.accuracy = Summarise(dab, ta);
  r.completeness = Summarise(dba, tb);
  r.chamfer_sum = r.accuracy.mean + r.completeness.mean;
  r.chamfer_half = 0.5 * r.chamfer_sum;
  for (double t : thresholds) {
    PRF p{t, 0, 0, 0};
    for (double d : dab) p.precision += d <= t;
    for (double d : dba) p.recall += d <= t;
    p.precision = dab.empty() ? 0 : p.precision / dab.size();
    p.recall = dba.empty() ? 0 : p.recall / dba.size();
    p.fscore = p.precision + p.recall > 0 ? 2 * p.precision * p.recall / (p.precision + p.recall) : 0;
    r.prf.push_back(p);
  }
  auto bbox = [](const std::vector<Eigen::Vector3d> &X) {
    Box b{Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN()),
          Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN())};
    if (X.empty()) return b;
    b.lo = b.hi = X[0];
    for (const auto &p : X) b.lo = b.lo.cwiseMin(p), b.hi = b.hi.cwiseMax(p);
    return b;
  };
  r.bbox_a = bbox(A), r.bbox_b = bbox(B);
  r.voxel_size = voxel_size;
  if (voxel_size > 0) {
    auto vox = [&](const std::vector<Eigen::Vector3d> &X) {
      std::vector<Key> v;
      v.reserve(X.size());
      for (const auto &p : X) v.push_back(KeyOf(p, voxel_size));
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
      return v;
    };
    const std::vector<Key> va = vox(A), vb = vox(B);
    std::vector<Key> both;
    std::set_intersection(va.begin(), va.end(), vb.begin(), vb.end(), std::back_inserter(both));
    r.voxels_a = va.size(), r.voxels_b = vb.size(), r.voxels_both = both.size();
    const size_t uni = va.size() + vb.size() - both.size();
    r.voxel_iou = uni ? double(both.size()) / uni : 0;
    r.voxel_b_covered_by_a = vb.empty() ? 0 : double(both.size()) / vb.size();
    r.voxel_a_in_b = va.empty() ? 0 : double(both.size()) / va.size();
  }
  return r;
}

std::string ToJson(const CompareResult &r, const std::string &extra) {
  std::ostringstream o;
  auto ds = [&](const char *name, const DistanceStats &s) {
    o << "  \"" << name << "\": {\"n\": " << s.n << ", \"truncated\": " << s.truncated << ", \"mean\": " << Fmt(s.mean)
      << ", \"median\": " << Fmt(s.median) << ", \"rmse\": " << Fmt(s.rmse) << ", \"p90\": " << Fmt(s.p90)
      << ", \"max\": " << Fmt(s.max) << "},\n";
  };
  auto box = [&](const Box &b) {
    return "{\"min\": [" + Fmt(b.lo.x()) + ", " + Fmt(b.lo.y()) + ", " + Fmt(b.lo.z()) + "], \"max\": [" +
           Fmt(b.hi.x()) + ", " + Fmt(b.hi.y()) + ", " + Fmt(b.hi.z()) + "]}";
  };
  o << "{\n" << extra;
  o << "  \"n_a\": " << r.n_a << ",\n  \"n_b\": " << r.n_b << ",\n";
  ds("accuracy_a_to_b", r.accuracy);
  ds("completeness_b_to_a", r.completeness);
  o << "  \"chamfer_sum_of_means\": " << Fmt(r.chamfer_sum) << ",\n  \"chamfer_half_sum_of_means\": "
    << Fmt(r.chamfer_half) << ",\n  \"prf\": [";
  for (size_t i = 0; i < r.prf.size(); ++i)
    o << (i ? ", " : "") << "{\"threshold\": " << Fmt(r.prf[i].threshold) << ", \"precision\": "
      << Fmt(r.prf[i].precision) << ", \"recall\": " << Fmt(r.prf[i].recall) << ", \"fscore\": "
      << Fmt(r.prf[i].fscore) << "}";
  o << "],\n  \"bbox_a\": " << box(r.bbox_a) << ",\n  \"bbox_b\": " << box(r.bbox_b) << ",\n";
  o << "  \"coverage\": {\"voxel_size\": " << Fmt(r.voxel_size) << ", \"voxels_a\": " << r.voxels_a
    << ", \"voxels_b\": " << r.voxels_b << ", \"voxels_both\": " << r.voxels_both << ", \"iou\": " << Fmt(r.voxel_iou)
    << ", \"b_covered_by_a\": " << Fmt(r.voxel_b_covered_by_a) << ", \"a_in_b\": " << Fmt(r.voxel_a_in_b) << "}\n}\n";
  return o.str();
}

}  // namespace scratch::recon
