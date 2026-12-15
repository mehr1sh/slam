// scratch_cloud_compare: EVALUATION-ONLY comparison of two point clouds (A = reconstruction, B = reference).
// Not part of any production library (links scratch_cloud_eval only).
//
// Usage:
//   scratch_cloud_compare --a A.ply (--b B.ply | --ref-mesh MESH.ply [--mesh-samples N=200000] [--mesh-seed S=1])
//                         [--transform-a FILE] [--transform-b FILE]   (4x4 row-major or 'sim3 s qx qy qz qw tx ty tz')
//                         [--crop xmin,ymin,zmin,xmax,ymax,zmax]      (applied after the transforms, to both clouds)
//                         [--max-dist M=0.1 (0 = none)] [--thresholds t1,t2,...=0.005,0.01,0.02,0.05]
//                         [--voxel M=0.01] [--out result.json]
//                         [--dump-distances PREFIX]  (writes PREFIX_a_to_b.f32 / PREFIX_b_to_a.f32: raw little-endian
//                                                     float32 NN distances in input order, for histograms)
// Prints the JSON (see slam/recon/cloud_compare.hpp for the definitions) and writes it to --out if given.

#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "slam/recon/cloud_compare.hpp"

using namespace scratch::recon;

namespace {

std::vector<double> ParseList(const std::string &s) {
  std::vector<double> v;
  std::stringstream ss(s);
  std::string c;
  while (std::getline(ss, c, ',')) v.push_back(std::stod(c));
  return v;
}
std::string Q(const std::string &s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}
int Usage() {
  std::cerr << "usage: scratch_cloud_compare --a A.ply (--b B.ply | --ref-mesh M.ply [--mesh-samples N] [--mesh-seed S])"
               " [--transform-a F] [--transform-b F] [--crop x0,y0,z0,x1,y1,z1] [--max-dist M] [--thresholds t,...]"
               " [--voxel M] [--out JSON]\n";
  return 2;
}

}  // namespace

int main(int argc, char **argv) {
  std::string a, b, mesh, ta, tb, crop, out, dump;
  size_t mesh_samples = 200000;
  unsigned long long seed = 1;
  double max_dist = 0.1, voxel = 0.01;
  std::vector<double> thr = {0.005, 0.01, 0.02, 0.05};
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string s = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(s + ": missing value");
        return argv[++i];
      };
      if (s == "--a") a = next();
      else if (s == "--b") b = next();
      else if (s == "--ref-mesh") mesh = next();
      else if (s == "--mesh-samples") mesh_samples = std::stoull(next());
      else if (s == "--mesh-seed") seed = std::stoull(next());
      else if (s == "--transform-a") ta = next();
      else if (s == "--transform-b") tb = next();
      else if (s == "--crop") crop = next();
      else if (s == "--max-dist") max_dist = std::stod(next());
      else if (s == "--thresholds") thr = ParseList(next());
      else if (s == "--voxel") voxel = std::stod(next());
      else if (s == "--out") out = next();
      else if (s == "--dump-distances") dump = next();
      else throw std::runtime_error("unknown argument " + s);
    }
    if (a.empty() || (b.empty() == mesh.empty())) return Usage();
    std::vector<Eigen::Vector3d> A = ReadPly(a).vertices, B;
    if (!mesh.empty()) {
      const PlyData m = ReadPly(mesh);
      if (m.triangles.empty()) throw std::runtime_error(mesh + ": no faces");
      B = SampleMesh(m, mesh_samples, seed);
    } else {
      B = ReadPly(b).vertices;
    }
    const size_t raw_a = A.size(), raw_b = B.size();
    if (!ta.empty()) { const Sim3 T = ReadTransform(ta); for (auto &p : A) p = T.Apply(p); }
    if (!tb.empty()) { const Sim3 T = ReadTransform(tb); for (auto &p : B) p = T.Apply(p); }
    if (!crop.empty()) {
      const std::vector<double> c = ParseList(crop);
      if (c.size() != 6) throw std::runtime_error("--crop: expected 6 numbers");
      const Box box{Eigen::Vector3d(c[0], c[1], c[2]), Eigen::Vector3d(c[3], c[4], c[5])};
      auto keep = [&](std::vector<Eigen::Vector3d> &X) {
        std::vector<Eigen::Vector3d> y;
        for (const auto &p : X)
          if (box.Contains(p)) y.push_back(p);
        X.swap(y);
      };
      keep(A), keep(B);
    }
    for (double t : thr)
      if (max_dist > 0 && t >= max_dist)
        std::cerr << "warning: threshold " << t << " >= max-dist " << max_dist << " (truncated distances count as "
                  << "max-dist)\n";
    const CompareResult r = CompareClouds(A, B, thr, max_dist, voxel);
    std::ostringstream ex;
    ex << "  \"a\": " << Q(a) << ",\n  \"b\": " << Q(mesh.empty() ? b : mesh) << ",\n  \"b_is_mesh_sample\": "
       << (mesh.empty() ? "false" : "true") << ",\n";
    if (!mesh.empty()) ex << "  \"mesh_samples\": " << mesh_samples << ",\n  \"mesh_seed\": " << seed << ",\n";
    ex << "  \"transform_a\": " << Q(ta) << ",\n  \"transform_b\": " << Q(tb) << ",\n  \"crop\": " << Q(crop)
       << ",\n  \"max_dist\": " << max_dist << ",\n  \"n_a_before_crop\": " << raw_a << ",\n  \"n_b_before_crop\": "
       << raw_b << ",\n";
    if (!dump.empty()) {
      auto write = [&](const std::vector<Eigen::Vector3d> &Q, const std::vector<Eigen::Vector3d> &P,
                       const std::string &path) {
        size_t tr = 0;
        const std::vector<double> d = NearestDistances(Q, P, max_dist, 0, &tr);
        std::ofstream f(path, std::ios::binary);
        for (double v : d) {
          const float x = float(v);
          f.write(reinterpret_cast<const char *>(&x), sizeof x);
        }
        if (!f) throw std::runtime_error("cannot write " + path);
      };
      write(A, B, dump + "_a_to_b.f32"), write(B, A, dump + "_b_to_a.f32");
    }
    const std::string js = ToJson(r, ex.str());
    std::cout << js;
    if (!out.empty()) {
      std::ofstream f(out);
      if (!(f << js)) throw std::runtime_error("cannot write " + out);
    }
  } catch (const std::exception &e) {
    std::cerr << "scratch_cloud_compare: " << e.what() << "\n";
    return 2;
  }
  return 0;
}
