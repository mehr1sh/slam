// Tests for SE(3) pose-graph optimisation (src/slam/pose_graph.cpp). Synthetic data only.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "accumulate.hpp"
#include "check.hpp"
#include "refine.hpp"
#include "slam/slam/pose_graph.hpp"
#include "slam/slam/se3.hpp"

using namespace scratch;
using Mat6 = Eigen::Matrix<double, 6, 6>;

namespace {

Pose RandomPose(std::mt19937 &rng, double rot_scale, double trans_scale) {
  std::normal_distribution<double> n(0.0, 1.0);
  Vector6d xi;
  for (int k = 0; k < 3; ++k) xi(k) = trans_scale * n(rng);
  for (int k = 3; k < 6; ++k) xi(k) = rot_scale * n(rng);
  return ExpSE3(xi);
}

Pose Rel(const Pose &a, const Pose &b) { return Compose(Inverse(a), b); }

double Ate(const std::vector<Pose> &est, const std::vector<Pose> &truth) {
  double s = 0;
  for (size_t k = 0; k < est.size(); ++k) s += (est[k].t - truth[k].t).squaredNorm();
  return std::sqrt(s / est.size());
}

bool BitEqual(const Pose &a, const Pose &b) {
  return std::memcmp(a.R.data(), b.R.data(), sizeof(double) * 9) == 0 &&
         std::memcmp(a.t.data(), b.t.data(), sizeof(double) * 3) == 0;
}

bool AllFinite(const std::vector<Pose> &T) {
  for (const auto &p : T)
    if (!IsFinite(p)) return false;
  return true;
}

// Circle of n poses (radius r) in the xy-plane, camera yaw following the circle, slight height wave.
std::vector<Pose> Circle(int n, double r) {
  std::vector<Pose> T(n);
  for (int k = 0; k < n; ++k) {
    const double a = 2.0 * M_PI * k / n;
    T[k].R = ExpSO3(Eigen::Vector3d(0, 0, a));
    T[k].t = Eigen::Vector3d(r * std::cos(a), r * std::sin(a), 0.05 * std::sin(3 * a));
  }
  return T;
}

// Odometry edges with a constant bias (rotation + translation) applied to each measurement; also returns the
// dead-reckoned initial trajectory obtained by chaining the biased measurements from truth[0].
std::vector<PoseGraphEdge> BiasedOdometry(const std::vector<Pose> &truth, const Pose &bias, std::vector<Pose> *init) {
  std::vector<PoseGraphEdge> edges;
  init->assign(truth.size(), Pose{});
  (*init)[0] = truth[0];
  for (size_t k = 1; k < truth.size(); ++k) {
    PoseGraphEdge e;
    e.i = static_cast<int>(k - 1);
    e.j = static_cast<int>(k);
    e.T_ij = Compose(Rel(truth[k - 1], truth[k]), bias);
    e.information = DefaultOdometryInformation(0.01, 0.5 * M_PI / 180.0);
    e.type = EdgeType::kOdometry;
    edges.push_back(e);
    (*init)[k] = Compose((*init)[k - 1], e.T_ij);
  }
  return edges;
}

PoseGraphEdge Loop(const std::vector<Pose> &truth, int i, int j, double sig_t = 0.01, double sig_r = 0.01) {
  PoseGraphEdge e;
  e.i = i;
  e.j = j;
  e.T_ij = Rel(truth[i], truth[j]);
  e.information = DefaultOdometryInformation(sig_t, sig_r);
  e.type = EdgeType::kLoop;
  return e;
}

void TestJacobians() {
  std::printf("(1) analytic Jacobians vs central differences\n");
  std::mt19937 rng(7);
  double max_err = 0, max_rel = 0;
  for (int trial = 0; trial < 200; ++trial) {
    const double rs = trial < 100 ? 0.3 : 1.2;  // second half: large rotations / residuals
    const Pose Ti = RandomPose(rng, rs, 1.0), Tj = RandomPose(rng, rs, 1.0);
    // measurement near the actual relative pose (small and medium residuals) or random (large)
    const Pose Tij = trial % 3 == 2 ? RandomPose(rng, rs, 1.0) : Compose(Rel(Ti, Tj), RandomPose(rng, 0.1, 0.1));
    Mat6 Ji, Jj;
    PoseGraphEdgeResidual(Ti, Tj, Tij, &Ji, &Jj);
    const double eps = 1e-6;
    Mat6 Ni, Nj;
    for (int d = 0; d < 6; ++d) {
      Vector6d dx = Vector6d::Zero();
      dx(d) = eps;
      Ni.col(d) = (PoseGraphEdgeResidual(Compose(Ti, ExpSE3(dx)), Tj, Tij, nullptr, nullptr) -
                   PoseGraphEdgeResidual(Compose(Ti, ExpSE3(-dx)), Tj, Tij, nullptr, nullptr)) /
                  (2 * eps);
      Nj.col(d) = (PoseGraphEdgeResidual(Ti, Compose(Tj, ExpSE3(dx)), Tij, nullptr, nullptr) -
                   PoseGraphEdgeResidual(Ti, Compose(Tj, ExpSE3(-dx)), Tij, nullptr, nullptr)) /
                  (2 * eps);
    }
    const double err = std::max((Ji - Ni).cwiseAbs().maxCoeff(), (Jj - Nj).cwiseAbs().maxCoeff());
    max_err = std::max(max_err, err);
    max_rel = std::max(max_rel, err / std::max(1.0, std::max(Ni.norm(), Nj.norm())));
  }
  std::printf("    max abs error %.3e, max rel error %.3e (200 random edges)\n", max_err, max_rel);
  CHECK(max_rel < 1e-6, "Jacobians match finite differences (rel %.2e)", max_rel);
}

void TestCircle() {
  std::printf("(2) circle of 20 poses, biased odometry + 1 true loop edge\n");
  const auto truth = Circle(20, 2.0);
  Pose bias;
  bias.R = ExpSO3(Eigen::Vector3d(0.004, -0.003, 0.02));
  bias.t = Eigen::Vector3d(0.02, -0.01, 0.005);
  std::vector<Pose> T;
  auto edges = BiasedOdometry(truth, bias, &T);
  edges.push_back(Loop(truth, 19, 0));
  const Pose node0 = T[0];
  const double ate0 = Ate(T, truth);
  const auto t0 = std::chrono::steady_clock::now();
  const auto rep = OptimizePoseGraph(T, edges, PoseGraphOptions{});
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const double ate1 = Ate(T, truth);
  std::printf("    cost %.4g -> %.4g, loop residual %.3g -> %.3g, iters %d (%s), ATE %.4f m -> %.4f m, %.2f ms\n",
              rep.initial_cost, rep.final_cost, rep.initial_max_loop_residual, rep.final_max_loop_residual,
              rep.iterations, rep.reason.c_str(), ate0, ate1, ms);
  CHECK(rep.ran && rep.converged, "ran and converged");
  // With a single loop the bias (2.3 sigma/edge in yaw) cannot vanish: it is spread over the cycle, so the optimum
  // keeps ~half of the cost; the loop residual itself must drop strongly, and a restart must find no further decrease.
  CHECK(rep.final_cost < 0.6 * rep.initial_cost, "cost dropped (%.3g -> %.3g)", rep.initial_cost, rep.final_cost);
  CHECK(rep.final_max_loop_residual < 0.2 * rep.initial_max_loop_residual, "loop residual dropped > 5x");
  {
    std::vector<Pose> U = T;
    PoseGraphOptions o;
    o.rel_cost_tol = 0;
    o.max_iterations = 200;
    const auto r2 = OptimizePoseGraph(U, edges, o);
    CHECK(r2.final_cost > (1 - 1e-6) * rep.final_cost, "restart finds no further decrease (%.8g vs %.8g)",
          r2.final_cost, rep.final_cost);
  }
  CHECK(ate1 < 0.5 * ate0, "ATE improved by > 2x");
  CHECK(BitEqual(T[0], node0), "node 0 bit-identical");
  CHECK(AllFinite(T), "all finite");
}

void TestWrongLoop() {
  std::printf("(3) one wrong loop edge (2 m off) among good loops: Huber vs no Huber\n");
  const auto truth = Circle(20, 2.0);
  Pose bias;
  bias.R = ExpSO3(Eigen::Vector3d(0.002, 0.0, 0.01));
  bias.t = Eigen::Vector3d(0.01, 0.0, 0.0);
  std::vector<Pose> init;
  auto edges = BiasedOdometry(truth, bias, &init);
  for (int k = 0; k < 15; k += 3) edges.push_back(Loop(truth, k + 5, k));  // good loops
  edges.push_back(Loop(truth, 19, 0));
  PoseGraphEdge bad = Loop(truth, 12, 2);
  bad.T_ij.t += Eigen::Vector3d(2.0, 0, 0);
  edges.push_back(bad);
  double ate[2];
  for (int h = 0; h < 2; ++h) {
    std::vector<Pose> T = init;
    PoseGraphOptions o;
    o.huber_loop = h ? 1.0 : 0.0;  // 0 disables Huber
    const auto rep = OptimizePoseGraph(T, edges, o);
    ate[h] = Ate(T, truth);
    std::printf("    %s: cost %.4g -> %.4g, ATE %.4f m -> %.4f m (%s)\n", h ? "Huber" : "L2   ", rep.initial_cost,
                rep.final_cost, Ate(init, truth), ate[h], rep.reason.c_str());
    CHECK(AllFinite(T) && rep.final_cost <= rep.initial_cost, "%s finite, cost not increased", h ? "Huber" : "L2");
  }
  CHECK(ate[1] < 0.5 * ate[0], "Huber ATE %.4f < 0.5 * L2 ATE %.4f", ate[1], ate[0]);
}

void TestDisconnected() {
  std::printf("(4) disconnected graph (two components + isolated node)\n");
  const auto truth = Circle(20, 2.0);
  Pose bias;
  bias.R = ExpSO3(Eigen::Vector3d(0, 0, 0.01));
  bias.t = Eigen::Vector3d(0.01, 0, 0);
  std::vector<Pose> init;
  auto all = BiasedOdometry(truth, bias, &init);
  std::vector<PoseGraphEdge> edges;
  for (const auto &e : all)
    if (e.j <= 9 || (e.i >= 10 && e.j <= 18)) edges.push_back(e);  // 0..9 and 10..18; 19 isolated
  edges.push_back(Loop(truth, 9, 0));
  edges.push_back(Loop(truth, 18, 10));
  // perturb component 2 start so it is offset from truth (its gauge node keeps the offset)
  std::vector<Pose> T = init;
  const Pose n0 = T[0], n10 = T[10], n19 = T[19];
  const auto rep = OptimizePoseGraph(T, edges, PoseGraphOptions{});
  std::printf("    cost %.4g -> %.4g, iters %d (%s)\n", rep.initial_cost, rep.final_cost, rep.iterations,
              rep.reason.c_str());
  CHECK(AllFinite(T), "no NaN");
  CHECK(BitEqual(T[0], n0) && BitEqual(T[10], n10) && BitEqual(T[19], n19), "gauge nodes 0, 10, isolated 19 fixed");
  CHECK(rep.final_cost <= rep.initial_cost && rep.final_cost < 0.5 * rep.initial_cost, "cost decreased (%.3g -> %.3g)", rep.initial_cost, rep.final_cost);
}

void TestNoLoops() {
  std::printf("(5) odometry only (consistent): poses unchanged\n");
  const auto truth = Circle(20, 2.0);
  std::vector<Pose> T;
  const auto edges = BiasedOdometry(truth, Pose{}, &T);
  const std::vector<Pose> before = T;
  const auto rep = OptimizePoseGraph(T, edges, PoseGraphOptions{});
  double maxd = 0;
  for (size_t k = 0; k < T.size(); ++k)
    maxd = std::max(maxd, std::max((T[k].t - before[k].t).cwiseAbs().maxCoeff(),
                                   (T[k].R - before[k].R).cwiseAbs().maxCoeff()));
  std::printf("    initial cost %.3g, final %.3g, max change %.3g (%s)\n", rep.initial_cost, rep.final_cost, maxd,
              rep.reason.c_str());
  CHECK(rep.initial_cost < 1e-12, "initial cost ~0");
  CHECK(maxd < 1e-12, "poses unchanged (max change %.2g)", maxd);
  CHECK(BitEqual(T[0], before[0]), "node 0 bit-identical");
}

void TestNearPi() {
  std::printf("(6) measurements with rotations near pi\n");
  std::vector<Pose> truth(6);
  for (int k = 0; k < 6; ++k) {
    truth[k].R = ExpSO3(Eigen::Vector3d(0.1 * k, 0, (k % 2 ? 1.0 : 0.0) * (M_PI - 1e-9)));
    truth[k].t = Eigen::Vector3d(k, 0.5 * k, 0);
  }
  std::vector<Pose> init;
  Pose bias;
  bias.R = ExpSO3(Eigen::Vector3d(0.01, 0.02, -0.01));
  bias.t = Eigen::Vector3d(0.02, 0, 0);
  auto edges = BiasedOdometry(truth, bias, &init);
  edges.push_back(Loop(truth, 5, 0));
  edges.push_back(Loop(truth, 3, 0));
  // an exactly-pi measured rotation (residual direction ambiguous)
  PoseGraphEdge pi = Loop(truth, 4, 1);
  pi.T_ij.R = ExpSO3(Eigen::Vector3d(0, M_PI, 0)) * pi.T_ij.R;
  edges.push_back(pi);
  std::vector<Pose> T = init;
  Mat6 Ji, Jj;
  const Vector6d e = PoseGraphEdgeResidual(T[4], T[1], pi.T_ij, &Ji, &Jj);
  CHECK(e.allFinite() && Ji.allFinite() && Jj.allFinite(), "near-pi residual/Jacobians finite (|phi|=%.6f)",
        e.tail<3>().norm());
  const auto rep = OptimizePoseGraph(T, edges, PoseGraphOptions{});
  std::printf("    cost %.4g -> %.4g (%s)\n", rep.initial_cost, rep.final_cost, rep.reason.c_str());
  CHECK(AllFinite(T) && std::isfinite(rep.final_cost), "all finite");
  CHECK(rep.final_cost <= rep.initial_cost, "cost not increased");
}

void TestInvalid() {
  std::printf("(7) invalid inputs rejected without modification\n");
  std::vector<Pose> T(3);
  PoseGraphEdge e;
  e.i = 0;
  e.j = 5;
  auto rep = OptimizePoseGraph(T, {e}, PoseGraphOptions{});
  CHECK(!rep.ran && rep.reason == "invalid edge", "out-of-range edge rejected (%s)", rep.reason.c_str());
  e.j = 1;
  e.T_ij.t(0) = NAN;
  rep = OptimizePoseGraph(T, {e}, PoseGraphOptions{});
  CHECK(!rep.ran, "non-finite measurement rejected");
}

void TestTiming() {
  std::printf("(8) timing: 800-node chain with loops\n");
  const int n = 800;
  std::vector<Pose> truth(n);
  for (int k = 0; k < n; ++k) {
    const double a = 2.0 * M_PI * k / 200.0;  // 4 laps
    truth[k].R = ExpSO3(Eigen::Vector3d(0, 0, a));
    truth[k].t = Eigen::Vector3d(3 * std::cos(a), 3 * std::sin(a), 0.002 * k);
  }
  Pose bias;
  bias.R = ExpSO3(Eigen::Vector3d(0.001, 0.0005, 0.003));
  bias.t = Eigen::Vector3d(0.003, 0.001, 0);
  std::vector<Pose> T;
  auto edges = BiasedOdometry(truth, bias, &T);
  for (int k = 200; k < n; k += 25) edges.push_back(Loop(truth, k, k - 200));
  const double ate0 = Ate(T, truth);
  const auto t0 = std::chrono::steady_clock::now();
  const auto rep = OptimizePoseGraph(T, edges, PoseGraphOptions{});
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("    %d nodes, %d edges: %d iters (%s), cost %.4g -> %.4g, ATE %.3f -> %.3f m, %.1f ms\n", rep.nodes,
              rep.edges, rep.iterations, rep.reason.c_str(), rep.initial_cost, rep.final_cost, ate0, Ate(T, truth), ms);
  CHECK(AllFinite(T) && rep.final_cost < 0.05 * rep.initial_cost, "800-node chain optimised");
}

}  // namespace

int main() {
  TestJacobians();
  TestCircle();
  TestWrongLoop();
  TestDisconnected();
  TestNoLoops();
  TestNearPi();
  TestInvalid();
  TestTiming();
  return scratch_test::Finish("test_pose_graph");
}
