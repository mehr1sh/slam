#pragma once

// SE(3) pose-graph optimisation over keyframe poses (implemented in src/slam/pose_graph.cpp).
//
// Conventions:
//   * Nodes are camera-to-world poses Twc (X_w = R X_c + t), indexed by KeyframeId.
//   * Edge measurement T_ij = Twc_i^-1 * Twc_j  (the pose of keyframe j expressed in keyframe i).
//   * Residual e_ij = LogSE3( T_ij^-1 * Twc_i^-1 * Twc_j )  (6-vector, (rho, phi), translation first).
//   * Cost = sum_edges rho( e^T Omega e ): odometry edges plain L2, loop edges Huber (huber_loop, whitened units).
//   * Gauge: per connected component the lowest node id is held fixed (node 0 for the main component).
//   * Jacobians: analytic (right/left Jacobian approximations) or central differences (eps 1e-7), validated in a
//     test against finite differences. Solver: sparse normal equations (Eigen::SparseMatrix + SimplicialLDLT),
//     dense LDLT fallback if factorisation fails; Levenberg-Marquardt with a cost check.
// This header is self-contained (it does not include map.hpp), so map.hpp can include it without a cycle.

#include <string>
#include <vector>

#include <Eigen/Core>

#include "common.hpp"

namespace scratch {

using KeyframeId = int;  // also declared (identically) in map.hpp

enum class EdgeType { kOdometry, kLoop };

struct PoseGraphEdge {
  KeyframeId i = -1, j = -1;
  Pose T_ij;  // measurement: Twc_i^-1 * Twc_j (pose of j in i)
  Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Identity();  // (rho, phi) order
  EdgeType type = EdgeType::kOdometry;
};

struct PoseGraphOptions {
  int max_iterations = 30;
  double huber_loop = 1.0;  // whitened units
  double rel_cost_tol = 1e-9;
  double initial_lambda = 1e-6;
};

struct PoseGraphReport {
  bool ran = false, converged = false;
  int nodes = 0, edges = 0, iterations = 0;
  double initial_cost = 0, final_cost = 0;
  double initial_max_loop_residual = 0, final_max_loop_residual = 0;
  std::string reason;
};

// Optimises Twc in place (size = number of nodes; every edge index must be < Twc.size()).
// Odometry edges are normally between consecutive keyframes (k-1, k), measured from the keyframe poses at
// creation time, information diag(1/0.01^2 for rho [m], 1/(0.5 deg)^2 for phi [rad]) unless configured.
PoseGraphReport OptimizePoseGraph(std::vector<Pose> &Twc, const std::vector<PoseGraphEdge> &edges,
                                  const PoseGraphOptions &options);

// Information matrix diag(1/sigma_t^2 x3 (rho, metres), 1/sigma_r^2 x3 (phi, radians)).
Eigen::Matrix<double, 6, 6> DefaultOdometryInformation(double sigma_t_m, double sigma_r_rad);

// Residual e = LogSE3(T_ij^-1 Twc_i^-1 Twc_j) of one edge, and (optionally) its analytic Jacobians with respect to
// RIGHT perturbations Twc <- Twc * ExpSE3(dxi) of node i and node j (the update OptimizePoseGraph applies).
Eigen::Matrix<double, 6, 1> PoseGraphEdgeResidual(const Pose &Twc_i, const Pose &Twc_j, const Pose &T_ij,
                                                  Eigen::Matrix<double, 6, 6> *J_i, Eigen::Matrix<double, 6, 6> *J_j);

}  // namespace scratch
