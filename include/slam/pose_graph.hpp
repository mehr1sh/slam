#pragma once

// SE(3) pose-graph optimisation over keyframe poses (book chapter 9).
//
//   * Nodes: camera-to-world poses Twc of the keyframes. Node 0 (the first keyframe) is held fixed.
//   * Edge (i, j) measures T_ij = Twc_i^-1 * Twc_j, the pose of keyframe j expressed in keyframe i.
//   * Residual: e_ij = Log( T_ij^-1 * Twc_i^-1 * Twc_j ), cost = sum e^T Omega e (Huber on loop edges).
//   * Solver: Levenberg-Marquardt on sparse normal equations, right perturbation Twc <- Twc * Exp(dxi).

#include <vector>

#include "slam/geometry.hpp"

namespace slam {

struct PoseGraphEdge {
  int i = -1, j = -1;  // keyframe ids
  Pose T_ij;           // measured relative pose
  Matrix6d information = Matrix6d::Identity();
  bool is_loop = false;
};

// Information matrix diag(1/sigma_t^2 (x3), 1/sigma_r^2 (x3)), translation first.
Matrix6d EdgeInformation(double sigma_t_m, double sigma_r_deg);

// Residual of one edge and its Jacobians with respect to right perturbations of node i and node j.
Vector6d PoseGraphResidual(const Pose &Twc_i, const Pose &Twc_j, const Pose &T_ij, Matrix6d *J_i, Matrix6d *J_j);

// Optimises Twc in place. Returns false (Twc unchanged) if the optimisation could not lower the cost.
bool OptimizePoseGraph(std::vector<Pose> &Twc, const std::vector<PoseGraphEdge> &edges);

}  // namespace slam
