#include "slam/pose_graph.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

namespace slam {

namespace {

constexpr int kMaxIterations = 30;
constexpr double kLoopHuber = 1.0;  // in whitened units

// Q(rho, phi): the off-diagonal block of the SE(3) left Jacobian (Barfoot, translation-first ordering).
Eigen::Matrix3d QBlock(const Eigen::Vector3d &rho, const Eigen::Vector3d &phi) {
  const double th = phi.norm();
  const Eigen::Matrix3d P = Skew(phi), Rr = Skew(rho);
  double c1, c2, c3;
  if (th < 1e-5) {
    const double t2 = th * th;
    c1 = 1.0 / 6.0 - t2 / 120.0;
    c2 = 1.0 / 24.0 - t2 / 720.0;
    c3 = 1.0 / 120.0 - t2 / 2520.0;
  } else {
    const double s = std::sin(th), c = std::cos(th);
    c1 = (th - s) / (th * th * th);
    c2 = (th * th + 2.0 * c - 2.0) / (2.0 * std::pow(th, 4));
    c3 = (2.0 * th - 3.0 * s + th * c) / (2.0 * std::pow(th, 5));
  }
  const Eigen::Matrix3d PR = P * Rr, RP = Rr * P, PRP = P * Rr * P;
  return 0.5 * Rr + c1 * (PR + RP + PRP) + c2 * (P * PR + RP * P - 3.0 * PRP) + c3 * (PRP * P + P * PRP);
}

// Inverse of the SE(3) right Jacobian: Jr(xi) = [[Jr3, Q(-rho, -phi)], [0, Jr3]].
Matrix6d RightJacobianInverseSE3(const Vector6d &xi) {
  const Eigen::Vector3d rho = xi.head<3>(), phi = xi.tail<3>();
  const Eigen::Matrix3d A = RightJacobianInverseSO3(phi);
  Matrix6d J = Matrix6d::Zero();
  J.topLeftCorner<3, 3>() = A;
  J.bottomRightCorner<3, 3>() = A;
  J.topRightCorner<3, 3>() = -A * QBlock(-rho, -phi) * A;
  return J;
}

// Adjoint of T (translation first): [[R, [t]x R], [0, R]].
Matrix6d Adjoint(const Pose &T) {
  Matrix6d A = Matrix6d::Zero();
  A.topLeftCorner<3, 3>() = T.R;
  A.bottomRightCorner<3, 3>() = T.R;
  A.topRightCorner<3, 3>() = Skew(T.t) * T.R;
  return A;
}

// Robust cost of one edge and the IRLS weight (Huber on loop edges only).
double EdgeCost(const PoseGraphEdge &e, const Vector6d &r, double *weight) {
  const double chi2 = std::max(0.0, r.dot(e.information * r));
  if (weight) *weight = 1.0;
  if (!e.is_loop || std::sqrt(chi2) <= kLoopHuber) return chi2;
  if (weight) *weight = kLoopHuber / std::sqrt(chi2);
  return 2.0 * kLoopHuber * std::sqrt(chi2) - kLoopHuber * kLoopHuber;
}

double TotalCost(const std::vector<Pose> &Twc, const std::vector<PoseGraphEdge> &edges) {
  double cost = 0;
  for (const PoseGraphEdge &e : edges)
    cost += EdgeCost(e, PoseGraphResidual(Twc[e.i], Twc[e.j], e.T_ij, nullptr, nullptr), nullptr);
  return cost;
}

}  // namespace

Matrix6d EdgeInformation(double sigma_t_m, double sigma_r_deg) {
  const double sigma_r = sigma_r_deg * M_PI / 180.0;
  Matrix6d I = Matrix6d::Zero();
  for (int k = 0; k < 3; ++k) {
    I(k, k) = 1.0 / (sigma_t_m * sigma_t_m);
    I(k + 3, k + 3) = 1.0 / (sigma_r * sigma_r);
  }
  return I;
}

Vector6d PoseGraphResidual(const Pose &Twc_i, const Pose &Twc_j, const Pose &T_ij, Matrix6d *J_i, Matrix6d *J_j) {
  const Pose T_ij_estimate = Compose(Inverse(Twc_i), Twc_j);
  const Vector6d e = LogSE3(Orthonormalize(Compose(Inverse(T_ij), T_ij_estimate)));
  if (J_i || J_j) {
    // E(d_i, d_j) = T_ij^-1 Exp(-d_i) Ti^-1 Tj Exp(d_j) = E Exp(-Ad(Tj^-1 Ti) d_i) Exp(d_j)
    const Matrix6d Jr_inv = RightJacobianInverseSE3(e);
    if (J_j) *J_j = Jr_inv;
    if (J_i) *J_i = -Jr_inv * Adjoint(Inverse(T_ij_estimate));
  }
  return e;
}

bool OptimizePoseGraph(std::vector<Pose> &Twc, const std::vector<PoseGraphEdge> &edges) {
  const int n = int(Twc.size());
  if (n < 2 || edges.empty()) return false;
  const int dim = 6 * (n - 1);  // node 0 is fixed; node k has variables 6(k-1) .. 6(k-1)+5
  std::vector<Pose> current = Twc;
  double cost = TotalCost(current, edges);
  const double initial_cost = cost;
  if (!std::isfinite(cost)) return false;

  double lambda = 1e-6;
  bool relinearise = true;
  Eigen::SparseMatrix<double> H(dim, dim);
  Eigen::VectorXd b(dim);
  for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
    if (relinearise) {  // normal equations H dx = b of the linearised problem
      std::vector<Eigen::Triplet<double>> triplets;
      b.setZero();
      for (const PoseGraphEdge &e : edges) {
        Matrix6d J[2];
        const Vector6d r = PoseGraphResidual(current[e.i], current[e.j], e.T_ij, &J[0], &J[1]);
        double weight;
        EdgeCost(e, r, &weight);
        const Matrix6d W = weight * e.information;
        const int var[2] = {e.i - 1, e.j - 1};  // -1 = the fixed node 0
        for (int a = 0; a < 2; ++a) {
          if (var[a] < 0) continue;
          b.segment<6>(6 * var[a]) -= J[a].transpose() * W * r;
          for (int c = 0; c < 2; ++c) {
            if (var[c] < 0) continue;
            const Matrix6d block = J[a].transpose() * W * J[c];
            for (int p = 0; p < 6; ++p)
              for (int q = 0; q < 6; ++q) triplets.emplace_back(6 * var[a] + p, 6 * var[c] + q, block(p, q));
          }
        }
      }
      H.setFromTriplets(triplets.begin(), triplets.end());
      relinearise = false;
    }
    Eigen::SparseMatrix<double> A = H;  // damped system: H + lambda diag(H)
    for (int k = 0; k < dim; ++k) A.coeffRef(k, k) += lambda * (std::max(H.coeff(k, k), 0.0) + 1e-9);
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(A);
    const Eigen::VectorXd dx = solver.info() == Eigen::Success ? Eigen::VectorXd(solver.solve(b)) : Eigen::VectorXd();
    std::vector<Pose> candidate = current;
    bool finite = dx.size() == dim && dx.allFinite();
    for (int k = 1; k < n && finite; ++k) {
      candidate[k] = Orthonormalize(Compose(current[k], ExpSE3(dx.segment<6>(6 * (k - 1)))));
      finite = IsFinite(candidate[k]);
    }
    const double new_cost = finite ? TotalCost(candidate, edges) : 0.0;
    if (finite && std::isfinite(new_cost) && new_cost < cost) {
      const double relative_decrease = (cost - new_cost) / std::max(cost, 1e-300);
      current.swap(candidate);
      cost = new_cost;
      lambda = std::max(lambda / 10.0, 1e-12);
      relinearise = true;
      if (relative_decrease < 1e-9) break;
    } else {
      lambda *= 10.0;
      if (lambda > 1e12) break;  // no descent direction left
    }
  }
  if (!(cost < initial_cost)) return false;
  Twc = current;
  return true;
}

}  // namespace slam
