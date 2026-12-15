// SE(3) pose-graph optimisation (Levenberg-Marquardt, sparse normal equations). See include/slam/slam/pose_graph.hpp.

#include "slam/slam/pose_graph.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include "accumulate.hpp"
#include "slam/slam/se3.hpp"

namespace scratch {
namespace {

using Mat6 = Eigen::Matrix<double, 6, 6>;
using Eigen::Matrix3d;
using Eigen::Vector3d;

// Q(rho, phi) block of the SE(3) left Jacobian (Barfoot, rho-first ordering).
Matrix3d QBlock(const Vector3d &rho, const Vector3d &phi) {
  const double th = phi.norm();
  const Matrix3d P = Skew(phi), Rr = Skew(rho);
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
  const Matrix3d PR = P * Rr, RP = Rr * P, PRP = P * Rr * P;
  return 0.5 * Rr + c1 * (PR + RP + PRP) + c2 * (P * PR + RP * P - 3.0 * PRP) + c3 * (PRP * P + P * PRP);
}

// Inverse of the SE(3) right Jacobian at xi = (rho, phi): Jr(xi) = Jl(-xi) = [[Jl3(-phi), Q(-rho,-phi)], [0, Jl3(-phi)]].
Mat6 RightJacobianInvSE3(const Vector6d &xi) {
  const Vector3d rho = xi.head<3>(), phi = xi.tail<3>();
  const Matrix3d A = RightJacobianInvSO3(phi);  // = Jl3(-phi)^-1
  const Matrix3d Q = QBlock(-rho, -phi);
  Mat6 J = Mat6::Zero();
  J.topLeftCorner<3, 3>() = A;
  J.bottomRightCorner<3, 3>() = A;
  J.topRightCorner<3, 3>() = -A * Q * A;
  return J;
}

// Adjoint of T (rho-first): Ad = [[R, [t]x R], [0, R]].
Mat6 Adjoint(const Pose &T) {
  Mat6 A = Mat6::Zero();
  A.topLeftCorner<3, 3>() = T.R;
  A.bottomRightCorner<3, 3>() = T.R;
  A.topRightCorner<3, 3>() = Skew(T.t) * T.R;
  return A;
}

bool FiniteInfo(const Mat6 &M) { return M.allFinite(); }

struct EdgeEval {
  double chi2 = 0, cost = 0, weight = 1;
};

EdgeEval Robust(const PoseGraphEdge &e, const Vector6d &r, double huber) {
  EdgeEval out;
  out.chi2 = std::max(0.0, r.dot(e.information * r));
  out.cost = out.chi2;
  if (e.type == EdgeType::kLoop && huber > 0) {
    const double s = std::sqrt(out.chi2);
    if (s > huber) {
      out.weight = huber / s;
      out.cost = 2.0 * huber * s - huber * huber;
    }
  }
  return out;
}

double TotalCost(const std::vector<Pose> &T, const std::vector<PoseGraphEdge> &edges, double huber, double *max_loop) {
  double c = 0, ml = 0;
  for (const auto &e : edges) {
    const Vector6d r = PoseGraphEdgeResidual(T[e.i], T[e.j], e.T_ij, nullptr, nullptr);
    const EdgeEval ev = Robust(e, r, huber);
    c += ev.cost;
    if (e.type == EdgeType::kLoop) ml = std::max(ml, std::sqrt(ev.chi2));
  }
  if (max_loop) *max_loop = ml;
  return c;
}

int Find(std::vector<int> &p, int x) {
  while (p[x] != x) x = p[x] = p[p[x]];
  return x;
}

}  // namespace

Mat6 DefaultOdometryInformation(double sigma_t_m, double sigma_r_rad) {
  Mat6 I = Mat6::Zero();
  for (int k = 0; k < 3; ++k) {
    I(k, k) = 1.0 / (sigma_t_m * sigma_t_m);
    I(k + 3, k + 3) = 1.0 / (sigma_r_rad * sigma_r_rad);
  }
  return I;
}

Vector6d PoseGraphEdgeResidual(const Pose &Twc_i, const Pose &Twc_j, const Pose &T_ij, Mat6 *J_i, Mat6 *J_j) {
  const Pose Tij_est = Compose(Inverse(Twc_i), Twc_j);
  const Pose E = Orthonormalize(Compose(Inverse(T_ij), Tij_est));
  const Vector6d e = LogSE3(E);
  if (J_i || J_j) {
    // E(d_i, d_j) = T_ij^-1 Exp(-d_i) Ti^-1 Tj Exp(d_j) = E Exp(-Ad(Tj^-1 Ti) d_i) Exp(d_j)
    const Mat6 Jinv = RightJacobianInvSE3(e);
    if (J_j) *J_j = Jinv;
    if (J_i) *J_i = -Jinv * Adjoint(Inverse(Tij_est));
  }
  return e;
}

PoseGraphReport OptimizePoseGraph(std::vector<Pose> &Twc, const std::vector<PoseGraphEdge> &edges,
                                  const PoseGraphOptions &options) {
  PoseGraphReport rep;
  const int n = static_cast<int>(Twc.size());
  rep.nodes = n;
  rep.edges = static_cast<int>(edges.size());
  if (n == 0 || edges.empty()) {
    rep.reason = n == 0 ? "no nodes" : "no edges";
    return rep;
  }
  for (const auto &T : Twc)
    if (!IsFinite(T)) {
      rep.reason = "non-finite input pose";
      return rep;
    }
  for (const auto &e : edges) {
    if (e.i < 0 || e.j < 0 || e.i >= n || e.j >= n || e.i == e.j || !IsFinite(e.T_ij) || !FiniteInfo(e.information)) {
      rep.reason = "invalid edge";
      return rep;
    }
  }
  const double huber = options.huber_loop;

  // Gauge: lowest node id of each connected component is fixed (isolated nodes are trivially fixed).
  std::vector<int> parent(n);
  std::iota(parent.begin(), parent.end(), 0);
  for (const auto &e : edges) {
    const int a = Find(parent, e.i), b = Find(parent, e.j);
    if (a != b) parent[std::max(a, b)] = std::min(a, b);  // root = lowest id
  }
  std::vector<int> var(n, -1);
  int nv = 0;
  for (int k = 0; k < n; ++k)
    if (Find(parent, k) != k) var[k] = nv++;
  if (nv == 0) {
    rep.reason = "no free nodes";
    return rep;
  }
  const int dim = 6 * nv;

  std::vector<Pose> cur = Twc;
  double max_loop = 0;
  double cost = TotalCost(cur, edges, huber, &max_loop);
  rep.ran = true;
  rep.initial_cost = rep.final_cost = cost;
  rep.initial_max_loop_residual = rep.final_max_loop_residual = max_loop;
  if (!std::isfinite(cost)) {
    rep.ran = false;
    rep.reason = "non-finite initial cost";
    return rep;
  }

  double lambda = options.initial_lambda;
  rep.reason = "max iterations";
  bool need_linearise = true;
  Eigen::SparseMatrix<double> H(dim, dim);
  Eigen::VectorXd b(dim);
  Eigen::VectorXd diag(dim);
  for (int it = 0; it < options.max_iterations; ++it) {
    rep.iterations = it + 1;
    if (need_linearise) {
      std::vector<Eigen::Triplet<double>> trip;
      trip.reserve(edges.size() * 4 * 36);
      b.setZero();
      for (const auto &e : edges) {
        Mat6 Ji, Jj;
        const Vector6d r = PoseGraphEdgeResidual(cur[e.i], cur[e.j], e.T_ij, &Ji, &Jj);
        const EdgeEval ev = Robust(e, r, huber);
        const Mat6 W = ev.weight * e.information;
        const int vi = var[e.i], vj = var[e.j];
        const Mat6 *J[2] = {&Ji, &Jj};
        const int v[2] = {vi, vj};
        for (int a = 0; a < 2; ++a) {
          if (v[a] < 0) continue;
          b.segment<6>(6 * v[a]) -= J[a]->transpose() * W * r;
          for (int c = 0; c < 2; ++c) {
            if (v[c] < 0) continue;
            const Mat6 blk = J[a]->transpose() * W * (*J[c]);
            for (int p = 0; p < 6; ++p)
              for (int q = 0; q < 6; ++q) trip.emplace_back(6 * v[a] + p, 6 * v[c] + q, blk(p, q));
          }
        }
      }
      H.setFromTriplets(trip.begin(), trip.end());
      diag = H.diagonal();
      need_linearise = false;
    }
    // LM damping: H + lambda * (diag(H) + 1e-9).
    Eigen::SparseMatrix<double> A = H;
    for (int k = 0; k < dim; ++k) A.coeffRef(k, k) += lambda * (std::max(diag(k), 0.0) + 1e-9);
    Eigen::VectorXd dx;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
    if (ldlt.info() == Eigen::Success) dx = ldlt.solve(b);
    if (ldlt.info() != Eigen::Success || !dx.allFinite()) {
      const Eigen::MatrixXd Ad = Eigen::MatrixXd(A);
      Eigen::LDLT<Eigen::MatrixXd> dense(Ad);
      dx = dense.solve(b);
    }
    if (!dx.allFinite()) {
      lambda *= 10.0;
      if (lambda > 1e12) {
        rep.reason = "solver failure";
        break;
      }
      continue;
    }
    std::vector<Pose> cand = cur;
    bool finite = true;
    for (int k = 0; k < n && finite; ++k) {
      if (var[k] < 0) continue;
      cand[k] = Orthonormalize(Compose(cur[k], ExpSE3(dx.segment<6>(6 * var[k]))));
      finite = IsFinite(cand[k]);
    }
    double ml = 0;
    const double new_cost = finite ? TotalCost(cand, edges, huber, &ml) : 0.0;
    if (finite && std::isfinite(new_cost) && new_cost < cost) {
      const double rel = (cost - new_cost) / std::max(cost, 1e-300);
      cur.swap(cand);
      cost = new_cost;
      max_loop = ml;
      lambda = std::max(lambda / 10.0, 1e-12);
      need_linearise = true;
      if (rel < options.rel_cost_tol || dx.norm() < 1e-12) {
        rep.converged = true;
        rep.reason = "converged";
        break;
      }
    } else {
      lambda *= 10.0;
      if (lambda > 1e12) {
        rep.converged = true;  // no descent possible: at a (local) minimum
        rep.reason = "no further decrease";
        break;
      }
    }
  }
  if (cost <= rep.initial_cost && std::isfinite(cost)) {
    Twc = cur;
    rep.final_cost = cost;
    rep.final_max_loop_residual = max_loop;
  } else {
    rep.reason = "cost increased; poses unchanged";
  }
  return rep;
}

}  // namespace scratch
