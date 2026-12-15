// SO(3) / SE(3) helpers (slam/slam/se3.hpp).

#include <cmath>
#include <random>

#include "check.hpp"
#include "refine.hpp"
#include "slam/slam/se3.hpp"

using namespace scratch;

namespace {
double RotDist(const Eigen::Matrix3d &A, const Eigen::Matrix3d &B) { return (A - B).norm(); }
Eigen::Vector3d RandomAxis(std::mt19937 &rng) {
  std::normal_distribution<double> n(0, 1);
  return Eigen::Vector3d(n(rng), n(rng), n(rng)).normalized();
}
}  // namespace

int main() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> u(-1, 1);

  std::printf("1. SO(3) Exp/Log round trips\n");
  {
    double worst = 0, worst_small = 0, worst_pi = 0;
    for (int k = 0; k < 2000; ++k) {
      const Eigen::Vector3d phi = RandomAxis(rng) * (std::abs(u(rng)) * (M_PI - 1e-3));
      worst = std::max(worst, (LogSO3(ExpSO3(phi)) - phi).norm());
    }
    for (double a : {0.0, 1e-15, 1e-12, 1e-9, 1e-7, 1e-5, 2e-5, 1e-3}) {
      const Eigen::Vector3d phi = RandomAxis(rng) * a;
      worst_small = std::max(worst_small, (LogSO3(ExpSO3(phi)) - phi).norm());
    }
    for (double e : {1e-2, 1e-4, 1e-6, 1e-8, 1e-10}) {
      for (int k = 0; k < 20; ++k) {
        const Eigen::Vector3d phi = RandomAxis(rng) * (M_PI - e);
        // compare rotations (log is unique for angle < pi) and the vector itself
        const Eigen::Vector3d l = LogSO3(ExpSO3(phi));
        worst_pi = std::max(worst_pi, (l - phi).norm());
      }
    }
    CHECK(worst < 1e-10, "generic angles: max |Log(Exp(phi)) - phi| = %.3g", worst);
    CHECK(worst_small < 1e-15, "near 0: max error %.3g", worst_small);
    CHECK(worst_pi < 1e-7, "near pi (pi - 1e-2 .. pi - 1e-10): max error %.3g", worst_pi);
    // exactly pi: either sign of the axis is valid; the rotation must be reproduced
    double worst_exact = 0;
    for (int k = 0; k < 20; ++k) {
      const Eigen::Matrix3d R = ExpSO3(RandomAxis(rng) * M_PI);
      const Eigen::Vector3d l = LogSO3(R);
      worst_exact = std::max(worst_exact, RotDist(ExpSO3(l), R) + std::abs(l.norm() - M_PI));
    }
    CHECK(worst_exact < 1e-12, "exactly pi: Exp(Log(R)) == R, |phi| == pi (err %.3g)", worst_exact);
    CHECK(LogSO3(Eigen::Matrix3d::Identity()).norm() == 0, "Log(I) == 0");
  }

  std::printf("2. right Jacobian of SO(3)\n");
  {
    double worst_fd = 0, worst_inv = 0;
    for (int k = 0; k < 200; ++k) {
      const Eigen::Vector3d phi = RandomAxis(rng) * (std::abs(u(rng)) * 3.0) * (k < 10 ? 1e-7 : 1.0);
      const Eigen::Matrix3d Jr = RightJacobianSO3(phi);
      // Exp(phi + d) = Exp(phi) Exp(Jr d): column i = Log(Exp(phi)^T Exp(phi + h e_i)) / h (central)
      Eigen::Matrix3d fd;
      const double h = 1e-6;
      for (int i = 0; i < 3; ++i) {
        const Eigen::Vector3d e = Eigen::Vector3d::Unit(i) * h;
        fd.col(i) = (LogSO3(ExpSO3(phi).transpose() * ExpSO3(phi + e)) - LogSO3(ExpSO3(phi).transpose() * ExpSO3(phi - e))) /
                    (2 * h);
      }
      worst_fd = std::max(worst_fd, (fd - Jr).cwiseAbs().maxCoeff());
      worst_inv = std::max(worst_inv, (Jr * RightJacobianInvSO3(phi) - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff());
    }
    CHECK(worst_fd < 1e-7, "Jr vs finite differences: %.3g", worst_fd);
    CHECK(worst_inv < 1e-10, "Jr * Jr^-1 == I: %.3g", worst_inv);
  }

  std::printf("3. SE(3) Exp/Log\n");
  {
    double worst = 0, worst_small = 0;
    for (int k = 0; k < 1000; ++k) {
      Vector6d xi;
      xi.head<3>() = Eigen::Vector3d(u(rng), u(rng), u(rng)) * 3;
      xi.tail<3>() = RandomAxis(rng) * (std::abs(u(rng)) * (M_PI - 1e-4));
      worst = std::max(worst, (LogSE3(ExpSE3(xi)) - xi).norm());
    }
    for (double a : {0.0, 1e-12, 1e-8, 1e-6}) {
      Vector6d xi;
      xi.head<3>() = Eigen::Vector3d(0.3, -0.2, 0.1);
      xi.tail<3>() = RandomAxis(rng) * a;
      worst_small = std::max(worst_small, (LogSE3(ExpSE3(xi)) - xi).norm());
    }
    CHECK(worst < 1e-8, "Log(Exp(xi)) == xi: %.3g", worst);
    CHECK(worst_small < 1e-12, "small rotation: %.3g", worst_small);
    Vector6d xi;
    xi << 0.1, 0.2, 0.3, 0.0, 0.0, 0.5;
    const Pose T = ExpSE3(xi);
    // closed form for a rotation about z: t = V rho with V = I + (1-cos)/th^2 K + (th - sin)/th^3 K^2
    const double th = 0.5;
    const Eigen::Matrix3d Kz = Skew(Eigen::Vector3d(0, 0, 1)) * th;
    const Eigen::Matrix3d V = Eigen::Matrix3d::Identity() + (1 - std::cos(th)) / (th * th) * Kz +
                              (th - std::sin(th)) / (th * th * th) * Kz * Kz;
    CHECK((T.t - V * Eigen::Vector3d(0.1, 0.2, 0.3)).norm() < 1e-14, "ExpSE3 translation = V rho (translation first)");
    // group property: Exp(xi) Exp(-xi) = I
    const Pose I = Compose(T, ExpSE3(-xi));
    CHECK(RotDist(I.R, Eigen::Matrix3d::Identity()) < 1e-14 && I.t.norm() < 1e-14, "Exp(xi) Exp(-xi) = identity");
  }

  std::printf("4. LeftUpdate matches the refine.cpp convention\n");
  {
    Pose T;
    T.R = ExpSO3(Eigen::Vector3d(0.3, -0.5, 0.9));
    T.t = Eigen::Vector3d(1, -2, 0.5);
    Vector6d xi;
    xi << 0.01, -0.02, 0.03, 0.004, -0.005, 0.006;
    const Pose L = LeftUpdate(T, xi);
    const Eigen::Matrix3d dR = ExpSO3(xi.tail<3>());
    CHECK((L.R - dR * T.R).norm() == 0 && (L.t - (dR * T.t + xi.head<3>())).norm() == 0,
          "R <- Exp(phi) R, t <- Exp(phi) t + rho (exact)");
    // first-order agreement with the SE(3) left multiplication Exp(xi) * T
    double prev = 1;
    bool quadratic = true;
    for (double s : {1e-1, 1e-2, 1e-3}) {
      const Pose A = LeftUpdate(T, s * xi), B = Compose(ExpSE3(s * xi), T);
      const double d = (A.t - B.t).norm() + RotDist(A.R, B.R);
      if (s < 1e-1) quadratic = quadratic && d < prev * 0.02;  // shrinks ~100x per decade
      prev = d;
    }
    CHECK(quadratic, "LeftUpdate(T, xi) - Exp(xi) T = O(|xi|^2)");
    // RefinePnP from a perturbed pose recovers the truth (same perturbation model as the derivative it uses)
    const Intrinsics K{520.9, 521.0, 325.1, 249.7};
    std::vector<Eigen::Vector3d> X;
    std::vector<Eigen::Vector2d> uv;
    for (int k = 0; k < 40; ++k) {
      X.emplace_back(u(rng), u(rng), 3 + u(rng));
      uv.push_back(projectPoint(X.back(), T.R, T.t + Eigen::Vector3d(0, 0, 4), K));
    }
    const Pose P = LeftUpdate(Pose{T.R, T.t + Eigen::Vector3d(0, 0, 4)}, xi);
    const RefineResult r = RefinePnP(X, uv, std::vector<bool>(40, true), K, P.R, P.t);
    CHECK(r.ok && (r.t - (T.t + Eigen::Vector3d(0, 0, 4))).norm() < 1e-8, "RefinePnP converges from a LeftUpdate perturbation");
  }

  std::printf("5. Orthonormalize / IsFinite\n");
  {
    Pose T;
    T.R = ExpSO3(Eigen::Vector3d(0.2, 0.1, -0.4));
    T.t = Eigen::Vector3d(1, 2, 3);
    Pose N = T;
    N.R += 1e-6 * Eigen::Matrix3d::Random();
    const Pose O = Orthonormalize(N);
    CHECK((O.R.transpose() * O.R - Eigen::Matrix3d::Identity()).norm() < 1e-14 && std::abs(O.R.determinant() - 1) < 1e-14,
          "orthonormal, det +1");
    CHECK(RotDist(O.R, T.R) < 1e-5 && O.t == T.t, "close to the input, t unchanged");
    CHECK(IsFinite(T) && !IsFinite(Pose{T.R, Eigen::Vector3d(NAN, 0, 0)}), "IsFinite");
  }
  return scratch_test::Finish("test_se3");
}
