#pragma once

// Rigid-body motion, Lie groups and the pinhole camera (book chapters 2-4).
//
// Conventions used everywhere in this project:
//   * Pose{R, t} maps points of frame a into frame b:  X_b = R * X_a + t.
//     Twc is camera-to-world, Tcw = Inverse(Twc) is world-to-camera.
//   * Tangent vectors are xi = (rho, phi): translation first, rotation second.

#include <Eigen/Core>

namespace slam {

using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;

struct Pose {
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
};

Pose Inverse(const Pose &T);
Pose Compose(const Pose &A, const Pose &B);  // A * B
bool IsFinite(const Pose &T);

// Skew-symmetric matrix [v]x, so that [v]x w = v x w.
Eigen::Matrix3d Skew(const Eigen::Vector3d &v);

// SO(3) exponential (Rodrigues' formula) and logarithm.
Eigen::Matrix3d ExpSO3(const Eigen::Vector3d &phi);
Eigen::Vector3d LogSO3(const Eigen::Matrix3d &R);

// Right Jacobian of SO(3) and its inverse. The left Jacobian is Jl(phi) = Jr(-phi).
Eigen::Matrix3d RightJacobianSO3(const Eigen::Vector3d &phi);
Eigen::Matrix3d RightJacobianInverseSO3(const Eigen::Vector3d &phi);

// SE(3) exponential and logarithm: R = Exp(phi), t = Jl(phi) * rho.
Pose ExpSE3(const Vector6d &xi);
Vector6d LogSE3(const Pose &T);

// Left perturbation used by PnP refinement and bundle adjustment:
//   R <- Exp(phi) R,  t <- Exp(phi) t + rho.
Pose LeftUpdate(const Pose &T, const Vector6d &xi);

// Projects T.R onto the nearest rotation matrix (removes numerical drift).
Pose Orthonormalize(const Pose &T);

double RotationAngleDeg(const Eigen::Matrix3d &R);

// Rotation matrix -> unit quaternion (x, y, z, w), for the TUM trajectory format.
Eigen::Vector4d RotationToQuaternion(const Eigen::Matrix3d &R);

// Pinhole camera with an RGB-D depth scale (depth PNG value = metres * depth_scale) and Brown-Conrady lens
// distortion (k1, k2, p1, p2, k3 in the OpenCV / TUM convention). Keypoints are undistorted once, when a frame is
// built; everything downstream uses the ideal pinhole model below.
struct Camera {
  double fx = 0, fy = 0, cx = 0, cy = 0;
  double depth_scale = 5000.0;
  double k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;

  // Observed (distorted) pixel -> ideal pinhole pixel, by fixed-point inversion of the distortion model.
  Eigen::Vector2d Undistort(const Eigen::Vector2d &pixel) const;
  // Ideal pinhole pixel -> observed (distorted) pixel.
  Eigen::Vector2d Distort(const Eigen::Vector2d &pixel) const;

  // Camera-frame point -> pixel:  u = fx X/Z + cx,  v = fy Y/Z + cy.
  Eigen::Vector2d Project(const Eigen::Vector3d &Xc) const;
  // Pixel and depth Z -> camera-frame point.
  Eigen::Vector3d BackProject(const Eigen::Vector2d &uv, double depth) const;
  // d(pixel) / d(Xc), the 2x3 Jacobian of Project.
  Eigen::Matrix<double, 2, 3> ProjectionJacobian(const Eigen::Vector3d &Xc) const;
};

// d(Xc) / d(xi) for Xc = R X + t under the left perturbation: [ I | -[Xc]x ].
Eigen::Matrix<double, 3, 6> PointJacobianLeftPerturbation(const Eigen::Vector3d &Xc);

// Linear (DLT) triangulation of one point from two views (book chapter 7): Tcw1, Tcw2 are world-to-camera poses,
// ray1, ray2 the normalised rays K^-1 [u v 1]^T of the point in each view. False if the solution is at infinity.
bool TriangulatePoint(const Pose &Tcw1, const Eigen::Vector3d &ray1, const Pose &Tcw2, const Eigen::Vector3d &ray2,
                      Eigen::Vector3d &X_w);

}  // namespace slam
