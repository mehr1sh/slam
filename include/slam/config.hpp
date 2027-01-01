#pragma once

// Every parameter of the system, with its single default value.

#include "slam/features.hpp"
#include "slam/pnp.hpp"

namespace slam {

struct Config {
  // ---- frontend ----
  FeatureParams features;              // 1400 ORB features, 8 pyramid levels
  double match_ratio = 0.87;           // nearest / second-nearest Hamming distance
  double depth_edge_m = 0.012;         // reject a keypoint depth if its 3x3 neighbourhood spans more than this
                                       // (or more than 5 sigma of the depth noise model below, if larger)
  PnPParams pnp;                       // RANSAC 650 iterations, 3 px; Huber 2 px
  int track_min_inliers = 20;          // a frame is tracked if PnP has at least this many inliers ...
  double track_min_inlier_ratio = 0.3; // ... and this inlier ratio

  // ---- keyframe decision ----
  int keyframe_min_inliers = 60;            // a keyframe needs at least this many inliers ...
  double keyframe_min_inlier_ratio = 0.5;   // ... and this inlier ratio
  double keyframe_max_translation_m = 0.10; // new keyframe after this much motion from the reference
  double keyframe_max_rotation_deg = 10.0;
  double keyframe_min_tracked_fraction = 0.6;  // ... or when inliers fall below this fraction of the reference's
  int keyframe_max_frames = 30;             // ... or after this many frames

  // ---- backend: local bundle adjustment ----
  int ba_window = 8;             // newest keyframes optimised after each new keyframe
  int ba_max_iterations = 15;
  double ba_huber_px = 2.0;
  double ba_huber_depth = 2.0;   // in standard deviations
  double ba_outlier_chi2 = 5.991;        // chi-square 2 dof, 95%: reprojection outlier
  double ba_depth_outlier_chi2 = 6.635;  // chi-square 1 dof, 99%: depth outlier
  // Axial depth noise of a Kinect-type sensor, sigma_z = a + b (z - z0)^2 metres (Nguyen, Izadi, Lovell 2012).
  double depth_noise_a = 0.0012, depth_noise_b = 0.0019, depth_noise_z0 = 0.4;

  // ---- loop closure and relocalisation ----
  int loop_min_keyframes = 8;              // no loop search before the map has this many keyframes
  int loop_exclude_recent_keyframes = 5;   // candidates must be older than this many keyframes ...
  double loop_exclude_recent_seconds = 3.0;// ... and this many seconds
  int loop_max_candidates = 3;
  double loop_min_score = 0.015;           // minimum place-recognition similarity
  double loop_min_score_ratio = 0.5;       // ... and at least this fraction of the best covisible keyframe's score
  int loop_min_matches = 40;
  int loop_min_inliers = 30;
  double loop_min_inlier_ratio = 0.5;
  double loop_max_rms_px = 2.0;
  double loop_max_depth_error_m = 0.03;    // median 3D distance of the inliers to the query's own depth
  double odometry_sigma_t_m = 0.01, odometry_sigma_r_deg = 0.5;  // pose-graph edge uncertainty
  double loop_sigma_t_m = 0.02, loop_sigma_r_deg = 1.0;
};

}  // namespace slam
