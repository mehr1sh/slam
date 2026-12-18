// Frame preparation, tracking against a reference keyframe and the keyframe policy (see slam/slam/tracking.hpp).

#include "slam/slam/tracking.hpp"

#include <algorithm>
#include <cmath>
#include <set>

#include "accumulate.hpp"
#include "slam/slam/loop_closure.hpp"

namespace scratch {

namespace detail {
DepthSample SampleKeypointDepth(const PngImage &D, double kpx, double kpy, const FrontendParams &fp) {
  DepthSample r;
  const int x = int(kpx), y = int(kpy);
  if (x < 0 || y < 0 || x >= D.width || y >= D.height || fp.depth_scale <= 0) return r;
  const uint16_t raw_d = D.samples[size_t(y) * D.width + x];
  if (raw_d == 0) return r;
  bool ok = true;
  if (fp.depth_edge_m > 0) {
    if (x < 1 || y < 1 || x >= D.width - 1 || y >= D.height - 1) {
      ok = false;
    } else {
      double lo = 1e30, hi = 0;
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const double v = D.samples[size_t(y + dy) * D.width + x + dx] / fp.depth_scale;
          if (v <= 0) ok = false;
          lo = std::min(lo, v);
          hi = std::max(hi, v);
        }
      ok = ok && hi - lo < fp.depth_edge_m;
    }
  }
  if (!ok) return r;
  r.depth = raw_d / fp.depth_scale;
  // Local depth slope (central differences) where the 3x3 neighbourhood is valid: a keypoint localisation error
  // of e pixels reads a depth that is wrong by about |grad Z| * e. BA adds this term to sigma_z.
  if (x >= 1 && y >= 1 && x + 1 < D.width && y + 1 < D.height) {
    const double zl = D.samples[size_t(y) * D.width + x - 1], zr = D.samples[size_t(y) * D.width + x + 1],
                 zu = D.samples[size_t(y - 1) * D.width + x], zd = D.samples[size_t(y + 1) * D.width + x];
    if (zl > 0 && zr > 0 && zu > 0 && zd > 0)
      r.grad = 0.5 * std::hypot(zr - zl, zd - zu) / fp.depth_scale;
  }
  // Sub-pixel (bilinear) refinement of the sampled depth at the raw keypoint location. Pixel (x,y) stores the
  // depth at its integer coordinate, so truncation alone biases the sample by up to one pixel in a fixed
  // direction; on slanted / curved surfaces that is a systematic mm-level depth error that the BA depth residual
  // (sigma ~ 0.3 mm at 0.5 m) would otherwise trust. Only used when the 2x2 support is valid and the 3x3
  // depth-edge test passed (or is disabled), so the validity rule is unchanged.
  const double ax = kpx - x, ay = kpy - y;
  if (x + 1 < D.width && y + 1 < D.height && (ax > 0 || ay > 0)) {
    const double d00 = raw_d, d10 = D.samples[size_t(y) * D.width + x + 1],
                 d01 = D.samples[size_t(y + 1) * D.width + x], d11 = D.samples[size_t(y + 1) * D.width + x + 1];
    const double lo = std::min(std::min(d00, d10), std::min(d01, d11)),
                 hi = std::max(std::max(d00, d10), std::max(d01, d11));
    if (lo > 0 && (fp.depth_edge_m <= 0 || (hi - lo) / fp.depth_scale < fp.depth_edge_m))
      r.depth = ((1 - ax) * (1 - ay) * d00 + ax * (1 - ay) * d10 + (1 - ax) * ay * d01 + ax * ay * d11) /
                   fp.depth_scale;
  }
  return r;
}
}  // namespace detail

SlamFrame PrepareSlamFrame(int index, double timestamp, const RgbdFrame &frame, const Intrinsics &K,
                           const PipelineParams &pp) {
  SlamFrame f;
  f.index = index;
  f.timestamp = timestamp;
  f.features = ExtractFeatures(frame.rgb, pp.frontend);
  f.depth_image = frame.depth;
  const PngImage &D = frame.depth;
  const FrontendParams &fp = pp.frontend;
  const size_t n = f.features.keypoints.size();
  f.uv.resize(n);
  f.depth.assign(n, 0.0);
  f.depth_grad.assign(n, 0.0);
  f.colour.assign(n, {0, 0, 0});
  const PngImage &C = frame.rgb;  // 8-bit, >= 3 channels (LoadRgbdFiles checks); PNG sample order R, G, B
  for (size_t k = 0; k < n; ++k) {
    const features::Keypoint &kp = f.features.keypoints[k];
    const Eigen::Vector2d raw(kp.x, kp.y);
    f.uv[k] = K.HasDistortion() ? UndistortPixel(raw, K) : raw;
    // same rule as MatchFrames: raw truncated pixel; depth-edge rejection over the 3x3 neighbourhood
    const int x = int(kp.x), y = int(kp.y);
    if (x >= 0 && y >= 0 && x < C.width && y < C.height && C.channels >= 3) {
      const size_t o = (size_t(y) * C.width + x) * size_t(C.channels);
      f.colour[k] = {std::uint8_t(C.samples[o]), std::uint8_t(C.samples[o + 1]), std::uint8_t(C.samples[o + 2])};
    }
    const detail::DepthSample ds = detail::SampleKeypointDepth(D, kp.x, kp.y, fp);
    f.depth[k] = ds.depth;
    f.depth_grad[k] = ds.grad;
  }
  return f;
}

TrackingResult TrackAgainstKeyframe(const Map &map, KeyframeId ref, const SlamFrame &cur, const Intrinsics &K,
                                    const SlamParams &params) {
  TrackingResult r;
  const bool trace = params.trace != nullptr;
  r.ref_kf = ref;
  if (ref < 0 || ref >= map.NumKeyframes() || map.kf(ref).bad) {
    r.reason = "invalid reference keyframe";
    return r;
  }
  const Keyframe &kf = map.kf(ref);
  if (kf.depth_image.width != cur.depth_image.width || kf.depth_image.height != cur.depth_image.height) {
    r.reason = "image size differs from the reference keyframe";
    return r;
  }
  const PairMatches pm = MatchFrames(kf.features, cur.features, kf.depth_image, cur.depth_image, K,
                                     params.pipeline.frontend);
  r.matches = int(pm.correspondences.size());
  const Pose Tcw = Inverse(kf.Twc);
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> uv;
  std::vector<std::pair<int, int>> pairs;
  std::set<LandmarkId> used_lm;
  for (const Correspondence &c : pm.correspondences) {
    const LandmarkId lid = kf.landmark.empty() ? -1 : kf.landmark[size_t(c.query)];
    if (trace) r.diag.corr.push_back({c.query, c.train});
    if (lid >= 0 && !map.lm(lid).bad && used_lm.insert(lid).second) {
      const Eigen::Vector3d Xc = Tcw.R * map.lm(lid).Xw + Tcw.t;
      if (Xc.z() > 0 && Xc.allFinite()) {
        if (trace) r.diag.corr.back().source = 1, r.diag.corr.back().pnp_index = int(X.size());
        X.push_back(Xc);
        uv.push_back(c.uv_j);
        pairs.emplace_back(c.query, c.train);
        ++r.from_landmarks;
        continue;
      }
    }
    if (!c.has_3d) continue;
    if (trace) r.diag.corr.back().source = 2, r.diag.corr.back().pnp_index = int(X.size());
    if (params.landmark_depth_bilinear && size_t(c.query) < kf.depth.size() && kf.depth[size_t(c.query)] > 0) {
      const double Z = kf.depth[size_t(c.query)];
      X.emplace_back((c.uv_i.x() - K.cx) / K.fx * Z, (c.uv_i.y() - K.cy) / K.fy * Z, Z);
    } else {
      X.push_back(c.X_i);
    }
    uv.push_back(c.uv_j);
    pairs.emplace_back(c.query, c.train);
  }
  r.pnp_inputs = int(X.size());
  if (trace) r.diag.filled = true, r.diag.raw_matches = int(pm.raw.size()), r.diag.filtered_matches = int(pm.correspondences.size());
  if (X.size() < 6) {
    r.reason = "too few 2D-3D correspondences";
    return r;
  }
  const PnPEstimate e = EstimatePosePnP(X, uv, K, params.pipeline);
  if (trace) {
    r.diag.pnp_ok = e.ok;
    for (TraceCorrespondence &tc : r.diag.corr) {
      if (tc.pnp_index < 0) continue;
      const size_t k = size_t(tc.pnp_index);
      tc.inlier = k < e.mask.size() && e.mask[k];
      if (e.ok) {
        const Eigen::Vector3d Xc = e.T.R * X[k] + e.T.t;
        tc.residual = Eigen::Vector2d(K.fx * Xc.x() / Xc.z() + K.cx, K.fy * Xc.y() / Xc.z() + K.cy) - uv[k];
      }
    }
  }
  r.inliers = e.inliers;
  r.inlier_ratio = double(e.inliers) / double(X.size());
  r.rms_px = e.rms_px;
  r.pose_std_t_m = e.pose_std_t_m;
  r.pose_std_r_deg = e.pose_std_r_deg;
  if (!e.ok) {
    r.reason = "PnP failed: " + e.reason;
    return r;
  }
  r.T_cur_ref = e.T;
  for (size_t k = 0; k < X.size(); ++k)
    if (e.mask[k]) r.inlier_pairs.push_back(pairs[k]), r.inlier_X_ref.push_back(X[k]);
  if (r.inliers < params.track_min_inliers) {
    r.reason = "too few inliers";
    return r;
  }
  if (r.inlier_ratio < params.track_min_inlier_ratio) {
    r.reason = "inlier ratio too low";
    return r;
  }
  r.ok = true;
  r.reason = "ok";
  return r;
}

bool ShouldPromoteKeyframe(const TrackingResult &t, int ref_inliers_at_creation, int frames_since_kf,
                           const SlamParams &params) {
  if (!t.ok) return false;
  const bool quality = t.inliers >= params.kf_min_inliers && t.inlier_ratio >= params.kf_min_inlier_ratio;
  if (!quality) return false;
  const Pose T_ref_cur = Inverse(t.T_cur_ref);
  const bool moved = T_ref_cur.t.norm() > params.kf_max_translation_m ||
                     RotAngleDeg(T_ref_cur.R) > params.kf_max_rotation_deg;
  const bool weak = ref_inliers_at_creation > 0 &&
                    t.inliers < params.kf_min_tracked_fraction * double(ref_inliers_at_creation);
  const bool old = frames_since_kf >= params.kf_max_frames;
  return moved || weak || old;
}

}  // namespace scratch
