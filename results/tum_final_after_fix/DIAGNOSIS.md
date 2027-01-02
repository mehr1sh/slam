# Diagnosis of the simplified RGB-D SLAM (baseline: `results/tum_final/`)

**Method.** I traced the source, then added temporary instrumentation (removed afterwards) to record:

- per-frame tracking statistics: features, valid depth, correspondences, RANSAC inliers, pose σ;
- every accepted loop transform;
- the trajectory just before the final bundle adjustment.

Ground truth was used offline only, to judge correspondences and loop constraints. It never entered the estimator.

## Confirmed issues and fixes

### 1. Lens distortion was ignored (Freiburg 1 and 2): a calibration bug

- **Evidence.** TUM publishes RGB distortion for fr1 (k1 = 0.2624, k3 = 1.1633) and fr2. Only the fr3 images are
  pre-undistorted. Our calibration files held only `fx fy cx cy depth_scale`, and the README told users to supply
  undistorted images, which the TUM fr1/fr2 PNGs are not.
- **Size of the error.** The ignored distortion displaces pixels by up to 33 px (fr1) and 27 px (fr2), and by more
  than the 3 px PnP inlier threshold over about 70 % of the image. Peripheral correspondences therefore became
  outliers or biased the pose.
- **Fix.** `Camera` has optional `k1 k2 p1 p2 k3` (Brown–Conrady, the TUM/OpenCV convention), read from an optional
  second half of the calibration line. `MakeFrame` reads depth at the observed pixel (depth is registered to the raw
  RGB image) and then undistorts the keypoint once, so all later geometry stays pinhole. This is the same scheme as
  ORB-SLAM2's RGB-D mode. The fr1/fr2 calibration files now carry the official values.
- **Test.** Undistortion inverts the model over the whole fr1 image.
- **Effect.** fr1_xyz ATE fell from 46.8 to 26.4 mm, measured together with fix 2 before fix 3 was added.

### 2. The depth-discontinuity test rejected most far depth: the cause of the fr1_room loss

- **Evidence.** A keypoint's depth was rejected when its 3×3 neighbourhood spanned ≥ 12 mm. Kinect noise grows
  roughly with z², so on continuous surfaces the 3×3 range is about 3 mm at 0.75 m, about 18 mm at 2.5 m and about
  28 mm at 4 m. At fr1_room frame 189 the camera faces a 2–5 m region, and the test rejected 78 % of valid depth
  pixels.
- **What failed.**

  | fr1_room frame 189 | Depth-valid keypoints | Correspondences | Inliers |
  |---|---:|---:|---:|
  | Before the fix | 166 | 36 | 26 |
  | After the fix | 556 | 118 | 92 |

  Before the fix, the pose σ (2.7 cm) exceeded the 2 cm limit, giving "poorly constrained pose". After that the
  frame was matched only against the stale reference keyframe, so the run stayed lost for 802 frames.
- **Fix.** Reject only when the range exceeds max(12 mm, 5 σ_z(z_min)), with σ_z from the Kinect axial noise model
  that bundle adjustment already uses. The range of 9 Gaussian noise samples exceeds 5σ with probability of about
  1.3 %, so on a continuous surface noise alone rarely triggers rejection. The 12 mm floor still applies below
  about 1.3 m, so near-range behaviour is unchanged. The threshold is tied to the sensor model, not to any
  sequence.

### 3. Loop corrections were undone by bundle adjustment: the loop-closure and accuracy bug

- **Evidence.**
  - The loop counter counts accepted loop constraints. Each one passed geometric verification and triggered a
    pose-graph correction.
  - Checked against ground truth, every fr1_xyz loop paired two views of the same place. The loop measurement was
    closer to the truth than the drifted estimate in 47 of 55 cases, so these were not false loops.
  - But the simplification had removed loop map-point fusion. Without it, a loop existed only in the pose graph:
    bundle adjustment had no observation linking the loop keyframes, and the final full BA relaxed the corrected
    trajectory back towards dead reckoning.

  | fr1_xyz (with fixes 1 and 2) | Before final BA | After final BA |
  |---|---:|---:|
  | Loops enabled | 15.8 mm | 26.4 mm |
  | Loops disabled | 31.5 mm | 31.5 mm |

  fr3 showed the same: 23.7 mm before the final BA and 34.7 mm after it.
- **The loop count.** Because nothing linked old keyframes to new ones, the covisibility check could not exclude
  them. Every revisit of the same desk a few seconds later therefore became a "new" loop.
- **Fix.** This is the minimal safeguard from ORB-SLAM's loop correction. After the pose-graph correction, the
  candidate's map points are fused into the query keyframe along the verified PnP inlier matches
  (`Map::ReplaceMapPoint`; `VerifiedLoop::inlier_pairs`).
- **Test.** A small unit test checks the merge and that the loop keyframes become covisible.
- **Effect on fr1_xyz.** The final BA now improves the trajectory (17.1 → 15.0 mm) instead of degrading it.
- **Effect on loop counts.** Accepted loops fall (fr1_xyz 55 → 46, fr2_xyz 89 → 55, fr3 33 → 16). On fr1_xyz the
  median time between the two loop keyframes rises from 3 s to 6 s.

## Investigated and left unchanged (no evidence for a change)

- **Pinhole maths, conventions and output.** Projection, back-projection and its Jacobian; the Twc/Tcw
  conventions; the left perturbation; the TUM quaternion (x, y, z, w) output; the depth scale of 5000 (TUM has
  already applied its depth correction); timestamp associations (counts identical to the TUM tools).
- **Bundle adjustment.** The residuals, the noise model, Huber weighting, Jacobians, the Schur step, the gauge
  (keyframe 0 and out-of-window keyframes fixed, their observations kept) and the write-back only on improvement are
  all consistent.
- **Pose graph.** Edge direction (T_ij = Twc_i⁻¹ Twc_j), residual, Jacobians, re-measurement of the odometry edges
  before each correction, and the map points moving with their reference keyframe.
- **Loop verification.** Temporal exclusion (5 keyframes and 3 s), at most one accepted loop per keyframe, PnP
  inlier thresholds, and the independent check against the query's own depth.
- **PnP and RANSAC.** These were not changed, although there is a known weakness.
  - **Iteration budget.** The 650 iterations with 6-point DLT samples are not enough to find inlier ratios near the
    accepted minimum of 0.3; that would need about 6,300.
  - **Where it showed.** In fast fr1_desk motion RANSAC occasionally returned far fewer inliers than the ground
    truth suggests, for example 11 of 104 correspondences at frame 160.
  - **Why no change.** The existing "promote the previous frame and retry" step recovers these frames, and after
    fixes 1–2 no frame was lost. The evidence did not justify a change.
- **Tracking against one reference keyframe.** There is no local map. Instead of adding one, I left this as the
  main remaining limitation (see below).

## Remaining limitations

- **fr1_room drift (64.6 mm).** Between frames 110 and 991 only one loop closes, and the error grows while the
  camera crosses the room. The cause is frame-to-keyframe odometry with no local-map tracking. Tracking against a
  local map of covisible keyframes, as ORB-SLAM does, is the natural next step, but it is an architectural
  addition and was not made here.
- **Loop measurement accuracy.** On fr1_xyz the median loop-transform error is about 10 mm / 0.7° against ground
  truth. The loop measurements are single PnP solves with no refinement after the loop.
- **Many keyframes in fast motion.** fr1_room has 214 keyframes and fr1_desk 98. The weak-tracking promotion
  creates them frame by frame.
