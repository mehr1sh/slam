# RGB-D SLAM from scratch

A small keyframe-based RGB-D SLAM system in C++17. Feature extraction, matching, PnP, bundle adjustment,
place recognition, loop closure and pose-graph optimisation are written from scratch on Eigen and the C++
standard library (no OpenCV, no g2o). The structure follows *Introduction to Visual SLAM: From Theory to
Practice* (Xiang Gao, Tao Zhang), with the book's stereo visual odometry (chapter 12) adapted to RGB-D input.

The system has not yet been evaluated on datasets in its current form.

## Build

Requirements: a C++17 compiler, CMake ≥ 3.16 and Eigen 3 (or `pixi install`, which provides all three).

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build          # synthetic checks of the math; no dataset needed
```

With pixi: `pixi run build` and `pixi run test`.

## Run

```bash
./build/rgbd_slam <sequence_dir> <associations.txt> <calibration.txt> [output_dir] [max_frames]
```

- **sequence_dir**: an RGB-D sequence in the [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
  layout: 8-bit RGB PNGs and 16-bit depth PNGs of the same size, registered to the RGB camera.
- **associations.txt**: one frame per line, `t_rgb rgb/<file>.png t_depth depth/<file>.png`, with paths relative to
  `sequence_dir`. This is the output of the TUM benchmark's `associate.py rgb.txt depth.txt`.
  Lines starting with `#` are ignored.
- **calibration.txt**: one line `fx fy cx cy depth_scale [k1 k2 p1 p2 k3]`, where depth PNG value =
  metres × depth_scale and k1…k3 is the optional Brown-Conrady lens distortion of the RGB camera (zero if omitted).
  The three TUM cameras are in `calibration/`, with the official TUM values: Freiburg 1 and 2 images are distorted;
  Freiburg 3 images are already undistorted.

Outputs, in `output_dir` (default `output/`):

| File | Content |
|---|---|
| `trajectory.txt` | Pose of every tracked frame: `timestamp tx ty tz qx qy qz qw`, camera to world (TUM format). Lost frames are left out. |
| `keyframes.txt` | Keyframe poses in the same format. |
| `map_points.ply` | Map points as an ASCII point cloud. |

The first frame defines the world frame. All parameters and their single default values are in
`include/slam/config.hpp`.

## Architecture

```
apps/main.cpp           read associations, calibration and images; call System per frame; save outputs
  System (system.cpp)   per frame:
    1. Frontend         MakeFrame: grey image -> ORB features (features.cpp); depth at each keypoint
    2. Frontend         TrackAgainstKeyFrame: match with the reference keyframe (mutual + ratio test);
                        3D points from its map points or its depth; PnP RANSAC + refinement (pnp.cpp)
    3.                  tracking failed -> promote the last good frame to a keyframe and retry;
                        still failed -> LoopCloser::Relocalise against all keyframes; else mark the frame lost
    4. Frontend         TrackLocalMap: project the map points of the reference's covisible keyframes, match
                        them in a window around the projection, refine the pose on all matches (pnp.cpp)
    5. Frontend         NeedNewKeyFrame: enough motion, fewer tracked points, or too many frames
    6. CreateKeyFrame   add observations to existing map points (reference and local-map matches),
                        create new ones from depth (map.cpp)
    7. Backend          local bundle adjustment over the newest 8 keyframes and the keyframes covisible
                        with the new one (backend.cpp)
    8.                  odometry edge between consecutive keyframes (pose_graph.cpp)
    9. LoopCloser       place recognition -> geometric verification -> loop edge -> pose-graph
                        optimisation -> keyframes and map points corrected -> loop map points
                        fused into the new keyframe (loop_closer.cpp)
  System::Finish        bundle adjustment over all keyframes
```

| File | Book chapter | Responsibility |
|---|---|---|
| `geometry.hpp/.cpp` | 2–4 | `Pose`, SO(3)/SE(3) exponential and logarithm, Jacobians, pinhole `Camera` |
| `png.hpp/.cpp` | – | PNG decoder (zlib/DEFLATE written from the specifications) |
| `features.hpp/.cpp` | 6 | FAST on an 8-level pyramid, Harris ranking, orientation, rotated BRIEF, matching |
| `pnp.hpp/.cpp` | 6 | DLT PnP, RANSAC, Levenberg–Marquardt pose refinement |
| `map.hpp/.cpp` | 12 | `Frame`, `KeyFrame`, `MapPoint`, `Map` and their bindings |
| `frontend.hpp/.cpp` | 6, 12 | depth association, tracking against the reference keyframe, keyframe decision |
| `backend.hpp/.cpp` | 8 | bundle adjustment with reprojection and depth residuals (Schur complement, LM) |
| `pose_graph.hpp/.cpp` | 9 | SE(3) pose-graph optimisation |
| `loop_closer.hpp/.cpp` | 10 | bag-of-binary-words place recognition, loop verification, correction, relocalisation |
| `system.hpp/.cpp` | 12 | the per-frame pipeline and the output files |
| `config.hpp` | – | every parameter with its default |

## The essential mathematics

- **Poses.** `Pose{R, t}` maps frame a to frame b: X_b = R X_a + t. `Twc` is camera-to-world. Updates use the left
  perturbation R ← Exp(φ) R, t ← Exp(φ) t + ρ with ξ = (ρ, φ), translation first.
- **Camera.** u = f_x X/Z + c_x, v = f_y Y/Z + c_y. A keypoint with depth Z back-projects to
  ((u − c_x) Z / f_x, (v − c_y) Z / f_y, Z). Depth is read bilinearly at the observed pixel and rejected when its
  3×3 neighbourhood spans more than max(12 mm, 5 σ_z) (a depth discontinuity; σ_z as in bundle adjustment below).
  The keypoint is then undistorted once (fixed-point inversion of the Brown-Conrady model), so all later geometry
  is pinhole.
- **PnP.** Minimise Σ ρ_Huber(‖π(K(R X_k + t)) − u_k‖) over the pose. The Jacobian of one residual is
  ∂π/∂X_c · [ I | −[X_c]_× ]. RANSAC uses the linear DLT solution as its 6-point minimal solver.
- **Bundle adjustment.** Over the keyframe poses and map points, minimise the Huber reprojection error plus the
  depth error (z_c − z_measured)/σ_z, where σ_z = 0.0012 + 0.0019 (z − 0.4)² m (Kinect axial noise model).
  The point blocks are eliminated with the Schur complement; keyframe 0 and keyframes outside the window stay fixed.
- **Pose graph.** Edge residual e_ij = Log(T_ij⁻¹ T_i⁻¹ T_j). The keyframe poses are optimised with keyframe 0
  fixed. After the update, each map point moves rigidly with its reference keyframe.
- **Place recognition.** Each 256-bit descriptor is hashed by 12 fixed bits in each of 4 tables. A keyframe
  becomes an L1-normalised tf-idf vector over these words, and the similarity is s = 1 − ½‖v₁ − v₂‖₁.
  A candidate must be older than 5 keyframes and 3 s, must not share map points with the query, and must pass PnP
  with ≥ 30 inliers. Its inliers must also agree with the query's own depth (median error ≤ 3 cm).

## Third-party material

`reference/opencv_slambook2/` holds slambook2 example code kept for reference. It is not built and is not used
by the system; see `THIRD_PARTY_NOTICES.md`.
