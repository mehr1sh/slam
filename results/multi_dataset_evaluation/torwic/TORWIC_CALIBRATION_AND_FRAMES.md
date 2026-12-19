# TorWIC-SLAM, Jun23 / Aisle_CCW_Run_1: calibration, timestamps and coordinate frames

The adapter is C++: `src/datasets/torwic.cpp`, the `scratch_torwic_prepare` tool, and tests in `tests/datasets/`. A NumPy script, `tools/datasets/check_torwic_frames.py`, checks it independently.

## Data used

| Item | Source | Count / size |
|---|---|---|
| `image_right/NNNNNN.png` | `https://datasets.rrcx.tk/TorWIC-SLAM/Jun23/Aisle_CCW_Run_1/` | 1066 files, 1280×720 RGB8, 1.2 GB |
| `depth_right/NNNNNN.png` | same | 1066 files, 1280×720 uint16, 219 MB |
| `frame_times.txt`, `traj_gt.txt`, `imu_right.txt` | same | 1066 / 1066 / 22003 lines |
| `calibrations.txt` | `https://datasets.rrcx.tk/TorWIC-SLAM/calibrations.txt`, at the dataset root, not the sequence folder | 2.2 KB |

Access and licence:
- The lab index lists TorWIC-SLAM as **open**, CC BY-NC 4.0.
- No checksums are published. Integrity was checked instead by decoding all 2132 PNGs in C++ (0 failures) and checking that every RGB and depth size matches the calibration.
- The local copy is at `~/datasets/torwic_slam/` and is never modified.
- Not downloaded: the left camera, LiDAR scans, segmentation and `imu_left.txt`.

This is TorWIC-SLAM: two Azure Kinect RGB-D cameras and an Ouster OS1-128. It is not the older TorWIC-Mapping dataset.

The ground truth comes from **LiDAR scan alignment, not motion capture**. Its accuracy is that of the scan alignment, and errors of a few centimetres in the reference should be expected.

## Timestamps and association

- **`frame_times.txt`:** one time per frame index, in seconds relative to the start of the sequence (0.0 to 106.499 s).
  - Median step 100.0 ms (range 98.6 to 101.5 ms); the sequence runs at 10 Hz.
- **RGB and depth:** the dataset gives **no separate depth timestamp**. Each `image_right` / `depth_right` pair shares the frame index and that single time, so the pairing is by index.
  - The equal file counts (1066 each) and the one-time-per-frame layout support this.
  - It cannot be checked independently from these files. `t_depth = t_rgb` and `dt_ms = 0` in `frames.csv` record the assumption; they are not a measurement.
- **Depth registration:** the depth is registered to the RGB image. Overlays in `visualisations/torwic/rgb_depth_pairs.png` show object edges aligned (box, ladder, cart).
- **Valid pairs:** all 1066 frames are valid RGB-depth pairs, and none is dropped.
- **Ground truth:** `traj_gt.txt` is sampled exactly at the frame times (max |t_gt − t_frame| = 0). All 1066 frames have an exact ground-truth pose; none is interpolated.
- **IMU:** `imu_right.txt` uses the same relative clock, from 0.120 to 106.725 s.
  - 22003 samples at a median rate of 206.4 Hz.
  - **One sample is out of order** (line 11145, 5.4 ms before its predecessor).
  - The largest gap after sorting is 16.1 ms.
  - The raw file is kept unchanged; the processed copy is sorted.
- **Not established:**
  - LiDAR scan timestamps, because the `lidar/` folder was not downloaded.
  - The LiDAR-to-camera timing offset. The dataset supplies GT already at frame times.
  - Segmentation timing (not downloaded; the dataset documentation pairs it with the RGB frame index).

## Coordinate frames and transform directions

Notation: `T_a_b` maps coordinates in frame b to frame a, `X_a = R X_b + t`. Quaternions are (x, y, z, w), Hamilton convention, and translations are in metres.

| Supplied | Meaning (verified) | Used as |
|---|---|---|
| `traj_gt.txt` "t x y z qx qy qz qw" | pose of `os_sensor` in the map | `T_world_os` |
| `T_cam2_os.{px..qw}` (parent `os_sensor`, frame `azure_right_camera`) | pose of the right camera in `os_sensor` | `T_os_cam` |
| `T_imu2_cam2.{px..qw}` (parent `azure_right_camera`, frame `azure_right_imu`) | pose of the right IMU in the right camera | `T_cam_imu` |

The names in `calibrations.txt` do **not** follow the `T_<to>_<from>` convention. Each block is the ROS parent→child transform, the pose of the child in the parent frame. The directions were decided from the data, never from GT accuracy:

1. **Camera extrinsic.**
   - With `X_os = R X_cam + t`, the right camera's image-down axis is LiDAR −z (−0.996), and its optical axis is horizontal, pointing forward-right (0.914, −0.396, −0.087).
   - The left camera points forward-left, and the right camera sits 0.20 m to its right.
   - The inverse reading would make the image-down axis point mostly backwards (−0.92 along LiDAR x), and both cameras would look to the right.
2. **IMU extrinsic.**
   - The mean accelerometer reading over the first second, with the robot at rest, is (0.34, −0.12, −9.79) m/s² in the IMU frame. Rotated by `R_cam_imu` it becomes (0.16, −9.78, −0.43) in the camera frame: up = camera −y, as expected.
   - The inverse rotation puts gravity along the camera's horizontal x axis.
3. **Ground-truth direction.**
   - With `T_world_os`, the motion between frames lies along the LiDAR +x axis (mean cosine 0.987 over 866 moving steps); with the inverse it is 0.325.
   - Gravity rotated into the world frame is (0.17, −0.07, 9.79): world z is up.

**Chain implemented** (`LidarToCamera`, `PrepareTorwic`):

```
T_world_cam = T_world_os * T_os_cam
T_world_imu = T_world_cam * T_cam_imu
```

Results:
- **Camera-LiDAR offset:** the camera-to-LiDAR distance is constant at 0.2007 m (= |t_os_cam|).
- **Height:** the camera height varies by 0.061 m over the run (planar robot).
- **Path length:** 80.3 m for the LiDAR, 80.9 m for the camera.
- **Independent check:** the NumPy recomputation agrees with the C++ output to < 1e-9 m and < 3e-6° (the rounding of the 9-decimal output).
- **Figure:** `visualisations/torwic/lidar_vs_camera_gt_and_rig.png`.

Camera estimates are compared only with `groundtruth_camera_right.txt` (in `frames.csv`), never with the LiDAR poses.

## Camera model

- Right camera (Camera2): fx 613.1006, fy 613.9037, cx 638.0868, cy 378.3147, 1280×720.
- Distortion: OpenCV [k1 k2 p1 p2 k3] = [0.08734, −0.06692, 0.00495, 0.00078, 0.02219].
- The images are **not undistorted**, so the RGB is raw.
- Depth: uint16 millimetres. `--depth-scale 1000` converts to metres inside the pipeline; the raw PNGs are never rewritten.
  - 50.0% of all depth pixels are 0 (no data).
  - Valid depth runs from 0.175 to 13.57 m, median 1.04 m.

## IMU

- **Format:** `t wx wy wz ax ay az`, rad/s and m/s² (specific force, about 9.8 at rest), in the right IMU frame.
- **Processed copies:**
  - `imu_right_raw_sorted.txt`, sorted by time;
  - `imu_right_camera_axes.txt`, rotated by `R_cam_imu`. This is not lever-arm corrected and has no bias removed.
- **Not used by the estimator.** The current system is RGB-D only. Feeding IMU data needs an inertial state, preintegration, bias and gravity handling, and tested optimisation factors: a separate future phase.

## Tests

- `test_frame_transforms` (synthetic): inversion, composition, LiDAR→camera on a known rig, quaternion round trips, point consistency, IMU axes.
- `test_torwic_adapter` (synthetic) plus `torwic_adapter_aisle_ccw_run_1` (real data). The real-data test runs the gravity, heading and rig-geometry checks above.
