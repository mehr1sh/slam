# Dataset setup for the multi-dataset evaluation

Raw datasets live outside Git and are never modified. Everything below can be reproduced from the commands listed.

## Storage

- This machine has no separate scratch disk. `/home` and `/` are one 257 GB encrypted volume, at 78% used and 57 GB free before the downloads.
- The lab-server convention `/scratch/datasets/` does not exist here and cannot be created without root. The existing local convention `~/datasets/` is used instead.

| Path | Contents | Size |
|---|---|---|
| `~/datasets/tum/rgbd_dataset_freiburg{1_xyz,1_desk,1_room,2_xyz,3_long_office_household}/` | TUM RGB-D, extracted | 7.4 GB total (fr1_xyz was already present) |
| `~/datasets/tum/processed/<sequence>/` | C++ association output (`frames.csv` etc.) | < 5 MB |
| `~/datasets/torwic_slam/Jun23/Aisle_CCW_Run_1/` | TorWIC right RGB-D, `frame_times`, `traj_gt`, `imu_right` | 1.4 GB |
| `~/datasets/torwic_slam/calibrations.txt` | TorWIC calibration (dataset root) | 2.2 KB |
| `~/datasets/torwic_slam/processed/Jun23/Aisle_CCW_Run_1/right/` | C++ adapter output | about 10 MB |
| `~/slam_benchmarks/frozen_71b1126*/` | frozen estimator builds | |
| `~/slam_benchmarks/multi_dataset/` | every run's outputs, logs, per-frame errors | generated |

New downloads totalled 4.8 GB of TUM archives and 1.4 GB of TorWIC files.

## Downloads

- **TUM:**
  - `https://cvg.cit.tum.de/rgbd/dataset/freiburg{1,2,3}/rgbd_dataset_<name>.tgz`, downloaded with `aria2c -c -x 8 -s 8` (resumable).
  - Each archive passed `gzip -t` and a full `tar -t` listing, and extracted completely. The C++ association then found every referenced image.
  - Only after that were the four new archives deleted. The older `fr1_xyz` archive is kept.
  - TUM publishes no checksums.
- **TorWIC-SLAM:**
  - Labelled "open" (CC BY-NC 4.0) on the lab index.
  - Only the right-camera subset was fetched: `image_right/`, `depth_right/`, `frame_times.txt`, `traj_gt.txt`, `imu_right.txt`, and the root `calibrations.txt`. This came to 2136 files, with 0 aria2c errors.
  - No checksums are published. All 2132 PNGs were decoded in C++ without error.

## Calibration

| Sequence | fx, fy, cx, cy | Distortion [k1 k2 p1 p2 k3] | Depth scale |
|---|---|---|---|
| TUM fr1_* | 517.3, 516.5, 318.6, 255.3 | 0.2624, −0.9531, −0.0054, 0.0026, 1.1633 | 5000 / m |
| TUM fr2_xyz | 520.9, 521.0, 325.1, 249.7 | 0.2312, −0.7849, −0.0033, −0.0001, 0.9172 | 5000 / m |
| TUM fr3_long_office_household | 535.4, 539.2, 320.1, 247.6 | none: the images are already undistorted | 5000 / m |
| TorWIC right camera | 613.1006, 613.9037, 638.0868, 378.3147 | 0.08734, −0.06692, 0.00495, 0.00078, 0.02219 | 1000 / m |

TUM values come from the "File Formats" page (RGB camera; the depth correction factor is already applied to the PNGs). TorWIC values come from `calibrations.txt` (Camera2).

## Association policy

- **TUM** uses C++ `scratch_tum_associate`, the same rule as the earlier fr1_xyz input. Its output is byte-identical to `associate.py` on fr1_xyz.
  - RGB and depth pairs with |t_rgb − t_depth| ≤ 20 ms are matched one-to-one, greedily from the closest.
  - Ground truth at t_rgb uses linear position and SLERP rotation between samples ≤ 50 ms apart, with no extrapolation.
  - Pairs without valid GT are kept with NaN GT and are reported, never dropped.
  - fr2_xyz's `groundtruth.txt` has **8 duplicated timestamps** (stamps rounded to 0.1 ms, poses ≤ 1.2 mm apart). They are handled by the explicit option `--gt-duplicates keep-first`, which keeps the first of each, drops 8, and records the count. The default is to stop with an error.
- **TorWIC** uses C++ `scratch_torwic_prepare`: pairing by frame index (one timestamp per frame), GT exact at the frame times. See `torwic/TORWIC_CALIBRATION_AND_FRAMES.md`.

Commands:

```
scratch_tum_associate --sequence ~/datasets/tum/rgbd_dataset_freiburg1_desk --out ~/datasets/tum/processed/freiburg1_desk
scratch_tum_associate --sequence ~/datasets/tum/rgbd_dataset_freiburg2_xyz --out ~/datasets/tum/processed/freiburg2_xyz --gt-duplicates keep-first
scratch_torwic_prepare --sequence ~/datasets/torwic_slam/Jun23/Aisle_CCW_Run_1 --calibration ~/datasets/torwic_slam/calibrations.txt \
    --out ~/datasets/torwic_slam/processed/Jun23/Aisle_CCW_Run_1/right
python3 tools/datasets/validate_sequences.py results/multi_dataset_evaluation/config/sequences.json results/multi_dataset_evaluation/summary
```

## Validation (every associated frame decoded)

See `summary/dataset_validation.csv`; the table is `summary/dataset_validation.md`.

| Sequence | Role | RGB / depth / GT (raw) | Pairs | With GT | Size | \|dt\| median / max ms | Zero-depth pixels mean (max) | Frames > 50% zero depth | Median valid depth |
|---|---|---|---|---|---|---|---|---|---|
| tum_fr1_xyz | development | 798 / 798 / 3000 | 792 | 788 | 640×480 | 7.3 / 17.2 | 24.3% (31.9%) | 0 | 0.98 m |
| tum_fr1_desk | evaluation | 613 / 595 / 2335 | 573 | 571 | 640×480 | 11.6 / 19.7 | 25.4% (39.9%) | 0 | 1.04 m |
| tum_fr1_room | evaluation | 1362 / 1360 / 4887 | 1352 | 1352 | 640×480 | 9.6 / 19.6 | 24.0% (45.0%) | 0 | 1.38 m |
| tum_fr2_xyz | evaluation | 3669 / 3666 / 36820 | 3615 | 3615 | 640×480 | 8.1 / 19.9 | 30.2% (60.6%) | 265 | 1.25 m |
| tum_fr3_long_office_household | evaluation | 2585 / 2509 / 8710 | 2488 | 2485 | 640×480 | 0.0 / 8.2 | 16.6% (26.9%) | 0 | 1.68 m |
| torwic_aisle_ccw_run_1 | evaluation | 1066 / 1066 / 1066 | 1066 | 1066 | 1280×720 | 0 by construction | 50.0% (67.9%) | 534 | 1.04 m |

No image failed to decode. No frame was removed for being difficult: every associated pair is processed.
