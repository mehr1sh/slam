# Local ORB-SLAM3 RGB-D baseline: five runs per sequence

ORB-SLAM3 is multi-threaded and its result varies between runs, so every sequence was run five times with an identical
setup and the benchmark reports the median of the five runs.

## Setup (identical for every run)

- Image `localhost/slam-baselines/orbslam3:v1.0`, built from `../orbslam3_build/Dockerfile`
  (ORB-SLAM3 commit `0df83dd`, 2021-12-22; Pangolin v0.6; viewer disabled). Rebuild log: `../orbslam3_build/build_rebuild.log`.
- Runner `../orbslam3_build/run_orbslam3.sh`, driven by `../orbslam3_build/run_trials.sh` (at most two runs at a time on a
  24-core machine).
- TUM: stock `yaml/TUM1.yaml`, `TUM2.yaml`, `TUM3.yaml`; TorWIC: `torwic_right.yaml` (stock RGB-D settings, right camera
  parameters). Associations in `associations/`. Only the RGB and depth folders, the association list and the settings file
  are mounted into the container; ground truth is read only by the offline evaluator.
- TorWIC uses the stock `SaveTrajectoryEuRoC` in addition to the TUM saver, which keeps only the frames of the largest
  Atlas map (`CameraTrajectory_largest_map.txt`).

## Layout

- `<dataset>/<seq>/run_<1..5>/`: one directory per run (trajectory, `run.log`, `command.txt`, settings copy).
- `torwic/Aisle_CW_Run_2/run_2_crashed/`: the one launched run (of 46) that crashed inside ORB-SLAM3
  (Sophus `SO3::exp` on a NaN rotation, exit 139, no trajectory written). It was repeated as `run_2`.
- Files directly under `<dataset>/<seq>/`: the earlier single run, built from the same Dockerfile before the image was
  rebuilt; kept for comparison only.

## Evaluation

`median_of_5.py` evaluates every run with `../evaluate_baselines.py` (20 ms one-to-one association, SE(3) ATE, 1 s RPE;
largest map on TorWIC; map count = "New Map created" lines in `run.log`) and writes:

- `median_of_5_trials.csv`: all 45 runs.
- `median_of_5_summary.csv` / `.json`: per sequence, the median and min–max of ATE, RPE, coverage and map count (each
  metric independently), and `median_run_id`, the run whose ATE is the median (the trajectory drawn in figures). The JSON
  also holds the earlier single run evaluated the same way.

Reproduce: `bash ../orbslam3_build/run_trials.sh 1 5 && python3 -B median_of_5.py`
