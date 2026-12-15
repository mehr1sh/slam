# Benchmark: RGB-D SLAM mode vs odometry on TUM fr1_xyz and the synthetic Bunny

Results and method are in **[report.md](report.md)**. The earlier odometry and COLMAP benchmark in `../tum_freiburg1_xyz/` is not modified by anything here.

| Path | Contents |
|---|---|
| `runs/tum_fr1_xyz/<config>/` | Outputs of `scratch_pipeline --mode slam`:<br>`trajectory.txt` (TUM format, T_wc, every frame)<br>`trajectory_states.csv`<br>`keyframes.txt`<br>`landmarks.ply`<br>`loops.csv` (every loop candidate and its outcome)<br>`ba_log.csv`<br>`pose_graph_log.csv`<br>`slam_summary.json`<br>`run_meta.json` (wall time, CPU, peak RSS)<br>`command.txt` |
| `runs/bunny/<config>/` | The same outputs for the Bunny. `odometry/` holds the default-mode output (trajectory, pairs, summary). |
| `logs/` | stdout and stderr of every run |
| `evaluation/{tum_fr1_xyz,bunny}.json` | ATE, RPE, SLAM statistics and runtime per configuration. `*_table.txt` gives a one-line summary per configuration. |
| `figures/` | Trajectories after SE(3) alignment, ATE over time, and ablation bar charts |
| `scripts/run_slam.py` | Runs one configuration and records wall time, CPU and peak RSS (`wait4`) |
| `scripts/evaluate_slam.py` | Evaluation against ground truth, run only after estimation. Reuses `../tum_freiburg1_xyz/scripts/traj_metrics.py`. |
| `scripts/make_figures.py` | Draws the figures |

Configurations:

| Name | Flags |
|---|---|
| `slam_default` | `--mode slam` |
| `slam_repeat` | Same as `slam_default`; determinism check |
| `slam_no_ba` | `--no-ba` |
| `slam_no_loop` | `--no-loop-closure` |
| `slam_no_ba_no_loop` | `--no-ba --no-loop-closure` |
| `slam_distortion` | `--distortion` with the fr1 coefficients, TUM only |

The original run directories are kept outside the repository in `~/slam_benchmarks/{tum_freiburg1_xyz_slam,bunny_slam}/`.
