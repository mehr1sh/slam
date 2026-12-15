# TUM fr1_xyz benchmark: RGB-D odometry, with COLMAP as an RGB-only baseline

Results and method are in **[report.md](report.md)**.

| Path | Contents |
|---|---|
| `config/benchmark_config.json` | Machine, compiler and build flags, parameters, commands, COLMAP configuration |
| `dataset/` | Association (`associations.txt`, `frames.csv`), interpolated ground truth, association statistics |
| `instrumentation/stage_timing.patch` | Stage-timer patch, applied only in a separate worktree. It doesn't change outputs. |
| `rgbd_odometry/` | `trajectory.txt` (TUM format, real timestamps), `frame_metrics.csv`, `stage_timings.csv` (raw, every run), `stage_timing_summary.csv`, `evaluation.json`, `run_logs/`, `figures/` |
| `colmap/` | `database.db`, `sparse/0/{cameras,images,points3D}.bin` (original model), `sparse_txt/0/`, **`sparse_points.ply`** (sparse cloud, image colours), `camera_centres.ply`, `trajectory.txt`, `evaluation.json` (Sim(3)), `diagnostics.json`, `model_analyzer.txt`, `run_logs/`, `figures/` |
| `plots/` | Combined plots from `evaluate.py`; `plots/figures/` holds the side-by-side comparisons |
| `frames_gen/` | Preliminary frame list from the repo's `tum_trajectory_eval` tool, used only to cross-check the association. **Not a benchmark result.** |
| `scripts/` | `associate.py`, `run_benchmark.py`, `evaluate.py`, `colmap_baseline.py`, `colmap_diagnostics.py`, `make_figures.py`, `record_environment.py`, `traj_metrics.py` |

**Alignment:** RGB-D trajectories use rigid SE(3) alignment. COLMAP uses Sim(3), because monocular reconstructions have arbitrary scale. The two are not directly equivalent.

**Size:** `colmap/database.db` (296 MB) is excluded from Git by the root `.gitignore`: no evaluation script reads it, and `scripts/colmap_baseline.py` rebuilds it. `colmap/sparse_txt` (76 MB) stays, because `scripts/colmap_diagnostics.py` and `scripts/make_figures.py` read it.

**Validity:** this COLMAP run is misconfigured: OPENCV camera model without k3, intrinsics refinement off. Its 14.3 cm ATE is not a valid COLMAP result; see `../reconstruction/report.md` section 10 and `docs/BENCHMARKS.md`.
