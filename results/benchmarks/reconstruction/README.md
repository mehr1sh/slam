# results/benchmarks/reconstruction

Sparse and dense reconstruction benchmark (Bunny + TUM fr1_xyz). Full write-up: `report.md`.

- `clouds/` - all produced clouds (pose source in each name; `*_gt_reference_eval_only` = GT poses, evaluation reference only). Largest is 15 MB, so nothing had to stay outside; raw run folders are in `~/slam_benchmarks/reconstruction/{runs,dense}`, NN-distance dumps in `~/slam_benchmarks/reconstruction/distances`.
- `evaluation/alignment/` - trajectory-derived cloud->GT transforms; `evaluation/compare/` - `scratch_cloud_compare` JSON per pair; `evaluation/runtime/` - wall/CPU/RSS; `evaluation/recon_summaries/` - fusion stats; `evaluation/tables.md`; `evaluation/bunny_mesh_frame_check.json`.
- `figures/` - cloud renders, panel grids, trajectories on geometry, P/R curves + histograms.
- `scripts/` - `run_timed.py`, `run_dense.sh`, `compute_alignments.py`, `verify_bunny_mesh_frame.py`, `evaluate_clouds.py`, `make_tables.py`, `make_figures.py`, `make_three_way.py` (TUM odometry vs SLAM vs COLMAP tables and figure, read-only over existing results; see report sections 9-10), `eval_colmap_project.py` (independent trajectory evaluation of the user-configured COLMAP project and the historical benchmark model; writes `evaluation/colmap_project/`; report section 10), `common.py`.
- `colmap_dense/`, `scripts/colmap_dense.py` - from a separate COLMAP dense session (not written by this benchmark). The second attempt produced `colmap_dense/fused.ply` (673,450 points; `report.md`, section 1); the first attempt's logs are kept in `colmap_dense/logs_attempt1_stopped_at_view22/`.
