# Visual-inspection outputs kept out of Git

Two generated outputs in this folder are not committed. Both only display data from saved runs and do not run the estimator.

| Path | Size | Contents | How to regenerate |
|---|---|---|---|
| `interactive/data/` | ~116 MB | Per-frame JPEGs and JS data for `interactive/visual_inspection.html` | `python3 tools/visual_inspection/build_interactive.py CONFIG.json` |
| `videos/*.mp4` | ~31 MB | Tracking videos (full SLAM, the three ablations, VO) on TUM fr1_xyz | `python3 tools/visual_inspection/render_videos.py CONFIG.json` |

`interactive/visual_inspection.html` is committed but needs `interactive/data/` to show anything.

The configs used are not saved. Their keys are documented in each script's docstring:
- `build_interactive.py` uses `out`, `slam_runs` (TUM), `bunny_runs`, `vo_run`, `colmap_model_txt` and `image_width`;
- `render_videos.py` uses the `render_tum.py` config: `out`, `slam_runs`, `vo_run` and `videos`.

The SLAM runs they read come from `--trace-dir` runs of `scratch_pipeline`. The commands are in `bunny_ba/runs/*/command.txt` and `tum_ba/runs/*/cmd.txt`. The TUM BA optimiser traces (368 MB) are not committed either. See `tum_ba/TUM_BA_ANALYSIS.md`.
