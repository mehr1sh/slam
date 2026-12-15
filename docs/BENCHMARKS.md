# Benchmarks

This is the index of every archived benchmark. Each benchmark directory contains:
- the **method and full results** in its own `report.md`;
- a **file map** in `README.md`;
- the **scripts** that produced it in `scripts/`;
- the **raw outputs** and **evaluation files**.

This page does not repeat that material. For each benchmark it says how to reproduce the results, where the
configuration, raw outputs and metrics are, the headline numbers, and what the numbers do and do not show.

**Common conventions:**
- **ATE:**
  - RGB-D methods use SE(3) Umeyama alignment.
  - Monocular (RGB-only) methods need Sim(3), and their numbers are only comparable with our Sim(3) figures.
  - Ground truth is interpolated at RGB timestamps. Frames in ground-truth gaps longer than 50 ms are dropped
    and listed (fr1_xyz: 788 of 792 associated frames are evaluated).
- **RPE:** Sturm et al., at 1 frame and 1 s.

Python for every script below: `.pixi/envs/results/bin/python` (`pixi install -e results`).

---

## 1. RGB-D SLAM vs odometry: TUM fr1_xyz and the synthetic Bunny

`results/benchmarks/tum_freiburg1_xyz_slam/`

| | |
|---|---|
| Reproduce | `report.md` §8. `scripts/run_slam.py` runs one configuration and records wall time, CPU and peak RSS. `scripts/evaluate_slam.py` and `scripts/make_figures.py` produce the rest. `scratch_pipeline` refuses to write inside `results/benchmarks/`, so runs go to an external directory and are copied in. |
| Configuration | `runs/<seq>/<config>/command.txt`, `run_meta.json`; configurations: `slam_default`, `slam_repeat`, `slam_no_ba`, `slam_no_loop`, `slam_no_ba_no_loop`, `slam_distortion` |
| Raw outputs | `runs/` (trajectory, keyframes, landmarks, loop log, BA log, pose-graph log), `logs/` |
| Metrics, plots | `evaluation/{tum_fr1_xyz,bunny}.json`, `evaluation/*_table.txt`, `figures/` |

**Headline (fr1_xyz):**

| Configuration | ATE SE(3) |
|---|---|
| Odometry | 57.9 mm |
| SLAM, default | 17.3 mm |
| SLAM, no BA | 17.4 mm |
| SLAM, no loop closure | 49.8 mm |
| SLAM, no BA and no loop closure | 31.9 mm |
| SLAM with `--distortion` | 16.1 mm |

Sim(3) ATE for the default SLAM run is 16.6 mm.

**Headline (Bunny):**

| Configuration | ATE |
|---|---|
| Odometry | 15.4 mm |
| SLAM, default | 3.4 mm |
| SLAM, no BA | 9.9 mm |

**Verification (2026-12 audit):**
- A fresh build of the current tree reproduces `slam_default` byte for byte. It was rebuilt again after the
  repository cleanup, with the same result.
- An independent evaluator reproduces every stored metric to within 0.02 cm.
- SLAM mode reads no ground truth.

**Interpretation and limits:**
- **Keyframe tracking** is what improves on odometry most.
- **Loop re-observation** removes most of the remaining drift: 37 accepted loops, 0 false positives against ground truth.
- **BA is not beneficial on fr1_xyz.**
  - It raises ATE when loops are off, and leaves it unchanged when they are on.
  - The measured cause is a depth-noise model that is about 10× too optimistic (`docs/architecture/ARCHITECTURE.md` §11).
  - On the noise-free Bunny, BA helps.
- **One sequence, one run per configuration.** `slam_repeat` is byte-identical to `slam_default` because the
  pipeline is deterministic, so it is not an independent repeat. Differences of about 1 mm between configurations are
  not resolved.
- **fr1_xyz has no large loop.** Its "loops" are re-observations of one desk 3–22 s apart.
- **Possible tuning on the test sequence:** the T0 front end was selected partly on fr1_xyz results.

## 2. RGB-D odometry runtime and accuracy, with an RGB-only COLMAP run: TUM fr1_xyz

`results/benchmarks/tum_freiburg1_xyz/`

| | |
|---|---|
| Reproduce | `report.md` §11: `scripts/associate.py` (association and interpolated ground truth; also produces the `dataset/frames.csv` used by every TUM benchmark), `scripts/run_benchmark.py` (warm-up plus 3 timed runs of an instrumented build; patch in `instrumentation/`), `scripts/evaluate.py`, `scripts/colmap_baseline.py`, `scripts/colmap_diagnostics.py`, `scripts/make_figures.py` |
| Configuration | `config/benchmark_config.json` (machine, compiler, flags, parameters, commands), `colmap/colmap_config.json` |
| Raw outputs | `rgbd_odometry/` (trajectory, per-frame metrics, raw stage timings, run logs), `colmap/` (sparse model, TXT export, trajectory, logs; the 296 MB `database.db` is excluded from Git) |
| Metrics, plots | `rgbd_odometry/evaluation.json`, `colmap/evaluation.json`, `colmap/diagnostics.json`, `plots/`, `*/figures/` |

**Headline:**
- Odometry ATE SE(3) is 5.79 cm, with a per-stage runtime breakdown.
- **The COLMAP result in this directory (14.32 cm Sim(3)) is invalid.** The run used an OPENCV camera model without
  k3, with intrinsics refinement disabled. It is kept as a historical record; the report carries a correction banner.

## 3. Reconstruction: sparse and dense clouds, Bunny and TUM fr1_xyz

`results/benchmarks/reconstruction/`

| | |
|---|---|
| Reproduce | `report.md` §8: `scratch_pipeline --mode slam` (sparse landmarks), `scripts/run_dense.sh` (`scratch_reconstruct` with SLAM, odometry and ground-truth poses), `scripts/compute_alignments.py`, `scripts/evaluate_clouds.py` (`scratch_cloud_compare`), `scripts/make_tables.py`, `scripts/make_figures.py`, `scripts/make_three_way.py`, `scripts/eval_colmap_project.py` |
| Configuration | `evaluation/recon_summaries/`, `evaluation/runtime/`, `colmap_dense/colmap_dense_config.json` |
| Raw outputs | `clouds/` (every cloud; the pose source is in the name; `*_gt_reference_eval_only` uses ground-truth poses and is an evaluation reference only), `colmap_dense/fused.ply` |
| Metrics, plots | `evaluation/compare/*.json`, `evaluation/tables.md`, `evaluation/three_way/`, `evaluation/colmap_project/`, `figures/` |

**Headline:**
- **Bunny, against the true mesh:** the dense SLAM cloud has a capped Chamfer of 5.5 mm, against 8.4 mm for odometry.
- **TUM:** the reference cloud is fused from the same depth with ground-truth poses. It is therefore a
  pseudo-reference that favours the RGB-D methods.
- **Capped Chamfer** is the sum of the two mean nearest-neighbour distances, each capped at `--max-dist`.

**COLMAP comparison:** `report.md` §10 replaces the invalid COLMAP numbers of §1–9 (banner at the top of the report).
- A correctly configured COLMAP project on the same frames reaches **1.87 cm Sim(3)** ATE.
- Our RGB-D SLAM reaches 1.66 cm Sim(3) (1.73 cm SE(3)).
- The two are comparable on this sequence:
  - COLMAP uses RGB only and works offline with global optimisation; our system uses RGB-D and runs online.
  - Each figure is a single run.

  This supports no claim that either is superior.

## 4. External baselines: ORB-SLAM3, COLMAP, TSDF fusion (fr1_xyz, 2026-11)

`experiments/baselines/` (tracked) has the report, scripts and presentation figures. The working outputs are several GB
and stay outside Git (see its `.gitignore`).

| | |
|---|---|
| Reproduce | `REPORT.md` §7; isolated pixi environment `experiments/baselines/env/`, ORB-SLAM3 `orbslam3/Dockerfile` |
| Results | `REPORT.md` §2, `presentation_results/{figures,tables}/`. `scripts/collect_results.sh` would copy the small evidence files to `results/benchmarks/tum_fr1_xyz_baselines/`; it has not been run in this tree, so that directory does not exist. |

**Headline** (from that report, measured with the then-current odometry T0, not with SLAM mode):

| Method | Input | ATE |
|---|---|---|
| ORB-SLAM3 RGB-D | RGB-D | 1.03 cm SE(3) |
| ORB-SLAM3 mono | RGB only | 0.94 cm Sim(3) |
| COLMAP (PINHOLE model, intrinsics fixed) | RGB only | 0.99 cm Sim(3) |
| our T0 odometry | RGB-D | 5.52 cm SE(3) |

This is a third COLMAP configuration, separate from the two in §2–3. It used the tracked 788-frame association.

## 5. Front-end configuration study (T0 decision), 2026-11

`results/archive/integration_2026-11/`:
- `README.md` (regeneration commands);
- `analysis_final2.md` (results);
- `raw/` (per-run CSVs over 10 Bunny seeds, 5 stride-4 seeds and 3 full-sequence seeds).

The reasoning is in `docs/components/pipeline.md`, "Production defaults (T0) and why".

## 6. Experimental dense ICP on the Bunny

`results/benchmarks/rgbd_icp/`. It is written only when `icp_sequence` is given this path explicitly (`COMMANDS.md`).

| Method | ATE |
|---|---|
| Point-to-plane ICP | 1.7 mm |
| ICP with pose graph | 1.2 mm |
| Feature baseline | 245 mm |

These come from 36 synthetic frames with noise-free depth. The study is experimental and is not part of production
(`docs/components/rgbd_icp.md`).

## Regression locks (not benchmarks)

`tests/fixtures/` holds frozen Stage-1/2 exports and ATE locks, checked by CTest (`scratch_baseline_lock`,
`fixture_checksums`) and by `tools/pipeline_analysis/run_baseline.sh`. See `tests/fixtures/README.md`.
