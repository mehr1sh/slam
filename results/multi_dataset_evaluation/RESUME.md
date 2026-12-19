# Resuming the paused TUM evaluation matrices

On 2026-12-19 the TUM matrices were paused so TorWIC validation could go first.

## How the pause works

- The frozen binary `~/slam_benchmarks/frozen_71b1126/build/scratch_pipeline` (SHA-256 `bb25759786ef…3c17e`) was renamed to `scratch_pipeline.real`.
- A 3-line stub took its place. The stub does nothing and exits with code 75.
- Jobs already running had loaded the real binary and finished normally, with correct timing and memory figures.
- Every job that had not started recorded `returncode: 75` in a `run_meta.json` placeholder, with no outputs.
- Completed runs (`returncode: 0`) were never touched.

## Resume

```
B=~/slam_benchmarks/frozen_71b1126/build
sha256sum $B/scratch_pipeline.real        # must be bb25759786eff4992661c7c015ea4b98b541157d21eef509cb4868ba1413c17e
mv $B/scratch_pipeline $B/scratch_pipeline.pause-stub && mv $B/scratch_pipeline.real $B/scratch_pipeline
cd results/multi_dataset_evaluation
python3 scripts/run_matrix.py --config config/sequences.json --out-root ~/slam_benchmarks/multi_dataset \
  --binary ~/slam_benchmarks/frozen_71b1126/build/scratch_pipeline \
  --binary-depth-scale ~/slam_benchmarks/frozen_71b1126_depthscale/build/scratch_pipeline \
  --sequences tum_fr1_xyz,tum_fr1_desk,tum_fr1_room,tum_fr2_xyz,tum_fr3_long_office_household --jobs 10
```

On resume, `run_matrix.py`:
- skips runs with return code 0;
- reruns deferred placeholders (return code 75, holding only `run_meta.json`) in place;
- moves any other incomplete directory to `<dir>.incomplete.<time>` and never deletes it.

`STATUS.md` records the state at the pause.
