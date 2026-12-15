# RGB-D visual odometry and keyframe SLAM from scratch

A C++17 implementation of RGB-D visual odometry and keyframe-based RGB-D SLAM. The following are written from scratch on
Eigen and the C++ standard library, with no OpenCV in the production code:
- feature detection and description;
- matching and depth association;
- PnP, RANSAC and pose refinement;
- the map, bundle adjustment, place recognition, loop closure and pose-graph optimisation.

Kept separate from the production code:
- an OpenCV/g2o reference implementation;
- experimental ICP and benchmark code;
- evaluation tools and Blender visualisation.

## What is implemented

| Component | Program | Status |
|---|---|---|
| **RGB-D odometry** (frame to frame) | `scratch_pipeline` (default mode) | production configuration **T0**, regression-locked |
| **Keyframe RGB-D SLAM** | `scratch_pipeline --mode slam` | working and tested; see the limitations below |
| **Dense reconstruction** from a finished trajectory | `scratch_reconstruct` | working; never estimates poses |
| **Point-cloud comparison** (evaluation only) | `scratch_cloud_compare` | working |
| Regression locks and multi-seed experiments | `scratch_baseline`, `scratch_experiments` | evaluation harness |
| OpenCV/g2o reference, RGB-D ICP, ORB benchmarks | `reference/`, `experiments/` | not production; OpenCV build only |

**Odometry (T0)** estimates each consecutive pair i → i+1, then chains the relative poses into a camera trajectory T_wc:
1. FAST on an 8-level pyramid with Harris ranking and a 1400-feature budget.
2. Rotated BRIEF descriptors.
3. Mutual nearest-neighbour matching with a 0.87 ratio test.
4. Depth back-projection, rejecting points at depth edges (12 mm).
5. DLT PnP inside RANSAC (650 iterations, 3 px).
6. Levenberg–Marquardt on SE(3) with a Huber loss.

**SLAM** adds the following on top of the same front end:
- tracking against a reference keyframe and its landmarks;
- keyframe selection and a persistent landmark map;
- local bundle adjustment with reprojection and depth residuals;
- bag-of-binary-words place recognition;
- geometrically verified loop closure;
- SE(3) pose-graph optimisation, with keyframe and landmark correction;
- relocalisation.

**Ground truth:** SLAM mode never reads it, and its first keyframe is the identity. Odometry mode uses it only to anchor
frame 0 for display and to score results after estimation.

Lens distortion (Brown–Conrady) is available with `--distortion` and is off by default.

How it works: [`docs/architecture/ARCHITECTURE.md`](docs/architecture/ARCHITECTURE.md).

## Build

Requirements: a C++17 compiler, CMake ≥ 3.16 (presets need ≥ 3.21) and Eigen 3. The pixi environment provides all of them.

```bash
pixi install                                   # optional: toolchain, Eigen, OpenCV, g2o, Sophus from pixi.lock

cmake --preset release                         # = cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build --preset release -j              # executables are written to build/
```

`cmake --preset opencv` (or `pixi run build`) also builds the OpenCV reference library and the experiments.

## Run

From the repository root:

```bash
# odometry on the synthetic Bunny (bundled) -> results/runs/run_bunny/
./build/scratch_pipeline --out results/runs/run_bunny

# SLAM on the synthetic Bunny
./build/scratch_pipeline --mode slam --out results/runs/slam_bunny

# TUM RGB-D fr1_xyz (external dataset; $SLAM_TUM_ROOT is the directory that contains rgbd_dataset_freiburg1_xyz/)
./build/scratch_pipeline --mode slam \
  --tum-frames results/benchmarks/tum_freiburg1_xyz/dataset/frames.csv \
  --tum-sequence "$SLAM_TUM_ROOT/rgbd_dataset_freiburg1_xyz" \
  --intrinsics 517.3,516.5,318.6,255.3 --out results/runs/slam_tum
```

Drop `--mode slam` for odometry on TUM.
- Dataset setup: [`docs/DATA_AND_ARCHIVE.md`](docs/DATA_AND_ARCHIVE.md).
- Every option, the reconstruction and evaluation tools, and the other programs: [`COMMANDS.md`](COMMANDS.md).

## Test

```bash
ctest --preset release                         # 36 tests; about 3 minutes, mostly test_slam_system
# the TUM regression lock (scratch_baseline_lock) is skipped unless SLAM_TUM_ROOT points at the TUM data
SLAM_TUM_ROOT=/path/to/tum ctest --preset release
```

The frozen fixtures in `tests/fixtures/` are checked against SHA-256 manifests by the test `fixture_checksums`.

## Benchmarks

The archived benchmarks live in `results/benchmarks/`. For how to reproduce them, their configurations, their
results and their limitations, see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

On TUM fr1_xyz, the stored runs give an ATE (SE(3)-aligned) of:

| System | ATE (SE(3)) |
|---|---|
| Odometry | 5.79 cm |
| SLAM | 1.73 cm |

These numbers come from one sequence, with one run per configuration.

## Documentation

| Read | For |
|---|---|
| [`docs/architecture/ARCHITECTURE.md`](docs/architecture/ARCHITECTURE.md) | what is implemented, modules, data flow, conventions, SLAM design, known issues |
| [`COMMANDS.md`](COMMANDS.md) | build, test and run commands for every program |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | benchmarks: reproduction, configuration, results, interpretation |
| [`docs/architecture/DATA_FLOW.md`](docs/architecture/DATA_FLOW.md) | one frame pair through the odometry front end, step by step |
| [`docs/architecture/COORDINATE_CONVENTIONS.md`](docs/architecture/COORDINATE_CONVENTIONS.md) | frames, transform directions, file formats |
| [`docs/architecture/MODULE_REFERENCE.md`](docs/architecture/MODULE_REFERENCE.md) | each CMake target, the dependency graph, layering rules |
| [`docs/architecture/LEARNING_PATH.md`](docs/architecture/LEARNING_PATH.md) | the order in which to study the code |
| [`docs/components/`](docs/components/) | why T0 is the default; RGB-D ICP; ORB benchmark; front-end visuals |
| [`docs/FILE_GUIDE.md`](docs/FILE_GUIDE.md) | every source, header, test, script and build file |
| [`docs/DATA_AND_ARCHIVE.md`](docs/DATA_AND_ARCHIVE.md) | datasets, tracked evidence, the external archive |
| [`docs/report/main.pdf`](docs/report/main.pdf) | research progress report (LaTeX source in `docs/report/`) |

## Current limitations

- **Bundle adjustment does not yet improve accuracy on real data.** On synthetic Bunny data it helps (ATE 9.9 → 3.4 mm).
  On TUM fr1_xyz, its depth-noise model is about 10× too optimistic:
  - without loop closure, it raises ATE from 3.2 cm to 5.0 cm;
  - with loop closure, it leaves ATE unchanged.

  Details are in [`ARCHITECTURE.md`](docs/architecture/ARCHITECTURE.md) §11.
- **Real-data evaluation is a single sequence** (TUM fr1_xyz, which has no large loop), with one run per configuration.
  The T0 front end was chosen using results on that same sequence.
- **No planar-degeneracy check:** PnP-RANSAC does not detect planar scenes.
- **Depth scale is uncorrected:** the fr1 depth-scale correction is not applied, which leaves a 3–4 % metric scale bias.
- **Odometry has no recovery:** frame-to-frame odometry drifts, and a failed pair holds the previous pose. Its
  `trajectory.txt` uses frame indices instead of TUM timestamps; SLAM mode writes real timestamps.
- **`--stage2-frontend` and `--legacy` reset all other options,** so give them first.
- **T0 is seed-dependent at larger inter-frame motion** (`docs/components/pipeline.md`, "Production defaults (T0) and why").
- **No final ICP decision:** the two reference ICP variants are both kept.

## Licence

`LICENSE`; third-party material and the Stanford Bunny terms: `THIRD_PARTY_NOTICES.md`.
