#!/usr/bin/env bash
# Dense fusion runs (scratch_reconstruct). Outputs to ~/slam_benchmarks/reconstruction/dense/<scene>_<source>.
# Usage: run_dense.sh BUILD_DIR
set -euo pipefail
BUILD=${1:?build dir}
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
R=$REPO/results/benchmarks/reconstruction
PY=$REPO/.pixi/envs/results/bin/python
O=$HOME/slam_benchmarks/reconstruction/dense
TUMB=$REPO/results/benchmarks/tum_freiburg1_xyz
SLAMB=$REPO/results/benchmarks/tum_freiburg1_xyz_slam/runs
mkdir -p "$O" "$R/evaluation/runtime"
run() { # name poses source args...
  local name=$1 poses=$2 src=$3; shift 3
  "$PY" "$R/scripts/run_timed.py" "$R/evaluation/runtime/$name.json" "$O/$name.log" -- \
    "$BUILD/scratch_reconstruct" --poses "$poses" --pose-source "$src" "$@" --out "$O/$name"
}
BUNNY=(--dataset-dir "$REPO/data/synthetic_bunny" --voxel-size 0.002 --depth-min 0.3 --depth-max 3.0)
run dense_bunny_slam      "$SLAMB/bunny/slam_default/trajectory.txt" slam     "${BUNNY[@]}"
run dense_bunny_odometry  "$SLAMB/bunny/odometry/trajectory.txt"     odometry "${BUNNY[@]}"
run dense_bunny_gt_reference "$REPO/data/synthetic_bunny/groundtruth.txt" gt  "${BUNNY[@]}"
TUM=(--tum-frames "$TUMB/dataset/frames.csv" --tum-sequence "$HOME/datasets/tum/rgbd_dataset_freiburg1_xyz"
     --intrinsics 517.3,516.5,318.6,255.3 --voxel-size 0.01 --depth-min 0.3 --depth-max 3.0)
run dense_tum_slam        "$SLAMB/tum_fr1_xyz/slam_default/trajectory.txt" slam     "${TUM[@]}"
run dense_tum_odometry    "$TUMB/rgbd_odometry/trajectory.txt"             odometry "${TUM[@]}"
run dense_tum_gt_reference "$TUMB/dataset/groundtruth_interp.txt"          gt       "${TUM[@]}"
