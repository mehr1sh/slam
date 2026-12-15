#!/usr/bin/env bash
# COLMAP 4.2.1 (conda-forge CUDA build) on the 788 associated fr1_xyz RGB frames.
# Usage: bash experiments/baselines/scripts/run_colmap.sh   (from the repository root)
# Inputs : experiments/baselines/runs/data/fr1_xyz/colmap_images (symlinks to the original RGB, named <t_rgb>.png)
# Outputs: experiments/baselines/runs/colmap/fr1_xyz/{database.db,sparse/,sparse_txt/,dense/,logs/,timing.csv}
# Calibration: TUM freiburg1 published intrinsics + distortion (k1 k2 p1 p2 k3) as FULL_OPENCV, kept FIXED in BA.
# COLMAP uses the RGB images only; depth is not read.
set -euo pipefail
B=experiments/baselines
O=$B/runs/colmap/fr1_xyz
IMG=$B/runs/data/fr1_xyz/colmap_images
mkdir -p "$O/logs" "$O/sparse" "$O/sparse_txt"
C() { pixi run --manifest-path $B/env/pixi.toml colmap "$@"; }
CAM="517.3,516.5,318.6,255.3,0.2624,-0.9531,-0.0054,0.0026,1.1633,0,0,0"
echo "stage,seconds" > "$O/timing.csv"
stage() { local name=$1; shift; local t0=$(date +%s.%N); echo "+ colmap $*" >> "$O/commands.txt"
  C "$@" > "$O/logs/$name.log" 2>&1; local t1=$(date +%s.%N)
  echo "$name,$(python3 -c "print(round($t1-$t0,2))")" >> "$O/timing.csv"; }
: > "$O/commands.txt"
[ -e "$O/database.db" ] && { echo "refusing to overwrite $O/database.db"; exit 1; }
stage feature_extractor feature_extractor --database_path "$O/database.db" --image_path "$IMG" \
  --ImageReader.camera_model FULL_OPENCV --ImageReader.single_camera 1 --ImageReader.camera_params "$CAM" \
  --FeatureExtraction.use_gpu 1 --SiftExtraction.max_num_features 8192
stage sequential_matcher sequential_matcher --database_path "$O/database.db" \
  --SequentialMatching.overlap 20 --SequentialMatching.quadratic_overlap 1 --FeatureMatching.use_gpu 1
stage mapper mapper --database_path "$O/database.db" --image_path "$IMG" --output_path "$O/sparse" \
  --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_principal_point 0 --Mapper.ba_refine_extra_params 0
for m in "$O"/sparse/*/; do n=$(basename "$m"); mkdir -p "$O/sparse_txt/$n"
  C model_converter --input_path "$m" --output_path "$O/sparse_txt/$n" --output_type TXT > /dev/null 2>&1
  C model_converter --input_path "$m" --output_path "$O/sparse_txt/$n/points.ply" --output_type PLY > /dev/null 2>&1
  C model_analyzer --path "$m" > "$O/logs/model_analyzer_$n.log" 2>&1; done
echo done
