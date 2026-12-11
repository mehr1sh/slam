#!/usr/bin/env bash
# COLMAP dense MVS (PatchMatch stereo, CUDA) on sparse model 0. Separate from the sparse SfM result.
set -euo pipefail
B=experiments/baselines; O=${COLMAP_OUT:-$B/runs/colmap/fr1_xyz}; IMG=$B/runs/data/fr1_xyz/colmap_images; D=$O/dense
C() { pixi run --manifest-path $B/env/pixi.toml colmap "$@"; }
stage() { local name=$1; shift; local t0=$(date +%s.%N); echo "+ colmap $*" >> "$O/commands.txt"
  C "$@" > "$O/logs/$name.log" 2>&1; local t1=$(date +%s.%N)
  echo "$name,$(python3 -c "print(round($t1-$t0,2))")" >> "$O/timing.csv"; }
mkdir -p "$D"
stage image_undistorter image_undistorter --image_path "$IMG" --input_path "$O/sparse/0" --output_path "$D" --output_type COLMAP --max_image_size 640
stage patch_match_stereo patch_match_stereo --workspace_path "$D" --workspace_format COLMAP --PatchMatchStereo.geom_consistency true --PatchMatchStereo.max_image_size 640
stage stereo_fusion stereo_fusion --workspace_path "$D" --workspace_format COLMAP --input_type geometric --output_path "$D/fused.ply"
echo done
