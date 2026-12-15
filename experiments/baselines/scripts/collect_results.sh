#!/usr/bin/env bash
# Copy the small evidence files of experiments/baselines/runs (git-ignored working output) into the tracked
# results/benchmarks/tum_fr1_xyz_baselines/. Absolute home-directory paths in copied text are replaced by "~".
# Usage (repository root): bash experiments/baselines/scripts/collect_results.sh
set -euo pipefail
R=experiments/baselines/runs
L=experiments/baselines/logs
D=results/benchmarks/tum_fr1_xyz_baselines
mkdir -p "$D"
cp_s() {  # copy one file, sanitising home paths in text files
  local src=$1 dst=$2
  mkdir -p "$(dirname "$dst")"
  if file -b --mime-encoding "$src" | grep -q binary; then cp "$src" "$dst"; else sed "s#$HOME#~#g" "$src" > "$dst"; fi
}
# evaluation inputs / outputs
cp_s $R/methods.json $D/eval/methods.json
for f in metrics.json eval_stdout.txt; do [ -f $R/eval/full/$f ] && cp_s $R/eval/full/$f $D/eval/$f; done
cp_s $R/eval/modality/ours_rgb_vs_rgbd_pairwise.json $D/eval/ours_rgb_vs_rgbd_pairwise.json
cp_s $R/fusion/fusion_metrics.json $D/fusion/fusion_metrics.json
cp_s $R/data/fr1_xyz/rgb.txt $D/frames/rgb.txt
cp_s $R/data/fr1_xyz/associations.txt $D/frames/associations.txt
# trajectories (TUM format) and per-run provenance
for run in $(ls $R/ours); do
  [ -f $R/ours/$run/trajectory_tum.txt ] || continue
  for f in trajectory_tum.txt audit.json summary.txt command.txt pairs.csv; do
    [ -f $R/ours/$run/$f ] && cp_s $R/ours/$run/$f $D/ours/$run/$f
  done
done
for c in $L/ours_*_cmd.txt; do cp_s $c $D/ours/commands/$(basename $c); done
for run in $(ls $R/orbslam3); do
  for f in CameraTrajectory.txt KeyFrameTrajectory.txt command.txt run.log; do
    [ -f $R/orbslam3/$run/$f ] && cp_s $R/orbslam3/$run/$f $D/orbslam3/$run/$f
  done
done
C=$R/colmap
for f in colmap_stats.json trajectory_tum.txt timing.csv commands.txt; do [ -f $C/diag_pinhole/$f ] && cp_s $C/diag_pinhole/$f $D/colmap/pinhole/$f; done
cp_s $C/diag_pinhole/sparse_txt/0/cameras.txt $D/colmap/pinhole/cameras.txt
for f in timing.csv commands.txt; do cp_s $C/fr1_xyz/$f $D/colmap/full_opencv_failed/$f; done
for f in mapper.log mapper_tri4.log global_mapper.log; do
  mkdir -p $D/colmap/full_opencv_failed/logs; tail -n 40 $C/fr1_xyz/logs/$f | sed "s#$HOME#~#g" > $D/colmap/full_opencv_failed/logs/${f%.log}_tail.log
done
# RANSAC refit guard and M1 matcher experiments
for d in refit_guard m1_mutual; do
  [ -d $R/$d ] || continue
  (cd $R/$d && find . -type f \( -name '*.csv' -o -name '*.json' -o -name 'command.txt' -o -name '*.txt' \) ) | while read -r f; do
    cp_s $R/$d/$f $D/$d/$f
  done
done
for f in build_after_fix.log ctest_after_fix2.log refit_guard_M0.log refit_guard_T0.log refit_guard_full3.log m1_mutual.log; do
  [ -f $L/$f ] && cp_s $L/$f $D/logs/$f
done
echo "collected -> $D ($(du -sh $D | cut -f1))"
