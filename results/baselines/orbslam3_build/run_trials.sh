#!/usr/bin/env bash
# Five independent ORB-SLAM3 RGB-D trials per sequence (5 TUM + 4 TorWIC right camera), for the median-of-5 baseline.
# Each trial is the exact invocation of run_all.sh / run_orbslam3.sh (same image, vocabulary, stock TUM1/2/3.yaml,
# torwic_right.yaml, association files, viewer off, multi-map-aware saver on TorWIC); only the output directory
# differs: orbslam3/<dataset>/<seq>/run_<k>/. At most two trials run at once (24-core machine) so that CPU contention
# does not induce extra tracking loss. Usage: run_trials.sh [first_trial] [last_trial]
set -u
R=$(cd "$(dirname "$0")/../../.." && pwd); B=$R/results/baselines; RUN=$B/orbslam3_build/run_orbslam3.sh
A=$B/orbslam3/associations; Y=$B/orbslam3/yaml
FIRST=${1:-1}; LAST=${2:-5}
jobs=()
for k in $(seq "$FIRST" "$LAST"); do
  for s in "fr1_xyz freiburg1_xyz TUM1" "fr1_desk freiburg1_desk TUM1" "fr1_room freiburg1_room TUM1" \
           "fr2_xyz freiburg2_xyz TUM2" "fr3_long_office_household freiburg3_long_office_household TUM3"; do
    set -- $s
    jobs+=("bash $RUN rgbd $HOME/datasets/tum/rgbd_dataset_$2 $A/tum_$1.txt $Y/$3.yaml $B/orbslam3/tum/$1/run_$k rgb depth")
  done
  for r in Aisle_CCW_Run_1 Aisle_CCW_Run_2 Aisle_CW_Run_1 Aisle_CW_Run_2; do
    jobs+=("bash $RUN rgbd_mm $HOME/datasets/torwic_slam/Jun23/$r $A/torwic_$r.txt $B/orbslam3/torwic_right.yaml $B/orbslam3/torwic/$r/run_$k image_right depth_right")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 2 -I{} bash -c '{} > /dev/null 2>&1'
echo "trials $FIRST-$LAST done"
