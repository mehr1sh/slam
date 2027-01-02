#!/usr/bin/env bash
# Driver for the local ORB-SLAM3 RGB-D benchmark. Stage "a": 5 TUM (TorWIC Aisle_CCW_Run_1 ran alongside in the first
# attempt, with the stock TUM saver only); stage "c": TorWIC Aisle_CCW_Run_1 (multi-map-aware saver); stage "b": other 3 TorWIC.
# Association files: the exact rgb.txt/depth.txt associations used by our v2 runs (TUM, 20 ms, no GT) and the
# frame-index pairing of image_right/depth_right (TorWIC).
set -u
R=/home/mehirizz/IIITH/RRC/slam/integration-teammate; B=$R/results/baselines; RUN=$B/orbslam3_build/run_orbslam3.sh
A=$B/orbslam3/associations; Y=$B/orbslam3/yaml
tum() { bash $RUN rgbd $HOME/datasets/tum/rgbd_dataset_$2 $A/tum_$1.txt $Y/$3.yaml $B/orbslam3/tum/$1 rgb depth; }
tw()  { bash $RUN rgbd_mm $HOME/datasets/torwic_slam/Jun23/$1 $A/torwic_$1.txt $B/orbslam3/torwic_right.yaml $B/orbslam3/torwic/$1 image_right depth_right; }
if [ "$1" = c ]; then
  tw Aisle_CCW_Run_1
elif [ "$1" = a ]; then
  tum fr1_xyz freiburg1_xyz TUM1 & tum fr1_desk freiburg1_desk TUM1 & tum fr1_room freiburg1_room TUM1 &
  tum fr2_xyz freiburg2_xyz TUM2 & tum fr3_long_office_household freiburg3_long_office_household TUM3 &
  :
else
  tw Aisle_CCW_Run_2 & tw Aisle_CW_Run_1 & tw Aisle_CW_Run_2 &
fi
wait; echo "stage $1 done"
