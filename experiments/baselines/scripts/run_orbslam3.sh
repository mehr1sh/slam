#!/usr/bin/env bash
# ORB-SLAM3 v1.0 (commit 0df83dd, image slam-baselines/orbslam3:v1.0) on the 788 associated fr1_xyz frames.
# Usage (from the repository root):
#   bash experiments/baselines/scripts/run_orbslam3.sh mono  <run_name>
#   bash experiments/baselines/scripts/run_orbslam3.sh rgbd  <run_name> [depth_root]
# depth_root: directory holding depth/<t>.png (default: the original sequence) -- used for the degraded-depth runs.
# Settings: the official Examples/{Monocular,RGB-D}/TUM1.yaml (fr1 calibration incl. distortion, 1000 ORB features,
# DepthMapFactor 5000). Viewer disabled at build time. For mono, SaveTrajectoryEuRoC (all tracked frames,
# timestamps in ns) is added before the stock SaveKeyFrameTrajectoryTUM; rebuilt in the throw-away container.
# The dataset is mounted read-only. Outputs: experiments/baselines/runs/orbslam3/<run_name>/
set -euo pipefail
MODE=$1; NAME=$2
SEQ=${SLAM_TUM_ROOT:?set SLAM_TUM_ROOT to the directory containing rgbd_dataset_freiburg1_xyz}/rgbd_dataset_freiburg1_xyz
DEPTH_ROOT=${3:-$SEQ}
REPO=$(pwd)
DATA=$REPO/experiments/baselines/runs/data/fr1_xyz
OUT=$REPO/experiments/baselines/runs/orbslam3/$NAME
[ -e "$OUT" ] && { echo "refusing to overwrite $OUT"; exit 1; }
mkdir -p "$OUT"
DEPTH_ROOT=$(realpath "$DEPTH_ROOT")
if [ "$MODE" = mono ]; then
  INNER='sed -i "s#SLAM.SaveKeyFrameTrajectoryTUM(\"KeyFrameTrajectory.txt\");#SLAM.SaveTrajectoryEuRoC(\"/out/CameraTrajectory_euroc.txt\"); SLAM.SaveKeyFrameTrajectoryTUM(\"/out/KeyFrameTrajectory.txt\");#" Examples/Monocular/mono_tum.cc && grep -n SaveTrajectoryEuRoC Examples/Monocular/mono_tum.cc && (cd build && make mono_tum 2>&1 | tail -1) && cd /out && /opt/ORB_SLAM3/Examples/Monocular/mono_tum /opt/ORB_SLAM3/Vocabulary/ORBvoc.txt /opt/ORB_SLAM3/Examples/Monocular/TUM1.yaml /data'
  MOUNTS=(-v "$DATA/rgb.txt:/data/rgb.txt:ro" -v "$SEQ/rgb:/data/rgb:ro")
else
  INNER='cd /out && /opt/ORB_SLAM3/Examples/RGB-D/rgbd_tum /opt/ORB_SLAM3/Vocabulary/ORBvoc.txt /opt/ORB_SLAM3/Examples/RGB-D/TUM1.yaml /data /data/associations.txt'
  MOUNTS=(-v "$DATA/associations.txt:/data/associations.txt:ro" -v "$SEQ/rgb:/data/rgb:ro" -v "$DEPTH_ROOT/depth:/data/depth:ro")
fi
{ echo "mode=$MODE depth_root=$DEPTH_ROOT"; echo "docker run --rm ${MOUNTS[*]} -v $OUT:/out slam-baselines/orbslam3:v1.0 bash -c '$INNER'"; } > "$OUT/command.txt"
t0=$(date +%s.%N)
docker run --rm "${MOUNTS[@]}" -v "$OUT:/out" slam-baselines/orbslam3:v1.0 bash -c "$INNER; rc=\$?; chown -R $(id -u):$(id -g) /out; exit \$rc" > "$OUT/run.log" 2>&1 || echo "exit status $?" >> "$OUT/run.log"
echo "wall_seconds $(python3 -c "print(round($(date +%s.%N)-$t0,2))")" >> "$OUT/run.log"
# rgbd_tum writes CameraTrajectory.txt / KeyFrameTrajectory.txt into its cwd (/out)
if [ -f "$OUT/CameraTrajectory_euroc.txt" ]; then   # ns -> s, TUM order already (t tx ty tz qx qy qz qw)
  awk '!/^#/ && NF>=8 {printf "%.6f %s %s %s %s %s %s %s\n", $1/1e9, $2,$3,$4,$5,$6,$7,$8}' "$OUT/CameraTrajectory_euroc.txt" > "$OUT/CameraTrajectory.txt"
fi
tail -4 "$OUT/run.log"; ls "$OUT"
