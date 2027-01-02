#!/usr/bin/env bash
# ORB-SLAM3 v1.0 (image localhost/slam-baselines/orbslam3:v1.0, built with rootless podman from ./Dockerfile,
# the archived experiments/baselines/orbslam3/Dockerfile of commit 39f506d; viewer disabled at build time).
# Usage:
#   run_orbslam3.sh rgbd <seq_dir> <assoc.txt> <settings.yaml> <out_dir> <rgb_subdir> <depth_subdir>
#   run_orbslam3.sh mono <seq_dir> <rgb_list.txt> <settings.yaml> <out_dir> <rgb_subdir>
# Only the listed sub-directories of <seq_dir>, the association/list file and the settings file are mounted,
# all read-only. Nothing else of the dataset directory (ground truth, IMU, other sensors) is visible inside the
# container. Ground truth is only used afterwards by the offline evaluators.
set -euo pipefail
MODE=$1; SEQ=$2; LIST=$3; YAML=$4; OUT=$5; RGB=$6; DEPTH=${7:-}
IMG=localhost/slam-baselines/orbslam3:v1.0
[ -e "$OUT/CameraTrajectory.txt" ] && { echo "refusing to overwrite $OUT"; exit 1; }
mkdir -p "$OUT"
cp "$YAML" "$OUT/settings.yaml"
MOUNTS=(-v "$(realpath "$LIST"):/data/list.txt:ro" -v "$(realpath "$YAML"):/data/settings.yaml:ro"
        -v "$(realpath "$SEQ/$RGB"):/data/$RGB:ro")
if [ "$MODE" = rgbd ] || [ "$MODE" = rgbd_mm ]; then
  MOUNTS+=(-v "$(realpath "$SEQ/$DEPTH"):/data/$DEPTH:ro")
  INNER='cd /out && /opt/ORB_SLAM3/Examples/RGB-D/rgbd_tum /opt/ORB_SLAM3/Vocabulary/ORBvoc.txt /data/settings.yaml /data /data/list.txt'
  if [ "$MODE" = rgbd_mm ]; then
    # Multi-map aware output (TorWIC): stock rgbd_tum only calls SaveTrajectoryTUM, which uses the *current* map's
    # keyframes and therefore writes frames of earlier Atlas maps in an inconsistent frame. Additionally call the
    # stock SaveTrajectoryEuRoC, which keeps only frames of the largest map. Output-only change, no algorithm change.
    INNER='sed -i "s#SLAM.SaveTrajectoryTUM(\"CameraTrajectory.txt\");#SLAM.SaveTrajectoryEuRoC(\"/out/CameraTrajectory_largest_map_euroc.txt\"); SLAM.SaveTrajectoryTUM(\"CameraTrajectory.txt\");#" Examples/RGB-D/rgbd_tum.cc && grep -c SaveTrajectoryEuRoC Examples/RGB-D/rgbd_tum.cc && (cd build && make rgbd_tum 2>&1 | tail -1) && '"$INNER"
  fi
else
  # mono_tum reads <dir>/rgb.txt; all tracked frames are saved with SaveTrajectoryEuRoC (ns stamps), as in the
  # archived run_orbslam3.sh, rebuilt inside the throw-away container.
  MOUNTS=(-v "$(realpath "$LIST"):/data/rgb.txt:ro" -v "$(realpath "$YAML"):/data/settings.yaml:ro"
          -v "$(realpath "$SEQ/$RGB"):/data/$RGB:ro")
  INNER='sed -i "s#SLAM.SaveKeyFrameTrajectoryTUM(\"KeyFrameTrajectory.txt\");#SLAM.SaveTrajectoryEuRoC(\"/out/CameraTrajectory_euroc.txt\"); SLAM.SaveKeyFrameTrajectoryTUM(\"/out/KeyFrameTrajectory.txt\");#" Examples/Monocular/mono_tum.cc && grep -c SaveTrajectoryEuRoC Examples/Monocular/mono_tum.cc && (cd build && make mono_tum 2>&1 | tail -1) && cd /out && /opt/ORB_SLAM3/Examples/Monocular/mono_tum /opt/ORB_SLAM3/Vocabulary/ORBvoc.txt /data/settings.yaml /data'
fi
{ echo "mode=$MODE seq=$SEQ list=$LIST yaml=$YAML"; echo "podman run --rm ${MOUNTS[*]} -v $OUT:/out $IMG bash -c '$INNER'"; } > "$OUT/command.txt"
t0=$(date +%s.%N)
podman run --rm --network=none "${MOUNTS[@]}" -v "$(realpath "$OUT"):/out" "$IMG" bash -c "$INNER" > "$OUT/run.log" 2>&1 \
  || echo "exit status $?" >> "$OUT/run.log"
echo "wall_seconds $(python3 -c "print(round($(date +%s.%N)-$t0,2))")" >> "$OUT/run.log"
if [ -f "$OUT/CameraTrajectory_euroc.txt" ]; then   # ns -> s; EuRoC writer order is t tx ty tz qx qy qz qw
  awk '!/^#/ && NF>=8 {printf "%.6f %s %s %s %s %s %s %s\n", $1/1e9, $2,$3,$4,$5,$6,$7,$8}' \
    "$OUT/CameraTrajectory_euroc.txt" > "$OUT/CameraTrajectory.txt"
fi
if [ -f "$OUT/CameraTrajectory_largest_map_euroc.txt" ]; then
  awk '!/^#/ && NF>=8 {printf "%.6f %s %s %s %s %s %s %s\n", $1/1e9, $2,$3,$4,$5,$6,$7,$8}' \
    "$OUT/CameraTrajectory_largest_map_euroc.txt" > "$OUT/CameraTrajectory_largest_map.txt"
fi
tail -3 "$OUT/run.log"
