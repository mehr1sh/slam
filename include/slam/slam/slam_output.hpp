#pragma once

// SLAM result files (implemented in src/slam/slam_output.cpp). All poses are Twc (camera-to-world).
//   trajectory.txt         TUM format "timestamp tx ty tz qx qy qz qw", one line per input frame (Map::FrameTwc)
//   trajectory_states.csv  frame,timestamp,state,ref_kf,is_keyframe,inliers
//   keyframes.txt          TUM format, one line per keyframe
//   landmarks.ply          ASCII PLY, x y z of every good landmark
//   loops.csv              one row per LoopCandidateLog
//   ba_log.csv             one row per BundleAdjustmentReport
//   pose_graph_log.csv     one row per PoseGraphReport
//   slam_summary.json      SlamStats
// plus the sparse reconstruction export (WriteSparseReconstruction; additional files, the ones above unchanged):
//   sparse_landmarks.ply   ASCII PLY per good landmark (sorted by id): x y z red green blue landmark_id n_obs;
//                          colour = Keyframe::colour at the landmark's observation in its ref_kf
//   observations.csv       landmark_id,keyframe_id,frame_index,keypoint,u_undist,v_undist,depth_m
//                          (good landmarks by id, observations by keyframe id)
//   cameras.csv            keyframe_id,frame_index,timestamp,tx,ty,tz,qx,qy,qz,qw (keyframe T_wc)
//   cameras.ply            keyframe camera centres (x y z keyframe_id frame_index)

#include <filesystem>

#include "slam/slam/slam_system.hpp"

namespace scratch {

void WriteSparseReconstruction(const Map &map, const std::filesystem::path &out_dir);
void WriteSlamOutputs(const SlamResult &result, const std::filesystem::path &out_dir);

}  // namespace scratch
