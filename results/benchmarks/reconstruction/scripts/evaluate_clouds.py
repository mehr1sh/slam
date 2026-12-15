#!/usr/bin/env python3
"""Run scratch_cloud_compare for every (cloud, reference) pair. All clouds are mapped into the GT world frame
with the trajectory-derived transforms from compute_alignments.py (--transform-a / --transform-b).
usage: evaluate_clouds.py BUILD_DIR"""
import json, os, subprocess, sys
from common import REPO, BENCH

BUILD = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
RB = os.path.abspath(os.path.join(HERE, ".."))
EV = os.path.join(RB, "evaluation", "compare")
AL = os.path.join(RB, "evaluation", "alignment")
DUMP = os.path.join(os.path.expanduser("~"), "slam_benchmarks", "reconstruction", "distances")
os.makedirs(EV, exist_ok=True); os.makedirs(DUMP, exist_ok=True)
C = lambda *p: os.path.join(RB, "clouds", *p)
T = lambda k: os.path.join(AL, k + ".txt")
MESH = os.path.join(REPO, "data", "meshes", "bunny", "bun_zipper.ply")
COLMAP_SPARSE = os.path.join(BENCH, "tum_freiburg1_xyz", "colmap", "sparse_points.ply")
COLMAP_DENSE = os.path.join(RB, "colmap_dense", "fused.ply")
BUN = dict(thr="0.001,0.002,0.005,0.01", voxel="0.002", maxd="0.1")
TUM = dict(thr="0.01,0.02,0.05,0.1", voxel="0.01", maxd="1.0")
BREF_V = C("bunny", "dense_bunny_gt_reference_eval_only.ply")
TREF = C("tum", "dense_tum_gt_reference_eval_only.ply")

# (name, kind, scene, A, transform_a, B or ('mesh', path), transform_b)
jobs = [
    ("bunny_sparse_slam__vs_mesh", "sparse", BUN, C("bunny", "sparse_bunny_slam_poses.ply"), T("bunny_slam"), ("mesh", MESH), None),
    ("bunny_sparse_slam__vs_visible_gtref", "sparse", BUN, C("bunny", "sparse_bunny_slam_poses.ply"), T("bunny_slam"), BREF_V, None),
    ("bunny_dense_slam__vs_mesh", "dense", BUN, C("bunny", "dense_bunny_slam_poses.ply"), T("bunny_slam"), ("mesh", MESH), None),
    ("bunny_dense_slam__vs_visible_gtref", "dense", BUN, C("bunny", "dense_bunny_slam_poses.ply"), T("bunny_slam"), BREF_V, None),
    ("bunny_dense_odometry__vs_mesh", "dense", BUN, C("bunny", "dense_bunny_odometry_poses.ply"), T("bunny_odometry"), ("mesh", MESH), None),
    ("bunny_dense_odometry__vs_visible_gtref", "dense", BUN, C("bunny", "dense_bunny_odometry_poses.ply"), T("bunny_odometry"), BREF_V, None),
    ("bunny_dense_gt_reference__vs_mesh", "dense", BUN, BREF_V, None, ("mesh", MESH), None),
    ("tum_sparse_slam__vs_gtref", "sparse", TUM, C("tum", "sparse_tum_slam_poses.ply"), T("tum_slam"), TREF, None),
    ("tum_sparse_colmap_sim3_all__vs_gtref", "sparse", TUM, COLMAP_SPARSE, T("tum_colmap_sim3_all"), TREF, None),
    ("tum_sparse_colmap_sim3_excl758_diagnostic__vs_gtref", "sparse", TUM, COLMAP_SPARSE, T("tum_colmap_sim3_excl758_diagnostic"), TREF, None),
    ("tum_dense_slam__vs_gtref", "dense", TUM, C("tum", "dense_tum_slam_poses.ply"), T("tum_slam"), TREF, None),
    ("tum_dense_odometry__vs_gtref", "dense", TUM, C("tum", "dense_tum_odometry_poses.ply"), T("tum_odometry"), TREF, None),
    ("tum_sparse_slam__vs__sparse_colmap_sim3_all", "sparse_vs_sparse", TUM, C("tum", "sparse_tum_slam_poses.ply"), T("tum_slam"), COLMAP_SPARSE, T("tum_colmap_sim3_all")),
    ("tum_sparse_slam__vs__sparse_colmap_sim3_excl758_diagnostic", "sparse_vs_sparse", TUM, C("tum", "sparse_tum_slam_poses.ply"), T("tum_slam"), COLMAP_SPARSE, T("tum_colmap_sim3_excl758_diagnostic")),
]
if os.path.exists(COLMAP_DENSE):
    for k in ("sim3_all", "sim3_excl758_diagnostic"):
        jobs.append((f"tum_dense_colmap_{k}__vs_gtref", "dense", TUM, COLMAP_DENSE, T("tum_colmap_" + k), TREF, None))
else:
    print("COLMAP dense fused.ply not found at", COLMAP_DENSE, "- skipped")
index = {}
for name, kind, P, A, ta, B, tb in jobs:
    cmd = [os.path.join(BUILD, "scratch_cloud_compare"), "--a", A]
    if isinstance(B, tuple):
        cmd += ["--ref-mesh", B[1], "--mesh-samples", "200000", "--mesh-seed", "1"]
    else:
        cmd += ["--b", B]
    if ta: cmd += ["--transform-a", ta]
    if tb: cmd += ["--transform-b", tb]
    cmd += ["--max-dist", P["maxd"], "--thresholds", P["thr"], "--voxel", P["voxel"], "--out", os.path.join(EV, name + ".json"),
            "--dump-distances", os.path.join(DUMP, name)]
    print("running", name, flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{name}: {r.stderr}")
    d = json.load(open(os.path.join(EV, name + ".json")))
    index[name] = {"kind": kind, "command": cmd}
    print(f"{name:<62} nA={d['n_a']:>7} nB={d['n_b']:>7} acc_med={d['accuracy_a_to_b']['median']*1000:8.2f}mm "
          f"comp_med={d['completeness_b_to_a']['median']*1000:8.2f}mm")
json.dump(index, open(os.path.join(EV, "index.json"), "w"), indent=1)
