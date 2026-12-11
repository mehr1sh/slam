#!/usr/bin/env python3
"""COLMAP dense MVS figures + metrics. Input: runs/fusion/colmap_dense_gtframe.ply and colmap_sparse_gtframe.ply
(COLMAP clouds mapped into the ground-truth frame with the trajectory's GT Sim(3), scripts/cloud_to_gt_frame.py) and
runs/fusion/groundtruth_cloud.ply (TSDF fusion of the TUM depth maps with GT poses, the reference)."""
import json
import numpy as np, open3d as o3d
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "presentation_results"
plt.rcParams.update({"font.size": 12, "savefig.dpi": 250, "savefig.bbox": "tight"})
ref = o3d.io.read_point_cloud("runs/fusion/groundtruth_cloud.ply")
dense = o3d.io.read_point_cloud("runs/fusion/colmap_dense_gtframe.ply")
sparse = o3d.io.read_point_cloud("runs/fusion/colmap_sparse_gtframe.ply")
R = np.asarray(ref.points); lo, hi = np.percentile(R, 1, 0), np.percentile(R, 99, 0); pad = .1 * (hi - lo); lo, hi = lo - pad, hi + pad
rng = np.random.default_rng(0)
def sub(pc, n=150000):
    P, C = np.asarray(pc.points), np.asarray(pc.colors)
    i = rng.choice(len(P), min(n, len(P)), replace=False); return P[i], C[i]
def ax3(ax, pc, title, el, az, s=.2):
    P, C = sub(pc); ax.scatter(*P.T, c=C, s=s, linewidths=0); ax.view_init(el, az); ax.set_axis_off(); ax.set_title(title, fontsize=11)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(np.ptp(np.c_[lo, hi], axis=1))
V = [("view A", 25, -60), ("view B", 10, 30), ("top-down", 89, -90)]
fig = plt.figure(figsize=(18, 6))
for k, (n, el, az) in enumerate(V): ax3(fig.add_subplot(1, 3, k + 1, projection="3d"), dense, n, el, az)
fig.suptitle(f"COLMAP dense MVS (PatchMatch + fusion): {len(dense.points):,} points, RGB only; shown in the GT frame via the trajectory's Sim(3)")
fig.savefig(f"{OUT}/figures/B6_colmap_dense_multiview.png"); plt.close(fig)
fig = plt.figure(figsize=(18, 6))
for k, (pc, t, s) in enumerate([(sparse, f"COLMAP sparse SfM ({len(sparse.points):,} pts)", 1.2),
                                (dense, f"COLMAP dense MVS ({len(dense.points):,} pts)", .2),
                                (ref, f"Reference: TUM depth fused with GT poses ({len(ref.points):,} pts @1 cm)", .2)]):
    ax3(fig.add_subplot(1, 3, k + 1, projection="3d"), pc, t, 25, -60, s)
fig.suptitle("Sparse vs dense vs depth-sensor reconstruction (same viewpoint and axis limits)")
fig.savefig(f"{OUT}/figures/B7_colmap_sparse_vs_dense_vs_depth.png"); plt.close(fig)
crop = o3d.geometry.AxisAlignedBoundingBox(lo, hi)
res = {}
for name, pc in (("colmap_sparse", sparse), ("colmap_dense", dense)):
    c = pc.crop(crop); d1 = np.asarray(c.voxel_down_sample(.01).compute_point_cloud_distance(ref)); d2 = np.asarray(ref.compute_point_cloud_distance(c))
    res[name] = {"points_total": len(pc.points), "points_in_reference_box": len(c.points), "accuracy_mean_m": float(d1.mean()),
                 "accuracy_median_m": float(np.median(d1)), "completeness_2cm": float((d2 < .02).mean()), "outlier_share_5cm": float((d1 > .05).mean())}
json.dump(res, open(f"{OUT}/tables/colmap_cloud_vs_depth_reference.json", "w"), indent=1)
with open(f"{OUT}/tables/colmap_cloud_vs_depth_reference.csv", "w") as f:
    f.write("cloud,points_total,points_in_reference_box,accuracy_mean_cm,accuracy_median_cm,completeness_2cm_pct,points_gt5cm_off_pct\n")
    for k, v in res.items():
        f.write(f"{k},{v['points_total']},{v['points_in_reference_box']},{100*v['accuracy_mean_m']:.2f},{100*v['accuracy_median_m']:.2f},{100*v['completeness_2cm']:.1f},{100*v['outlier_share_5cm']:.1f}\n")
print(open(f"{OUT}/tables/colmap_cloud_vs_depth_reference.csv").read())
