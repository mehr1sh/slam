#!/usr/bin/env python3
"""COLMAP figures from the completed SPARSE model (runs/colmap/diag_pinhole/sparse_txt/0, PINHOLE camera run).
Dense MVS had not finished when this ran (no fused.ply), so no dense figure is produced."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SP = "runs/colmap/diag_pinhole/sparse_txt/0"; OUT = "presentation_results/figures"
plt.rcParams.update({"font.size": 12, "savefig.dpi": 250, "savefig.bbox": "tight"})
pts = np.array([[float(v) for v in l.split()[1:8]] for l in open(f"{SP}/points3D.txt") if l[0] != "#"])
X, C, err = pts[:, :3], pts[:, 3:6] / 255, pts[:, 6]
cam = np.array([[float(v) for v in l.split()[1:8]] for l in open(f"{SP}/images.txt") if l[0] != "#"][0::2])

def q2R(w, x, y, z):
    n = np.sqrt(w*w + x*x + y*y + z*z); w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
centres = np.array([-q2R(*c[:4]).T @ c[4:7] for c in cam])          # camera centre = -R^T t (COLMAP world->camera)
views = np.array([q2R(*c[:4]).T @ np.array([0, 0, 1]) for c in cam])  # optical axis in world
lo, hi = np.percentile(X, 2, axis=0), np.percentile(X, 98, axis=0)
keep = np.all((X >= lo) & (X <= hi), axis=1)
rng = np.random.default_rng(0)

fig = plt.figure(figsize=(16, 7))
for i, (el, az, name) in enumerate([(-60, -90, "view A"), (-25, -50, "view B")]):
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    ax.scatter(*X[keep].T, c=C[keep], s=.6, linewidths=0)
    ax.plot(*centres.T, color="#1f6fb4", lw=1.5, label=f"camera centres ({len(centres)} registered)")
    s = np.arange(0, len(centres), 40)
    ax.quiver(*centres[s].T, *views[s].T, length=.6 * np.ptp(centres, axis=0).max() / 3, color="#1f6fb4", lw=.8)
    ax.view_init(el, az); ax.set_axis_off(); ax.set_title(name)
    r = np.ptp(X[keep], axis=0).max() / 2; c = X[keep].mean(0)
    ax.set_xlim(c[0]-r, c[0]+r); ax.set_ylim(c[1]-r, c[1]+r); ax.set_zlim(c[2]-r, c[2]+r); ax.set_box_aspect((1, 1, 1))
    if i == 0: ax.legend(loc="upper left")
fig.suptitle(f"COLMAP sparse reconstruction: {len(X):,} points (central 96% per axis shown), cameras every 40th frame; SfM frame, arbitrary scale")
fig.savefig(f"{OUT}/B1_colmap_sparse_points_cameras.png"); plt.close(fig)

# B4: COLMAP camera trajectory vs ground truth, from the existing evaluation (Sim(3)-aligned)
M = {m["key"]: m for m in json.load(open("runs/eval/full/metrics.json"))["methods"] if m.get("status") == "evaluated"}
S = json.load(open("runs/eval/full/series.json"))
gt = np.array(S["colmap"]["gt"]); p = np.array(S["colmap"]["sim3_pos"])
fig, axs = plt.subplots(1, 3, figsize=(20, 7))
A = np.vstack([gt, p]); cc = (A.max(0) + A.min(0)) / 2; rr = (A.max(0) - A.min(0)).max() / 2 * 1.06
for ax, (a, b) in zip(axs, [(0, 1), (0, 2), (1, 2)]):
    ax.plot(p[:, a], p[:, b], color="#2e9e4f", lw=1.3, label="COLMAP camera centres (Sim(3)-aligned, scale %.4f)" % M["colmap"]["ate_sim3"]["scale"])
    ax.plot(gt[:, a], gt[:, b], color="black", ls="--", lw=2, label="Ground truth (motion capture)")
    ax.set_xlim(cc[a]-rr, cc[a]+rr); ax.set_ylim(cc[b]-rr, cc[b]+rr); ax.set_aspect("equal"); ax.grid(alpha=.3)
    ax.set_xlabel("xyz"[a] + " [m]"); ax.set_ylabel("xyz"[b] + " [m]"); ax.set_title("xyz"[a].upper() + "xyz"[b].upper())
axs[0].legend(loc="upper left", fontsize=10)
fig.suptitle("COLMAP SfM camera trajectory vs ground truth (ATE %.2f cm after Sim(3))" % (100 * M["colmap"]["ate_sim3"]["rmse_m"]))
fig.savefig(f"{OUT}/B4_colmap_trajectory_vs_gt.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(err, bins=60, color="#2e9e4f"); ax.set_xlabel("per-point mean reprojection error [px]"); ax.set_ylabel("3D points")
ax.set_title("COLMAP sparse model: reprojection error (mean %.2f px)" % err.mean()); ax.grid(alpha=.3)
fig.savefig(f"{OUT}/B5_colmap_reprojection_error_hist.png"); plt.close(fig)
print("colmap figures done", len(X), len(centres))
