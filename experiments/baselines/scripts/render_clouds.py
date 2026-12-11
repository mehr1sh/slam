#!/usr/bin/env python3
"""Render fused / sparse point clouds as static images (matplotlib, no GPU / display needed).
Usage: render_clouds.py <fusion_dir> <fig_dir> [extra_cloud.ply:label ...]
For every <key>_cloud.ply in <fusion_dir> (from fuse_rgbd.py): true-colour views from three fixed viewpoints
(same axes limits for every method, taken from the ground-truth fusion) and one view coloured by the distance
to the ground-truth-pose fusion. Extra clouds (e.g. COLMAP sparse/dense, in their own frame) are rendered
in true colour with their own limits. Points are randomly subsampled to <= 120k per panel for plotting only."""
import glob, json, os, sys
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fus, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
ref = o3d.io.read_point_cloud(os.path.join(fus, "groundtruth_cloud.ply"))
R = np.asarray(ref.points)
lo, hi = np.percentile(R, 1, axis=0), np.percentile(R, 99, axis=0)
pad = 0.1 * (hi - lo); lo, hi = lo - pad, hi + pad
VIEWS = [("view A", 25, -60), ("view B", 10, 30), ("top-down", 89, -90)]
meta = json.load(open(os.path.join(fus, "fusion_metrics.json")))["methods"]

def sub(P, C, n=120000):
    if len(P) > n:
        i = rng.choice(len(P), n, replace=False); return P[i], (C[i] if C is not None else None)
    return P, C

def panel(pc, title, path, limits=True, dist=None):
    P = np.asarray(pc.points); C = np.asarray(pc.colors) if pc.has_colors() else None
    fig = plt.figure(figsize=(13, 4.4))
    for k, (name, el, az) in enumerate(VIEWS):
        ax = fig.add_subplot(1, 4 if dist is not None else 3, k + 1, projection="3d")
        p, c = sub(P, C)
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=c if c is not None else "k", s=.15, linewidths=0)
        ax.view_init(el, az); ax.set_title(name, fontsize=8); ax.set_axis_off()
        if limits:
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(np.ptp(np.c_[lo, hi] if limits else np.c_[P.min(0), P.max(0)], axis=1))
    if dist is not None:
        ax = fig.add_subplot(1, 4, 4, projection="3d")
        p, d = sub(P, dist[:, None]); d = d[:, 0]
        sc = ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=np.clip(d, 0, .1), cmap="inferno", s=.15, linewidths=0, vmin=0, vmax=.1)
        ax.view_init(*VIEWS[0][1:]); ax.set_axis_off(); ax.set_title("distance to GT-pose fusion (0-10 cm)", fontsize=8)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(np.ptp(np.c_[lo, hi], axis=1))
        fig.colorbar(sc, ax=ax, shrink=.6, label="m")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

for f in sorted(glob.glob(os.path.join(fus, "*_cloud.ply"))):
    key = os.path.basename(f)[:-len("_cloud.ply")]
    pc = o3d.io.read_point_cloud(f)
    if key == "groundtruth":
        panel(pc, f"RGB-D fusion with ground-truth poses ({len(pc.points):,} points at 1 cm)", os.path.join(out, "recon_groundtruth.png"))
        continue
    d = np.asarray(pc.compute_point_cloud_distance(ref))
    m = meta[key]
    t = (f"{m['label']}: RGB-D fusion with its {m['alignment'].upper()}-aligned poses — accuracy {100 * m['accuracy_mean_m']:.1f} cm, "
         f"completeness@2cm {100 * m['completeness_2cm']:.0f}%")
    panel(pc, t, os.path.join(out, f"recon_{key}.png"), dist=d)
for spec in sys.argv[3:]:  # "path:label" (own frame) or "path:label:gt" (already in the GT frame -> GT limits)
    path, label, *frame = spec.split(":")
    pc = o3d.io.read_point_cloud(path)
    gtf = bool(frame and frame[0] == "gt")
    note = "GT frame via Sim(3)" if gtf else "own SfM frame and scale"
    panel(pc, f"{label} ({len(pc.points):,} points; {note})", os.path.join(out, "recon_" + os.path.basename(path).replace(".ply", ".png")), limits=gtf)
print("rendered ->", out)
