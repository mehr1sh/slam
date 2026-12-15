#!/usr/bin/env python3
"""Figures for the reconstruction benchmark. All clouds are mapped to the GT world frame with the
trajectory-derived transforms (evaluation/alignment/*.txt). Subsampling is for PLOTTING ONLY and deterministic
(numpy default_rng(0) choice, sorted indices). Same view (elev/azim) and axis limits for every cloud of a scene."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import REPO, BENCH, read_tum, read_ply, xyz, rgb

HERE = os.path.dirname(os.path.abspath(__file__))
RB = os.path.abspath(os.path.join(HERE, ".."))
FIG = os.path.join(RB, "figures"); os.makedirs(FIG, exist_ok=True)
AL = os.path.join(RB, "evaluation", "alignment")
EV = os.path.join(RB, "evaluation", "compare")
DUMP = os.path.join(os.path.expanduser("~"), "slam_benchmarks", "reconstruction", "distances")
C = lambda *p: os.path.join(RB, "clouds", *p)
TUMB = os.path.join(BENCH, "tum_freiburg1_xyz"); SLAMB = os.path.join(BENCH, "tum_freiburg1_xyz_slam", "runs")
COLMAP_DENSE = os.path.join(RB, "colmap_dense", "fused.ply")
DPI = 200


def T(k):
    return np.loadtxt(os.path.join(AL, k + ".txt"), comments="#")


def apply(Tm, X):
    return X @ Tm[:3, :3].T + Tm[:3, 3]


def load(path, tkey, n_max, mesh=False):
    d = read_ply(path)
    X = xyz(d)
    col = rgb(d)
    if tkey:
        X = apply(T(tkey), X)
    idx = np.arange(len(X))
    if len(X) > n_max:
        idx = np.sort(np.random.default_rng(0).choice(len(X), n_max, replace=False))
    c = col[idx] if col is not None else np.full((len(idx), 3), 0.55)
    return X[idx], c, len(X)


def traj(path, tkey):
    _, p, _ = read_tum(path)
    return apply(T(tkey), p) if tkey else p


SCENES = {
    "bunny": dict(view=(20, -60), n=60000, s=0.6, unit=1e3, uname="mm", gt=os.path.join(REPO, "data", "synthetic_bunny", "groundtruth.txt"),
                  clouds=[("SLAM sparse landmarks", C("bunny", "sparse_bunny_slam_poses.ply"), "bunny_slam", 3.0),
                          ("SLAM dense (SLAM poses)", C("bunny", "dense_bunny_slam_poses.ply"), "bunny_slam", None),
                          ("Odometry dense (odometry poses)", C("bunny", "dense_bunny_odometry_poses.ply"), "bunny_odometry", None),
                          ("gt_reference dense (GT poses; eval only)", C("bunny", "dense_bunny_gt_reference_eval_only.ply"), None, None),
                          ("True mesh (bun_zipper vertices)", os.path.join(REPO, "data", "meshes", "bunny", "bun_zipper.ply"), None, None)],
                  trajs=[("GT", os.path.join(REPO, "data", "synthetic_bunny", "groundtruth.txt"), None, "k"),
                         ("SLAM", os.path.join(SLAMB, "bunny", "slam_default", "trajectory.txt"), "bunny_slam", "tab:blue"),
                         ("Odometry", os.path.join(SLAMB, "bunny", "odometry", "trajectory.txt"), "bunny_odometry", "tab:orange")]),
    "tum": dict(view=(35, -120), n=120000, s=0.3, unit=1e2, uname="cm", gt=os.path.join(TUMB, "dataset", "groundtruth_interp.txt"),
                clouds=[("SLAM sparse landmarks", C("tum", "sparse_tum_slam_poses.ply"), "tum_slam", 1.5),
                        ("COLMAP sparse (Sim(3) all frames)", os.path.join(TUMB, "colmap", "sparse_points.ply"), "tum_colmap_sim3_all", 1.5),
                        ("COLMAP sparse (Sim(3) excl. 758, diagnostic)", os.path.join(TUMB, "colmap", "sparse_points.ply"), "tum_colmap_sim3_excl758_diagnostic", 1.5),
                        ("SLAM dense (SLAM poses)", C("tum", "dense_tum_slam_poses.ply"), "tum_slam", None),
                        ("Odometry dense (odometry poses)", C("tum", "dense_tum_odometry_poses.ply"), "tum_odometry", None),
                        ("gt_reference dense (GT poses; PSEUDO-reference)", C("tum", "dense_tum_gt_reference_eval_only.ply"), None, None)]
                + ([("COLMAP dense fused (Sim(3) all frames)", COLMAP_DENSE, "tum_colmap_sim3_all", None)] if os.path.exists(COLMAP_DENSE) else []),
                trajs=[("GT", os.path.join(TUMB, "dataset", "groundtruth_interp.txt"), None, "k"),
                       ("SLAM", os.path.join(SLAMB, "tum_fr1_xyz", "slam_default", "trajectory.txt"), "tum_slam", "tab:blue"),
                       ("Odometry", os.path.join(TUMB, "rgbd_odometry", "trajectory.txt"), "tum_odometry", "tab:orange"),
                       ("COLMAP Sim(3) all", os.path.join(TUMB, "colmap", "trajectory.txt"), "tum_colmap_sim3_all", "tab:red"),
                       ("COLMAP Sim(3) excl. 758 (diag.)", os.path.join(TUMB, "colmap", "trajectory.txt"), "tum_colmap_sim3_excl758_diagnostic", "tab:purple")]),
}


def limits(ref, extra=None, pad=0.05):
    lo, hi = np.percentile(ref, 0.5, 0), np.percentile(ref, 99.5, 0)
    if extra is not None:  # trajectories: include every pose exactly
        lo, hi = np.minimum(lo, extra.min(0)), np.maximum(hi, extra.max(0))
    c, r = (lo + hi) / 2, (hi - lo).max() / 2 * (1 + pad)
    return [(c[i] - r, c[i] + r) for i in range(3)]


def setup(ax, lim, view, title):
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_zlim(*lim[2]); ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=view[0], azim=view[1]); ax.set_title(title, fontsize=9)
    ax.set_xlabel("x [m]", fontsize=7); ax.set_ylabel("y [m]", fontsize=7); ax.set_zlabel("z [m]", fontsize=7)
    ax.tick_params(labelsize=6)


for scene, S in SCENES.items():
    data = [(name, *load(p, tk, S["n"]), ps) for name, p, tk, ps in S["clouds"]]
    ref = [d for d in data if d[0].startswith("gt_reference")][0][1]
    gt_p = traj(S["gt"], None)
    lim = limits(ref)
    for name, X, c, n, ps in data:
        fig = plt.figure(figsize=(7, 7)); ax = fig.add_subplot(projection="3d")
        ax.scatter(*X.T, c=c, s=ps or S["s"], linewidths=0, depthshade=False)
        setup(ax, lim, S["view"], f"{scene}: {name}\n{n} points (plotted {len(X)}), GT world frame")
        fn = f"{scene}_" + "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")[:60] + ".png"
        fig.savefig(os.path.join(FIG, fn), dpi=DPI, bbox_inches="tight"); plt.close(fig)
    k = len(data); cols = 3; rows = (k + cols - 1) // cols
    fig = plt.figure(figsize=(5 * cols, 5 * rows))
    for i, (name, X, c, n, ps) in enumerate(data):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        ax.scatter(*X.T, c=c, s=ps or S["s"], linewidths=0, depthshade=False)
        setup(ax, lim, S["view"], f"{name}\n{n} pts")
    fig.suptitle(f"{scene}: all clouds, same viewpoint and limits (GT world frame)")
    fig.savefig(os.path.join(FIG, f"{scene}_panel_grid.png"), dpi=DPI, bbox_inches="tight"); plt.close(fig)
    # trajectories on geometry
    X, c = [(d[1], d[2]) for d in data if d[0].startswith("gt_reference")][0]
    fig = plt.figure(figsize=(9, 9)); ax = fig.add_subplot(projection="3d")
    ax.scatter(*X.T, c=c, s=S["s"], linewidths=0, depthshade=False, alpha=0.5)
    for lbl, p, tk, col in S["trajs"]:
        P = traj(p, tk)
        ax.plot(*P.T, color=col, lw=1.2, label=lbl, ls="--" if "diag" in lbl else "-")
    setup(ax, limits(ref, gt_p), S["view"], f"{scene}: camera trajectories (aligned to GT) on gt_reference dense geometry")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(os.path.join(FIG, f"{scene}_trajectories_on_geometry.png"), dpi=DPI, bbox_inches="tight"); plt.close(fig)

# quantitative plots from the dumped NN distances
idx = json.load(open(os.path.join(EV, "index.json")))
for scene, unit, uname, tmax in (("bunny", 1e3, "mm", 0.02), ("tum", 1e2, "cm", 0.2)):
    for ref_tag in sorted({n.split("__")[1] for n in idx if n.startswith(scene) and idx[n]["kind"] != "sparse_vs_sparse"}):
        names = [n for n in sorted(idx) if n.startswith(scene) and n.split("__")[1] == ref_tag and idx[n]["kind"] != "sparse_vs_sparse"]
        if not names:
            continue
        ts = np.linspace(0, tmax, 201)
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
        for n in names:
            a = np.fromfile(os.path.join(DUMP, n + "_a_to_b.f32"), dtype="<f4")
            b = np.fromfile(os.path.join(DUMP, n + "_b_to_a.f32"), dtype="<f4")
            ls = "--" if idx[n]["kind"] == "sparse" else "-"
            lbl = n.split("__")[0].replace(scene + "_", "")
            axs[0].plot(ts * unit, [(a <= t).mean() for t in ts], ls, label=lbl)
            axs[1].plot(ts * unit, [(b <= t).mean() for t in ts], ls, label=lbl)
            axs[2].hist(np.clip(a, 0, tmax) * unit, bins=100, range=(0, tmax * unit), histtype="step", density=True, label=lbl)
        axs[0].set_title(f"precision vs threshold (vs {ref_tag})"); axs[1].set_title(f"recall vs threshold (vs {ref_tag})")
        axs[2].set_title(f"accuracy distance A->ref histogram (clipped at {tmax*unit:g} {uname})")
        for ax in axs[:2]:
            ax.set_xlabel(f"threshold [{uname}]"); ax.set_ylim(0, 1.01); ax.grid(alpha=0.3)
        axs[2].set_xlabel(f"distance [{uname}]"); axs[2].set_ylabel("density")
        axs[0].legend(fontsize=7)
        fig.suptitle(f"{scene} vs {ref_tag} (dashed = sparse, solid = dense)")
        fig.savefig(os.path.join(FIG, f"{scene}_prf_hist__{ref_tag}.png"), dpi=DPI, bbox_inches="tight"); plt.close(fig)
print("figures written to", FIG)
