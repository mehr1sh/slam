#!/usr/bin/env python3
"""Bunny BA figures (Figures 1-7) from saved runs + the outputs of bunny_ba_analysis.py.

Usage: bunny_ba_figures.py RUNS_DIR OUT_DIR
  RUNS_DIR/{full,noba,nodepth}/  the same saved runs given to bunny_ba_analysis.py (with trace/)
  OUT_DIR                        the bunny_ba folder holding metrics.json and data/ (written by bunny_ba_analysis.py)

Visualisation only: nothing is re-estimated. Every plotted point is a saved landmark / keyframe / keypoint, mapped into
the mesh frame with one of the two alignments documented in bunny_ba_analysis.py (traj or anchor). The alignment used
is printed on every figure.
"""
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BUNNY_DIR, K_BUNNY, Trace, bunny_image, project, read_tum_traj  # noqa: E402
import bunny_ba_analysis as A  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.dpi": 100, "savefig.bbox": "tight"})
VIEW = dict(elev=12, azim=-58, vertical_axis="y")
COL = {"noba": "#d9480f", "full": "#1c7ed6", "nodepth": "#7048e8", "ref": "#9a9a9a", "gt": "#212529"}
NAME = {"noba": "No BA", "full": "With BA (depth residual on)", "nodepth": "BA, depth residual off"}
DMAX = 10.0   # common linear colour scale for BA vs no BA [mm]
CMAP = "turbo"
SUB = "Bunny synthetic RGB-D (36 frames, noise-free depth). Distances: exact point-to-triangle to bun_zipper.ply."


# ------------------------------------------------------------------ helpers
def rcsv(path):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def pts(out, c, al):
    d = rcsv(os.path.join(out, "data", f"points_{c}_{al}.csv"))
    return np.c_[d["x_m"], d["y_m"], d["z_m"]], d["dist_to_surface_mm"]


def setup(ax, V, title=None, pad=0.06, axes=False):
    lo, hi = V.min(0), V.max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2 + pad * (hi - lo).max()
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1), zoom=1.35); ax.view_init(**VIEW)
    if title:
        ax.set_title(title, fontsize=12, pad=0)
    if not axes:
        ax.set_axis_off()
    else:
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_pane_color((1, 1, 1, 0))
        ax.tick_params(labelsize=6)


def scale_bar(ax, V, length=0.05):
    lo = V.min(0)
    p = np.array([lo[0], lo[1] - 0.01, lo[2]])
    ax.plot([p[0], p[0] + length], [p[1]] * 2, [p[2]] * 2, color="k", lw=2)
    ax.text(p[0] + length / 2, p[1] - 0.012, p[2], f"{length * 1000:.0f} mm", ha="center", va="top", fontsize=8)


def mesh_pts(V, n, seed=0):
    return V[np.random.default_rng(seed).choice(len(V), size=min(n, len(V)), replace=False)]


def stats_line(d):
    return f"median {np.median(d):.2f} | p90 {np.percentile(d, 90):.2f} | mean {d.mean():.2f} | RMS {np.sqrt((d**2).mean()):.2f} mm"


def frustum(ax, R, t, colour, size=0.022, lw=0.8, alpha=1.0):
    fx, fy, cx, cy = K_BUNNY
    c = np.array([[(0 - cx) / fx, (0 - cy) / fy, 1], [(640 - cx) / fx, (0 - cy) / fy, 1],
                  [(640 - cx) / fx, (480 - cy) / fy, 1], [(0 - cx) / fx, (480 - cy) / fy, 1]]) * size
    P = c @ R.T + t
    for p in P:
        ax.plot(*np.c_[t, p], color=colour, lw=lw, alpha=alpha)
    L = np.vstack([P, P[:1]])
    ax.plot(L[:, 0], L[:, 1], L[:, 2], color=colour, lw=lw, alpha=alpha)


def save(fig, path):
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(path))


def metric_table(ax, cols, rows, title=None, fs=9, col_w=None):
    ax.axis("off")
    t = ax.table(cellText=[r[1:] for r in rows], rowLabels=[r[0] for r in rows], colLabels=cols, loc="center",
                 cellLoc="center", colWidths=col_w)
    t.auto_set_font_size(False); t.set_fontsize(fs); t.scale(1, 1.35)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#ced4da")
        if i == 0 or j == -1:
            cell.set_text_props(weight="bold")
    if title:
        ax.set_title(title, fontsize=10, loc="left")


# ------------------------------------------------------------------ stage progression (map error across the run)
def stage_progression(runs, out, V, F, gt):
    """Median landmark-to-surface distance and keyframe position RMS at each recorded map state (anchor alignment)."""
    path = os.path.join(out, "data", "stage_progression.csv")
    surf = A.Surface(V, F)
    Rg, tg = gt[0.0]
    rows = []
    for c in ("full", "noba", "nodepth"):
        tr = Trace(os.path.join(runs, c, "trace"))
        for st in tr.stages:
            name = st["stage"]
            if name.startswith("ba_"):
                continue  # local BA calls are summarised in ba_calls_*.csv
            kfs, lms, _ = tr.stage_data(int(st["id"]))
            if not lms:
                continue
            ids = sorted(lms)
            P = np.array([lms[k][0] for k in ids]) @ Rg.T + tg
            d = 1e3 * surf.distance(P)
            ke = [np.linalg.norm(Rg @ kfs[k][3] + tg - gt[float(kfs[k][0])][1]) for k in kfs if not kfs[k][1]]
            rows.append([c, st["id"], name, len(kfs), len(ids), round(float(np.median(d)), 3),
                         round(float(np.percentile(d, 90)), 3), round(1e3 * float(np.sqrt(np.mean(np.square(ke)))), 3)])
            print(c, rows[-1])
    A.write_csv(path, ["config", "stage_id", "stage", "keyframes", "landmarks", "median_dist_mm", "p90_dist_mm",
                       "kf_pos_rms_mm"], rows)
    return rows


# ------------------------------------------------------------------ Figure 1
def fig1(out, V, Vobs, M):
    Pn, _ = pts(out, "noba", "traj")
    Pf, _ = pts(out, "full", "traj")
    fig = plt.figure(figsize=(18, 7.2))
    S = 1.6
    for i, (P, title, col) in enumerate([(mesh_pts(Vobs, 4000), "Reference mesh (observed vertices, 4,000 shown)", COL["ref"]),
                                         (Pn, f"No BA: {len(Pn):,} landmarks", COL["noba"]),
                                         (Pf, f"With BA: {len(Pf):,} landmarks", COL["full"])]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        if i:
            G = mesh_pts(Vobs, 6000, 1)
            ax.scatter(G[:, 0], G[:, 1], G[:, 2], s=0.3, c="#dee2e6", depthshade=False)
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=S, c=col, depthshade=False, linewidths=0)
        setup(ax, V, title)
        scale_bar(ax, V)
    r = M["runs"]
    fig.suptitle("Bunny sparse map: no BA vs BA, same viewpoint, scale and point size", fontsize=15, y=0.98)
    fig.text(0.5, 0.02, "Each SLAM map is mapped into the mesh frame with the SE(3) alignment of its own trajectory (the ATE "
             f"alignment). Light grey in the SLAM panels = reference surface. Median distance to surface: no BA "
             f"{r['noba']['traj']['median_mm']:.2f} mm, BA {r['full']['traj']['median_mm']:.2f} mm. Different runs: "
             f"{r['noba']['keyframes']}/{r['full']['keyframes']} keyframes.\n" + SUB, ha="center", fontsize=9, color="#495057")
    fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0.08, wspace=-0.05)
    save(fig, os.path.join(out, "before_after", "fig1_bunny_noba_vs_ba_vs_reference.png"))


# ------------------------------------------------------------------ Figure 2
def fig2(out, V, Vobs, M, al):
    Pn, dn = pts(out, "noba", al)
    Pf, df = pts(out, "full", al)
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.12, wspace=0.15)
    norm = Normalize(0, DMAX)
    for j, (P, d, c) in enumerate([(Pn, dn, "noba"), (Pf, df, "full")]):
        ax = fig.add_subplot(gs[0, j], projection="3d")
        G = mesh_pts(Vobs, 6000, 1)
        ax.scatter(G[:, 0], G[:, 1], G[:, 2], s=0.3, c="#e9ecef", depthshade=False)
        o = np.argsort(d)
        sc = ax.scatter(P[o, 0], P[o, 1], P[o, 2], s=2.2, c=np.minimum(d[o], DMAX), cmap=CMAP, norm=norm,
                        depthshade=False, linewidths=0)
        setup(ax, V, f"{NAME[c]}\n{stats_line(d)}")
    cax = fig.add_axes([0.665, 0.55, 0.008, 0.3])
    cb = fig.colorbar(sc, cax=cax); cb.set_label(f"distance to mesh surface [mm] (clipped at {DMAX:.0f})")
    # metrics table on the right of row 1
    r = M["runs"]
    axT = fig.add_subplot(gs[0, 2]); axT.set_position([0.73, 0.5, 0.26, 0.4])
    m = {c: r[c][al] for c in ("noba", "full")}
    rows = [["accuracy median (1-sided)", *[f"{m[c]['median_mm']:.2f}" for c in m]],
            ["accuracy p90 (1-sided)", *[f"{m[c]['p90_mm']:.2f}" for c in m]],
            ["accuracy mean (1-sided)", *[f"{m[c]['mean_mm']:.2f}" for c in m]],
            ["accuracy RMS (1-sided)", *[f"{m[c]['rms_mm']:.2f}" for c in m]],
            ["completeness mean (1-sided)", *[f"{m[c]['completeness_mean_mm']:.2f}" for c in m]],
            ["Chamfer-L1 (symmetric)", *[f"{m[c]['chamfer_l1_mm']:.2f}" for c in m]],
            ["Chamfer-L1, density-matched*", *[f"{m[c]['density_matched_chamfer_l1_mm']:.2f}" for c in m]]]
    for tau in (1, 2, 5):
        rows.append([f"precision / recall / F @{tau} mm", *[f"{m[c][f'precision@{tau}mm']:.2f} / {m[c][f'recall@{tau}mm']:.2f} / "
                                                           f"{m[c][f'fscore@{tau}mm']:.2f}" for c in m]])
    rows.append(["landmarks", *[f"{m[c]['n_points']:,}" for c in m]])
    metric_table(axT, ["No BA", "With BA"], rows, fs=8.5, col_w=[0.32, 0.32])
    axT.text(0, -0.05, "Distances in mm. Accuracy: landmark -> surface. Completeness: observed reference vertex -> nearest\n"
             "landmark (sparse maps, so large for both). *mean over 20 random subsets of 2,531 landmarks\n"
             "(size of the smallest map) to remove the density advantage of the larger map.",
             transform=axT.transAxes, fontsize=7.5, va="top", color="#495057")
    # distribution + CDF + per-config box
    ax = fig.add_subplot(gs[1, 0])
    bins = np.linspace(0, 15, 61)
    for d, c in ((dn, "noba"), (df, "full")):
        ax.hist(d, bins, color=COL[c], alpha=0.55, label=f"{NAME[c]} (n={len(d):,})", density=True)
        ax.axvline(np.median(d), color=COL[c], ls="--", lw=1.2)
    ax.set_xlabel("landmark distance to surface [mm]"); ax.set_ylabel("density"); ax.legend(fontsize=8)
    ax.set_title("Distribution (dashed = median)", loc="left")
    ax = fig.add_subplot(gs[1, 1])
    for d, c in ((dn, "noba"), (df, "full")):
        s = np.sort(d)
        ax.plot(s, np.arange(1, len(s) + 1) / len(s), color=COL[c], lw=2, label=NAME[c])
    for tau in (1, 2, 5):
        ax.axvline(tau, color="#adb5bd", lw=0.8, ls=":")
    ax.set_xlim(0, 15); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    ax.set_xlabel("distance threshold [mm]"); ax.set_ylabel("fraction of landmarks within (precision)")
    ax.set_title("Cumulative distribution (dotted: 1, 2, 5 mm)", loc="left"); ax.legend(fontsize=8, loc="lower right")
    ax = fig.add_subplot(gs[1, 2])
    rows = list(csv.DictReader(open(os.path.join(out, "data", "seed_variation.csv"))))
    for k, c in enumerate(("noba", "full")):
        v = [float(x["median_dist_mm"]) for x in rows if x["config"] == c]
        ax.scatter([k] * len(v), v, color=COL[c], s=40, zorder=3)
        ax.plot([k - 0.15, k + 0.15], [min(v)] * 2, color=COL[c]); ax.plot([k - 0.15, k + 0.15], [max(v)] * 2, color=COL[c])
    ax.set_xticks([0, 1], ["No BA", "With BA"]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, None); ax.grid(alpha=0.3, axis="y")
    ax.set_ylabel("median distance to surface [mm]")
    ax.set_title("Repeated runs: default seed + seeds 1-3 (traj alignment)", loc="left")
    alname = {"traj": "SE(3) trajectory alignment (as ATE), identical procedure for both runs",
              "anchor": "anchor alignment (GT pose of frame 0; nothing fitted to the estimate)"}[al]
    fig.suptitle(f"Landmark-to-surface error, no BA vs BA, common colour scale 0-{DMAX:.0f} mm", fontsize=15, y=0.97)
    fig.text(0.5, 0.925, f"Alignment: {alname}. " + SUB, ha="center", fontsize=9, color="#495057")
    save(fig, os.path.join(out, "error_maps", f"fig2_error_maps_noba_vs_ba_{al}.png"))


# ------------------------------------------------------------------ Figure 3
def fig3(out, V, Vobs, M):
    d = rcsv(os.path.join(out, "data", "final_ba_landmarks_full.csv"))
    B = np.c_[d["x_before"], d["y_before"], d["z_before"]]
    Af = np.c_[d["x_after"], d["y_after"], d["z_after"]]
    mv = d["move_mm"]
    D = Af - B
    # how much of the displacement is a single rigid motion of the whole map?
    s, R, t = A.umeyama_align(B, Af, scale=False)
    resid = 1e3 * np.linalg.norm(B @ R.T + t - Af, axis=1)
    mean_vec = 1e3 * D.mean(0)
    # stratified sample for arrows
    rng = np.random.default_rng(0)
    q = np.quantile(mv, np.linspace(0, 1, 11))
    sel = np.concatenate([rng.choice(np.where((mv >= a) & (mv <= b))[0], size=min(15, ((mv >= a) & (mv <= b)).sum()), replace=False)
                          for a, b in zip(q[:-1], q[1:])])
    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1], hspace=0.15, wspace=0.12)
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    G = mesh_pts(Vobs, 6000, 1)
    ax.scatter(G[:, 0], G[:, 1], G[:, 2], s=0.3, c="#dee2e6", depthshade=False)
    ax.scatter(B[sel, 0], B[sel, 1], B[sel, 2], s=10, c="#e03131", depthshade=False, label="before final BA")
    ax.scatter(Af[sel, 0], Af[sel, 1], Af[sel, 2], s=10, c="#1971c2", depthshade=False, label="after final BA")
    ex = 3.0
    ax.quiver(B[sel, 0], B[sel, 1], B[sel, 2], ex * D[sel, 0], ex * D[sel, 1], ex * D[sel, 2], color="#343a40", lw=0.7,
              arrow_length_ratio=0.25)
    setup(ax, V, f"{len(sel)} landmarks (stratified by displacement),\narrows exaggerated x{ex:.0f}")
    ax.legend(loc="lower left", fontsize=8, markerscale=1.5)
    ax = fig.add_subplot(gs[0, 1], projection="3d")
    ax.scatter(G[:, 0], G[:, 1], G[:, 2], s=0.3, c="#dee2e6", depthshade=False)
    sc = ax.scatter(Af[:, 0], Af[:, 1], Af[:, 2], s=2, c=mv, cmap="viridis", depthshade=False, linewidths=0)
    setup(ax, V, f"All {len(mv):,} landmarks after final BA,\ncoloured by displacement magnitude")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.0); cb.set_label("displacement by final BA [mm]")
    ax = fig.add_subplot(gs[0, 2], projection="3d")
    norm = Normalize(0, DMAX)
    o = np.argsort(d["dist_after_mm"])
    ax.scatter(G[:, 0], G[:, 1], G[:, 2], s=0.3, c="#dee2e6", depthshade=False)
    sc2 = ax.scatter(Af[o, 0], Af[o, 1], Af[o, 2], s=2, c=np.minimum(d["dist_after_mm"][o], DMAX), cmap=CMAP, norm=norm,
                     depthshade=False, linewidths=0)
    setup(ax, V, "After final BA, coloured by distance to surface")
    cb = fig.colorbar(sc2, ax=ax, shrink=0.6, pad=0.0); cb.set_label(f"distance to surface [mm] (0-{DMAX:.0f})")
    ax = fig.add_subplot(gs[1, 0])
    bins = np.linspace(0, 14, 57)
    ax.hist(d["dist_before_mm"], bins, color="#e03131", alpha=0.55, label=f"before final BA  ({stats_line(d['dist_before_mm'])})")
    ax.hist(d["dist_after_mm"], bins, color="#1971c2", alpha=0.55, label=f"after final BA  ({stats_line(d['dist_after_mm'])})")
    ax.set_xlabel("landmark distance to surface [mm]"); ax.set_ylabel("landmarks"); ax.legend(fontsize=7.5)
    ax.set_title("Same 3,419 landmarks, same anchor alignment", loc="left")
    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(d["dist_before_mm"], d["dist_after_mm"], s=3, alpha=0.4, color="#495057", linewidths=0)
    lim = max(d["dist_before_mm"].max(), d["dist_after_mm"].max()) * 1.02
    ax.plot([0, lim], [0, lim], "k--", lw=0.8, label="no change")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("distance before final BA [mm]"); ax.set_ylabel("distance after final BA [mm]")
    fr = (d["dist_after_mm"] < d["dist_before_mm"]).mean()
    ax.set_title(f"Per landmark: {100 * fr:.1f}% end closer to the surface", loc="left"); ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 2])
    ax.hist(mv, 50, color="#2f9e44", alpha=0.7, label="total displacement")
    ax.hist(resid, 50, color="#868e96", alpha=0.7, label="after removing the best single rigid motion")
    ax.set_xlabel("displacement [mm]"); ax.set_ylabel("landmarks"); ax.legend(fontsize=8)
    ax.set_title(f"Displacement: median {np.median(mv):.2f} mm; non-rigid part median {np.median(resid):.2f} mm", loc="left",
                 fontsize=10)
    fig.suptitle("What the final BA does to the landmarks (full run; identical landmark set before and after)", fontsize=15, y=0.97)
    fig.text(0.5, 0.925, "Anchor alignment: X_world = T_wc_gt(frame 0) X_slam (keyframe 0 is fixed by BA), so before and after share one "
             f"transform and nothing is fitted. Mean displacement vector [{mean_vec[0]:.1f}, {mean_vec[1]:.1f}, {mean_vec[2]:.1f}] mm. "
             "The before state is the map after loop closure (pose-graph optimisation + fusion + loop BA).",
             ha="center", fontsize=9, color="#495057")
    save(fig, os.path.join(out, "landmark_displacements", "fig3_final_ba_landmark_displacement.png"))
    return {"rigid_part_rot_deg": float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))),
            "rigid_part_trans_mm": float(1e3 * np.linalg.norm(t)), "nonrigid_median_mm": float(np.median(resid)),
            "nonrigid_p90_mm": float(np.percentile(resid, 90)), "mean_displacement_vec_mm": mean_vec.tolist(),
            "n_arrow_landmarks": int(len(sel))}


# ------------------------------------------------------------------ Figure 4
def fig4(runs, out, V, Vobs, gt):
    tr = Trace(os.path.join(runs, "full", "trace"))
    sid = {s["stage"]: int(s["id"]) for s in tr.stages}
    kb, lb, _ = tr.stage_data(sid["final_ba_before"])
    ka, la, _ = tr.stage_data(sid["final_ba_after"])
    Rg, tg = gt[0.0]
    W = lambda R, t: (Rg @ R, Rg @ t + tg)  # noqa: E731
    cam = rcsv(os.path.join(out, "data", "final_ba_cameras_full.csv"))
    gts = sorted(gt)
    GT = np.array([gt[k][1] for k in gts])
    fig = plt.figure(figsize=(19, 10.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1, 1], hspace=0.25, wspace=0.08)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    G = mesh_pts(Vobs, 5000, 1)
    ax.scatter(G[:, 0], G[:, 1], G[:, 2], s=0.3, c="#ced4da", depthshade=False)
    La = np.array([la[k][0] for k in sorted(la)]) @ Rg.T + tg
    ax.scatter(La[::3, 0], La[::3, 1], La[::3, 2], s=0.8, c="#74c0fc", depthshade=False, label="map after final BA (1/3 shown)")
    ax.plot(GT[:, 0], GT[:, 1], GT[:, 2], color=COL["gt"], lw=1.2, label="ground-truth camera path (36 frames)")
    for kfs, col, lab in ((kb, "#e03131", "keyframes before final BA"), (ka, "#1971c2", "keyframes after final BA")):
        P = []
        for k in sorted(kfs):
            R, t = W(kfs[k][2], kfs[k][3]); P.append(t)
            frustum(ax, R, t, col)
        P = np.array(P)
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=10, c=col, depthshade=False, label=lab)
    for k in sorted(kb):
        f = float(kb[k][0]); R, t = gt[f]
        frustum(ax, R, t, COL["gt"], lw=0.5, alpha=0.6)
    allp = np.vstack([V, GT])
    setup(ax, allp, "Keyframe frusta before (red) and after (blue) final BA, GT frusta (black)", axes=False)
    ax.legend(loc="lower left", fontsize=8)
    ax = fig.add_subplot(gs[0, 1])
    o = np.argsort(cam["frame"])
    ax.plot(cam["frame"][o], cam["pos_err_before_mm"][o], "o-", color="#e03131", label=f"before final BA (RMS "
            f"{np.sqrt(np.mean(cam['pos_err_before_mm']**2)):.2f} mm)")
    ax.plot(cam["frame"][o], cam["pos_err_after_mm"][o], "o-", color="#1971c2", label=f"after final BA (RMS "
            f"{np.sqrt(np.mean(cam['pos_err_after_mm']**2)):.2f} mm)")
    ax.set_xlabel("frame"); ax.set_ylabel("keyframe position error vs GT [mm]"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("Per-keyframe position error (anchor alignment, keyframe 0 fixed)", loc="left")
    # rotation errors
    ax = fig.add_subplot(gs[1, 1])
    rb, ra, fr = [], [], []
    for k in sorted(kb):
        f = float(kb[k][0]); Rgt = gt[f][0]
        for kfs, L in ((kb, rb), (ka, ra)):
            R, _ = W(kfs[k][2], kfs[k][3])
            L.append(np.degrees(np.arccos(np.clip((np.trace(Rgt.T @ R) - 1) / 2, -1, 1))))
        fr.append(f)
    ax.plot(fr, rb, "o-", color="#e03131", label=f"before (RMS {np.sqrt(np.mean(np.square(rb))):.3f} deg)")
    ax.plot(fr, ra, "o-", color="#1971c2", label=f"after (RMS {np.sqrt(np.mean(np.square(ra))):.3f} deg)")
    ax.set_xlabel("frame"); ax.set_ylabel("keyframe rotation error vs GT [deg]"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("Per-keyframe rotation error", loc="left")
    fig.suptitle("Camera poses before and after the final BA (full run): poses and landmarks are refined jointly", fontsize=15, y=0.97)
    fig.text(0.5, 0.925, "Same keyframes, same anchor transform (GT pose of frame 0) for before and after; ground truth is used only for "
             "plotting/evaluation. GT trajectory and GT frusta in black.", ha="center", fontsize=9, color="#495057")
    save(fig, os.path.join(out, "camera_poses", "fig4_final_ba_camera_poses.png"))
    return {"kf_rot_rms_before_deg": float(np.sqrt(np.mean(np.square(rb)))), "kf_rot_rms_after_deg": float(np.sqrt(np.mean(np.square(ra))))}


# ------------------------------------------------------------------ Figure 5
def fig5(runs, out):
    tr = Trace(os.path.join(runs, "full", "trace"))
    sid = {s["stage"]: int(s["id"]) for s in tr.stages}
    kb, lb, ob = tr.stage_data(sid["final_ba_before"])
    ka, la, oa = tr.stage_data(sid["final_ba_after"])
    kps = tr.keypoints()
    per_kf = {}
    allb, alla = [], []
    for lm, kf, kp in ob:
        if lm not in la or kf not in ka:
            continue
        fr = kb[kf][0]
        x, y = kps[fr][kp, 1], kps[fr][kp, 2]
        ub, zb = project(K_BUNNY, kb[kf][2], kb[kf][3], lb[lm][0][None])
        ua, za = project(K_BUNNY, ka[kf][2], ka[kf][3], la[lm][0][None])
        if zb[0] <= 0 or za[0] <= 0:
            continue
        per_kf.setdefault(kf, []).append((x, y, ub[0], ua[0]))
        allb.append(np.hypot(*(ub[0] - (x, y)))); alla.append(np.hypot(*(ua[0] - (x, y))))
    allb, alla = np.array(allb), np.array(alla)
    score = {}
    for kf, L in per_kf.items():
        if len(L) < 40:
            continue
        a = np.array([[x, y, *ub, *ua] for x, y, ub, ua in L])
        eb = np.hypot(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]); ea = np.hypot(a[:, 4] - a[:, 0], a[:, 5] - a[:, 1])
        score[kf] = np.median(eb) - np.median(ea)
    order = sorted(score, key=score.get)
    picks = [("largest change", order[-1]), ("typical change", order[len(order) // 2])]
    rows = [[kf, kb[kf][0], len(per_kf[kf]), round(score[kf], 4)] for kf in order]
    A.write_csv(os.path.join(out, "data", "reprojection_change_per_keyframe.csv"),
                ["keyframe", "frame", "observations", "median_before_minus_after_px"], rows)
    fig = plt.figure(figsize=(19, 13))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.75], hspace=0.22, wspace=0.22)
    EX = 20
    for i, (why, kf) in enumerate(picks):
        fr = kb[kf][0]
        im = np.asarray(Image.open(bunny_image(fr)).convert("L"))
        a = np.array([[x, y, *ub, *ua] for x, y, ub, ua in per_kf[kf]])
        for j, (lab, cu, col) in enumerate((("before final BA", 2, "#ff6b6b"), ("after final BA", 4, "#4dabf7"))):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(im, cmap="gray", vmin=0, vmax=180)
            e = np.hypot(a[:, cu] - a[:, 0], a[:, cu + 1] - a[:, 1])
            ax.scatter(a[:, 0], a[:, 1], s=14, facecolors="none", edgecolors="#ffd43b", lw=0.8, label="observed keypoint")
            ax.scatter(a[:, cu], a[:, cu + 1], s=10, marker="x", color=col, lw=0.8, label=f"projected landmark ({lab})")
            for r in a:
                ax.plot([r[0], r[0] + EX * (r[cu] - r[0])], [r[1], r[1] + EX * (r[cu + 1] - r[1])], color=col, lw=0.7)
            x0, x1 = a[:, 0].min() - 40, a[:, 0].max() + 40; y0, y1 = a[:, 1].min() - 40, a[:, 1].max() + 40
            ax.set_xlim(max(0, x0), min(640, x1)); ax.set_ylim(min(480, y1), max(0, y0)); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"Frame {fr} (keyframe {kf}, {why}), {lab}\nreprojection median {np.median(e):.2f} px, RMS "
                         f"{np.sqrt(np.mean(e**2)):.2f} px, n = {len(e)}", fontsize=10, loc="left")
            ax.legend(loc="lower right", fontsize=7, framealpha=0.8)
    ax = fig.add_subplot(gs[0, 2])
    bins = np.linspace(0, 4, 81)
    ax.hist(allb, bins, color="#ff6b6b", alpha=0.6, label=f"before: median {np.median(allb):.2f}, RMS {np.sqrt(np.mean(allb**2)):.2f} px")
    ax.hist(alla, bins, color="#4dabf7", alpha=0.6, label=f"after: median {np.median(alla):.2f}, RMS {np.sqrt(np.mean(alla**2)):.2f} px")
    ax.set_xlabel("reprojection error [px]"); ax.set_ylabel("observations"); ax.legend(fontsize=8)
    ax.set_title(f"All {len(alla):,} observations kept by final BA", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1, 2])
    ks = sorted(score, key=lambda k: kb[k][0])
    ax.bar([kb[k][0] for k in ks], [score[k] for k in ks], color="#495057")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("frame"); ax.set_ylabel("median reprojection: before - after [px]"); ax.grid(alpha=0.3, axis="y")
    ax.set_title("Per keyframe (> 0 = final BA reduced the residual)", loc="left", fontsize=10)
    fig.suptitle("Reprojection before and after the final BA on the real Bunny RGB frames (full run)", fontsize=15, y=0.95)
    fig.text(0.5, 0.915, f"Error vectors drawn from the observed keypoint towards the projection, exaggerated x{EX}. Residuals are "
             "computed in the SLAM frame (no alignment needed). Keyframes chosen by rule: largest and median per-keyframe change.",
             ha="center", fontsize=9, color="#495057")
    save(fig, os.path.join(out, "reprojection", "fig5_final_ba_reprojection.png"))
    return {"reproj_before_median_px": float(np.median(allb)), "reproj_after_median_px": float(np.median(alla)),
            "reproj_before_rms_px": float(np.sqrt(np.mean(allb ** 2))), "reproj_after_rms_px": float(np.sqrt(np.mean(alla ** 2))),
            "frames_shown": [int(kb[k][0]) for _, k in picks]}


# ------------------------------------------------------------------ Figure 6
def fig6(runs, out, V, Vobs, M, gt):
    r = M["runs"]
    fig = plt.figure(figsize=(19, 12))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.3, 1], hspace=0.2, wspace=0.25, right=0.9)
    norm = LogNorm(0.3, 60)
    G = mesh_pts(Vobs, 6000, 1)
    D = {}
    for j, c in enumerate(("full", "nodepth")):
        P, d = pts(out, c, "traj"); D[c] = d
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2], projection="3d")
        ax.scatter(G[:, 0], G[:, 1], G[:, 2], s=0.3, c="#e9ecef", depthshade=False)
        o = np.argsort(d)
        sc = ax.scatter(P[o, 0], P[o, 1], P[o, 2], s=2.2, c=np.clip(d[o], 0.3, 60), cmap=CMAP, norm=norm, depthshade=False,
                        linewidths=0)
        setup(ax, np.vstack([V, P]), f"{NAME[c]}: {len(P):,} landmarks, {r[c]['keyframes']} keyframes\n{stats_line(d)}")
    cax = fig.add_axes([0.92, 0.55, 0.008, 0.3])
    cb = fig.colorbar(sc, cax=cax); cb.set_label("distance to surface [mm], log scale 0.3-60")
    ax = fig.add_subplot(gs[1, 0])
    bins = np.logspace(-2, 2, 60)
    for c in ("full", "nodepth"):
        ax.hist(D[c], bins, color=COL[c], alpha=0.55, density=False, label=NAME[c])
    ax.set_xscale("log"); ax.set_xlabel("landmark distance to surface [mm]"); ax.set_ylabel("landmarks"); ax.legend(fontsize=7.5)
    ax.set_title("Surface distance (traj alignment)", loc="left", fontsize=10)
    # depth residual distribution per observation
    ax = fig.add_subplot(gs[1, 1])
    for c in ("full", "nodepth"):
        run = A.load_run(os.path.join(runs, c), gt)
        _, dz = A.residuals(run["cams"], dict(zip(run["ids"], run["X"])), run["obs"])
        ax.hist(1e3 * dz, np.linspace(-120, 60, 91), color=COL[c], alpha=0.55,
                label=f"{NAME[c]}: mean {1e3 * dz.mean():+.1f} mm")
    ax.axvline(0, color="k", lw=0.6); ax.set_yscale("log")
    ax.set_xlabel("depth residual z_landmark - z_measured [mm]"); ax.set_ylabel("observations"); ax.legend(fontsize=7.5)
    ax.set_title("Depth residual in each keyframe (SLAM frame)", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1, 2])
    for c in ("noba", "full", "nodepth"):
        t = rcsv(os.path.join(out, "data", f"trajectory_error_{c}.csv"))
        ax.plot(t["frame"], t["pos_err_mm"], "o-", ms=3, color=COL[c], label=f"{NAME[c]} (ATE {r[c]['ate_se3_mm']:.2f} mm)")
    ax.set_xlabel("frame"); ax.set_ylabel("camera position error [mm]"); ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    ax.set_title("Trajectory error per frame (SE(3) aligned)", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1, 3])
    rows = [["ATE SE(3) [mm]", *[f"{r[c]['ate_se3_mm']:.2f}" for c in ("full", "nodepth")]],
            ["Sim(3) scale", *[f"{r[c]['sim3_scale']:.3f}" for c in ("full", "nodepth")]],
            ["median dist, traj [mm]", *[f"{r[c]['traj']['median_mm']:.2f}" for c in ("full", "nodepth")]],
            ["median dist, anchor [mm]", *[f"{r[c]['anchor']['median_mm']:.2f}" for c in ("full", "nodepth")]],
            ["Chamfer-L1 traj [mm]", *[f"{r[c]['traj']['chamfer_l1_mm']:.2f}" for c in ("full", "nodepth")]],
            ["precision @5 mm", *[f"{r[c]['traj']['precision@5mm']:.2f}" for c in ("full", "nodepth")]],
            ["reproj. median [px]", *[f"{r[c]['reproj_px_median']:.2f}" for c in ("full", "nodepth")]],
            ["|depth res.| median [mm]", *[f"{r[c]['depth_resid_mm_median_abs']:.2f}" for c in ("full", "nodepth")]],
            ["keyframes / landmarks", *[f"{r[c]['keyframes']} / {r[c]['landmarks']:,}" for c in ("full", "nodepth")]]]
    sd = list(csv.DictReader(open(os.path.join(out, "data", "seed_variation.csv"))))
    rows.append(["ATE range, 4 runs [mm]", *[f"{min(float(x['ate_se3_mm']) for x in sd if x['config'] == c):.1f}-"
                                             f"{max(float(x['ate_se3_mm']) for x in sd if x['config'] == c):.1f}" for c in ("full", "nodepth")]])
    ax.set_position([0.86, 0.1, 0.12, 0.3])
    metric_table(ax, ["depth on", "depth off"], rows, fs=8.5, col_w=[0.5, 0.5])
    fig.suptitle("Depth residual ablation: BA with vs without the depth term (all else identical)", fontsize=15, y=0.96)
    fig.text(0.5, 0.915, "Without the depth term the reprojection residual is smaller (0.29 vs 0.54 px median) but landmarks sit on "
             "average 17 mm in front of the measured depth and the map drifts off the surface. Points mapped with the run's "
             "own trajectory alignment; each 3-D panel has its own limits so the whole no-depth map is visible.",
             ha="center", fontsize=9, color="#495057")
    save(fig, os.path.join(out, "depth_ablation", "fig6_depth_residual_ablation.png"))


# ------------------------------------------------------------------ Figure 7
def fig7(out, V, Vobs, M, fb):
    r = M["runs"]
    Pn, dn = pts(out, "noba", "traj")
    Pf, df = pts(out, "full", "traj")
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("white")
    norm = Normalize(0, DMAX)
    G = mesh_pts(Vobs, 6000, 1)
    boxes = [[0.0, 0.32, 0.33, 0.55], [0.31, 0.32, 0.33, 0.55], [0.62, 0.32, 0.33, 0.55]]
    for k, (P, d, title) in enumerate([(mesh_pts(Vobs, 4000), None, "Reference (Stanford Bunny mesh)"),
                                       (Pn, dn, f"No BA: median {np.median(dn):.2f} mm"),
                                       (Pf, df, f"With BA: median {np.median(df):.2f} mm")]):
        ax = fig.add_axes(boxes[k], projection="3d")
        if d is None:
            ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=1.4, c=COL["ref"], depthshade=False, linewidths=0)
        else:
            ax.scatter(G[:, 0], G[:, 1], G[:, 2], s=0.3, c="#e9ecef", depthshade=False)
            o = np.argsort(d)
            sc = ax.scatter(P[o, 0], P[o, 1], P[o, 2], s=2.0, c=np.minimum(d[o], DMAX), cmap=CMAP, norm=norm,
                            depthshade=False, linewidths=0)
        setup(ax, V, title)
    cax = fig.add_axes([0.955, 0.4, 0.008, 0.42])
    cb = fig.colorbar(sc, cax=cax); cb.set_label("distance to surface [mm]", fontsize=9); cb.ax.tick_params(labelsize=8)
    ax = fig.add_axes([0.05, 0.07, 0.27, 0.24])
    for d, c, n in ((dn, "noba", "No BA"), (df, "full", "With BA")):
        s = np.sort(d)
        ax.plot(s, np.arange(1, len(s) + 1) / len(s), color=COL[c], lw=2.2, label=n)
    ax.set_xlim(0, 12); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    ax.set_xlabel("distance to surface [mm]", fontsize=9); ax.set_ylabel("fraction of landmarks", fontsize=9)
    ax.legend(fontsize=9, loc="lower right"); ax.tick_params(labelsize=8)
    m = {c: r[c]["traj"] for c in ("noba", "full")}
    rows = [["Landmark error median / p90 [mm]", f"{m['noba']['median_mm']:.2f} / {m['noba']['p90_mm']:.2f}",
             f"{m['full']['median_mm']:.2f} / {m['full']['p90_mm']:.2f}"],
            ["Precision @2 mm / @5 mm", f"{m['noba']['precision@2mm']:.2f} / {m['noba']['precision@5mm']:.2f}",
             f"{m['full']['precision@2mm']:.2f} / {m['full']['precision@5mm']:.2f}"],
            ["Chamfer-L1 (density-matched) [mm]", f"{m['noba']['density_matched_chamfer_l1_mm']:.2f}",
             f"{m['full']['density_matched_chamfer_l1_mm']:.2f}"],
            ["Trajectory ATE, SE(3) [mm]", f"{r['noba']['ate_se3_mm']:.2f}", f"{r['full']['ate_se3_mm']:.2f}"],
            ["ATE over 4 runs (seeds) [mm]", "8.9-11.1", "3.2-3.5"]]
    sd = list(csv.DictReader(open(os.path.join(out, "data", "seed_variation.csv"))))
    rng_ = {c: (min(float(x['ate_se3_mm']) for x in sd if x['config'] == c), max(float(x['ate_se3_mm']) for x in sd if x['config'] == c))
            for c in ("noba", "full")}
    rows[-1] = ["ATE over 4 runs [mm]", f"{rng_['noba'][0]:.1f}-{rng_['noba'][1]:.1f}", f"{rng_['full'][0]:.1f}-{rng_['full'][1]:.1f}"]
    axT = fig.add_axes([0.66, 0.06, 0.3, 0.25])
    metric_table(axT, ["No BA", "With BA"], rows, fs=9.5, col_w=[0.3, 0.3])
    fig.text(0.36, 0.27, "Controlled test, same run and same\nlandmarks (final BA, anchor alignment):", fontsize=9.5, weight="bold",
             va="top")
    fig.text(0.36, 0.19, f"median distance {fb['median_dist_before_mm']:.2f} -> {fb['median_dist_after_mm']:.2f} mm\n"
             f"{100 * fb['frac_landmarks_closer']:.0f}% of 3,419 landmarks move closer\n"
             f"keyframe position RMS {fb['kf_pos_err_rms_before_mm']:.1f} -> {fb['kf_pos_err_rms_after_mm']:.1f} mm",
             fontsize=9.5, va="top")
    fig.text(0.03, 0.965, "Bundle adjustment substantially improves the geometric consistency of the Bunny reconstruction",
             fontsize=18, weight="bold", va="top")
    fig.text(0.03, 0.915, "Synthetic Bunny RGB-D (36 frames, noise-free depth); one sequence, default seed. Colour = exact distance "
             "to the mesh, common 0-10 mm scale. SE(3) alignment from each run's own trajectory.", fontsize=10, color="#495057", va="top")
    save(fig, os.path.join(out, "presentation", "fig7_bunny_ba_summary_16x9.png"))


def main(runs, out):
    M = json.load(open(os.path.join(out, "metrics.json")))
    V, F = A.load_mesh()
    seen = np.load(os.path.join(out, "data", "observed_reference_mask.npy"))
    Vobs = V[seen]
    gt = read_tum_traj(os.path.join(BUNNY_DIR, "groundtruth.txt"))
    extra = {}
    fig1(out, V, Vobs, M)
    for al in ("traj", "anchor"):
        fig2(out, V, Vobs, M, al)
    extra["final_ba_displacement"] = fig3(out, V, Vobs, M)
    extra["final_ba_rotation"] = fig4(runs, out, V, Vobs, gt)
    extra["final_ba_reprojection"] = fig5(runs, out)
    fig6(runs, out, V, Vobs, M, gt)
    fig7(out, V, Vobs, M, M["final_ba_full"])
    if not os.path.exists(os.path.join(out, "data", "stage_progression.csv")):
        stage_progression(runs, out, V, F, gt)
    json.dump(extra, open(os.path.join(out, "figure_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
