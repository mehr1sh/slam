#!/usr/bin/env python3
"""Figures and PLY exports for the TUM fr1_xyz benchmark, generated only from recorded benchmark outputs.

Reads
  dataset/groundtruth_interp.txt, dataset/frames.csv
  rgbd_odometry/{trajectory.txt, stage_timings.csv, evaluation.json}
  colmap/{sparse/<model>/ (binary model, never modified), sparse_txt/<model>/, trajectory.txt, colmap_meta.json}
Writes
  colmap/sparse_points.ply          COLMAP's own PLY export of the sparse model (model_converter --output_type PLY)
  colmap/camera_centres.ply         registered camera centres as coloured vertices (ASCII PLY, COLMAP frame)
  colmap/model_analyzer.txt         `colmap model_analyzer` statistics of the selected model
  colmap/figures/*.png              sparse point cloud + cameras, several viewpoints; COLMAP trajectory vs GT (Sim(3))
  rgbd_odometry/figures/*.png       RGB-D trajectory vs GT (SE(3)), ATE / RPE over time, runtime
  plots/figures/*.png               side-by-side RGB-D vs COLMAP (separate panels, separate alignments)
Display-only choices (the PLY files are unfiltered): the sparse-cloud figures drop points outside the
2-98th percentile box of each axis so that a few far triangulations do not shrink the view; the number dropped is
printed in the figure title.
"""

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import traj_metrics as tm

C_RGBD, C_COLMAP, C_GT = "#1f77b4", "#d62728", "#222222"
DPI = 220


def load_tum(path):
    a = np.loadtxt(path, comments="#", ndmin=2)
    return a[:, 0], a[:, 1:4], np.array([tm.quat_to_R(*q) for q in a[:, 4:8]])


def read_points_txt(path):
    xyz, rgb, err, tl = [], [], [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        xyz.append([float(v) for v in f[1:4]])
        rgb.append([int(v) for v in f[4:7]])
        err.append(float(f[7]))
        tl.append((len(f) - 8) // 2)
    return np.array(xyz), np.array(rgb) / 255.0, np.array(err), np.array(tl)


def read_cameras_txt(images_txt):
    """Registered images: name, camera centre, R_wc (camera->world)."""
    out = []
    lines = [l for l in Path(images_txt).read_text().splitlines() if not l.startswith("#")]
    for l in lines[0::2]:
        if not l.strip():
            continue
        f = l.split()
        qw, qx, qy, qz, tx, ty, tz = map(float, f[1:8])
        R_cw = tm.quat_to_R(qx, qy, qz, qw)
        out.append((f[9], -R_cw.T @ np.array([tx, ty, tz]), R_cw.T))
    out.sort(key=lambda x: x[0])
    return out


def frustum_lines(c, R_wc, K, size):
    """Wire-frame camera pyramid in world coordinates (image plane at depth `size`)."""
    fx, fy, cx, cy, w, h = K
    corners = np.array([[(0 - cx) / fx, (0 - cy) / fy, 1], [(w - cx) / fx, (0 - cy) / fy, 1],
                        [(w - cx) / fx, (h - cy) / fy, 1], [(0 - cx) / fx, (h - cy) / fy, 1]]) * size
    wc = (R_wc @ corners.T).T + c
    segs = [(c, wc[i]) for i in range(4)] + [(wc[i], wc[(i + 1) % 4]) for i in range(4)]
    return segs


def set_equal_3d(ax, pts):
    lo, hi = pts.min(0), pts.max(0)
    mid, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(mid[0] - r, mid[0] + r), ax.set_ylim(mid[1] - r, mid[1] + r), ax.set_zlim(mid[2] - r, mid[2] + r)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def write_ply_points(path, xyz, rgb_u8, comment):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"comment {comment}\n")
        f.write(f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(xyz, rgb_u8):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]}\n")


def rpe_series(t, eR, ep, gR, gp, valid, delta_frames=None, delta_s=None, tol=0.1):
    n, wins = len(t), []
    if delta_frames:
        wins = [(k, k + delta_frames) for k in range(n - delta_frames)]
    else:
        j = 0
        for k in range(n):
            target = t[k] + delta_s
            while j < n - 1 and t[j] < target:
                j += 1
            best = min((jj for jj in (j - 1, j) if k < jj < n), key=lambda jj: abs(t[jj] - target), default=None)
            if best is not None and abs(t[best] - target) <= tol:
                wins.append((k, best))
    T = lambda R, p: np.block([[R, p[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
    ts, te, re_ = [], [], []
    for k, j in wins:
        if not (valid[k] and valid[j]):
            continue
        E = np.linalg.inv(np.linalg.inv(T(gR[k], gp[k])) @ T(gR[j], gp[j])) @ (
            np.linalg.inv(T(eR[k], ep[k])) @ T(eR[j], ep[j]))
        ts.append(t[j]), te.append(np.linalg.norm(E[:3, 3])), re_.append(tm.rot_angle_deg(E[:3, :3]))
    return np.array(ts), np.array(te), np.array(re_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="results/benchmarks/tum_freiburg1_xyz")
    ap.add_argument("--colmap-bin", default="/usr/bin/colmap")
    a = ap.parse_args()
    B = Path(a.bench)
    cdir, odir, pdir = B / "colmap", B / "rgbd_odometry", B / "plots"
    cfig, ofig, pfig = cdir / "figures", odir / "figures", pdir / "figures"
    for d in (cfig, ofig, pfig):
        d.mkdir(parents=True, exist_ok=True)

    # ---------------- ground truth + RGB-D ----------------
    frows = tm.read_csv(B / "dataset" / "frames.csv")
    t_all = np.array([float(r["t_rgb"]) for r in frows])
    gt_p_all = np.array([[float(r[k]) for k in ("gt_x", "gt_y", "gt_z")] for r in frows])
    valid = ~np.isnan(gt_p_all).any(1)
    gt_R_all = np.array([tm.quat_to_R(*(float(r[k]) for k in ("gt_qx", "gt_qy", "gt_qz", "gt_qw"))) if v
                         else np.full((3, 3), np.nan) for r, v in zip(frows, valid)])
    te_, ep, eR = load_tum(odir / "trajectory.txt")
    assert len(te_) == len(t_all) and np.allclose(te_, t_all, atol=1e-5)
    vi = np.where(valid)[0]
    s_se3, err_se3, (_, R_a, t_a), al = tm.ate(ep[vi], gt_p_all[vi], "se3")
    al_R = np.array([R_a @ eR[k] for k in vi])
    tt = t_all - t_all[0]
    ev = json.loads((odir / "evaluation.json").read_text())

    def traj_panel(ax, i, j, est, label_est, color, gt=gt_p_all[vi]):
        ax.plot(gt[:, i], gt[:, j], "-", color=C_GT, lw=1.6, label="Ground truth")
        ax.plot(est[:, i], est[:, j], "-", color=color, lw=1, label=label_est)
        ax.plot(*gt[0, [i, j]], "o", color="g", ms=6, label="start")
        ax.set_xlabel("xyz"[i] + " (m)"), ax.set_ylabel("xyz"[j] + " (m)"), ax.axis("equal"), ax.grid(alpha=0.3)

    for name, (i, j) in {"rgbd_trajectory_xy.png": (0, 1), "rgbd_trajectory_xz.png": (0, 2)}.items():
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        traj_panel(ax, i, j, al, "RGB-D odometry (SE(3)-aligned)", C_RGBD)
        ax.set_title(f"RGB-D odometry vs ground truth, {'xyz'[i]}-{'xyz'[j]} plane\n"
                     f"rigid SE(3) alignment, no scale; ATE RMSE {s_se3['rmse'] * 100:.2f} cm over {len(vi)} frames")
        ax.legend(fontsize=8)
        fig.tight_layout(), fig.savefig(ofig / name, dpi=DPI), plt.close(fig)

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(projection="3d")
    g = gt_p_all[vi]
    ax.plot(*g.T, color=C_GT, lw=1.6, label="Ground truth")
    ax.plot(*al.T, color=C_RGBD, lw=1, label="RGB-D odometry (SE(3)-aligned)")
    for k in range(0, len(vi), 40):  # orientation: camera optical axis (z) every 40 frames
        ax.quiver(*al[k], *(al_R[k][:, 2] * 0.06), color=C_RGBD, lw=0.8)
        ax.quiver(*g[k], *(gt_R_all[vi[k]][:, 2] * 0.06), color=C_GT, lw=0.8)
    set_equal_3d(ax, np.vstack([g, al]))
    ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)"), ax.set_zlabel("z (m)"), ax.view_init(elev=25, azim=-60)
    ax.set_title(f"RGB-D odometry vs ground truth, 3D (arrows: optical axis every 40 frames)\n"
                 f"SE(3)-aligned, ATE RMSE {s_se3['rmse'] * 100:.2f} cm")
    ax.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(ofig / "rgbd_trajectory_3d.png", dpi=DPI), plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(tt[vi], err_se3 * 100, color=C_RGBD, lw=1)
    ax.axhline(s_se3["rmse"] * 100, color="k", ls="--", lw=0.8, label=f"RMSE {s_se3['rmse'] * 100:.2f} cm")
    if (~valid).any():
        ax.axvspan(tt[~valid].min(), tt[~valid].max(), color="0.8", label=f"no ground truth ({(~valid).sum()} frames)")
    ax.set_xlabel("time since first frame (s)"), ax.set_ylabel("position error (cm)"), ax.grid(alpha=0.3)
    ax.set_title("RGB-D odometry: absolute trajectory error per frame after SE(3) alignment"), ax.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(ofig / "rgbd_ate_over_time.png", dpi=DPI), plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for col, (kw, lab) in enumerate([({"delta_frames": 1}, "consecutive frames (~33 ms)"), ({"delta_s": 1.0}, "1 s")]):
        ts, tr, rr = rpe_series(t_all, eR, ep, gt_R_all, gt_p_all, valid, **kw)
        ax[0, col].plot(ts - t_all[0], tr * 100, lw=0.8, color=C_RGBD)
        ax[0, col].set_ylabel("translation RPE (cm)")
        ax[0, col].set_title(f"RPE over {lab}: RMSE {np.sqrt(np.mean(tr ** 2)) * 100:.2f} cm, "
                             f"{np.sqrt(np.mean(rr ** 2)):.2f} deg ({len(ts)} windows)")
        ax[1, col].plot(ts - t_all[0], rr, lw=0.8, color="#ff7f0e")
        ax[1, col].set_ylabel("rotation RPE (deg)"), ax[1, col].set_xlabel("time since first frame (s)")
        for r in (0, 1):
            ax[r, col].grid(alpha=0.3)
    fig.suptitle("RGB-D odometry: relative pose error (alignment-free)")
    fig.tight_layout(), fig.savefig(ofig / "rgbd_rpe.png", dpi=DPI), plt.close(fig)

    st = tm.read_csv(odir / "stage_timings.csv")
    stages = ["decode_ms", "preprocess_ms", "extract_ms", "keypoint_io_ms", "match_ms", "depth_assoc_ms",
              "essential_diag_ms", "pnp_ransac_ms", "refine_ms", "gate_ms"]
    labels = {"decode_ms": "Image loading (PNG decode)", "preprocess_ms": "Grayscale + pyramid",
              "extract_ms": "Feature extraction", "keypoint_io_ms": "Keypoint CSV export", "match_ms": "Matching + filtering",
              "depth_assoc_ms": "Depth association", "essential_diag_ms": "Two-view diagnostics (F + E)",
              "pnp_ransac_ms": "PnP + RANSAC", "refine_ms": "SE(3) refinement", "gate_ms": "Validity gate (not enforced)"}
    pp = [r for r in st if r["match_ms"] != ""]
    runs = sorted({r["run"] for r in pp})
    M = {s: np.array([float(r[s]) for r in pp]) for s in stages + ["frame_total_ms"]}
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    ys = np.arange(len(stages))
    med = [np.median(M[s]) for s in stages]
    ax[0].barh(ys, med, color=C_RGBD)
    ax[0].errorbar(med, ys, xerr=[[0] * len(stages), [np.percentile(M[s], 95) - m for s, m in zip(stages, med)]],
                   fmt="none", ecolor="k", capsize=3)
    for y, s_ in zip(ys, stages):
        ax[0].text(np.percentile(M[s_], 95) + 4, y, f"{np.median(M[s_]):.1f} ms", va="center", fontsize=8)
    ax[0].set_xlim(0, max(np.percentile(M[s_], 95) for s_ in stages) * 1.15)
    ax[0].set_yticks(ys, [labels[s] for s in stages]), ax[0].invert_yaxis()
    ax[0].set_xlabel("ms per frame (bar: median, whisker: p95)"), ax[0].grid(axis="x", alpha=0.3)
    ax[0].set_title(f"Per-stage time, {len(pp)} frames over {len(runs)} runs")
    means = np.array([M[s].mean() for s in stages])
    order = np.argsort(-means)
    other = means[order[4:]].sum()
    share = 100 * means / M["frame_total_ms"].mean()
    left, cols = 0.0, plt.cm.tab10(np.arange(5))
    for c, (lab, v) in zip(cols, [(labels[stages[i]], share[i]) for i in order[:4]] + [("all other stages", 100 * other / M["frame_total_ms"].mean())]):
        ax[1].barh(0, v, left=left, color=c, label=f"{lab}: {v:.1f}%")
        left += v
    ax[1].set_xlim(0, 100), ax[1].set_yticks([]), ax[1].set_xlabel("% of mean frame time")
    ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1)
    ax[1].set_title(f"Share of mean frame time ({M['frame_total_ms'].mean():.0f} ms)")
    fig.suptitle("RGB-D odometry runtime breakdown (single CPU thread, Release -O3)")
    fig.tight_layout(), fig.savefig(ofig / "rgbd_runtime_breakdown.png", dpi=DPI), plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    for r, c in zip(runs, ["#1f77b4", "#2ca02c", "#9467bd"]):
        rows = [x for x in pp if x["run"] == r]
        ax[0].plot([tt[int(x["frame"])] for x in rows], [float(x["frame_total_ms"]) for x in rows], lw=0.7, color=c,
                   alpha=0.8, label=r)
    ft = M["frame_total_ms"]
    for v, ls, lab in ((np.median(ft), "--", "median"), (np.percentile(ft, 95), ":", "p95")):
        ax[0].axhline(v, color="k", ls=ls, lw=0.8, label=f"{lab} {v:.0f} ms")
    ax[0].set_xlabel("time since first frame (s)"), ax[0].set_ylabel("frame time (ms)"), ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8), ax[0].set_title("Per-frame processing time, every measured run")
    ax[1].hist(ft, bins=60, color=C_RGBD)
    ax[1].set_xlabel("frame time (ms)"), ax[1].set_ylabel("frames"), ax[1].grid(alpha=0.3)
    ax[1].set_title(f"Distribution (n={len(ft)}): mean {ft.mean():.0f}, max {ft.max():.0f} ms")
    fig.tight_layout(), fig.savefig(ofig / "rgbd_frame_time.png", dpi=DPI), plt.close(fig)

    # ---------------- COLMAP ----------------
    meta = json.loads((cdir / "colmap_meta.json").read_text())
    diag_p = cdir / "diagnostics.json"  # from colmap_diagnostics.py; gross mis-registrations are not drawn
    gross_imgs = {g["image"] for g in json.loads(diag_p.read_text())["gross_outliers_gt_1m"]} if diag_p.exists() else set()
    model = meta["selected_model"]
    mbin, mtxt = cdir / "sparse" / model, cdir / "sparse_txt" / model
    if not (cdir / "sparse_points.ply").exists():
        subprocess.check_call([a.colmap_bin, "model_converter", "--input_path", str(mbin), "--output_path",
                               str(cdir / "sparse_points.ply"), "--output_type", "PLY"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ana = subprocess.run([a.colmap_bin, "model_analyzer", "--path", str(mbin)], capture_output=True, text=True)
    (cdir / "model_analyzer.txt").write_text(ana.stdout + ana.stderr)
    xyz, rgb, perr, tl = read_points_txt(mtxt / "points3D.txt")
    cams = read_cameras_txt(mtxt / "images.txt")
    cc = np.array([c for _, c, _ in cams])
    drawn = np.array([n not in gross_imgs for n, _, _ in cams])  # cameras drawn in figures
    cR = [R for _, _, R in cams]
    cam_line = [l for l in (mtxt / "cameras.txt").read_text().splitlines() if l and not l.startswith("#")][0].split()
    w, h = float(cam_line[2]), float(cam_line[3])
    fx, fy, cx, cy = map(float, cam_line[4:8])
    K = (fx, fy, cx, cy, w, h)
    tcol = plt.cm.viridis(np.linspace(0, 1, len(cc)))
    write_ply_points(cdir / "camera_centres.ply", cc, (tcol[:, :3] * 255).astype(int),
                     f"COLMAP model {model}: {len(cc)} registered camera centres, colour = time (viridis)")

    lo, hi = np.percentile(xyz, 2, axis=0), np.percentile(xyz, 98, axis=0)
    keep = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    P, Cc = xyz[keep], rgb[keep]
    ccd = cc[drawn]
    scene = np.vstack([P, ccd])
    size = 0.12 * (ccd.max(0) - ccd.min(0)).max()  # frustum depth relative to the camera path extent
    stats_txt = (f"{len(cams)} registered images / {meta['input_images']}, {len(xyz)} points, "
                 f"mean track {tl.mean():.2f}, mean reproj. error {perr.mean():.3f} px")
    views = {"overview": (20, -70), "front": (0, -90), "top": (89, -90), "side": (0, 0), "oblique": (35, 30)}

    def draw(ax, elev, azim, every=12):
        ax.scatter(*P.T, c=Cc, s=0.6, depthshade=False, linewidths=0)
        ax.plot(*ccd.T, "-", color=C_COLMAP, lw=0.9)
        for k in range(0, len(cams), every):
            if not drawn[k]:
                continue
            for s0, s1 in frustum_lines(cc[k], cR[k], K, size):
                ax.plot(*np.vstack([s0, s1]).T, color=tcol[k], lw=0.7)
        set_equal_3d(ax, scene)
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("X"), ax.set_ylabel("Y"), ax.set_zlabel("Z")

    for vname, (el, az) in views.items():
        fig = plt.figure(figsize=(10, 9))
        ax = fig.add_subplot(projection="3d")
        draw(ax, el, az)
        ax.set_title(f"COLMAP sparse reconstruction (RGB only, NOT dense): {vname} view\n{stats_txt}\n"
                     f"points coloured from the images; cameras: red path, frusta every 12th image coloured by time; "
                     f"{(~keep).sum()} points outside the 2-98th percentile box hidden (kept in PLY);\n"
                     f"{(~drawn).sum()} grossly mis-registered camera(s) not drawn: {', '.join(sorted(gross_imgs)) or 'none'}; "
                     f"arbitrary scale, COLMAP frame", fontsize=8)
        fig.tight_layout(), fig.savefig(cfig / f"colmap_sparse_{vname}.png", dpi=DPI), plt.close(fig)
    fig = plt.figure(figsize=(18, 13))
    for i, (vname, (el, az)) in enumerate(list(views.items())[:4]):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        draw(ax, el, az, every=24)
        ax.set_title(vname)
    fig.suptitle(f"COLMAP sparse reconstruction of TUM fr1_xyz (RGB only, sparse SfM, arbitrary scale)\n{stats_txt}")
    fig.tight_layout(), fig.savefig(cfig / "colmap_sparse_multiview.png", dpi=DPI), plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].hist(tl, bins=np.arange(1.5, min(tl.max(), 60) + 1.5), color=C_COLMAP)
    ax[0].set_xlabel("track length (images per point)"), ax[0].set_ylabel("points"), ax[0].set_yscale("log")
    ax[0].set_title(f"Track length (mean {tl.mean():.2f})")
    ax[1].hist(perr, bins=60, color=C_COLMAP)
    ax[1].set_xlabel("mean reprojection error per point (px)"), ax[1].set_title(f"Reprojection error (mean {perr.mean():.3f} px)")
    reg_t = np.array([float(Path(n).stem) for n, _, _ in cams])
    ax[2].eventplot([t_all - t_all[0], reg_t - t_all[0]], colors=["0.6", C_COLMAP], lineoffsets=[0, 1], linelengths=0.8)
    ax[2].set_yticks([0, 1], ["input", "registered"]), ax[2].set_xlabel("time since first frame (s)")
    ax[2].set_title(f"Registration: {len(cams)}/{meta['input_images']} images")
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout(), fig.savefig(cfig / "colmap_model_statistics.png", dpi=DPI), plt.close(fig)

    ct, cp, cRr = load_tum(cdir / "trajectory.txt")
    idx = np.array([int(np.argmin(np.abs(t_all - x))) for x in ct])
    m = valid[idx]
    cs, cerr, (sc, Rc, tc), cal = tm.ate(cp[m], gt_p_all[idx[m]], "sim3")
    ok_draw = np.array([f"{x:.6f}.png" not in gross_imgs for x in ct[m]])  # hide gross outliers from lines only
    gross_note = (f"; {(~ok_draw).sum()} gross outlier frame(s) included in the fit/metric but not drawn"
                  if (~ok_draw).any() else "")
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    for k, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
        traj_panel(ax[k], i, j, cal[ok_draw], "COLMAP camera centres (Sim(3)-aligned)", C_COLMAP, gt=gt_p_all[idx[m]])
        ax[k].set_title(f"{'xyz'[i]}-{'xyz'[j]}")
    ax[0].legend(fontsize=8)
    fig.suptitle(f"COLMAP RGB-only SfM vs ground truth after Sim(3) alignment (scale {sc:.4f}): "
                 f"ATE RMSE {cs['rmse'] * 100:.2f} cm over {m.sum()} registered frames{gross_note}", fontsize=10)
    fig.tight_layout(), fig.savefig(cfig / "colmap_trajectory_vs_gt.png", dpi=DPI), plt.close(fig)
    if (~ok_draw).any():  # diagnostic: Sim(3) fitted without the gross outliers
        cs2, _, (sc2, _, _), cal2 = tm.ate(cp[m][ok_draw], gt_p_all[idx[m]][ok_draw], "sim3")
        fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
        for k, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
            traj_panel(ax[k], i, j, cal2, "COLMAP (Sim(3) fitted without gross outliers)", C_COLMAP,
                       gt=gt_p_all[idx[m]][ok_draw])
            ax[k].set_title(f"{'xyz'[i]}-{'xyz'[j]}")
        ax[0].legend(fontsize=8)
        fig.suptitle(f"DIAGNOSTIC: COLMAP vs ground truth, Sim(3) fitted on {ok_draw.sum()} frames (excluding "
                     f"{(~ok_draw).sum()} gross outlier(s)); scale {sc2:.4f}, ATE RMSE {cs2['rmse'] * 100:.2f} cm", fontsize=10)
        fig.tight_layout(), fig.savefig(cfig / "colmap_trajectory_vs_gt_excluding_gross_outliers.png", dpi=DPI), plt.close(fig)

    # ---------------- comparison (separate panels) ----------------
    fig, ax = plt.subplots(2, 2, figsize=(14, 11))
    for r, (est, gtp, col, lab) in enumerate([(al, gt_p_all[vi], C_RGBD, "RGB-D odometry, rigid SE(3) alignment (metric, no scale fitted)"),
                                             (cal[ok_draw], gt_p_all[idx[m]], C_COLMAP, f"COLMAP RGB-only SfM, Sim(3) alignment, scale {sc:.3f} fitted\n({(~ok_draw).sum()} gross outlier frame not drawn; included in fit and metric)")]):
        for c, (i, j) in enumerate([(0, 1), (0, 2)]):
            traj_panel(ax[r, c], i, j, est, lab.split(",")[0], col, gt=gtp)
            ax[r, c].set_title(f"{lab}\n{'xyz'[i]}-{'xyz'[j]} plane", fontsize=9)
        ax[r, 0].legend(fontsize=8)
    fig.suptitle("Separate panels on purpose: the two systems solve different problems (RGB-D frame-to-frame odometry vs "
                 "offline RGB-only SfM with global bundle adjustment)\nand are aligned differently, so their errors are "
                 "not directly equivalent", fontsize=10)
    fig.tight_layout(), fig.savefig(pfig / "rgbd_vs_colmap_trajectories.png", dpi=DPI), plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(tt[vi], err_se3 * 100, color=C_RGBD, lw=1, label=f"RGB-D odometry, SE(3) (RMSE {s_se3['rmse'] * 100:.2f} cm)")
    ax.set_yscale("symlog", linthresh=20)
    ax.plot(t_all[idx[m]] - t_all[0], cerr * 100, ".", ms=2.5, color=C_COLMAP,
            label=f"COLMAP RGB-only, Sim(3) (RMSE {cs['rmse'] * 100:.2f} cm, {m.sum()} frames)")
    ax.set_xlabel("time since first frame (s)"), ax.set_ylabel("position error after alignment (cm)")
    ax.set_title("ATE per frame (different alignment models; see legend)"), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(pfig / "ate_over_time_rgbd_vs_colmap.png", dpi=DPI), plt.close(fig)

    print(json.dumps({"colmap_points": len(xyz), "colmap_registered": len(cams), "mean_track": float(tl.mean()),
                      "mean_reproj_px": float(perr.mean()), "hidden_outliers_in_figures": int((~keep).sum()),
                      "colmap_ate_sim3_rmse_m": cs["rmse"], "sim3_scale": sc}, indent=1))


if __name__ == "__main__":
    main()
