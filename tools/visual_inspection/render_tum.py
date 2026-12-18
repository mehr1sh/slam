#!/usr/bin/env python3
"""TUM fr1_xyz image-level and 3-D visual inspection from saved runs.

Usage: render_tum.py CONFIG.json
CONFIG keys: out (output dir), slam_runs {name: run dir with trace/}, vo_run (odometry dir with keypoints/ and
correspondences/), colmap_db, colmap_model_txt (dir with images.txt / points3D.txt), parts (list, optional).
Ground truth (frames.csv gt_* columns) is used only for display alignment and for the feature geometric-consistency
measurement, never by an estimator.
"""
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import draw  # noqa: E402

DIST = (0.2624, -0.9531, -0.0054, 0.0026, 1.1633)  # TUM fr1 RGB, OpenCV order (used for measurement only)
MAG = 5.0  # reprojection-vector magnification in image overlays


# ----------------------------------------------------------------------------------------------- loading helpers
def gt_poses():
    out = {}
    for r in csv.DictReader(open(C.TUM_FRAMES)):
        if r["gt_x"] in ("", "nan"):
            continue
        q = [float(r[k]) for k in ("gt_qx", "gt_qy", "gt_qz", "gt_qw")]
        if not np.all(np.isfinite(q)):
            continue
        out[int(r["frame"])] = (C.tm.quat_to_R(*q), np.array([float(r[k]) for k in ("gt_x", "gt_y", "gt_z")]))
    return out


def traj_by_frame(path, frames):
    """trajectory.txt (timestamps t_rgb or frame indices) -> {frame: (R, t)}"""
    tr = C.read_tum_traj(path)
    by_t = {round(v["t"], 6): f for f, v in frames.items()}
    out = {}
    for t, pose in tr.items():
        if t in by_t:
            out[by_t[t]] = pose
        elif float(t).is_integer() and int(t) in frames and t < 10000:
            out[int(t)] = pose
    return out


def colmap_by_frame(images_txt, frames):
    imgs = C.read_colmap_images_txt(images_txt)
    by_name = {os.path.basename(v["rgb"]): f for f, v in frames.items()}
    return {by_name[n]: (R, t) for n, (R, t, _) in imgs.items() if n in by_name}, imgs, by_name


def align(est, gt, scale):
    ks = sorted(set(est) & set(gt))
    s, R, t = C.umeyama_align([est[k][1] for k in ks], [gt[k][1] for k in ks], scale)
    return {k: (R @ v[0], s * (R @ v[1]) + t) for k, v in est.items()}, (s, R, t)


def vo_frame(vo_dir, f):
    p = os.path.join(vo_dir, "keypoints", "frame_%06d.csv" % f)
    if not os.path.exists(p):
        return None
    a = np.genfromtxt(p, delimiter=",", skip_header=1, usecols=(0, 1, 2, 3, 4))
    return a  # index, x, y, score, angle_deg


def vo_pair(vo_dir, i, j):
    p = os.path.join(vo_dir, "correspondences", f"pair_{i}_{j}.csv")
    return C.load_csv(p)


def undistort(px, K=C.K_TUM, D=DIST, iters=20):
    fx, fy, cx, cy = K
    k1, k2, p1, p2, k3 = D
    xd = (px[:, 0] - cx) / fx; yd = (px[:, 1] - cy) / fy
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / rad; y = (yd - dy) / rad
    return np.c_[x, y]


def sampson(xa, xb, R_ba, t_ba):
    """Sampson distance (normalised coords) of matches under E = [t]x R (b <- a)."""
    tx = np.array([[0, -t_ba[2], t_ba[1]], [t_ba[2], 0, -t_ba[0]], [-t_ba[1], t_ba[0], 0]])
    E = tx @ R_ba
    a = np.c_[xa, np.ones(len(xa))]; b = np.c_[xb, np.ones(len(xb))]
    Ea = a @ E.T; Etb = b @ E
    num = np.sum(b * Ea, 1) ** 2
    den = Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-300))


# ------------------------------------------------------------------------------------------------- 1. trajectories
def part_trajectories(cfg, out, frames, gt):
    d = os.path.join(out, "tum", "trajectories")
    os.makedirs(d, exist_ok=True)
    runs = {}
    if cfg.get("vo_run"):
        runs["vo"] = traj_by_frame(os.path.join(cfg["vo_run"], "trajectory.txt"), frames)
    for n, rd in cfg["slam_runs"].items():
        runs[n] = traj_by_frame(os.path.join(rd, "trajectory.txt"), frames)
    cm = None
    if cfg.get("colmap_model_txt"):
        cm, _, _ = colmap_by_frame(os.path.join(cfg["colmap_model_txt"], "images.txt"), frames)
    aligned, raw = {"gt": gt}, {"gt": gt}
    for n, tr in runs.items():
        aligned[n], _ = align(tr, gt, scale=False)
        raw[n] = tr
    if cm:
        aligned["colmap"], _ = align(cm, gt, scale=True)
        raw["colmap"] = cm
    order = [n for n in ("gt", "colmap", "vo", "slam_noba_noloop", "slam_noba", "slam_noloop", "loop_fusion_only",
                         "loop_pgo_only", "full") if n in aligned]
    for tag, data, note in (("aligned", aligned, "SE(3)-aligned to ground truth (COLMAP: Sim(3), RGB only, scale-free)"),
                            ("raw", raw, "raw, no alignment: each method in its own frame (COLMAP arbitrary scale)")):
        fig = plt.figure(figsize=(17, 7.5))
        ax3 = fig.add_subplot(1, 2, 1, projection="3d"); ax2 = fig.add_subplot(1, 2, 2)
        for n in order:
            if tag == "raw" and n == "colmap":
                continue
            ks = sorted(data[n])
            P = np.array([data[n][k][1] for k in ks])
            lw = 2.2 if n == "gt" else 1.1
            ax3.plot(*P.T, color=C.METHOD_COLOURS[n], lw=lw, label=C.METHOD_LABELS[n])
            ax2.plot(P[:, 0], P[:, 1], color=C.METHOD_COLOURS[n], lw=lw, label=C.METHOD_LABELS[n])
            if n in ("gt", "full"):
                for k in ks[::120]:
                    R, t = data[n][k]
                    for axis, col in ((2, C.METHOD_COLOURS[n]),):
                        ax3.plot(*np.c_[t, t + 0.05 * R[:, axis]], color=col, lw=0.8)
        ax3.set_title(f"3-D view ({note})", loc="left", fontsize=9)
        ax2.set_title("top-down view (x-y)", loc="left", fontsize=9); ax2.set_aspect("equal", "datalim")
        ax2.set_xlabel("x [m]"); ax2.set_ylabel("y [m]")
        ax2.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.suptitle(f"TUM fr1_xyz trajectories, {len(gt)} frames with ground truth; short lines = camera optical axis every 120 frames",
                     x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(os.path.join(d, f"tum_trajectories_{tag}.png"), dpi=140)
        plt.close(fig)
    # per-method error-coloured top-down panels: where each path departs from ground truth
    names = [n for n in order if n != "gt"]
    fig, axs = plt.subplots(2, (len(names) + 1) // 2, figsize=(4.6 * ((len(names) + 1) // 2), 9))
    G = np.array([gt[k][1] for k in sorted(gt)])
    for ax, n in zip(axs.flat, names):
        ks = sorted(set(aligned[n]) & set(gt))
        P = np.array([aligned[n][k][1] for k in ks]); E = 1e3 * np.linalg.norm(P - np.array([gt[k][1] for k in ks]), axis=1)
        ax.plot(G[:, 0], G[:, 1], color="#111", lw=1.4)
        sc = ax.scatter(P[:, 0], P[:, 1], c=np.clip(E, 0, 60), cmap="inferno_r", vmin=0, vmax=60, s=5)
        for k, e in zip(ks, E):
            pass
        worst = ks[int(np.argmax(E))]
        ax.annotate(f"worst: frame {worst}\n{E.max():.0f} mm", aligned[n][worst][1][:2], fontsize=7,
                    xytext=(10, 10), textcoords="offset points", arrowprops=dict(arrowstyle="-", lw=0.5))
        ax.set_title(f"{C.METHOD_LABELS[n]}\nRMSE {np.sqrt(np.mean(E ** 2)):.1f} mm", fontsize=8, loc="left")
        ax.set_aspect("equal", "datalim"); ax.tick_params(labelsize=6)
    for ax in list(axs.flat)[len(names):]:
        ax.axis("off")
    fig.colorbar(sc, ax=axs, shrink=0.6, label="position error after alignment [mm] (clipped at 60)")
    fig.suptitle("Where each estimated path departs from ground truth (black), top-down", x=0.01, ha="left")
    fig.savefig(os.path.join(d, "tum_trajectories_error_coloured.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    return aligned, raw


# --------------------------------------------------------------------------------------- 2. tracking overlays (SLAM)
def tracking_panels(trace, cfg_name, frame, frames, out_path):
    tr = trace.tracking.get(frame)
    if tr is None:
        return None
    kps = trace.keypoints()
    corr = trace.correspondences()[frame]
    ref = int(tr["ref_frame"])
    if frame not in kps or ref not in kps:
        return None
    kc, kr = kps[frame], kps[ref]
    cls_cur = draw.classify(kc, corr)
    # reference-side classes from the same correspondences
    cls_ref = np.array(["unmatched"] * len(kr), dtype=object)
    for row in corr:
        i = int(row[2])
        if 0 <= i < len(kr):
            cls_ref[i] = cls_cur[int(row[3])] if 0 <= int(row[3]) < len(kc) else "unmatched"
    im_ref = draw.load_rgb(frames[ref]["rgb"]); im_cur = draw.load_rgb(frames[frame]["rgb"])
    title = f"{cfg_name} | frame {frame} (t={frames[frame]['t']:.6f}) tracked against keyframe frame {ref} (t={frames[ref]['t']:.6f})"
    n = {k: int((cls_cur == k).sum()) for k in C.CLASS_COLOURS}
    p1 = draw.legend(draw.draw_keypoints(draw.load_rgb(frames[ref]["rgb"], 0.85), kr, cls_ref), draw.LEGEND,
                     title=f"reference keyframe: {len(kr)} keypoints")
    p2 = draw.legend(draw.draw_keypoints(draw.load_rgb(frames[frame]["rgb"], 0.85), kc, cls_cur), draw.LEGEND,
                     title=f"current frame: {len(kc)} keypoints")
    # correspondences (all filtered descriptor matches)
    pa, pb, cols, pa2, pb2, cols2 = [], [], [], [], [], []
    for row in corr:
        i, j, src, inl = int(row[2]), int(row[3]), int(row[4]), int(row[5])
        a, b = kr[i, 1:3], kc[j, 1:3]
        c = C.CLASS_COLOURS[cls_cur[j]]
        pa.append(a); pb.append(b); cols.append(c)
        if src > 0:
            pa2.append(a); pb2.append(b); cols2.append((22, 163, 74) if inl else (220, 38, 38))
    p3 = draw.legend(draw.pair_lines(im_ref, im_cur, pa, pb, cols), draw.LEGEND,
                     title=f"{len(corr)} descriptor matches after filtering (of {tr['raw_matches']} raw)")
    p4 = draw.legend(draw.pair_lines(im_ref, im_cur, pa2, pb2, cols2),
                     [((22, 163, 74), f"PnP RANSAC inlier ({sum(1 for c in cols2 if c[0] == 22)})"),
                      ((220, 38, 38), f"PnP RANSAC outlier ({sum(1 for c in cols2 if c[0] == 220)})")],
                     title=f"{tr['pnp_inputs']} PnP inputs (2-D/3-D)")
    # reprojection residual vectors on the current image
    im = draw.load_rgb(frames[frame]["rgb"], 0.6)
    dd = draw.ImageDraw.Draw(im)
    res_in, res_out = [], []
    for row in corr:
        if int(row[4]) == 0 or tr["pnp_ok"] != "1":
            continue
        j = int(row[3]); x, y = kc[j, 1], kc[j, 2]; u, v = row[6], row[7]
        c = (22, 163, 74) if int(row[5]) else (220, 38, 38)
        (res_in if int(row[5]) else res_out).append(np.hypot(u, v))
        dd.line([x, y, x + MAG * u, y + MAG * v], fill=c, width=1)
        draw.dot(dd, x, y, 1.5, (255, 255, 255))
    p5 = draw.legend(im, [((255, 255, 255), "observed keypoint (current frame)"),
                          ((22, 163, 74), f"inlier residual x{MAG:g}, median {np.median(res_in) if res_in else float('nan'):.2f} px"),
                          ((220, 38, 38), f"outlier residual x{MAG:g}, median {np.median(res_out) if res_out else float('nan'):.1f} px")],
                     title="final PnP pose: projection - observation")
    stats = draw.Image.new("RGB", (640, 480), "white")
    sd = draw.ImageDraw.Draw(stats)
    lines = [f"configuration: {cfg_name}", f"frame {frame}, timestamp {frames[frame]['t']:.6f}",
             f"reference keyframe: frame {ref}", f"tracking: {'OK' if tr['ok'] == '1' else 'FAILED'} ({tr['reason']})",
             f"raw descriptor matches: {tr['raw_matches']}", f"after matcher filters: {tr['filtered_matches']}",
             f"PnP inputs: {tr['pnp_inputs']} ({tr['from_landmarks']} from landmarks)",
             f"PnP inliers: {tr['inliers']}  (ratio {int(tr['inliers']) / max(1, int(tr['pnp_inputs'])):.2f})",
             f"inlier RMS: {float(tr['rms_px']):.2f} px", "",
             "classes are the algorithm's own decisions:", " source = landmark / reference depth / none",
             " inlier flag = PnP RANSAC + refinement mask"] + [f" {k}: {v}" for k, v in n.items()]
    for i, l in enumerate(lines):
        sd.text((14, 12 + 21 * i), l, fill=(17, 17, 17), font=draw.FONT)
    fig = draw.vstack([draw.caption(draw.hstack([p1, p2]), "1-2  reference keyframe and current frame with detected keypoints (orientation ticks)"),
                       draw.caption(p3, "3  correspondence lines: every descriptor match kept by the matcher"),
                       draw.caption(p4, "4  PnP RANSAC: inliers and outliers among the 2-D/3-D inputs"),
                       draw.caption(draw.hstack([p5, stats]), "5  reprojection residuals of the final pose, and counts")])
    fig = draw.caption(fig, title, h=34, font=draw.FONT_L)
    fig.save(out_path)
    return out_path


def vo_panels(vo_dir, i, j, frames, out_path):
    rows = vo_pair(vo_dir, i, j)
    ka, kb = vo_frame(vo_dir, i), vo_frame(vo_dir, j)
    if ka is None or kb is None:
        return None
    pa, pb, cols = [], [], []
    for r in rows:
        if r["pnp_used"] == "1":
            c = (22, 163, 74) if r["pnp_inlier"] == "1" else (220, 38, 38)
        else:
            c = C.CLASS_COLOURS["no_depth"]
        pa.append((float(r["u_i"]), float(r["v_i"]))); pb.append((float(r["u_j"]), float(r["v_j"]))); cols.append(c)
    im = draw.pair_lines(draw.load_rgb(frames[i]["rgb"]), draw.load_rgb(frames[j]["rgb"]), pa, pb, cols)
    im = draw.legend(im, [((22, 163, 74), "PnP inlier"), ((220, 38, 38), "PnP outlier"),
                          (C.CLASS_COLOURS["no_depth"], "matched, no valid depth (not a PnP input)")],
                     title=f"odometry: {len(ka)} / {len(kb)} keypoints, {len(rows)} filtered matches")
    draw.caption(im, f"Original odometry: frame {i} -> frame {j} (t={frames[j]['t']:.6f})", font=draw.FONT_L).save(out_path)
    return out_path


# ------------------------------------------------------------------------------------- 3. keypoints and matching
def part_keypoints(cfg, out, frames, gt, trace):
    d = os.path.join(out, "tum", "keypoints")
    os.makedirs(d, exist_ok=True)
    kps = trace.keypoints()
    fr = sorted(kps)
    counts = np.array([len(kps[f]) for f in fr])
    cov = []
    for f in fr:
        k = kps[f]
        gx = np.clip((k[:, 1] // 80).astype(int), 0, 7); gy = np.clip((k[:, 2] // 80).astype(int), 0, 5)
        cov.append(len(set(zip(gx, gy))) / 48.0)
    tracking = trace.tracking
    tf = sorted(tracking)
    raw = np.array([int(tracking[f]["raw_matches"]) for f in tf]); filt = np.array([int(tracking[f]["filtered_matches"]) for f in tf])
    pnp = np.array([int(tracking[f]["pnp_inputs"]) for f in tf]); inl = np.array([int(tracking[f]["inliers"]) for f in tf])
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.5))
    axs[0, 0].plot(fr, counts, lw=0.8); axs[0, 0].set_title("detected keypoints per frame (descriptive)", loc="left")
    axs[0, 1].plot(fr, cov, lw=0.8); axs[0, 1].set_title("image coverage: fraction of 8x6 cells (80 px) with >=1 keypoint", loc="left")
    allk = np.vstack([kps[f] for f in fr])
    h = axs[0, 2].hist2d(allk[:, 1], allk[:, 2], bins=[64, 48], range=[[0, 640], [0, 480]], cmap="magma")
    axs[0, 2].invert_yaxis(); axs[0, 2].set_aspect("equal"); axs[0, 2].set_title("spatial density of all keypoints (image plane)", loc="left")
    axs[1, 0].stackplot(tf, inl, pnp - inl, filt - pnp, raw - filt, colors=["#16a34a", "#dc2626", "#06b6d4", "#d1d5db"],
                        labels=["PnP inlier", "PnP outlier", "no 3-D point", "rejected by matcher filters"])
    axs[1, 0].legend(fontsize=7, loc="upper right", frameon=False); axs[1, 0].set_title("match funnel per frame (rejection reasons)", loc="left")
    axs[1, 1].plot(tf, inl / np.maximum(pnp, 1), lw=0.8); axs[1, 1].set_ylim(0, 1.02)
    axs[1, 1].set_title("PnP inlier ratio per frame", loc="left")
    ang = np.degrees(allk[:, 3]) % 360
    axs[1, 2].hist(ang, bins=72, color="#2563eb"); axs[1, 2].set_title("keypoint orientation distribution [deg]", loc="left")
    for ax in axs.flat:
        ax.tick_params(labelsize=7)
    fig.suptitle("Our front end on TUM fr1_xyz (full SLAM trace). Descriptive statistics - counts are not a quality measure.", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(d, "tum_keypoint_statistics.png"), dpi=130); plt.close(fig)
    with open(os.path.join(d, "tum_keypoint_statistics.csv"), "w") as f:
        f.write("frame,keypoints,coverage_8x6\n")
        for a, b, c in zip(fr, counts, cov):
            f.write(f"{a},{b},{c:.4f}\n")
    with open(os.path.join(d, "tum_match_funnel.csv"), "w") as f:
        f.write("frame,raw_matches,filtered_matches,pnp_inputs,inliers\n")
        for a, b, c, e, g in zip(tf, raw, filt, pnp, inl):
            f.write(f"{a},{b},{c},{e},{g}\n")
    # landmark re-observation frequency (final map)
    fin = [s for s in trace.stages if s["stage"] == "final_ba_after"]
    if fin:
        _, lms, _ = trace.stage_data(fin[-1]["id"])
        nobs = np.array([v[1] for v in lms.values()])
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.hist(nobs, bins=np.arange(1.5, min(40, nobs.max()) + 1.5), color="#2563eb")
        ax.set_title(f"keyframe observations per landmark (final map, {len(nobs)} landmarks; median {np.median(nobs):.0f})", loc="left", fontsize=9)
        ax.set_xlabel("number of keyframes observing the landmark")
        fig.tight_layout(); fig.savefig(os.path.join(d, "tum_landmark_reobservation.png"), dpi=130); plt.close(fig)


def part_feature_quality(cfg, out, frames, gt, trace):
    """Geometric consistency of matches under the ground-truth relative pose, ours vs COLMAP, on identical image pairs."""
    d = os.path.join(out, "tum", "matches")
    os.makedirs(d, exist_ok=True)
    db = cfg.get("colmap_db")
    kps = trace.keypoints(); corr = trace.correspondences()
    sel = [f for f in sorted(trace.tracking) if int(trace.tracking[f]["ref_frame"]) in gt and f in gt][::8]
    rows = []
    for f in sel:
        ref = int(trace.tracking[f]["ref_frame"])
        if ref == f or f not in kps or ref not in kps or not len(corr[f]):
            continue
        Ra, ta = gt[ref]; Rb, tb = gt[f]
        R_ba = Rb.T @ Ra; t_ba = Rb.T @ (ta - tb)
        if np.linalg.norm(t_ba) < 0.01:
            continue  # baseline too small for a meaningful epipolar test
        c = corr[f]
        xa = undistort(kps[ref][c[:, 2].astype(int), 1:3]); xb = undistort(kps[f][c[:, 3].astype(int), 1:3])
        s_ours = sampson(xa, xb, R_ba, t_ba) * C.K_TUM[0]
        rec = {"frame": f, "ref_frame": ref, "baseline_m": float(np.linalg.norm(t_ba)), "ours_matches": len(c),
               "ours_consistent_2px": float((s_ours < 2).mean())}
        if db:
            na, nb = os.path.basename(frames[ref]["rgb"]), os.path.basename(frames[f]["rgb"])
            _, kpa = C.colmap_keypoints(db, na); _, kpb = C.colmap_keypoints(db, nb)
            rawm, ver, _ = C.colmap_verified_matches(db, na, nb)
            for tag, m in (("colmap_raw", rawm), ("colmap_verified", ver)):
                if len(m):
                    # COLMAP keypoint coordinates: pixel-corner origin -> subtract 0.5 for the centre convention
                    sa = undistort(kpa[m[:, 0], :2] - 0.5); sb = undistort(kpb[m[:, 1], :2] - 0.5)
                    sc = sampson(sa, sb, R_ba, t_ba) * C.K_TUM[0]
                    rec[f"{tag}_matches"] = len(m); rec[f"{tag}_consistent_2px"] = float((sc < 2).mean())
                else:
                    rec[f"{tag}_matches"] = 0; rec[f"{tag}_consistent_2px"] = float("nan")
        rows.append(rec)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(os.path.join(d, "tum_match_geometric_consistency.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
    x = [r["frame"] for r in rows]
    for tag, col, lab in (("ours", "#2563eb", "ours: matches after filters (before RANSAC)"),
                          ("colmap_raw", "#a78bfa", "COLMAP: raw SIFT matches"),
                          ("colmap_verified", "#7c3aed", "COLMAP: geometrically verified matches")):
        if f"{tag}_consistent_2px" in rows[0]:
            axs[0].plot(x, [r[f"{tag}_consistent_2px"] for r in rows], ".-", lw=0.7, ms=3, color=col, label=lab)
            axs[1].plot(x, [r[f"{tag}_matches"] for r in rows], ".-", lw=0.7, ms=3, color=col, label=lab)
    axs[0].set_title("fraction of matches within 2 px (Sampson) of the GROUND-TRUTH epipolar geometry", loc="left", fontsize=9)
    axs[1].set_title("number of matches on the same image pairs (descriptive)", loc="left", fontsize=9)
    for ax in axs:
        ax.set_xlabel("current frame (pair = SLAM reference keyframe -> frame, baseline >= 1 cm)"); ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Feature-quality measurement on identical image pairs (undistorted with the TUM coefficients; GT used only to score)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(d, "tum_match_geometric_consistency.png"), dpi=130); plt.close(fig)
    summ = {k: float(np.nanmedian([r[k] for r in rows])) for k in keys if k.endswith("consistent_2px") or k.endswith("_matches")}
    summ["pairs"] = len(rows)
    json.dump(summ, open(os.path.join(d, "tum_match_geometric_consistency_summary.json"), "w"), indent=1)


def colmap_frame_panels(cfg, out, frames, trace, frame):
    """Same original image: our keypoints vs COLMAP SIFT; our matches/inliers vs COLMAP verified; reprojections."""
    db, mt = cfg.get("colmap_db"), cfg.get("colmap_model_txt")
    if not db or not mt:
        return None
    d = os.path.join(out, "tum", "colmap_comparison")
    os.makedirs(d, exist_ok=True)
    tr = trace.tracking.get(frame)
    if tr is None:
        return None
    ref = int(tr["ref_frame"])
    kps = trace.keypoints(); corr = trace.correspondences()[frame]
    name_c, name_r = os.path.basename(frames[frame]["rgb"]), os.path.basename(frames[ref]["rgb"])
    _, ck = C.colmap_keypoints(db, name_c); _, ckr = C.colmap_keypoints(db, name_r)
    rawm, ver, conf = C.colmap_verified_matches(db, name_r, name_c)
    # panel a: our keypoints
    a = draw.legend(draw.draw_keypoints(draw.load_rgb(frames[frame]["rgb"], 0.85), kps[frame], None),
                    [((250, 204, 21), f"our FAST + oriented BRIEF keypoints ({len(kps[frame])})")])
    # panel b: COLMAP SIFT keypoints (scale from affine shape)
    b = draw.load_rgb(frames[frame]["rgb"], 0.85); bd = draw.ImageDraw.Draw(b)
    for row in ck:
        x, y = row[0] - 0.5, row[1] - 0.5
        sc = np.sqrt(abs(row[2] * row[5] - row[3] * row[4]))
        r = float(np.clip(sc, 1.5, 12))
        bd.ellipse([x - r, y - r, x + r, y + r], outline=(167, 139, 250), width=1)
    b = draw.legend(b, [((167, 139, 250), f"COLMAP SIFT keypoints ({len(ck)}), circle = feature scale")])
    # panel c: our matches with PnP decision
    pa, pb, cols = [], [], []
    for row in corr:
        if int(row[4]) == 0:
            continue
        pa.append(kps[ref][int(row[2]), 1:3]); pb.append(kps[frame][int(row[3]), 1:3])
        cols.append((22, 163, 74) if int(row[5]) else (220, 38, 38))
    c = draw.legend(draw.pair_lines(draw.load_rgb(frames[ref]["rgb"]), draw.load_rgb(frames[frame]["rgb"]), pa, pb, cols),
                    [((22, 163, 74), f"ours: PnP inlier ({sum(1 for x in cols if x[0] == 22)})"),
                     ((220, 38, 38), f"ours: PnP outlier ({sum(1 for x in cols if x[0] == 220)})")])
    # panel d: COLMAP verified matches on the same pair
    pa, pb = [ckr[m[0], :2] - 0.5 for m in ver], [ck[m[1], :2] - 0.5 for m in ver]
    dd = draw.legend(draw.pair_lines(draw.load_rgb(frames[ref]["rgb"]), draw.load_rgb(frames[frame]["rgb"]), pa, pb,
                                     [(124, 58, 237)] * len(pa)),
                     [((124, 58, 237), f"COLMAP verified inlier matches ({len(ver)} of {len(rawm)} raw; config {conf})")])
    # panel e: COLMAP reprojection of its sparse points in this image
    imgs = C.read_colmap_images_txt(os.path.join(mt, "images.txt"))
    e = draw.load_rgb(frames[frame]["rgb"], 0.6)
    errs = []
    if name_c in imgs:
        R, t, obs = imgs[name_c]
        pid = np.array([o[2] for o in obs]); has = pid >= 0
        ids, X, _, _ = colmap_points(mt)
        lut = {k: i for i, k in enumerate(ids)}
        sel = [(o[0], o[1], lut[o[2]]) for o in obs if o[2] in lut]
        if sel:
            P = X[[s[2] for s in sel]]
            # COLMAP FULL_OPENCV camera: project with distortion
            uv = project_fullopencv(P, R, t)
            ed = draw.ImageDraw.Draw(e)
            for (x, y, _), (u, v) in zip(sel, uv):
                x, y = x - 0.5, y - 0.5; u, v = u - 0.5, v - 0.5
                errs.append(np.hypot(u - x, v - y))
                ed.line([x, y, x + MAG * (u - x), y + MAG * (v - y)], fill=(124, 58, 237), width=1)
                draw.dot(ed, x, y, 1.5, (255, 255, 255))
    e = draw.legend(e, [((255, 255, 255), "COLMAP observation"), ((124, 58, 237),
                        f"COLMAP reprojection error x{MAG:g}, median {np.median(errs) if errs else float('nan'):.2f} px ({len(errs)} points)")])
    # panel f: our reprojection residuals
    f_ = draw.load_rgb(frames[frame]["rgb"], 0.6); fd = draw.ImageDraw.Draw(f_)
    ours = []
    for row in corr:
        if int(row[4]) == 0 or not int(row[5]):
            continue
        x, y = kps[frame][int(row[3]), 1:3]
        ours.append(np.hypot(row[6], row[7]))
        fd.line([x, y, x + MAG * row[6], y + MAG * row[7]], fill=(22, 163, 74), width=1); draw.dot(fd, x, y, 1.5, (255, 255, 255))
    f_ = draw.legend(f_, [((255, 255, 255), "our observation"), ((22, 163, 74),
                          f"our PnP inlier reprojection error x{MAG:g}, median {np.median(ours) if ours else float('nan'):.2f} px")])
    fig = draw.vstack([draw.caption(draw.hstack([a, b]), "Same original image: our detections (left) vs COLMAP SIFT (right)"),
                       draw.caption(c, f"Our matches, reference keyframe frame {ref} -> frame {frame}, with the PnP decision"),
                       draw.caption(dd, f"COLMAP verified matches for the identical image pair ({ref} -> {frame})"),
                       draw.caption(draw.hstack([f_, e]), "Reprojection: our tracking pose (left) vs COLMAP's final model (right)")])
    fig = draw.caption(fig, f"TUM frame {frame} (t={frames[frame]['t']:.6f}): our RGB-D SLAM (full) vs COLMAP A (RGB only, offline, calibration fixed)",
                       h=34, font=draw.FONT_L)
    p = os.path.join(d, f"tum_frame{frame:04d}_ours_vs_colmap.png")
    fig.save(p)
    return p


_PTS = {}


def colmap_points(mt):
    if mt not in _PTS:
        _PTS[mt] = C.read_colmap_points3d(os.path.join(mt, "points3D.txt"))
    return _PTS[mt]


def colmap_camera(mt):
    for line in open(os.path.join(mt, "cameras.txt")):
        if line.startswith("#"):
            continue
        p = line.split()
        return p[1], list(map(float, p[4:]))


def project_fullopencv(P, R_wc, t_wc, mt=None):
    model, prm = colmap_camera(_MT[0])
    fx, fy, cx, cy = prm[:4]
    Xc = (P - t_wc) @ R_wc
    x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    if model in ("FULL_OPENCV", "OPENCV"):
        k1, k2, p1, p2 = prm[4:8]
        k3, k4, k5, k6 = (prm[8:12] if model == "FULL_OPENCV" else (0, 0, 0, 0))
        r2 = x * x + y * y
        rad = (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3)
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = xd, yd
    return np.c_[fx * x + cx, fy * y + cy]


_MT = [None]


def part_pointclouds(cfg, out, frames, gt, traces):
    """COLMAP sparse cloud and our landmark map: separate panels and an aligned combined view."""
    mt = cfg.get("colmap_model_txt")
    d = os.path.join(out, "tum", "colmap_comparison")
    os.makedirs(d, exist_ok=True)
    full = traces.get("full")
    if not full or not mt:
        return
    cm, _, _ = colmap_by_frame(os.path.join(mt, "images.txt"), frames)
    _, (sc, Rc, tc) = align(cm, gt, scale=True)
    ours = traj_by_frame(os.path.join(cfg["slam_runs"]["full"], "trajectory.txt"), frames)
    _, (_, Ro, to) = align(ours, gt, scale=False)
    ids, X, col, err = colmap_points(mt)
    Xc = sc * X @ Rc.T + tc
    fin = [s for s in full.stages if s["stage"] == "final_ba_after"]
    _, lms, _ = full.stage_data(fin[-1]["id"])
    L = np.array([v[0] for v in lms.values()]) @ Ro.T + to
    G = np.array([gt[k][1] for k in sorted(gt)])
    lo, hi = np.percentile(np.vstack([Xc, L]), 1, axis=0), np.percentile(np.vstack([Xc, L]), 99, axis=0)
    fig = plt.figure(figsize=(20, 7))
    for i, (ttl, pts) in enumerate([(f"COLMAP A sparse points ({len(Xc)}), Sim(3)-aligned", [(Xc, "#7c3aed")]),
                                    (f"our landmarks ({len(L)}, full SLAM final map), SE(3)-aligned", [(L, "#2563eb")]),
                                    ("combined (same alignment to ground truth)", [(Xc, "#7c3aed"), (L, "#2563eb")])]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        for P, c in pts:
            sub = P[np.random.default_rng(0).choice(len(P), min(len(P), 25000), replace=False)]
            ax.scatter(*sub.T, s=0.3, c=c, alpha=0.5, depthshade=False)
        ax.plot(*G.T, color="#111", lw=1.2)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(hi - lo)
        ax.view_init(elev=25, azim=-120); ax.set_title(ttl, fontsize=9, loc="left"); ax.tick_params(labelsize=6)
    fig.suptitle("TUM fr1_xyz maps (black = ground-truth camera path). COLMAP: RGB only; ours: RGB-D. 1-99 percentile view box.", x=0.01, ha="left")
    fig.savefig(os.path.join(d, "tum_pointclouds_colmap_vs_ours.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- 4. BA before/after
def ba_events(trace):
    st = trace.stages
    ev = []
    for a, b in zip(st, st[1:]):
        if a["stage"] == "ba_before" and b["stage"] == "ba_after":
            ev.append((int(a["id"]), int(b["id"]), [int(x) for x in a["window"].split(";")]))
    return ev


def ba_change(trace, ev):
    kb, lb, ob = trace.stage_data(ev[0]); ka, la, oa = trace.stage_data(ev[1])
    win = ev[2]
    ch = [np.linalg.norm(ka[k][3] - kb[k][3]) for k in win if k in ka and k in kb]
    mv = [np.linalg.norm(la[l][0] - lb[l][0]) for l in lb if l in la]
    return (kb, lb, ob, ka, la, oa), float(np.mean(ch)) if ch else 0.0, float(np.median(mv)) if mv else 0.0


def part_ba(cfg, out, frames, trace, cfg_name="full", n_pick=2):
    d = os.path.join(out, "tum", "ba")
    os.makedirs(d, exist_ok=True)
    evs = ba_events(trace)
    kps = trace.keypoints()
    scored = []
    for ev in evs[3:-1]:
        data, cam_move, lm_move = ba_change(trace, ev)
        kb, lb, ob, ka, la, oa = data
        newest = ev[2][-1]; fr = kb[newest][0]
        kept = {(l, kf) for l, kf, kp in oa}
        eb, ea = [], []
        for l, kf, kp in ob:
            if kf != newest or l not in la or (l, kf) not in kept or fr not in kps:
                continue
            x = kps[fr][kp, 1:3]
            eb.append(np.linalg.norm(C.project(C.K_TUM, kb[kf][2], kb[kf][3], lb[l][0][None])[0][0] - x))
            ea.append(np.linalg.norm(C.project(C.K_TUM, ka[kf][2], ka[kf][3], la[l][0][None])[0][0] - x))
        if len(eb) < 30:
            continue
        # improvement on the observations BA KEPT (removed ones are shown separately)
        scored.append((float(np.median(eb) - np.median(ea)), cam_move, lm_move, ev, data))
    if not scored:
        return []
    scored.sort(key=lambda x: x[0])
    picks = [("largest_improvement", scored[-1][1:]), ("least_improvement", min(scored, key=lambda x: abs(x[0]))[1:])]
    made = []
    for tag, (cam_move, lm_move, ev, data) in picks:
        kb, lb, ob, ka, la, oa = data
        newest = ev[2][-1]
        fr = kb[newest][0]
        obs = [(l, kp) for l, kf, kp in ob if kf == newest]
        after_obs = {(l, kf) for l, kf, kp in oa}
        panels, stats = [], {}
        for name, kfs, lms in (("before", kb, lb), ("after", ka, la)):
            im = draw.load_rgb(frames[fr]["rgb"], 0.6); dd = draw.ImageDraw.Draw(im)
            errs, errs_kept, removed = [], [], 0
            for l, kp in obs:
                x, y = kps[fr][kp, 1], kps[fr][kp, 2]
                kept = (l, newest) in after_obs and l in la
                if name == "after" and not kept:
                    draw.cross(dd, x, y, 4, (220, 38, 38)); removed += 1
                    continue
                if l not in lms:
                    continue
                uv, z = C.project(C.K_TUM, kfs[newest][2], kfs[newest][3], lms[l][0][None])
                e = uv[0] - (x, y)
                errs.append(np.hypot(*e))
                if kept:
                    errs_kept.append(np.hypot(*e))
                if name == "before" and not kept:
                    draw.cross(dd, x, y, 4, (220, 38, 38))
                dd.line([x, y, x + MAG * e[0], y + MAG * e[1]], fill=(234, 88, 12), width=1)
                draw.dot(dd, x, y, 1.5, (255, 255, 255))
            stats[name] = (np.median(errs_kept) if errs_kept else float("nan"), np.percentile(errs_kept, 90) if errs_kept else float("nan"),
                           removed, len(errs_kept), np.median(errs) if errs else float("nan"), len(errs))
            im = draw.legend(im, [((255, 255, 255), "observed keypoint"), ((234, 88, 12), f"projection - observation x{MAG:g}"),
                                  ((220, 38, 38), "observation that this BA removes (outlier)")])
            extra = (f"; all {stats[name][5]} obs incl. those BA removes: median {stats[name][4]:.2f} px" if name == "before"
                     else f"; {stats[name][2]} observations removed (red x)")
            panels.append(draw.caption(im, f"{name} BA, the {stats[name][3]} observations BA keeps: median {stats[name][0]:.2f} px, "
                                           f"p90 {stats[name][1]:.2f} px\n{extra.lstrip('; ')}", h=44))
        # 3-D: window landmarks before vs after, same view; camera centres before/after
        common_ids = sorted(set(lb) & set(la))
        Pb = np.array([lb[k][0] for k in common_ids]); Pa = np.array([la[k][0] for k in common_ids])
        rem = [k for k in lb if k not in la]
        lo, hi = np.percentile(np.vstack([Pb, Pa]), 2, axis=0), np.percentile(np.vstack([Pb, Pa]), 98, axis=0)
        fig = plt.figure(figsize=(16, 5.6))
        for i, (ttl, P, kfs) in enumerate([("before", Pb, kb), ("after", Pa, ka)]):
            ax = fig.add_subplot(1, 3, i + 1, projection="3d")
            ax.scatter(*P.T, s=0.6, c="#2563eb", depthshade=False)
            if i == 0 and rem:
                R_ = np.array([lb[k][0] for k in rem]); ax.scatter(*R_.T, s=8, marker="x", c="#dc2626", label=f"removed ({len(rem)})")
                ax.legend(fontsize=7)
            Cw = np.array([kfs[k][3] for k in ev[2]])
            ax.plot(*Cw.T, "o-", color="#111", ms=3, lw=1)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(np.maximum(hi - lo, 1e-3))
            ax.view_init(elev=20, azim=-110); ax.set_title(f"window landmarks {ttl} BA (black = window keyframe centres)", fontsize=8, loc="left")
            ax.tick_params(labelsize=6)
        ax = fig.add_subplot(1, 3, 3, projection="3d")
        mv = np.linalg.norm(Pa - Pb, axis=1)
        for k in np.argsort(mv)[-300:]:
            ax.plot(*np.c_[Pb[k], Pa[k]], color="#ea580c", lw=0.7)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(np.maximum(hi - lo, 1e-3))
        ax.view_init(elev=20, azim=-110)
        ax.set_title(f"300 largest landmark moves; median {1e3 * np.median(mv):.1f} mm, max {1e3 * mv.max():.0f} mm", fontsize=8, loc="left")
        p3d = os.path.join(d, f"tum_ba_{tag}_kf{newest}_frame{fr:04d}_3d.png")
        fig.savefig(p3d, dpi=120, bbox_inches="tight"); plt.close(fig)
        img = draw.caption(draw.hstack(panels), f"{cfg_name}: local BA over keyframes {ev[2][0]}-{ev[2][-1]}, image = newest keyframe, frame {fr} "
                                                f"(t={frames[fr]['t']:.6f})\nselected as the {tag.replace('_', ' ')} of the median reprojection error on kept "
                                                f"observations; mean window-keyframe move {1e3 * cam_move:.1f} mm", h=48)
        pim = os.path.join(d, f"tum_ba_{tag}_kf{newest}_frame{fr:04d}_reprojection.png")
        img.save(pim)
        made.append({"tag": tag, "frame": fr, "keyframe": newest, "window": ev[2], "cam_move_mm": 1e3 * cam_move,
                     "median_landmark_move_mm": 1e3 * lm_move, "reproj_before_kept_px": stats["before"][0], "reproj_before_all_px": stats["before"][4],
                     "reproj_after_kept_px": stats["after"][0], "removed": stats["after"][2], "image": pim, "image3d": p3d})
    json.dump(made, open(os.path.join(d, "tum_ba_examples.json"), "w"), indent=1, default=float)
    return made


# ---------------------------------------------------------------------------------------------- 5. loop closure
def part_loops(cfg, out, frames, gt, trace, n_show=3):
    d = os.path.join(out, "tum", "loop_closure")
    os.makedirs(d, exist_ok=True)
    kps = trace.keypoints()
    pairs = {}
    for r in csv.DictReader(open(os.path.join(trace.dir, "loop_pairs.csv"))):
        pairs.setdefault(int(r["id"]), []).append((int(r["cand_kp"]), int(r["query_kp"]), int(r["inlier"])))
    acc = [l for l in trace.loops if l["accepted"] == "1"]
    rej = [l for l in trace.loops if l["accepted"] != "1" and int(l["id"]) in pairs and len(pairs[int(l["id"])]) > 20]
    shown = []
    # candidate pairs: a spread of accepted loops plus rejected ones that reached PnP
    pick = acc[:: max(1, len(acc) // n_show)][:n_show] + rej[:: max(1, len(rej) // 2)][:2]
    for l in pick:
        lid = int(l["id"]); qf, cf = int(l["query_frame"]), int(l["cand_frame"])
        if qf not in kps or cf not in kps:
            continue
        pa, pb, cols = [], [], []
        for a, b, inl in pairs.get(lid, []):
            pa.append(kps[cf][a, 1:3]); pb.append(kps[qf][b, 1:3]); cols.append((22, 163, 74) if inl else (220, 38, 38))
        im = draw.pair_lines(draw.load_rgb(frames[cf]["rgb"]), draw.load_rgb(frames[qf]["rgb"]), pa, pb, cols)
        im = draw.legend(im, [((22, 163, 74), f"forward PnP inlier ({sum(1 for c in cols if c[0] == 22)})"),
                              ((220, 38, 38), f"rejected correspondence ({sum(1 for c in cols if c[0] == 220)})")],
                         title=f"{len(pa)} 2-D/3-D candidate correspondences")
        status = "ACCEPTED" if l["accepted"] == "1" else "REJECTED - " + l["reason"]
        cap = (f"loop candidate {lid}: historical keyframe {l['cand_kf']} (frame {cf}, left) vs current keyframe {l['query_kf']} "
               f"(frame {qf}, right) | BoW score {float(l['score']):.3f}, inlier ratio {float(l['inlier_ratio']):.2f}, rms "
               f"{float(l['rms_px']):.2f} px, 3-D median {1e3 * float(l['median_3d_m']):.1f} mm, reverse check "
               f"{float(l['reverse_rot_deg']):.2f} deg / {1e3 * float(l['reverse_trans_m']):.1f} mm | {status}")
        p = os.path.join(d, f"tum_loop{lid:03d}_q{qf:04d}_c{cf:04d}_{'accepted' if l['accepted'] == '1' else 'rejected'}.png")
        draw.caption(im, cap, h=30, font=draw.FONT_S).save(p)
        shown.append(p)
    # all candidates of the run: accepted / rejected, on a query-vs-candidate frame plot, coloured by reason
    fig, ax = plt.subplots(figsize=(8, 6))
    reasons = {}
    for l in trace.loops:
        if l["accepted"] == "1":
            continue
        key = l["reason"].split("(")[0].strip()
        reasons.setdefault(key, []).append((int(l["query_frame"]), int(l["cand_frame"])))
    for k, v in sorted(reasons.items(), key=lambda x: -len(x[1])):
        v = np.array(v); ax.scatter(v[:, 0], v[:, 1], s=9, label=f"rejected: {k} ({len(v)})", alpha=0.7)
    a = np.array([(int(l["query_frame"]), int(l["cand_frame"])) for l in acc])
    if len(a):
        ax.scatter(a[:, 0], a[:, 1], s=30, marker="*", c="#111", label=f"accepted ({len(a)})")
    ax.set_xlabel("current (query) keyframe frame index"); ax.set_ylabel("retrieved historical keyframe frame index")
    ax.legend(fontsize=6, frameon=False); ax.set_title("Every loop candidate of the full run", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(d, "tum_loop_candidates_all.png"), dpi=130); plt.close(fig)
    # stage-by-stage effect of each accepted loop: keyframe trajectory before / after PGO / after fusion / after BA
    st = trace.stages
    loops_st = []
    for i, s in enumerate(st):
        if s["stage"] == "loop_before" and i + 3 < len(st):
            loops_st.append([int(st[i + k]["id"]) for k in range(4)])
    if loops_st:
        moves = []
        for ids in loops_st:
            kb, _, _ = trace.stage_data(ids[0]); kp_, _, _ = trace.stage_data(ids[1])
            moves.append(np.mean([np.linalg.norm(kp_[k][3] - kb[k][3]) for k in kb if k in kp_]))
        best = loops_st[int(np.argmax(moves))]
        names = ["before loop closure", "after pose graph", "after landmark fusion", "after loop BA"]
        data = [trace.stage_data(i) for i in best]
        q_c = [int(x) for x in [s for s in st if int(s["id"]) == best[0]][0]["window"].split(";")]
        fig = plt.figure(figsize=(20, 5.6))
        G = np.array([gt[k][1] for k in sorted(gt)])
        # align every stage with the SAME transform (the 'before' keyframes) so motion between stages is visible
        kb0 = data[0][0]
        ks = [k for k in sorted(kb0) if kb0[k][0] in gt]
        _, R0, t0 = C.umeyama_align([kb0[k][3] for k in ks], [gt[kb0[k][0]][1] for k in ks], False)
        for i, ((kfs, lms, _), nm) in enumerate(zip(data, names)):
            ax = fig.add_subplot(1, 4, i + 1)
            ax.plot(G[:, 0], G[:, 1], color="#d1d5db", lw=1)
            P = np.array([R0 @ kfs[k][3] + t0 for k in sorted(kfs)])
            ax.plot(P[:, 0], P[:, 1], "o-", ms=2, lw=0.8, color="#2563eb")
            a_, b_ = R0 @ kfs[q_c[0]][3] + t0, R0 @ kfs[q_c[1]][3] + t0
            ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color="#dc2626", lw=2, label="loop constraint")
            if i:
                P0 = np.array([R0 @ data[0][0][k][3] + t0 for k in sorted(kfs)])
                mv = 1e3 * np.linalg.norm(P - P0, axis=1)
                ax.set_title(f"{nm}\nkeyframe move vs before: mean {mv.mean():.1f} mm, max {mv.max():.1f} mm", fontsize=8, loc="left")
            else:
                ax.set_title(f"{nm}\n(keyframes; grey = ground truth)", fontsize=8, loc="left")
            ax.set_aspect("equal", "datalim"); ax.tick_params(labelsize=6); ax.legend(fontsize=6)
        fig.suptitle(f"One accepted loop (keyframe {q_c[1]} -> historical keyframe {q_c[0]}), four captured stages, same alignment",
                     x=0.01, ha="left")
        fig.savefig(os.path.join(d, "tum_loop_stages_trajectory.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
        # landmark map before / after fusion: fused (merged away) landmarks highlighted
        _, lb, _ = data[1]; _, lf, _ = data[2]
        fused = [k for k in lb if k not in lf]
        keep = np.array([lf[k][0] for k in lf])
        F = np.array([lb[k][0] for k in fused]) if fused else np.zeros((0, 3))
        lo, hi = np.percentile(keep, 2, axis=0), np.percentile(keep, 98, axis=0)
        fig = plt.figure(figsize=(13, 6))
        for i, (ttl, P, hl) in enumerate([("map before fusion (after PGO)", np.array([lb[k][0] for k in lb]), F),
                                          ("map after fusion", keep, np.zeros((0, 3)))]):
            ax = fig.add_subplot(1, 2, i + 1, projection="3d")
            sub = P[np.random.default_rng(0).choice(len(P), min(len(P), 20000), replace=False)]
            ax.scatter(*sub.T, s=0.3, c="#9ca3af", depthshade=False)
            if len(hl):
                ax.scatter(*hl.T, s=6, c="#dc2626", depthshade=False, label=f"landmarks merged into an older landmark ({len(hl)})")
                ax.legend(fontsize=7)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(hi - lo)
            ax.view_init(elev=25, azim=-120); ax.set_title(ttl, fontsize=9, loc="left")
        fig.savefig(os.path.join(d, "tum_loop_landmark_fusion.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
    return shown


# ------------------------------------------------------------------------------------- 9. representative cases
def pick_cases(trace, frames):
    tr = trace.tracking
    kps = trace.keypoints()
    corr = trace.correspondences()
    fr = [f for f in sorted(tr) if f in kps]
    def val(f, k):
        return float(tr[f][k])
    inl = {f: val(f, "inliers") for f in fr}; inp = {f: val(f, "pnp_inputs") for f in fr}
    ratio = {f: inl[f] / max(1, inp[f]) for f in fr}
    nk = {f: len(kps[f]) for f in fr}
    cov = {f: len(set(zip(np.clip((kps[f][:, 1] // 80).astype(int), 0, 7), np.clip((kps[f][:, 2] // 80).astype(int), 0, 5)))) / 48.0 for f in fr}
    outl = {f: inp[f] - inl[f] for f in fr}
    rms = {f: val(f, "rms_px") for f in fr if tr[f]["pnp_ok"] == "1"}
    nodepth = {f: float((kps[f][:, 5] <= 0).mean()) for f in fr}
    med = np.median(list(inl.values()))
    cases = {
        "typical (median inliers)": min(fr, key=lambda f: abs(inl[f] - med)),
        # every frame has the same keypoint count when the detector's budget is saturated (TUM: 1400): then the
        # keypoint cases are chosen by image coverage instead, and labelled so
        **({"most keypoints": max(fr, key=nk.get), "fewest keypoints": min(fr, key=nk.get)} if len(set(nk.values())) > 1 else
           {"widest keypoint coverage (count is constant)": max(fr, key=cov.get),
            "narrowest keypoint coverage (count is constant)": min(fr, key=cov.get)}),
        "lowest inlier ratio": min(fr, key=ratio.get), "most RANSAC outliers": max(fr, key=outl.get),
        "highest inlier reprojection RMS": max(rms, key=rms.get),
        "largest fraction of keypoints without valid depth": max(fr, key=nodepth.get),
        "hardest tracking (fewest inliers)": min(fr, key=inl.get),
    }
    failed = [f for f in fr if tr[f]["ok"] != "1"]
    if failed:
        cases["tracking failed (retried / fallback)"] = failed[0]
    acc = [l for l in trace.loops if l["accepted"] == "1"]
    if acc:
        cases["around an accepted loop closure"] = int(acc[len(acc) // 2]["query_frame"])
    return cases, {"inliers": inl, "ratio": ratio, "keypoints": nk, "outliers": outl, "rms": rms, "nodepth": nodepth}


def main(cfg_path):
    cfg = json.load(open(cfg_path))
    out = cfg["out"]
    parts = set(cfg.get("parts", ["trajectories", "tracking", "keypoints", "quality", "colmap", "ba", "loops", "cases"]))
    _MT[0] = cfg.get("colmap_model_txt")
    frames = C.tum_frames()
    gt = gt_poses()
    traces = {n: C.Trace(os.path.join(rd, "trace")) for n, rd in cfg["slam_runs"].items()
              if os.path.exists(os.path.join(rd, "trace", "tracking.csv"))}
    index = {"cases": {}, "tracking": [], "ba": [], "loops": []}
    if "trajectories" in parts:
        part_trajectories(cfg, out, frames, gt)
    full = traces.get("full")
    if full is None:
        return
    if "keypoints" in parts:
        part_keypoints(cfg, out, frames, gt, full)
    if "quality" in parts:
        part_feature_quality(cfg, out, frames, gt, full)
    if "cases" in parts or "tracking" in parts:
        cases, _ = pick_cases(full, frames)
        dd = os.path.join(out, "tum", "tracking"); os.makedirs(dd, exist_ok=True)
        for why, f in cases.items():
            slug = why.split(" (")[0].replace(" ", "_").replace(",", "")
            p = tracking_panels(full, "full SLAM", f, frames, os.path.join(dd, f"tum_full_frame{f:04d}_{slug}.png"))
            index["cases"][why] = {"frame": f, "t": frames[f]["t"], "image": p}
        # the same frame under other configurations, and the original odometry
        f0 = cases["typical (median inliers)"]
        for n, t in traces.items():
            if n != "full":
                tracking_panels(t, n, f0, frames, os.path.join(dd, f"tum_{n}_frame{f0:04d}_typical.png"))
        if cfg.get("vo_run"):
            vo_panels(cfg["vo_run"], f0 - 1, f0, frames, os.path.join(dd, f"tum_odometry_frame{f0:04d}_typical.png"))
    if "colmap" in parts:
        for f in [index["cases"].get("typical (median inliers)", {}).get("frame", 300), index["cases"].get("lowest inlier ratio", {}).get("frame", 500)]:
            colmap_frame_panels(cfg, out, frames, full, f)
        part_pointclouds(cfg, out, frames, gt, traces)
    if "ba" in parts:
        index["ba"] = part_ba(cfg, out, frames, full)
    if "loops" in parts:
        index["loops"] = part_loops(cfg, out, frames, gt, full)
    json.dump(index, open(os.path.join(out, "tum", "index.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1])
