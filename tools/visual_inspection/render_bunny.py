#!/usr/bin/env python3
"""Bunny 3-D reconstruction figures from saved SLAM runs (with --trace-dir) and the reference mesh.

Usage: render_bunny.py RUNS_DIR OUT_DIR      RUNS_DIR/bunny/<config>/ = SLAM output dir containing trace/
Alignment (documented): each SLAM trajectory is SE(3)-aligned (Umeyama, no scale) to the Bunny ground-truth camera
positions; the same transform maps its landmarks into the mesh frame. Ground truth is not used anywhere else.
Distance to the reference = distance to the nearest mesh VERTEX (35,947 vertices, mean edge ~1 mm): an upper bound
on the point-to-surface distance.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BUNNY_DIR, BUNNY_MESH, K_BUNNY, METHOD_COLOURS, METHOD_LABELS, Trace, bunny_image,  # noqa: E402
                    read_ply_vertices, read_tum_traj, umeyama_align, project)
import draw  # noqa: E402

VIEW = dict(elev=18, azim=-62)


def mesh_vertices():
    data, names = read_ply_vertices(BUNNY_MESH)
    return data[:, :3]


def nearest_dist(P, V, chunk=512):
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        d2 = ((P[s:s + chunk, None, :] - V[None, :, :]) ** 2).sum(-1)
        out[s:s + chunk] = np.sqrt(d2.min(1))
    return out


def alignment(run_dir):
    est = read_tum_traj(os.path.join(run_dir, "trajectory.txt"))
    gt = read_tum_traj(os.path.join(BUNNY_DIR, "groundtruth.txt"))
    keys = sorted(set(est) & set(gt))
    s, R, t = umeyama_align([est[k][1] for k in keys], [gt[k][1] for k in keys], scale=False)
    return R, t, est, gt


def stage_ids(trace, name):
    return [int(s["id"]) for s in trace.stages if s["stage"] == name]


def final_landmarks(run_dir, trace, which="final_ba_after"):
    ids = stage_ids(trace, which)
    if ids:
        _, lms, _ = trace.stage_data(ids[-1])
        keys = sorted(lms)
        return keys, np.array([lms[k][0] for k in keys])
    data, _ = read_ply_vertices(os.path.join(run_dir, "landmarks.ply"))
    return list(range(len(data))), data[:, :3]


def setup(ax, V, title):
    lo, hi = V.min(0), V.max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() * 0.62
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(**VIEW)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("x [m]", fontsize=7); ax.set_ylabel("y [m]", fontsize=7); ax.set_zlabel("z [m]", fontsize=7)
    ax.tick_params(labelsize=6)


def mesh_scatter(ax, V, n=9000):
    idx = np.random.default_rng(0).choice(len(V), size=min(n, len(V)), replace=False)
    ax.scatter(V[idx, 0], V[idx, 1], V[idx, 2], s=0.4, c="#c8c8c8", alpha=0.5, depthshade=False, label="reference mesh vertices")


def frustum(ax, R, t, colour, size=0.03, K=K_BUNNY, w=640, h=480):
    fx, fy, cx, cy = K
    corners = np.array([[(0 - cx) / fx, (0 - cy) / fy, 1], [(w - cx) / fx, (0 - cy) / fy, 1],
                        [(w - cx) / fx, (h - cy) / fy, 1], [(0 - cx) / fx, (h - cy) / fy, 1]]) * size
    P = (R @ corners.T).T + t
    for p in P:
        ax.plot(*np.c_[t, p], color=colour, lw=0.6)
    loop = np.vstack([P, P[:1]])
    ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color=colour, lw=0.6)


def main(runs, out):
    for sub in ("reconstruction", "ba", "landmarks"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    V = mesh_vertices()
    configs = [c for c in ("full", "ba_no_depth", "slam_noba") if os.path.isdir(os.path.join(runs, "bunny", c))]
    summary = {}
    clouds = {}
    for c in configs:
        d = os.path.join(runs, "bunny", c)
        tr = Trace(os.path.join(d, "trace"))
        R, t, est, gt = alignment(d)
        ids, X = final_landmarks(d, tr)
        Xw = X @ R.T + t
        dist = nearest_dist(Xw, V)
        clouds[c] = (Xw, dist, R, t, est, gt, tr)
        summary[c] = {"landmarks": int(len(Xw)), "median_dist_mm": float(1e3 * np.median(dist)),
                      "p90_dist_mm": float(1e3 * np.percentile(dist, 90)),
                      "frac_over_5mm": float((dist > 0.005).mean())}
        np.savetxt(os.path.join(out, "landmarks", f"bunny_{c}_landmarks_aligned.csv"), np.c_[Xw, 1e3 * dist],
                   delimiter=",", header="x,y,z,dist_to_mesh_vertex_mm", comments="", fmt="%.6f")

    # 1. reconstruction vs reference, one panel per configuration, same view and scale
    fig = plt.figure(figsize=(6 * (len(configs) + 1), 6.2))
    ax = fig.add_subplot(1, len(configs) + 1, 1, projection="3d")
    mesh_scatter(ax, V, 30000)
    setup(ax, V, "Reference: bun_zipper.ply vertices (input geometry)")
    for i, c in enumerate(configs):
        Xw, dist, *_ = clouds[c]
        ax = fig.add_subplot(1, len(configs) + 1, i + 2, projection="3d")
        mesh_scatter(ax, V, 6000)
        sc = ax.scatter(Xw[:, 0], Xw[:, 1], Xw[:, 2], s=2.5, c=np.clip(1e3 * dist, 0, 10), cmap="viridis_r",
                        vmin=0, vmax=10, depthshade=False)
        s = summary[c]
        setup(ax, V, f"{METHOD_LABELS[c]}\n{s['landmarks']} landmarks, median {s['median_dist_mm']:.1f} mm, "
                     f"p90 {s['p90_dist_mm']:.1f} mm to mesh")
    cb = fig.colorbar(sc, ax=fig.axes, shrink=0.5, pad=0.02)
    cb.set_label("distance to nearest mesh vertex [mm] (clipped at 10)")
    fig.suptitle("Synthetic Bunny: final landmark map vs reference geometry (SE(3)-aligned via trajectory; same view and scale)",
                 x=0.01, ha="left")
    fig.savefig(os.path.join(out, "reconstruction", "bunny_reconstruction_vs_mesh.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2. depth term on vs off: side views (same axes), outliers (> 10 mm) in red
    fig = plt.figure(figsize=(13, 6.2))
    for i, c in enumerate([c for c in ("full", "ba_no_depth") if c in clouds]):
        Xw, dist, *_ = clouds[c]
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        mesh_scatter(ax, V, 6000)
        far = dist > 0.01
        ax.scatter(*Xw[~far].T, s=2, c=METHOD_COLOURS[c], depthshade=False, label="landmark within 10 mm")
        ax.scatter(*Xw[far].T, s=5, c="#dc2626", depthshade=False, label=f"landmark > 10 mm from mesh ({far.sum()})")
        setup(ax, V, METHOD_LABELS[c])
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("BA depth residual on (left) vs off (right): same view, same scale", x=0.01, ha="left")
    fig.savefig(os.path.join(out, "reconstruction", "bunny_depth_term_on_vs_off.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3. before / after the final global BA (full config): landmark displacement, same landmarks, same view
    full = clouds.get("full")
    if full:
        Xw, dist, R, t, est, gt, tr = full
        b, a = stage_ids(tr, "final_ba_before"), stage_ids(tr, "final_ba_after")
        if b and a:
            kb, lb, ob = tr.stage_data(b[-1])
            ka, la, oa = tr.stage_data(a[-1])
            # each stage is aligned with ITS OWN keyframe poses (SE(3) Umeyama to ground truth), so neither side
            # inherits the other's alignment
            def stage_align(kfs):
                ks = [k for k in sorted(kfs) if float(kfs[k][0]) in gt or round(float(kfs[k][0]), 6) in gt]
                E = [kfs[k][3] for k in ks]; G = [gt[round(float(kfs[k][0]), 6)][1] for k in ks]
                _, Rs, ts = umeyama_align(E, G, scale=False)
                return Rs, ts
            Rb, tb = stage_align(kb); Ra, ta = stage_align(ka)
            common_ids = sorted(set(lb) & set(la))
            Pb = np.array([lb[k][0] for k in common_ids]) @ Rb.T + tb
            Pa = np.array([la[k][0] for k in common_ids]) @ Ra.T + ta
            removed = sorted(set(lb) - set(la))
            Pr = np.array([lb[k][0] for k in removed]) @ Rb.T + tb if removed else np.zeros((0, 3))
            raw_move = np.linalg.norm(np.array([la[k][0] for k in common_ids]) - np.array([lb[k][0] for k in common_ids]), axis=1)
            db, da = nearest_dist(Pb, V), nearest_dist(Pa, V)
            mv = np.linalg.norm(Pa - Pb, axis=1)
            fig = plt.figure(figsize=(19, 6.4))
            for i, (P, dd, ttl) in enumerate([(Pb, db, "before final BA"), (Pa, da, "after final BA")]):
                ax = fig.add_subplot(1, 3, i + 1, projection="3d")
                mesh_scatter(ax, V, 6000)
                ax.scatter(*P.T, s=2.5, c=np.clip(1e3 * dd, 0, 10), cmap="viridis_r", vmin=0, vmax=10, depthshade=False)
                if i == 0 and len(Pr):
                    ax.scatter(*Pr.T, s=14, marker="x", c="#dc2626", depthshade=False, label=f"removed by BA ({len(Pr)})")
                    ax.legend(fontsize=7, loc="upper left")
                setup(ax, V, f"{ttl}: median {1e3 * np.median(dd):.2f} mm, p90 {1e3 * np.percentile(dd, 90):.2f} mm to mesh")
            ax = fig.add_subplot(1, 3, 3, projection="3d")
            mesh_scatter(ax, V, 4000)
            big = np.argsort(mv)[-400:]
            for k in big:
                ax.plot(*np.c_[Pb[k], Pa[k]], color="#ea580c", lw=0.8)
            ax.scatter(*Pa[big].T, s=4, c="#ea580c", depthshade=False)
            setup(ax, V, f"400 largest landmark moves (each stage aligned by its own keyframes)\nmedian {1e3 * np.median(mv):.2f} mm, max {1e3 * mv.max():.1f} mm; "
                         f"in the SLAM frame (keyframe 0 fixed): median {1e3 * np.median(raw_move):.2f} mm")
            fig.savefig(os.path.join(out, "ba", "bunny_final_ba_before_after.png"), dpi=130, bbox_inches="tight")
            plt.close(fig)
            summary["final_ba"] = {"landmarks_before": len(lb), "landmarks_after": len(la), "removed": len(removed),
                                   "median_move_mm": float(1e3 * np.median(mv)), "median_move_slam_frame_mm": float(1e3 * np.median(raw_move)), "max_move_mm": float(1e3 * mv.max()),
                                   "median_dist_before_mm": float(1e3 * np.median(db)),
                                   "median_dist_after_mm": float(1e3 * np.median(da))}
            # reprojection before / after on one real keyframe image
            render_reprojection(tr, kb, lb, ka, la, ob, oa, out)

        # 4. cameras: ground truth vs estimate (aligned), frustums at every keyframe
        fig = plt.figure(figsize=(13, 6.4))
        for i, (elev, azim, ttl) in enumerate([(18, -62, "3-D view"), (89, -90, "top-down view")]):
            ax = fig.add_subplot(1, 2, i + 1, projection="3d")
            mesh_scatter(ax, V, 4000)
            keys = sorted(set(est) & set(gt))
            G = np.array([gt[k][1] for k in keys]); E = np.array([est[k][1] for k in keys]) @ R.T + t
            ax.plot(*G.T, color=METHOD_COLOURS["gt"], lw=1.6, label="ground truth")
            ax.plot(*E.T, color=METHOD_COLOURS["full"], lw=1.2, label="full SLAM (SE(3)-aligned)")
            for k in keys[::3]:
                frustum(ax, gt[k][0], gt[k][1], METHOD_COLOURS["gt"])
                frustum(ax, R @ est[k][0], R @ est[k][1] + t, METHOD_COLOURS["full"])
            allp = np.vstack([G, V])
            setup(ax, allp, f"Cameras and frustums (every 3rd frame), {ttl}")
            ax.view_init(elev=elev, azim=azim)
            ax.legend(fontsize=7, loc="upper left")
        fig.savefig(os.path.join(out, "reconstruction", "bunny_cameras_frustums.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

        # 5. loop closure on Bunny: the orbit returns to its start, so a revisit exists; show what was verified
        render_bunny_loops(tr, out, summary)

    json.dump(summary, open(os.path.join(out, "bunny_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


def render_reprojection(tr, kb, lb, ka, la, ob, oa, out):
    """Observed keypoints vs projected landmarks on one real keyframe, before and after the final BA."""
    kps = tr.keypoints()
    obs_b = {}
    for lm, kf, kp in ob:
        obs_b.setdefault(kf, []).append((lm, kp))
    after = {(lm, kf) for lm, kf, kp in oa}
    # the keyframe with the largest mean reprojection change
    best, best_kf = -1, None
    for kf, lst in obs_b.items():
        fr = kb[kf][0]
        if fr not in kps or len(lst) < 30:
            continue
        P = np.array([lb[l][0] for l, _ in lst if l in la])
        if not len(P):
            continue
        ub, _ = project(K_BUNNY, kb[kf][2], kb[kf][3], P)
        Pa = np.array([la[l][0] for l, _ in lst if l in la])
        ua, _ = project(K_BUNNY, ka[kf][2], ka[kf][3], Pa)
        ch = np.nanmean(np.linalg.norm(ua - ub, axis=1))
        if ch > best:
            best, best_kf = ch, kf
    if best_kf is None:
        return
    fr = kb[best_kf][0]
    kp = kps[fr]
    lst = obs_b[best_kf]
    panels = []
    for name, kfs, lms in (("before final BA", kb, lb), ("after final BA", ka, la)):
        im = draw.load_rgb(bunny_image(fr), 0.6)
        d = draw.ImageDraw.Draw(im)
        errs = []
        for lm, k in lst:
            if lm not in lms:
                x, y = kp[k, 1], kp[k, 2]
                draw.cross(d, x, y, 4, (220, 38, 38))
                continue
            u, _ = project(K_BUNNY, kfs[best_kf][2], kfs[best_kf][3], lms[lm][0][None])
            x, y = kp[k, 1], kp[k, 2]
            errs.append(np.hypot(u[0, 0] - x, u[0, 1] - y))
            d.line([x, y, x + 10 * (u[0, 0] - x), y + 10 * (u[0, 1] - y)], fill=(234, 88, 12), width=1)
            draw.dot(d, x, y, 2, (255, 255, 255))
        im = draw.legend(im, [((255, 255, 255), "observed keypoint"), ((234, 88, 12), "reprojection error x10"),
                              ((220, 38, 38), "observation removed by BA")])
        panels.append(draw.caption(im, f"Bunny frame {fr} (keyframe {best_kf}), {name}: median reprojection "
                                       f"{np.median(errs):.2f} px over {len(errs)} landmarks"))
    draw.hstack(panels).save(os.path.join(out, "ba", f"bunny_frame{fr:03d}_reprojection_final_ba_before_after.png"))


def render_bunny_loops(tr, out, summary):
    kps = tr.keypoints()
    pairs = {}
    import csv
    for r in csv.DictReader(open(os.path.join(tr.dir, "loop_pairs.csv"))):
        pairs.setdefault(int(r["id"]), []).append((int(r["cand_kp"]), int(r["query_kp"]), int(r["inlier"])))
    acc = [l for l in tr.loops if l["accepted"] == "1"]
    rej = [l for l in tr.loops if l["accepted"] != "1" and int(l["id"]) in pairs]
    summary["loops"] = {"candidates": len(tr.loops), "accepted": len(acc),
                        "accepted_pairs": [(int(l["query_frame"]), int(l["cand_frame"])) for l in acc]}
    for l in acc[:3] + rej[:2]:
        lid = int(l["id"]); qf, cf = int(l["query_frame"]), int(l["cand_frame"])
        if qf not in kps or cf not in kps:
            continue
        pa, pb, cols = [], [], []
        for a, b, inl in pairs.get(lid, []):
            pa.append(kps[cf][a, 1:3]); pb.append(kps[qf][b, 1:3])
            cols.append((22, 163, 74) if inl else (220, 38, 38))
        im = draw.pair_lines(draw.load_rgb(bunny_image(cf)), draw.load_rgb(bunny_image(qf)), pa, pb, cols)
        im = draw.legend(im, [((22, 163, 74), "PnP inlier"), ((220, 38, 38), "PnP outlier")])
        status = "ACCEPTED" if l["accepted"] == "1" else "REJECTED: " + l["reason"]
        draw.caption(im, f"Bunny loop candidate {lid}: candidate frame {cf} (left) vs query frame {qf} (right); "
                         f"{l['inliers']} inliers; {status}").save(
            os.path.join(out, "reconstruction", f"bunny_loop_q{qf:03d}_c{cf:03d}_{'accepted' if l['accepted'] == '1' else 'rejected'}.png"))


if __name__ == "__main__":
    main(*sys.argv[1:])
