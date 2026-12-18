#!/usr/bin/env python3
"""Build results/optimisation_audit/visual_inspection/interactive/ (HTML + data) from saved runs.

Usage: build_interactive.py CONFIG.json
CONFIG: out, slam_runs (TUM), bunny_runs, vo_run, colmap_model_txt, image_width (inspector JPEG width, default 400).
Nothing here runs the estimator: the page only displays data extracted from saved outputs. Display precision: keypoint/match
coordinates are rounded to whole pixels and residuals to 0.1 px (the PNG figures keep full precision). Per-frame data are small
JS files (window.VI.frame(...)) so the page works when opened directly from disk (file://).
"""
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from render_tum import align, colmap_by_frame, gt_poses, traj_by_frame, vo_frame, vo_pair  # noqa: E402
from render_bunny import mesh_vertices  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_CODE = {"unmatched": 0, "no_depth": 1, "inlier_landmark": 2, "inlier_new": 3, "outlier": 4}


def r4(a):
    return [round(float(x), 4) for x in a]


def pose_rows(traj, frames_t):
    """[frame, t, x, y, z, r00..r22] for each frame (R as 9 numbers, for frustums)."""
    out = []
    for f in sorted(traj):
        R, t = traj[f]
        out.append([int(f), round(float(frames_t(f)), 6)] + r4(t) + r4(R.reshape(-1)))
    return out


def write_js(path, var, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"window.VI = window.VI || {{}}; window.VI.{var} = ")
        json.dump(obj, f, separators=(",", ":"))
        f.write(";\n")


def sub(P, n, seed=0):
    if len(P) <= n:
        return P
    return P[np.random.default_rng(seed).choice(len(P), n, replace=False)]


def tum_scene(cfg, frames, gt):
    tmeth, clouds, stages = {}, {}, []
    ft = lambda f: frames[f]["t"]
    runs = {}
    if cfg.get("vo_run"):
        runs["vo"] = traj_by_frame(os.path.join(cfg["vo_run"], "trajectory.txt"), frames)
    for n, rd in cfg["slam_runs"].items():
        runs[n] = traj_by_frame(os.path.join(rd, "trajectory.txt"), frames)
    tmeth["gt"] = {"aligned": pose_rows(gt, ft), "raw": pose_rows(gt, ft)}
    for n, tr in runs.items():
        al, _ = align(tr, gt, False)
        tmeth[n] = {"aligned": pose_rows(al, ft), "raw": pose_rows(tr, ft)}
    if cfg.get("colmap_model_txt"):
        cm, _, _ = colmap_by_frame(os.path.join(cfg["colmap_model_txt"], "images.txt"), frames)
        al, (s, R, t) = align(cm, gt, True)
        tmeth["colmap"] = {"aligned": pose_rows(al, ft), "raw": pose_rows(cm, ft)}
        _, X, _, _ = C.read_colmap_points3d(os.path.join(cfg["colmap_model_txt"], "points3D.txt"), max_err=2.0)
        clouds["COLMAP A sparse points (Sim(3)-aligned)"] = {"colour": C.METHOD_COLOURS["colmap"],
                                                            "aligned": np.round(sub(s * X @ R.T + t, 12000), 4).tolist()}
    full_dir = cfg["slam_runs"].get("full")
    loops = []
    if full_dir and os.path.exists(os.path.join(full_dir, "trace", "stages.csv")):
        tr = C.Trace(os.path.join(full_dir, "trace"))
        _, (_, Ro, to) = align(runs["full"], gt, False)
        fin = [s for s in tr.stages if s["stage"] == "final_ba_after"]
        _, lms, _ = tr.stage_data(fin[-1]["id"])
        L = np.array([v[0] for v in lms.values()])
        clouds["full SLAM landmarks (final map)"] = {"colour": C.METHOD_COLOURS["full"],
                                                    "aligned": np.round(sub(L @ Ro.T + to, 12000), 4).tolist(),
                                                    "raw": np.round(sub(L, 12000), 4).tolist()}
        loops = [[int(l["query_frame"]), int(l["cand_frame"])] for l in tr.loops if l["accepted"] == "1"]
        # loop stages: keyframe positions at each of the four captured stages, for every accepted loop
        st = tr.stages
        for i, s in enumerate(st):
            if s["stage"] != "loop_before" or i + 3 >= len(st):
                continue
            q_c = [int(x) for x in s["window"].split(";")]
            entry = {"candidate_kf": q_c[0], "query_kf": q_c[1], "stages": {}}
            for k in range(4):
                kfs, lmk, _ = tr.stage_data(st[i + k]["id"])
                entry["stages"][st[i + k]["stage"]] = [[kfs[x][0]] + r4(Ro @ kfs[x][3] + to) for x in sorted(kfs)]
                if k == 1:
                    before_ids = set(lmk)
                if k == 2:
                    fused = sorted(before_ids - set(lmk))
                    _, lb, _ = tr.stage_data(st[i + 1]["id"])
                    entry["fused_landmarks"] = np.round(np.array([lb[x][0] for x in fused]) @ Ro.T + to, 4).tolist() if fused else []
            entry["query_frame"] = entry["stages"]["loop_before"][-1][0]
            stages.append(entry)
    return {"methods": tmeth, "clouds": clouds, "loops": loops, "loop_stages": stages,
            "labels": C.METHOD_LABELS, "colours": C.METHOD_COLOURS}


def bunny_scene(cfg):
    tmeth, clouds = {}, {}
    gt = C.read_tum_traj(os.path.join(C.BUNNY_DIR, "groundtruth.txt"))
    gtf = {int(round(k)): v for k, v in gt.items()}
    tmeth["gt"] = {"aligned": pose_rows(gtf, float), "raw": pose_rows(gtf, float)}
    V = mesh_vertices()
    clouds["reference mesh vertices (bun_zipper.ply)"] = {"colour": "#9ca3af", "aligned": np.round(sub(V, 12000), 4).tolist(),
                                                          "raw": None}
    for n, rd in cfg.get("bunny_runs", {}).items():
        est = {int(round(k)): v for k, v in C.read_tum_traj(os.path.join(rd, "trajectory.txt")).items()}
        al, (s, R, t) = align(est, gtf, False)
        tmeth[n] = {"aligned": pose_rows(al, float), "raw": pose_rows(est, float)}
        tr = C.Trace(os.path.join(rd, "trace"))
        fin = [s_ for s_ in tr.stages if s_["stage"] == "final_ba_after"]
        if fin:
            _, lms, _ = tr.stage_data(fin[-1]["id"])
            L = np.array([v[0] for v in lms.values()])
        else:
            L, _ = C.read_ply_vertices(os.path.join(rd, "landmarks.ply")); L = L[:, :3]
        clouds[f"{C.METHOD_LABELS.get(n, n)} landmarks"] = {"colour": C.METHOD_COLOURS.get(n, "#2563eb"),
                                                           "aligned": np.round(L @ R.T + t, 4).tolist(),
                                                           "raw": np.round(L, 4).tolist()}
    return {"methods": tmeth, "clouds": clouds, "loops": [], "loop_stages": [], "labels": C.METHOD_LABELS,
            "colours": C.METHOD_COLOURS}


def frame_data(out, dataset, runs, frames_list, img_path, vo_dir=None, width=400):
    """Per-frame JS: scaled JPEG + keypoints + each configuration's correspondences with the algorithm's classes."""
    traces = {n: C.Trace(os.path.join(rd, "trace")) for n, rd in runs.items()
              if os.path.exists(os.path.join(rd, "trace", "tracking.csv"))}
    kpall = {n: t.keypoints() for n, t in traces.items()}
    corr = {n: t.correspondences() for n, t in traces.items()}
    d = os.path.join(out, "data", dataset)
    os.makedirs(os.path.join(d, "img"), exist_ok=True)
    index = []
    for f in frames_list:
        im = Image.open(img_path(f)).convert("RGB")
        s = width / im.width
        im.resize((width, int(im.height * s)), Image.BILINEAR).save(os.path.join(d, "img", f"{f:04d}.jpg"), quality=72)
        rec = {"frame": f, "scale": s, "cfg": {}}
        kp_written = False
        for n, t in traces.items():
            kps = kpall[n]
            if f not in kps:
                continue
            if not kp_written:
                k = kps[f]
                rec["kp"] = [[int(round(a)), int(round(b)), round(float(c), 1), int(d > 0)] for a, b, c, d in zip(k[:, 1], k[:, 2], k[:, 3], k[:, 5])]
                kp_written = True
            tr = t.tracking.get(f)
            if tr is None:
                continue
            c = corr[n][f]
            rec["cfg"][n] = {"ref": int(tr["ref_frame"]), "ok": tr["ok"] == "1", "reason": tr["reason"],
                             "raw": int(tr["raw_matches"]), "kept": int(tr["filtered_matches"]), "pnp": int(tr["pnp_inputs"]),
                             "inl": int(tr["inliers"]), "rms": round(float(tr["rms_px"]), 3),
                             # ref kp, cur kp, source (0 none / 1 landmark / 2 ref depth), inlier, residual u, v (px)
                             "c": [[int(r[2]), int(r[3]), int(r[4]), int(r[5]), round(float(r[6]), 1), round(float(r[7]), 1)] for r in c]}
        if vo_dir:
            kv = vo_frame(vo_dir, f)
            if kv is not None:
                rec["vo_kp"] = np.round(kv[:, 1:3]).astype(int).tolist()
                rows = vo_pair(vo_dir, f - 1, f) if f > 0 else []
                rec["vo"] = [[int(round(float(r["u_i"]))), int(round(float(r["v_i"]))), int(round(float(r["u_j"]))), int(round(float(r["v_j"]))),
                              int(r["pnp_used"]), int(r["pnp_inlier"] or 0)] for r in rows]
        with open(os.path.join(d, f"f{f:04d}.js"), "w") as fh:
            fh.write("window.VI.frame(")
            json.dump(rec, fh, separators=(",", ":"))
            fh.write(");\n")
        index.append(f)
    return index


def gallery(out_root):
    """Relative paths of the rendered PNG/MP4 files, grouped by folder, for the page's gallery tabs."""
    g = {}
    for root, _, files in os.walk(out_root):
        if "interactive" in root:
            continue
        for fn in sorted(files):
            if fn.endswith((".png", ".mp4")):
                rel = os.path.relpath(os.path.join(root, fn), os.path.join(out_root, "interactive"))
                g.setdefault(os.path.relpath(root, out_root), []).append(rel)
    return g


def main(cfg_path):
    cfg = json.load(open(cfg_path))
    vi = cfg["out"]
    out = os.path.join(vi, "interactive")
    if os.path.isdir(os.path.join(out, "data")):
        shutil.rmtree(os.path.join(out, "data"))
    os.makedirs(out, exist_ok=True)
    frames = C.tum_frames(); gt = gt_poses()
    scenes = {"tum": tum_scene(cfg, frames, gt), "bunny": bunny_scene(cfg)}
    tum_frames = sorted(frames)
    tidx = frame_data(out, "tum", cfg["slam_runs"], tum_frames, lambda f: frames[f]["rgb"], cfg.get("vo_run"),
                      cfg.get("image_width", 400))
    bidx = frame_data(out, "bunny", cfg.get("bunny_runs", {}), list(range(36)), C.bunny_image, None, cfg.get("image_width", 400))
    meta = {"tum": {"frames": tidx, "t": {f: frames[f]["t"] for f in tidx}, "configs": list(cfg["slam_runs"]),
                    "cases": json.load(open(os.path.join(vi, "tum", "index.json"))).get("cases", {}) if os.path.exists(os.path.join(vi, "tum", "index.json")) else {}},
            "bunny": {"frames": bidx, "t": {f: float(f) for f in bidx}, "configs": list(cfg.get("bunny_runs", {})), "cases": {}},
            "gallery": gallery(vi)}
    write_js(os.path.join(out, "data", "scenes.js"), "scenes", scenes)
    write_js(os.path.join(out, "data", "meta.js"), "meta", meta)
    shutil.copy(os.path.join(HERE, "visual_inspection.html"), os.path.join(out, "visual_inspection.html"))
    print("frames:", len(tidx), len(bidx))


if __name__ == "__main__":
    main(sys.argv[1])
