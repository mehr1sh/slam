#!/usr/bin/env python3
"""Bunny BA evidence: metrics + CSVs from saved SLAM runs (no estimator changes, nothing rerun here).

Usage: bunny_ba_analysis.py RUNS_DIR OUT_DIR [SEEDS_DIR]
  RUNS_DIR/{full,noba,nodepth}/  scratch_pipeline --mode slam outputs, each with trace/ (--trace-dir)
        full    = default configuration (BA on, depth residual on, loop closure on)
        noba    = --no-ba          (local AND final BA off; verified identical to --no-ba --no-final-ba)
        nodepth = --slam-ba-no-depth (BA on, depth residual off)
      All three: same binary, same data (data/synthetic_bunny, 36 frames), same calibration and depth scale
      (intrinsics.txt, depth x 5000), default RANSAC seed (12345), invoked as
      `scratch_pipeline --repo <root> --mode slam [flag] --out D --trace-dir D/trace`.
  SEEDS_DIR/{full,noba,nodepth}_s{1,2,3}/  same configs with --seed N (repeated-run variation; no trace)

Writes OUT_DIR/metrics.json and CSVs (see README.md). Distances are EXACT point-to-triangle distances to
data/meshes/bunny/bun_zipper.ply (69,451 faces), the geometry the synthetic images were rendered from.

Alignments (both reported; never chosen per configuration):
  traj   : SE(3) Umeyama of the run's own camera trajectory to the ground-truth cameras (same as ATE).
  anchor : keyframe 0 is the SLAM world frame and is held fixed by every BA, so X_world = T_wc_gt(frame 0) X_slam.
           Fits no parameter to the estimate: identical for before/after-BA states of one run.
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BUNNY_DIR, BUNNY_MESH, K_BUNNY, Trace, read_tum_traj, umeyama_align, tm  # noqa: E402

CONFIGS = ("noba", "full", "nodepth")
LABEL = {"noba": "SLAM without BA", "full": "SLAM with BA (depth residual on)", "nodepth": "SLAM with BA, depth residual off"}
TAUS_MM = (1.0, 2.0, 5.0)


# ------------------------------------------------------------------ reference geometry
def load_mesh(path=BUNNY_MESH):
    with open(path) as f:
        nv = nf = 0
        while True:
            line = f.readline().strip()
            if line.startswith("element vertex"):
                nv = int(line.split()[2])
            elif line.startswith("element face"):
                nf = int(line.split()[2])
            elif line == "end_header":
                break
        V = np.array([list(map(float, f.readline().split()[:3])) for _ in range(nv)])
        F = np.array([list(map(int, f.readline().split()[1:4])) for _ in range(nf)])
    return V, F


class Surface:
    """Exact unsigned distance from points to a triangle mesh (candidate faces by a provable centroid bound)."""

    def __init__(self, V, F):
        self.V, self.A, self.B, self.C = V, V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        self.cen = (self.A + self.B + self.C) / 3
        self.rho = np.max(np.stack([np.linalg.norm(X - self.cen, axis=1) for X in (self.A, self.B, self.C)]), 0).max()

    def nearest_vertex(self, P, chunk=256):
        out = np.empty(len(P))
        for s in range(0, len(P), chunk):
            out[s:s + chunk] = np.sqrt(((P[s:s + chunk, None] - self.V[None]) ** 2).sum(-1).min(1))
        return out

    @staticmethod
    def _seg(p, P0, P1):
        d = P1 - P0
        s = np.clip(((p - P0) * d).sum(1) / np.maximum((d * d).sum(1), 1e-30), 0, 1)
        return np.linalg.norm(p - (P0 + s[:, None] * d), axis=1)

    def distance(self, P):
        P = np.asarray(P, float)
        dv = self.nearest_vertex(P)
        out = np.empty(len(P))
        for i, p in enumerate(P):
            m = np.linalg.norm(self.cen - p, axis=1) <= dv[i] + self.rho + 1e-12
            A, B, C = self.A[m], self.B[m], self.C[m]
            n = np.cross(B - A, C - A)
            nn = (n * n).sum(1)
            ok = nn > 1e-30
            t = ((p - A) * n).sum(1) / np.where(ok, nn, 1)
            q = p - t[:, None] * n
            v0, v1, v2 = B - A, C - A, q - A
            d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
            d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
            den = np.where(ok, d00 * d11 - d01 * d01, 1)
            v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
            inside = ok & (v >= 0) & (w >= 0) & (v + w <= 1)
            dplane = np.abs(t) * np.sqrt(nn)
            dedge = np.minimum(np.minimum(self._seg(p, A, B), self._seg(p, B, C)), self._seg(p, C, A))
            out[i] = np.min(np.where(inside, dplane, dedge)) if len(A) else dv[i]
        return out


def observed_reference(V, gt, stride=2, voxel=0.001):
    """Mesh vertices seen by at least one ground-truth depth image (evaluation-only use of GT)."""
    fx, fy, cx, cy = K_BUNNY
    keys = set()
    for k, (R, t) in gt.items():
        D = np.asarray(Image.open(os.path.join(BUNNY_DIR, "%06d_depth.png" % int(k)))).astype(float) / 5000.0
        v, u = np.mgrid[0:D.shape[0]:stride, 0:D.shape[1]:stride]
        z = D[::stride, ::stride]
        m = z > 0
        Xc = np.c_[(u[m] - cx) / fx * z[m], (v[m] - cy) / fy * z[m], z[m]]
        Xw = Xc @ R.T + t
        keys.update(map(tuple, np.floor(Xw / voxel).astype(int)))
    vk = np.floor(V / voxel).astype(int)
    off = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    seen = np.array([any(tuple(x + o) in keys for o in off) for x in vk])
    return seen


# ------------------------------------------------------------------ run loading
def read_sparse_ply(path):
    with open(path) as f:
        while f.readline().strip() != "end_header":
            pass
        a = np.loadtxt(f, ndmin=2)
    return a[:, 6].astype(int), a[:, :3]  # landmark_id, X (SLAM frame)


def read_cameras(path):
    out = {}
    for r in csv.DictReader(open(path)):
        q = [float(r[k]) for k in ("qx", "qy", "qz", "qw")]
        out[int(r["keyframe_id"])] = (int(r["frame_index"]), tm.quat_to_R(*q), np.array([float(r[k]) for k in ("tx", "ty", "tz")]))
    return out


def read_obs(path):
    return [(int(r["landmark_id"]), int(r["keyframe_id"]), int(r["frame_index"]), int(r["keypoint"]),
             float(r["u_undist"]), float(r["v_undist"]), float(r["depth_m"])) for r in csv.DictReader(open(path))]


def load_run(d, gt):
    est = read_tum_traj(os.path.join(d, "trajectory.txt"))
    ks = sorted(set(est) & set(gt))
    E, G = np.array([est[k][1] for k in ks]), np.array([gt[k][1] for k in ks])
    _, R, t = umeyama_align(E, G, scale=False)
    s_sim, _, _ = umeyama_align(E, G, scale=True)
    err = np.linalg.norm(E @ R.T + t - G, axis=1)
    ids, X = read_sparse_ply(os.path.join(d, "sparse_landmarks.ply"))
    Rg0, tg0 = gt[0.0]
    return {"dir": d, "est": est, "keys": ks, "traj_err": err, "ate_mm": 1e3 * float(np.sqrt((err ** 2).mean())),
            "sim3_scale": float(s_sim), "align": {"traj": (R, t), "anchor": (Rg0, tg0)}, "ids": ids, "X": X,
            "cams": read_cameras(os.path.join(d, "cameras.csv")), "obs": read_obs(os.path.join(d, "observations.csv"))}


def apply(Rt, X):
    R, t = Rt
    return X @ R.T + t


def residuals(cams, X_by_id, obs):
    """Per observation: reprojection error (px) and depth residual z_cam - measured depth (m) in the run's own frame."""
    fx, fy, cx, cy = K_BUNNY
    rp, dz = [], []
    for lm, kf, fr, kp, u, v, z in obs:
        if lm not in X_by_id or kf not in cams:
            continue
        _, R, t = cams[kf]
        Xc = R.T @ (X_by_id[lm] - t)
        if Xc[2] <= 0:
            continue
        rp.append(np.hypot(fx * Xc[0] / Xc[2] + cx - u, fy * Xc[1] / Xc[2] + cy - v))
        if z > 0:
            dz.append(Xc[2] - z)
    return np.array(rp), np.array(dz)


# ------------------------------------------------------------------ metrics
def cloud_metrics(acc, comp_fn, n_points, ref_n, rng, n_match=None, reps=20):
    """acc: per-point distance recon->surface (m). comp_fn(idx) -> per-ref-vertex distance to the recon subset."""
    m = {"n_points": int(n_points), "median_mm": 1e3 * float(np.median(acc)), "p90_mm": 1e3 * float(np.percentile(acc, 90)),
         "mean_mm": 1e3 * float(acc.mean()), "rms_mm": 1e3 * float(np.sqrt((acc ** 2).mean())), "max_mm": 1e3 * float(acc.max())}
    comp = comp_fn(np.arange(n_points))
    m["completeness_mean_mm"] = 1e3 * float(comp.mean())
    m["chamfer_l1_mm"] = 0.5 * (m["mean_mm"] + m["completeness_mean_mm"])
    for tau in TAUS_MM:
        p = float((acc < tau / 1e3).mean()); r = float((comp < tau / 1e3).mean())
        m[f"precision@{tau:g}mm"], m[f"recall@{tau:g}mm"] = p, r
        m[f"fscore@{tau:g}mm"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    if n_match and n_match < n_points:  # density-matched: random subsets of equal size
        rec = {tau: [] for tau in TAUS_MM}; ch = []
        for _ in range(reps):
            idx = rng.choice(n_points, n_match, replace=False)
            c = comp_fn(idx)
            ch.append(0.5 * (1e3 * acc[idx].mean() + 1e3 * c.mean()))
            for tau in TAUS_MM:
                rec[tau].append(float((c < tau / 1e3).mean()))
        m["density_matched_n"] = int(n_match)
        m["density_matched_chamfer_l1_mm"] = float(np.mean(ch))
        for tau in TAUS_MM:
            m[f"density_matched_recall@{tau:g}mm"] = float(np.mean(rec[tau]))
    return m


def nn_dist(Q, P, chunk=512):
    out = np.empty(len(Q))
    for s in range(0, len(Q), chunk):
        out[s:s + chunk] = np.sqrt(((Q[s:s + chunk, None] - P[None]) ** 2).sum(-1).min(1))
    return out


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(runs, out, seeds=None):
    for sub in ("before_after", "error_maps", "landmark_displacements", "camera_poses", "reprojection", "depth_ablation",
                "presentation", "data"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    data = os.path.join(out, "data")
    rng = np.random.default_rng(0)
    V, F = load_mesh()
    surf = Surface(V, F)
    gt = read_tum_traj(os.path.join(BUNNY_DIR, "groundtruth.txt"))
    seen = observed_reference(V, gt)
    Vobs = V[seen]
    np.save(os.path.join(data, "observed_reference_mask.npy"), seen)
    M = {"reference": {"mesh": os.path.relpath(BUNNY_MESH), "vertices": int(len(V)), "faces": int(len(F)),
                       "observed_vertices": int(seen.sum()), "observed_fraction": float(seen.mean())}}

    runs_ = {c: load_run(os.path.join(runs, c), gt) for c in CONFIGS}
    n_min = min(len(r["X"]) for r in runs_.values())
    M["runs"] = {}
    for c, r in runs_.items():
        rp, dz = residuals(r["cams"], dict(zip(r["ids"], r["X"])), r["obs"])
        M["runs"][c] = {"label": LABEL[c], "ate_se3_mm": r["ate_mm"], "sim3_scale": r["sim3_scale"],
                        "keyframes": len(r["cams"]), "landmarks": int(len(r["X"])), "observations": len(r["obs"]),
                        "reproj_px_median": float(np.median(rp)), "reproj_px_rms": float(np.sqrt((rp ** 2).mean())),
                        "depth_resid_mm_median_abs": 1e3 * float(np.median(np.abs(dz))),
                        "depth_resid_mm_rms": 1e3 * float(np.sqrt((dz ** 2).mean())), "depth_resid_mm_mean": 1e3 * float(dz.mean())}
        for al in ("traj", "anchor"):
            Xw = apply(r["align"][al], r["X"])
            acc = surf.distance(Xw)
            M["runs"][c][al] = cloud_metrics(acc, lambda idx, Xw=Xw: nn_dist(Vobs, Xw[idx]), len(Xw), len(Vobs), rng, n_min)
            write_csv(os.path.join(data, f"points_{c}_{al}.csv"), ["landmark_id", "x_m", "y_m", "z_m", "dist_to_surface_mm"],
                      [(int(i), *map(float, x), 1e3 * float(d)) for i, x, d in zip(r["ids"], Xw, acc)])
        e = r["traj_err"]
        write_csv(os.path.join(data, f"trajectory_error_{c}.csv"), ["frame", "pos_err_mm"],
                  [(int(k), 1e3 * float(v)) for k, v in zip(r["keys"], e)])

    # ---------------- within-run before/after: final BA and every local BA (full and nodepth), anchor alignment
    for c in ("full", "nodepth"):
        tr = Trace(os.path.join(runs, c, "trace"))
        A = runs_[c]["align"]["anchor"]
        per_call = []
        for st in tr.stages:
            if st["stage"] not in ("ba_before", "final_ba_before"):
                continue
            sid = int(st["id"])
            after = [s for s in tr.stages if int(s["id"]) == sid + 1][0]
            kb, lb, ob = tr.stage_data(sid)
            ka, la, oa = tr.stage_data(sid + 1)
            win = [int(x) for x in st["window"].split(";") if x]
            lm_in = sorted({lm for lm, kf, kp in ob if kf in win} & set(la))
            if c == "full" and st["stage"] == "final_ba_before":
                final = (sid, kb, lb, ob, ka, la, oa)
            sub = lm_in if len(lm_in) <= 400 else list(np.random.default_rng(sid).choice(lm_in, 400, replace=False))
            Pb = apply(A, np.array([lb[k][0] for k in sub])); Pa = apply(A, np.array([la[k][0] for k in sub]))
            db, da = surf.distance(Pb), surf.distance(Pa)
            kf_new = max(win)
            fr = kb[kf_new][0]
            g = gt[float(fr)][1]
            eb = np.linalg.norm(apply(A, kb[kf_new][3][None])[0] - g); ea = np.linalg.norm(apply(A, ka[kf_new][3][None])[0] - g)
            per_call.append((c, st["stage"], sid, len(win), len(lm_in), len(sub), 1e3 * np.median(db), 1e3 * np.median(da),
                             1e3 * np.median(np.linalg.norm(Pa - Pb, axis=1)), int(fr), 1e3 * eb, 1e3 * ea,
                             len(set(lb) - set(la))))
        write_csv(os.path.join(data, f"ba_calls_{c}.csv"),
                  ["config", "stage", "stage_id", "window_keyframes", "window_landmarks", "landmarks_evaluated",
                   "median_dist_before_mm", "median_dist_after_mm", "median_move_mm", "newest_kf_frame",
                   "newest_kf_pos_err_before_mm", "newest_kf_pos_err_after_mm", "landmarks_removed"], per_call)
        loc = np.array([[r[6], r[7]] for r in per_call if r[1] == "ba_before"])
        M.setdefault("local_ba", {})[c] = {"calls": int(len(loc)), "calls_improved": int((loc[:, 1] < loc[:, 0]).sum()),
                                           "median_of_call_medians_before_mm": float(np.median(loc[:, 0])),
                                           "median_of_call_medians_after_mm": float(np.median(loc[:, 1]))}

    # final BA (full): all landmarks, displacement, cameras, reprojection on images
    sid, kb, lb, ob, ka, la, oa = final
    A = runs_["full"]["align"]["anchor"]
    ids = sorted(set(lb) & set(la))
    Pb = apply(A, np.array([lb[k][0] for k in ids])); Pa = apply(A, np.array([la[k][0] for k in ids]))
    db, da = surf.distance(Pb), surf.distance(Pa)
    mv = np.linalg.norm(Pa - Pb, axis=1)
    write_csv(os.path.join(data, "final_ba_landmarks_full.csv"),
              ["landmark_id", "x_before", "y_before", "z_before", "x_after", "y_after", "z_after", "move_mm",
               "dist_before_mm", "dist_after_mm"],
              [(int(i), *map(float, b), *map(float, a), 1e3 * float(m), 1e3 * float(x), 1e3 * float(y))
               for i, b, a, m, x, y in zip(ids, Pb, Pa, mv, db, da)])
    rows = []
    for k in sorted(kb):
        fr = kb[k][0]
        g = gt[float(fr)]
        pb = apply(A, kb[k][3][None])[0]; pa = apply(A, ka[k][3][None])[0]
        rows.append((k, fr, *pb, *pa, *g[1], 1e3 * np.linalg.norm(pb - g[1]), 1e3 * np.linalg.norm(pa - g[1])))
    write_csv(os.path.join(data, "final_ba_cameras_full.csv"),
              ["kf", "frame", "x_before", "y_before", "z_before", "x_after", "y_after", "z_after", "x_gt", "y_gt", "z_gt",
               "pos_err_before_mm", "pos_err_after_mm"], rows)
    ce = np.array([[r[-2], r[-1]] for r in rows])
    M["final_ba_full"] = {"landmarks": len(ids), "removed": len(set(lb) - set(la)),
                          "median_dist_before_mm": 1e3 * float(np.median(db)), "median_dist_after_mm": 1e3 * float(np.median(da)),
                          "p90_dist_before_mm": 1e3 * float(np.percentile(db, 90)), "p90_dist_after_mm": 1e3 * float(np.percentile(da, 90)),
                          "mean_dist_before_mm": 1e3 * float(db.mean()), "mean_dist_after_mm": 1e3 * float(da.mean()),
                          "frac_landmarks_closer": float((da < db).mean()), "median_move_mm": 1e3 * float(np.median(mv)),
                          "p90_move_mm": 1e3 * float(np.percentile(mv, 90)), "max_move_mm": 1e3 * float(mv.max()),
                          "kf_pos_err_rms_before_mm": float(np.sqrt((ce[:, 0] ** 2).mean())),
                          "kf_pos_err_rms_after_mm": float(np.sqrt((ce[:, 1] ** 2).mean()))}

    # cumulative: landmark positions at creation (first stage they appear in) vs final map, full run
    tr = Trace(os.path.join(runs, "full", "trace"))
    first = {}
    for st in tr.stages:
        if st["stage"] != "ba_before":
            continue
        _, lms, _ = tr.stage_data(int(st["id"]))
        for k, (X, _) in lms.items():
            first.setdefault(k, X)
    fin = dict(zip(runs_["full"]["ids"], runs_["full"]["X"]))
    ids2 = sorted(set(first) & set(fin))
    P0 = apply(A, np.array([first[k] for k in ids2])); P1 = apply(A, np.array([fin[k] for k in ids2]))
    d0, d1 = surf.distance(P0), surf.distance(P1)
    write_csv(os.path.join(data, "creation_vs_final_full.csv"),
              ["landmark_id", "x0", "y0", "z0", "x1", "y1", "z1", "move_mm", "dist_initial_mm", "dist_final_mm"],
              [(int(i), *map(float, a), *map(float, b), 1e3 * float(np.linalg.norm(b - a)), 1e3 * float(x), 1e3 * float(y))
               for i, a, b, x, y in zip(ids2, P0, P1, d0, d1)])
    M["creation_vs_final_full"] = {"landmarks": len(ids2), "median_dist_initial_mm": 1e3 * float(np.median(d0)),
                                   "median_dist_final_mm": 1e3 * float(np.median(d1)),
                                   "note": "includes every map update between creation and the end (local BA, loop fusion/PGO, final BA)"}

    # ---------------- repeated seeds
    if seeds and os.path.isdir(seeds):
        rows = []
        for c in CONFIGS:
            for s in (1, 2, 3):
                d = os.path.join(seeds, f"{c}_s{s}")
                if not os.path.isdir(d):
                    continue
                r = load_run(d, gt)
                acc = surf.distance(apply(r["align"]["traj"], r["X"]))
                rows.append((c, s, r["ate_mm"], len(r["X"]), 1e3 * np.median(acc), 1e3 * np.percentile(acc, 90)))
        for c in CONFIGS:  # default seed
            m = M["runs"][c]
            rows.append((c, "default(12345)", m["ate_se3_mm"], m["landmarks"], m["traj"]["median_mm"], m["traj"]["p90_mm"]))
        write_csv(os.path.join(data, "seed_variation.csv"), ["config", "seed", "ate_se3_mm", "landmarks", "median_dist_mm", "p90_dist_mm"], rows)
        M["seeds"] = {c: {"ate_range_mm": [min(r[2] for r in rows if r[0] == c), max(r[2] for r in rows if r[0] == c)],
                          "median_dist_range_mm": [min(r[4] for r in rows if r[0] == c), max(r[4] for r in rows if r[0] == c)],
                          "n_runs": sum(r[0] == c for r in rows)} for c in CONFIGS}
    json.dump(M, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    print(json.dumps({c: (round(M["runs"][c]["ate_se3_mm"], 2), round(M["runs"][c]["traj"]["median_mm"], 2),
                          round(M["runs"][c]["anchor"]["median_mm"], 2)) for c in CONFIGS}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
