"""Shared loaders for the visual-inspection renderers (offline only; never imported by the estimator).

Everything here reads saved experiment outputs:
  * SLAM run dirs (trajectory.txt, trajectory_states.csv, ...) and their --trace-dir CSVs (src/slam/slam_trace.cpp)
  * odometry run dirs (keypoints/frame_*.csv, correspondences/pair_*_*.csv)
  * COLMAP database.db (SIFT keypoints, verified two-view matches) and a TXT model (images.txt, points3D.txt)
  * TUM fr1_xyz RGB images, the synthetic Bunny renders and data/meshes/bunny/bun_zipper.ply
Ground truth is used only for display alignment and scoring, after estimation.
"""
import csv
import os
import sqlite3
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "results/benchmarks/tum_freiburg1_xyz/scripts"))
import traj_metrics as tm  # noqa: E402

TUM_SEQ = os.environ.get("TUM_SEQ", "/home/mehirizz/datasets/tum/rgbd_dataset_freiburg1_xyz")
TUM_FRAMES = os.path.join(REPO, "results/benchmarks/tum_freiburg1_xyz/dataset/frames.csv")
TUM_GT = os.path.join(REPO, "results/benchmarks/tum_freiburg1_xyz/dataset/groundtruth_interp.txt")
BUNNY_DIR = os.path.join(REPO, "data/synthetic_bunny")
BUNNY_MESH = os.path.join(REPO, "data/meshes/bunny/bun_zipper.ply")
K_TUM = (517.3, 516.5, 318.6, 255.3)
K_BUNNY = (520.9, 521.0, 325.1, 249.7)

# One colour per method, used by every renderer.
METHOD_COLOURS = {
    "gt": "#111111", "colmap": "#7c3aed", "vo": "#0f766e", "slam_noba_noloop": "#f59e0b",
    "slam_noba": "#d97706", "slam_noloop": "#dc2626", "loop_fusion_only": "#0891b2", "loop_pgo_only": "#db2777",
    "full": "#2563eb", "ba_no_depth": "#65a30d",
}
METHOD_LABELS = {
    "gt": "ground truth", "colmap": "COLMAP A (RGB only, Sim(3)-aligned)", "vo": "odometry (frame-to-frame)",
    "slam_noba_noloop": "SLAM, no BA, no loop", "slam_noba": "SLAM without BA (loops on)",
    "slam_noloop": "SLAM with BA, no loop closure", "loop_fusion_only": "SLAM, loop = landmark fusion only",
    "loop_pgo_only": "SLAM, loop = pose graph only", "full": "full SLAM", "ba_no_depth": "full, BA without depth term",
}
# Correspondence classes (the algorithm's own classification).
CLASS_COLOURS = {"inlier_landmark": (37, 99, 235), "inlier_new": (22, 163, 74), "outlier": (220, 38, 38),
                 "no_depth": (6, 182, 212), "unmatched": (234, 179, 8)}


def tum_frames():
    """frame index -> dict(t_rgb, rgb, depth, gt available)."""
    out = {}
    for r in csv.DictReader(open(TUM_FRAMES)):
        out[int(r["frame"])] = {"t": float(r["t_rgb"]), "rgb": os.path.join(TUM_SEQ, r["rgb"]),
                                "depth": os.path.join(TUM_SEQ, r["depth"]),
                                "has_gt": r["gt_x"] not in ("", "nan") and np.isfinite(float(r["gt_x"] or "nan"))}
    return out


def bunny_image(frame):
    return os.path.join(BUNNY_DIR, "%06d.png" % frame)


def read_tum_traj(path):
    """timestamp -> (R_wc, t_wc)"""
    out = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        v = list(map(float, line.split()))
        out[round(v[0], 6)] = (tm.quat_to_R(*v[4:8]), np.array(v[1:4]))
    return out


def read_colmap_images_txt(path):
    """image name -> (R_wc, t_wc, [(x, y, point3D_id)])"""
    out = {}
    lines = [l for l in open(path) if not l.startswith("#")]
    for a, b in zip(lines[::2], lines[1::2]):
        p = a.split()
        qw, qx, qy, qz = map(float, p[1:5])
        t = np.array(list(map(float, p[5:8])))
        Rcw = tm.quat_to_R(qx, qy, qz, qw)
        pts = b.split()
        obs = [(float(pts[i]), float(pts[i + 1]), int(pts[i + 2])) for i in range(0, len(pts), 3)]
        out[p[9]] = (Rcw.T, -Rcw.T @ t, obs)
    return out


def read_colmap_points3d(path, max_err=None):
    ids, X, col, err = [], [], [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if max_err is not None and float(p[7]) > max_err:
            continue
        ids.append(int(p[0])); X.append(list(map(float, p[1:4]))); col.append(list(map(int, p[4:7]))); err.append(float(p[7]))
    return np.array(ids), np.array(X), np.array(col), np.array(err)


def colmap_keypoints(db, image_name):
    c = sqlite3.connect(db)
    iid = c.execute("select image_id from images where name=?", (image_name,)).fetchone()[0]
    rows, cols, blob = c.execute("select rows, cols, data from keypoints where image_id=?", (iid,)).fetchone()
    kp = np.frombuffer(blob, dtype=np.float32).reshape(rows, cols)
    return iid, kp


def colmap_verified_matches(db, name_a, name_b):
    """Geometrically verified inlier matches between two images (COLMAP's pair id ordering handled)."""
    c = sqlite3.connect(db)
    ia = c.execute("select image_id from images where name=?", (name_a,)).fetchone()[0]
    ib = c.execute("select image_id from images where name=?", (name_b,)).fetchone()[0]
    lo, hi = min(ia, ib), max(ia, ib)
    pid = lo * 2147483647 + hi
    raw = c.execute("select rows, data from matches where pair_id=?", (pid,)).fetchone()
    ver = c.execute("select rows, data, config from two_view_geometries where pair_id=?", (pid,)).fetchone()
    def arr(r):
        if r is None or r[0] == 0 or r[1] is None:
            return np.zeros((0, 2), np.uint32)
        m = np.frombuffer(r[1], dtype=np.uint32).reshape(-1, 2)
        return m if ia == lo else m[:, ::-1]
    return arr(raw), arr(ver), (ver[2] if ver else None)


def umeyama_align(est, gt, scale):
    s, R, t = tm.umeyama(np.asarray(est), np.asarray(gt), with_scale=scale)
    return s, R, t


def associate(est, gt, tol=0.02):
    """Pairs of timestamps (est, gt) within tol, sorted."""
    tg = np.array(sorted(gt))
    pairs = []
    for t in sorted(est):
        j = np.searchsorted(tg, t)
        best = None
        for k in (j - 1, j):
            if 0 <= k < len(tg) and abs(tg[k] - t) <= tol and (best is None or abs(tg[k] - t) < abs(tg[best] - t)):
                best = k
        if best is not None:
            pairs.append((t, round(float(tg[best]), 6)))
    return pairs


def load_csv(path, types=None):
    if not os.path.exists(path):
        return []
    rows = list(csv.DictReader(open(path)))
    if types:
        for r in rows:
            for k, f in types.items():
                if k in r and r[k] != "":
                    r[k] = f(r[k])
    return rows


class Trace:
    """A SLAM --trace-dir directory."""

    def __init__(self, d):
        self.dir = d
        self.tracking = {int(r["frame"]): r for r in load_csv(os.path.join(d, "tracking.csv"))}
        self._kp = None
        self._corr = None
        self.stages = load_csv(os.path.join(d, "stages.csv"))
        self.loops = load_csv(os.path.join(d, "loop_candidates.csv"))

    def keypoints(self):
        if self._kp is None:
            a = np.genfromtxt(os.path.join(self.dir, "keypoints.csv"), delimiter=",", skip_header=1)
            self._kp = {}
            for f in np.unique(a[:, 0]).astype(int):
                self._kp[f] = a[a[:, 0] == f][:, 1:]  # kp, x, y, angle, score, depth
        return self._kp

    def correspondences(self):
        if self._corr is None:
            a = np.genfromtxt(os.path.join(self.dir, "correspondences.csv"), delimiter=",", skip_header=1)
            self._corr = defaultdict(lambda: np.zeros((0, 8)))
            if a.size:
                a = a.reshape(-1, 8)
                order = np.argsort(a[:, 0], kind="stable")
                a = a[order]
                frames, starts = np.unique(a[:, 0].astype(int), return_index=True)
                ends = list(starts[1:]) + [len(a)]
                for f, s, e in zip(frames, starts, ends):
                    self._corr[int(f)] = a[s:e]  # frame, ref_frame, ref_kp, cur_kp, source, inlier, res_u, res_v
        return self._corr

    def stage_data(self, sid):
        """(keyframes {kf: (frame, bad, R, t)}, landmarks {lm: (X, nobs)}, obs [(lm, kf, kp)]) for one stage id."""
        sid = str(sid)
        kfs, lms, obs = {}, {}, []
        for line in _grep(os.path.join(self.dir, "stage_keyframes.csv"), sid):
            v = line.split(",")
            R = np.array(list(map(float, v[4:13]))).reshape(3, 3)
            kfs[int(v[1])] = (int(v[2]), v[3] == "1", R, np.array(list(map(float, v[13:16]))))
        for line in _grep(os.path.join(self.dir, "stage_landmarks.csv"), sid):
            v = line.split(",")
            lms[int(v[1])] = (np.array(list(map(float, v[2:5]))), int(v[5]))
        for line in _grep(os.path.join(self.dir, "stage_obs.csv"), sid):
            v = line.split(",")
            obs.append((int(v[1]), int(v[2]), int(v[3])))
        return kfs, lms, obs


_INDEX = {}


def _grep(path, sid):
    """Lines of a stage CSV whose first column equals sid (file is written in stage order: index by byte offset)."""
    if path not in _INDEX:
        idx = {}
        with open(path, "rb") as f:
            f.readline()
            off = f.tell()
            cur, start = None, off
            for line in f:
                key = line[: line.index(b",")].decode()
                if key != cur:
                    if cur is not None:
                        idx[cur] = (start, off)
                    cur, start = key, off
                off += len(line)
            if cur is not None:
                idx[cur] = (start, off)
        _INDEX[path] = idx
    rng = _INDEX[path].get(sid)
    if not rng:
        return []
    with open(path, "rb") as f:
        f.seek(rng[0])
        return f.read(rng[1] - rng[0]).decode().splitlines()


def project(K, R_wc, t_wc, X):
    """World points -> pixels for camera-to-world pose (R_wc, t_wc). Returns (uv, z)."""
    fx, fy, cx, cy = K
    Xc = (X - t_wc) @ R_wc  # R_wc^T (X - t)
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.c_[fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy]
    return uv, z


def read_ply_vertices(path):
    """ASCII or binary_little_endian PLY: returns (N,3) float array of x, y, z (and colours if present)."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        fmt = [h for h in header if h.startswith("format")][0].split()[1]
        n = 0
        props, in_vertex = [], False
        for h in header:
            if h.startswith("element"):
                in_vertex = h.split()[1] == "vertex"
                if in_vertex:
                    n = int(h.split()[2])
            elif h.startswith("property") and in_vertex:
                props.append((h.split()[-1], h.split()[1]))
        if fmt == "ascii":
            data = np.array([list(map(float, f.readline().split()[: len(props)])) for _ in range(n)])
        else:
            tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4",
                    "uint": "<u4", "short": "<i2", "ushort": "<u2"}
            dt = np.dtype([(nm, tmap[t]) for nm, t in props])
            rec = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
            data = np.stack([rec[nm].astype(float) for nm, _ in props], axis=1)
        names = [nm for nm, _ in props]
        return data, names
