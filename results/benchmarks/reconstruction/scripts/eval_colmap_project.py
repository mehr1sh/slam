#!/usr/bin/env python3
"""Independent trajectory evaluation of the separately configured COLMAP project model
(/home/mehirizz/colmap_projects/tum, built by the user outside this benchmark) next to the
historical benchmark COLMAP model, our RGB-D SLAM and odometry, on the identical frame set.

Read-only on all inputs. Writes ONLY new files under evaluation/colmap_project/:
  evaluation.json                 metrics, alignment transforms, model inventory, checks
  residuals_<method>.csv          per-frame ATE residuals (frame, t_rgb, rgb, error_m, est/gt positions)

usage: eval_colmap_project.py [PROJECT_MODEL_DIR]
Conventions (verified in the 2026-12-12 audit):
  COLMAP images.bin: q = (qw,qx,qy,qz), t: world->camera; camera centre C = -R^T t.
  TUM groundtruth / our trajectory.txt: tx ty tz qx qy qz qw, camera->world.
  Umeyama Sim(3)/SE(3) estimate->GT; scale multiplies positions only.
"""
import csv, hashlib, json, os, struct, sys
from datetime import datetime, timezone
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RB = os.path.abspath(os.path.join(HERE, ".."))
BENCH = os.path.abspath(os.path.join(RB, ".."))
sys.path.insert(0, os.path.join(BENCH, "tum_freiburg1_xyz", "scripts"))
import traj_metrics as tm  # the benchmark's own Umeyama; cross-checked below against an independent one

PROJECT = sys.argv[1] if len(sys.argv) > 1 else "/home/mehirizz/colmap_projects/tum"
BENCH_MODEL = os.path.join(BENCH, "tum_freiburg1_xyz", "colmap", "sparse", "0")
FRAMES = os.path.join(BENCH, "tum_freiburg1_xyz", "dataset", "frames.csv")
SLAM_TRAJ = os.path.join(BENCH, "tum_freiburg1_xyz_slam", "runs", "tum_fr1_xyz", "slam_default", "trajectory.txt")
OUT = os.path.join(RB, "evaluation", "colmap_project")
if os.path.exists(OUT) and os.listdir(OUT):
    sys.exit(f"refusing to overwrite non-empty {OUT}")
os.makedirs(OUT, exist_ok=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_images_bin(p):
    """COLMAP images.bin -> {name: (qw,qx,qy,qz,tx,ty,tz, camera_id, n_points2D_with_3D)}"""
    out = {}
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<I7dI", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            n2 = struct.unpack("<Q", f.read(8))[0]
            pts = np.frombuffer(f.read(24 * n2), dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<u8")])
            out[name.decode()] = (qw, qx, qy, qz, tx, ty, tz, cid, int((pts["id"] != np.iinfo(np.uint64).max).sum()))
    return out


CAM_NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
CAM_NAMES = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV", 5: "OPENCV_FISHEYE", 6: "FULL_OPENCV"}


def read_cameras_bin(p):
    cams = {}
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, mid, w, h = struct.unpack("<IiQQ", f.read(24))
            k = CAM_NPARAMS[mid]
            cams[cid] = (CAM_NAMES.get(mid, str(mid)), w, h, struct.unpack(f"<{k}d", f.read(8 * k)))
    return cams


def n_points3d(p):
    with open(p, "rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def centre(qw, qx, qy, qz, tx, ty, tz):
    R = tm.quat_to_R(qx, qy, qz, qw)  # traj_metrics takes TUM order (qx,qy,qz,qw)
    return -R.T @ np.array([tx, ty, tz])


def inventory(d):
    files = {}
    for fn in sorted(os.listdir(d)):
        p = os.path.join(d, fn)
        if os.path.isfile(p):
            st = os.stat(p)
            files[fn] = {"bytes": st.st_size, "mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(), "sha256": sha256(p)}
    imgs, cams = read_images_bin(os.path.join(d, "images.bin")), read_cameras_bin(os.path.join(d, "cameras.bin"))
    models = sorted({c[0] for c in cams.values()})
    f = np.array([c[3][0] for c in cams.values()])
    obs = np.array([v[8] for v in imgs.values()])
    inv = {"path": d, "files": files, "registered_images": len(imgs), "points3D": n_points3d(os.path.join(d, "points3D.bin")),
           "cameras": len(cams), "camera_models": models,
           "focal_px": {"min": float(f.min()), "median": float(np.median(f)), "max": float(f.max())},
           "first_camera_params": list(next(iter(cams.values()))[3]),
           "obs_with_3D_per_image": {"min": int(obs.min()), "median": float(np.median(obs)), "max": int(obs.max())}}
    ini = os.path.join(d, "project.ini")
    if os.path.exists(ini):
        keys = ("database_path", "image_path", "camera_model", "single_camera", "camera_params", "refine_focal_length",
                "refine_principal_point", "refine_extra_params", "ba_refine_focal_length", "ba_refine_principal_point", "ba_refine_extra_params")
        kv = {}
        for line in open(ini):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                if k in keys:
                    kv.setdefault(k, []).append(v)
        inv["project_ini_selected"] = kv
    return imgs, inv


# ---- frame set and ground truth (identical to the benchmark: frames.csv, 788 frames with GT) ----
rows = list(csv.DictReader(open(FRAMES)))
gt_rows = [r for r in rows if r["gt_x"] not in ("", "nan")]
NAME = lambda r: os.path.basename(r["rgb"])


def gt_pos(r):
    return np.array([float(r["gt_x"]), float(r["gt_y"]), float(r["gt_z"])])


def read_tum(p):
    d = {}
    for line in open(p):
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        d[v[0]] = np.array(list(map(float, v[1:4])))
    return d


def tum_lookup(traj, r):
    """trajectory.txt timestamps are t_rgb strings; match exactly, else by value to 1e-6 s."""
    if r["t_rgb"] in traj:
        return traj[r["t_rgb"]]
    t = float(r["t_rgb"])
    for k, v in traj.items():
        if abs(float(k) - t) < 1e-6:
            return v
    return None


# odometry trajectory used by the historical benchmark
odo_candidates = [os.path.join(BENCH, "tum_freiburg1_xyz", "rgbd_odometry", "trajectory.txt"),
                  os.path.expanduser("~/slam_benchmarks/tum_freiburg1_xyz/rgbd_runs/run1/trajectory.txt")]
ODOM_TRAJ = next((p for p in odo_candidates if os.path.exists(p)), None)

proj_imgs, proj_inv = inventory(PROJECT)
bench_imgs, bench_inv = inventory(BENCH_MODEL)
methods = {
    "colmap_project": {n: centre(*v[:7]) for n, v in proj_imgs.items()},
    "colmap_benchmark_historical": {n: centre(*v[:7]) for n, v in bench_imgs.items()},
}
slam = read_tum(SLAM_TRAJ)
odo = read_tum(ODOM_TRAJ) if ODOM_TRAJ else {}

# common frame set: frames with GT present in EVERY method (expected: all 788)
def est_for(m, r):
    if m.startswith("colmap"):
        return methods[m].get(NAME(r))
    return tum_lookup(slam if m == "slam_default" else odo, r)

ALL = ["colmap_project", "colmap_benchmark_historical", "slam_default"] + (["odometry"] if odo else [])
common = [r for r in gt_rows if all(est_for(m, r) is not None for m in ALL)]
G = np.array([gt_pos(r) for r in common])

# independent Umeyama cross-check (own implementation, synthetic test first)
def umeyama_indep(X, Y, scale):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: S[2, 2] = -1
    R = U @ S @ Vt; s = float(np.trace(np.diag(D) @ S) / (Xc ** 2).sum(1).mean()) if scale else 1.0
    return s, R, my - s * R @ mx
rng = np.random.default_rng(0); X = rng.normal(size=(100, 3)); th = 0.9
Rt = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
s0, R0, t0 = umeyama_indep(X, 0.37 * X @ Rt.T + [1, -2, 3], True)
assert abs(s0 - 0.37) < 1e-12 and np.allclose(R0, Rt) and np.allclose(t0, [1, -2, 3])

res = {"generated_by": "results/benchmarks/reconstruction/scripts/eval_colmap_project.py",
       "note": ("Independent evaluation added by the 2026-12-12 audit. The colmap_benchmark_historical model "
                "(tum_freiburg1_xyz/colmap/sparse/0) was built with a MISCONFIGURED camera: OPENCV model without the "
                "fr1 k3 = 1.1633 term and with all intrinsic refinement disabled (tum_freiburg1_xyz/scripts/colmap_baseline.py:33,83-84,91-92). "
                "Its results are retained as historical but are INVALID for a fair COLMAP comparison. colmap_project is the user's "
                "independently configured COLMAP 4.2.0 project (per-image SIMPLE_RADIAL, focal and radial refined), built outside this benchmark."),
       "frame_set": {"source": "tum_freiburg1_xyz/dataset/frames.csv", "frames_with_gt": len(gt_rows), "common_to_all_methods": len(common),
                     "frame_758_included": any(r["frame"] == "758" for r in common)},
       "models": {"colmap_project": proj_inv, "colmap_benchmark_historical": bench_inv},
       "inputs": {"slam_trajectory": SLAM_TRAJ, "slam_trajectory_sha256": sha256(SLAM_TRAJ),
                  "odometry_trajectory": ODOM_TRAJ, "odometry_trajectory_sha256": sha256(ODOM_TRAJ) if ODOM_TRAJ else None,
                  "frames_csv_sha256": sha256(FRAMES)},
       "ate": {}}

evals = [("colmap_project", "sim3"), ("colmap_benchmark_historical", "sim3"), ("slam_default", "sim3"), ("slam_default", "se3")]
if odo:
    evals += [("odometry", "sim3"), ("odometry", "se3")]
for m, mode in evals:
    E = np.array([est_for(m, r) for r in common])
    st, err, (s, R, t), aligned = tm.ate(E, G, mode)
    si, Ri, ti = umeyama_indep(E, G, mode == "sim3")
    worst = int(np.argmax(err))
    key = f"{m}__{mode}"
    res["ate"][key] = {"stats_m": st, "scale": s, "R": R.tolist(), "t": t.tolist(),
                       "worst_frame": int(common[worst]["frame"]), "worst_rgb": common[worst]["rgb"],
                       "independent_umeyama_max_abs_diff": {"scale": abs(s - si), "R": float(np.abs(R - Ri).max()), "t": float(np.abs(t - ti).max())}}
    with open(os.path.join(OUT, f"residuals_{key}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_rgb", "rgb", "error_m", "est_aligned_x", "est_aligned_y", "est_aligned_z", "gt_x", "gt_y", "gt_z"])
        for r, e, a, g in zip(common, err, aligned, G):
            w.writerow([r["frame"], r["t_rgb"], r["rgb"], f"{e:.9f}", *[f"{x:.9f}" for x in a], *[f"{x:.9f}" for x in g]])

# labelled diagnostic only: benchmark COLMAP model without frame 758
m = [r["frame"] != "758" for r in common]
E = np.array([est_for("colmap_benchmark_historical", r) for r in common])[m]
st, err, (s, R, t), _ = tm.ate(E, G[m], "sim3")
res["ate"]["colmap_benchmark_historical__sim3__DIAGNOSTIC_excl_frame758"] = {"stats_m": st, "scale": s}

# consistency with stored historical evaluations
hist = {"colmap_benchmark_historical__sim3": json.load(open(os.path.join(BENCH, "tum_freiburg1_xyz", "colmap", "evaluation.json")))["ate_sim3_m"]["rmse"],
        "slam_default__se3": json.load(open(os.path.join(BENCH, "tum_freiburg1_xyz_slam", "evaluation", "tum_fr1_xyz.json")))["runs"]["slam_default"]["metrics"]["ate_se3_m"]["rmse"],
        "slam_default__sim3": json.load(open(os.path.join(BENCH, "tum_freiburg1_xyz_slam", "evaluation", "tum_fr1_xyz.json")))["runs"]["slam_default"]["metrics"]["ate_sim3_m_diagnostic"]["rmse"]}
res["consistency_with_stored"] = {k: {"stored_rmse_m": v, "recomputed_rmse_m": res["ate"][k]["stats_m"]["rmse"], "abs_diff_m": abs(v - res["ate"][k]["stats_m"]["rmse"])} for k, v in hist.items()}
json.dump(res, open(os.path.join(OUT, "evaluation.json"), "w"), indent=1)

print(f"frames: {len(common)} common (frame 758 included: {res['frame_set']['frame_758_included']})")
for k, v in res["ate"].items():
    s = v["stats_m"]
    print(f"{k:<62} RMSE {s['rmse']*100:6.2f} cm  median {s['median']*100:6.2f}  max {s['max']*100:7.2f}  scale {v['scale']:.5f}")
for k, v in res["consistency_with_stored"].items():
    print(f"consistency {k}: stored {v['stored_rmse_m']:.7f} recomputed {v['recomputed_rmse_m']:.7f}")
