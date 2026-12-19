#!/usr/bin/env python3
"""Run COLMAP 4.2 sparse SfM (primary configuration) on one sequence of the multi-dataset evaluation.

Offline comparison tooling only: COLMAP is an external reference system, never part of the C++ estimator.
Ground truth is never read here: the image list comes from frames.csv's `frame`, `t_rgb` and `rgb` columns only.

Primary configuration (identical for every sequence):
  * images: exactly the RGB frames our estimator uses (frames.csv rows), in frame order;
  * camera: ONE shared camera with the dataset's published calibration, held FIXED
    (FULL_OPENCV = OpenCV k1 k2 p1 p2 k3 with k4=k5=k6=0, i.e. the same Brown-Conrady model our --distortion uses;
    PINHOLE where the dataset publishes no distortion (TUM fr3, already undistorted)),
    Mapper.ba_refine_focal_length / principal_point / extra_params = 0 -> no self-calibration is possible;
  * features: SIFT (GPU), default 8192 max features;
  * matching: sequential, overlap 10, quadratic overlap, no loop detection (no vocabulary tree is installed; this
    is recorded as a limitation);
  * mapper: incremental, defaults otherwise; multiple models allowed and all are recorded; the largest is used.

Outputs in OUT/: database.db, sparse/<k>/ (binary + TXT), image_list.txt, logs/*.log, colmap_run.json
(version, every command, wall/peak RSS per step, model statistics) and trajectory_tum.txt
(t_rgb tx ty tz qx qy qz qw, T_wc camera->world, registered frames only, largest model).

Usage: run_colmap.py --name NAME --frames-csv CSV --sequence-dir DIR --camera-model M --camera-params P --out OUT
"""
import argparse
import json
import os
import resource
import subprocess
import time

import numpy as np

LIBDIR = os.path.expanduser("~/slam_benchmarks/colmap_runtime_libs")  # provides libopenblas.so.0 (see README)


def run(cmd, log_path, env):
    t0 = time.time()
    with open(log_path, "w") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        _, status, ru = os.wait4(p.pid, 0)
    rc = os.waitstatus_to_exitcode(status)
    step = {"command": cmd, "returncode": rc, "wall_s": time.time() - t0,
            "cpu_s": ru.ru_utime + ru.ru_stime, "peak_rss_mb": ru.ru_maxrss / 1024.0, "log": log_path}
    if rc != 0:
        raise RuntimeError(f"{cmd[1]} failed (rc {rc}), see {log_path}")
    return step


def qvec_to_R(qw, qx, qy, qz):
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def R_to_xyzw(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def read_model_txt(d):
    """images.txt -> {name: (R_cw, t_cw)}, cameras.txt lines, number of points3D."""
    poses = {}
    lines = [l for l in open(os.path.join(d, "images.txt")) if not l.startswith("#")]
    for i in range(0, len(lines), 2):  # every image has a pose line followed by a 2D-point line
        v = lines[i].split()
        if len(v) < 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, v[1:8])
        poses[v[9]] = (qvec_to_R(qw, qx, qy, qz), np.array([tx, ty, tz]))
    cams = [l.strip() for l in open(os.path.join(d, "cameras.txt")) if not l.startswith("#") and l.strip()]
    npts = sum(1 for l in open(os.path.join(d, "points3D.txt")) if not l.startswith("#") and l.strip())
    return poses, cams, npts


def main():
    ap = argparse.ArgumentParser()
    for a in ("--name", "--frames-csv", "--sequence-dir", "--camera-model", "--camera-params", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--overlap", type=int, default=10)
    a = ap.parse_args()
    out = os.path.abspath(os.path.expanduser(a.out))
    seq = os.path.abspath(os.path.expanduser(a.sequence_dir))
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    if os.path.exists(os.path.join(out, "colmap_run.json")):
        raise SystemExit(f"{out} already has a finished run; refusing to overwrite")
    env = dict(os.environ, LD_LIBRARY_PATH=LIBDIR)

    import csv
    rows = list(csv.DictReader(open(os.path.expanduser(a.frames_csv))))
    names = [r["rgb"] for r in rows]
    name_to_frame = {r["rgb"]: (int(r["frame"]), r["t_rgb"]) for r in rows}
    with open(os.path.join(out, "image_list.txt"), "w") as f:
        f.write("\n".join(names) + "\n")

    version = subprocess.run(["colmap", "-h"], capture_output=True, text=True, env=env).stdout.splitlines()[0]
    db = os.path.join(out, "database.db")
    il = os.path.join(out, "image_list.txt")
    steps = {}
    steps["feature_extractor"] = run(
        ["colmap", "feature_extractor", "--database_path", db, "--image_path", seq, "--image_list_path", il,
         "--ImageReader.camera_model", a.camera_model, "--ImageReader.single_camera", "1",
         "--ImageReader.camera_params", a.camera_params, "--FeatureExtraction.use_gpu", "1"],
        os.path.join(out, "logs", "feature_extractor.log"), env)
    steps["sequential_matcher"] = run(
        ["colmap", "sequential_matcher", "--database_path", db, "--SequentialMatching.overlap", str(a.overlap),
         "--SequentialMatching.quadratic_overlap", "1", "--SequentialMatching.loop_detection", "0",
         "--FeatureMatching.use_gpu", "1"],
        os.path.join(out, "logs", "sequential_matcher.log"), env)
    sparse = os.path.join(out, "sparse")
    os.makedirs(sparse, exist_ok=True)
    steps["mapper"] = run(
        ["colmap", "mapper", "--database_path", db, "--image_path", seq, "--output_path", sparse,
         "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
         "--Mapper.ba_refine_extra_params", "0", "--Mapper.multiple_models", "1"],
        os.path.join(out, "logs", "mapper.log"), env)

    models = []
    for k in sorted(os.listdir(sparse), key=lambda s: int(s) if s.isdigit() else 1 << 30):
        d = os.path.join(sparse, k)
        if not os.path.isdir(d):
            continue
        run(["colmap", "model_converter", "--input_path", d, "--output_path", d, "--output_type", "TXT"],
            os.path.join(out, "logs", f"model_converter_{k}.log"), env)
        poses, cams, npts = read_model_txt(d)
        models.append({"id": k, "registered": len(poses), "points3D": npts, "cameras": cams, "poses": poses})
    for m in models:
        if len(m["cameras"]) != 1 or not m["cameras"][0].split()[1] == a.camera_model:
            raise RuntimeError(f"model {m['id']}: unexpected cameras {m['cameras']}")
    best = max(models, key=lambda m: m["registered"]) if models else None

    traj = os.path.join(out, "trajectory_tum.txt")
    with open(traj, "w") as f:
        f.write("# COLMAP largest model; t_rgb tx ty tz qx qy qz qw (T_wc camera->world, COLMAP world, no scale)\n")
        if best:
            for name in names:  # frame order
                if name in best["poses"]:
                    Rcw, tcw = best["poses"][name]
                    Rwc, twc = Rcw.T, -Rcw.T @ tcw
                    q = R_to_xyzw(Rwc)
                    f.write(f"{name_to_frame[name][1]} {twc[0]:.9f} {twc[1]:.9f} {twc[2]:.9f} "
                            f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
    reg_best = set(best["poses"]) if best else set()
    summary = {
        "name": a.name, "colmap_version": version, "image_path": seq, "frames_csv": a.frames_csv,
        "camera_model": a.camera_model, "camera_params": a.camera_params, "calibration": "fixed (no refinement)",
        "input_images": len(names), "models": [{"id": m["id"], "registered": m["registered"],
                                                "points3D": m["points3D"], "camera": m["cameras"][0]}
                                               for m in models],
        "largest_model": best["id"] if best else None,
        "registered_largest": len(reg_best), "unregistered_largest": len(names) - len(reg_best),
        "registered_any_model": len(set().union(*[set(m["poses"]) for m in models])) if models else 0,
        "points3D_largest": best["points3D"] if best else 0,
        "steps": steps, "wall_s_total": sum(s["wall_s"] for s in steps.values()),
        "peak_rss_mb_max": max(s["peak_rss_mb"] for s in steps.values()),
        "trajectory": traj,
    }
    json.dump(summary, open(os.path.join(out, "colmap_run.json"), "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("name", "input_images", "registered_largest", "points3D_largest",
                                              "wall_s_total")}))


if __name__ == "__main__":
    main()
