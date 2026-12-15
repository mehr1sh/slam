#!/usr/bin/env python3
"""COLMAP RGB-only sparse SfM baseline on a TUM RGB-D sequence. Depth images are NOT used.

Fixed configuration (also written to colmap/colmap_config.json):
  feature_extractor  : SIFT on GPU 0; one shared OPENCV camera fixed to the official TUM freiburg1 calibration
                       fx fy cx cy k1 k2 p1 p2 = 517.3 516.5 318.6 255.3 0.2624 -0.9531 -0.0054 0.0026
  sequential_matcher : video-order matching (overlap 10, quadratic overlap), GPU 0, no vocabulary-tree loop detection
  mapper             : incremental SfM, COLMAP defaults except that the known intrinsics are held fixed
                       (no focal / principal point / distortion refinement)
Inputs : exactly the RGB images listed in the association frames.csv (symlinked into --images-dir, no copy).
Outputs (--out):
  database.db, sparse/<k>/ (binary models), sparse_txt/<k>/ (TXT export of each model)
  run_logs/<step>.log, run_logs/<step>_gpu.csv (nvidia-smi samples every 200 ms)
  trajectory.txt      : TUM format "t tx ty tz qx qy qz qw", T_wc (camera->world) of the largest model,
                        t = RGB timestamp parsed from the image file name; arbitrary scale and world frame
  colmap_meta.json    : version, commands, per-step runtime and exit code, GPU peaks, model statistics
Pose convention: COLMAP images.txt stores world->camera (R_cw = q, t_cw); the camera centre is
c = -R_cw^T t_cw and R_wc = R_cw^T.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

import traj_metrics as tm

TUM_FR1 = "517.3,516.5,318.6,255.3,0.2624,-0.9531,-0.0054,0.0026"


def run_step(cmd, log, gpu_csv, env):
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits", "-lms", "200"],
                           stdout=open(gpu_csv, "w"), stderr=subprocess.DEVNULL)
    t0 = time.perf_counter()
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    wall = time.perf_counter() - t0
    smi.terminate()
    smi.wait()
    util, mem = [], []
    for line in Path(gpu_csv).read_text().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 3 and p[1].isdigit() and p[2].isdigit():
            util.append(int(p[1]))
            mem.append(int(p[2]))
    return code, wall, {"samples": len(util), "util_pct_max": max(util, default=None),
                        "util_pct_mean": float(np.mean(util)) if util else None,
                        "mem_used_mib_max": max(mem, default=None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colmap", default="/usr/bin/colmap")
    ap.add_argument("--sequence", required=True, help="TUM sequence dir (contains rgb/)")
    ap.add_argument("--frames-csv", required=True, help="association frames.csv: the images to use")
    ap.add_argument("--images-dir", required=True, help="scratch dir for image symlinks (recreated)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    out, imgs = Path(a.out), Path(a.images_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to overwrite an earlier COLMAP result")
    (out / "run_logs").mkdir(parents=True, exist_ok=True)
    if imgs.exists():
        shutil.rmtree(imgs)
    imgs.mkdir(parents=True)
    rows = tm.read_csv(a.frames_csv)
    for r in rows:
        (imgs / Path(r["rgb"]).name).symlink_to(Path(a.sequence) / r["rgb"])
    db, sparse = out / "database.db", out / "sparse"
    sparse.mkdir()
    C = a.colmap
    steps = {
        "feature_extractor": [C, "feature_extractor", "--database_path", db, "--image_path", imgs,
                              "--ImageReader.camera_model", "OPENCV", "--ImageReader.single_camera", "1",
                              "--ImageReader.camera_params", TUM_FR1,
                              "--FeatureExtraction.use_gpu", "1", "--FeatureExtraction.gpu_index", "0"],
        "sequential_matcher": [C, "sequential_matcher", "--database_path", db,
                               "--SequentialMatching.overlap", "10", "--SequentialMatching.quadratic_overlap", "1",
                               "--SequentialMatching.loop_detection", "0",
                               "--FeatureMatching.use_gpu", "1", "--FeatureMatching.gpu_index", "0"],
        "mapper": [C, "mapper", "--database_path", db, "--image_path", imgs, "--output_path", sparse,
                   "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
                   "--Mapper.ba_refine_extra_params", "0"],
    }
    version = subprocess.run([C, "-v"], capture_output=True, text=True, env=env).stdout.strip()
    meta = {"colmap_binary": C, "colmap_version": version, "input_images": len(rows),
            "camera": {"model": "OPENCV", "params_fx_fy_cx_cy_k1_k2_p1_p2": TUM_FR1, "refined": False},
            "commands": {k: " ".join(str(x) for x in v) for k, v in steps.items()}, "steps": {}}
    (out / "colmap_config.json").write_text(json.dumps({k: meta[k] for k in ("colmap_binary", "colmap_version",
                                                                             "camera", "commands")}, indent=1))
    for name, cmd in steps.items():
        code, wall, gpu = run_step([str(c) for c in cmd], out / "run_logs" / f"{name}.log",
                                   out / "run_logs" / f"{name}_gpu.csv", env)
        meta["steps"][name] = {"exit_code": code, "wall_s": wall, "gpu": gpu}
        print(f"{name}: exit {code}, {wall:.1f} s, GPU max {gpu['util_pct_max']}% {gpu['mem_used_mib_max']} MiB",
              flush=True)
        if code != 0:
            (out / "colmap_meta.json").write_text(json.dumps(meta, indent=1))
            raise SystemExit(f"COLMAP step {name} failed (exit {code}); see run_logs/{name}.log")
    meta["total_wall_s"] = sum(s["wall_s"] for s in meta["steps"].values())
    meta["models"], best = [], None
    for m in sorted((p for p in sparse.iterdir() if p.is_dir()), key=lambda p: p.name):
        txt = out / "sparse_txt" / m.name
        txt.mkdir(parents=True)
        subprocess.check_call([C, "model_converter", "--input_path", str(m), "--output_path", str(txt),
                               "--output_type", "TXT"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              env=env)
        poses = []
        lines = [l for l in (txt / "images.txt").read_text().splitlines() if not l.startswith("#")]
        for l in lines[0::2]:  # IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME / then its POINTS2D line
            if not l.strip():
                continue
            f = l.split()
            qw, qx, qy, qz, tx, ty, tz = map(float, f[1:8])
            R_cw = tm.quat_to_R(qx, qy, qz, qw)
            poses.append((float(Path(f[9]).stem), -R_cw.T @ np.array([tx, ty, tz]), R_cw.T))
        n_pts, n_obs, errs = 0, 0, []
        for l in (txt / "points3D.txt").read_text().splitlines():
            if l.startswith("#") or not l.strip():
                continue
            f = l.split()  # POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID, POINT2D_IDX) pairs
            n_pts += 1
            n_obs += (len(f) - 8) // 2
            errs.append(float(f[7]))
        cams = [l for l in (txt / "cameras.txt").read_text().splitlines() if l and not l.startswith("#")]
        meta["models"].append({"model": m.name, "registered_images": len(poses), "points3D": n_pts,
                               "observations": n_obs, "mean_track_length": n_obs / max(n_pts, 1),
                               "mean_reprojection_error_px": float(np.mean(errs)) if errs else None,
                               "camera": cams})
        if best is None or len(poses) > len(best[1]):
            best = (m.name, poses)
    if best is None:
        (out / "colmap_meta.json").write_text(json.dumps(meta, indent=1))
        raise SystemExit("COLMAP mapper produced no model")
    meta["selected_model"] = best[0]
    meta["registered_images"] = len(best[1])
    with open(out / "trajectory.txt", "w") as f:
        f.write(f"# t tx ty tz qx qy qz qw  COLMAP sparse model {best[0]}; T_wc (camera->world); arbitrary scale "
                "and world frame (evaluate with Sim(3) alignment)\n")
        for ts, c, R in sorted(best[1], key=lambda p: p[0]):
            f.write(f"{ts:.6f} " + " ".join(f"{v:.9f}" for v in (*c, *tm.R_to_quat(R))) + "\n")
    (out / "colmap_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("registered_images", "input_images", "total_wall_s", "models")}, indent=1))


if __name__ == "__main__":
    main()
