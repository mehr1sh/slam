#!/usr/bin/env python3
"""COLMAP dense reconstruction (undistort -> patch_match_stereo -> stereo_fusion) of TUM fr1_xyz
from the EXISTING sparse model (read-only). Records per-step wall/CPU time, exit code, peak RSS
(os.wait4 rusage) and GPU utilisation/memory (nvidia-smi, 1 s sampling to CSV).

Patch-match progress is monitored from its log; if the projected total exceeds --max-hours the
process is stopped (by its own PID) and the estimate is recorded instead.

Output frame: COLMAP's arbitrary-scale sparse-model frame (same as colmap/sparse/0, colmap/trajectory.txt).
"""
import argparse, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SPARSE = REPO / "results/benchmarks/tum_freiburg1_xyz/colmap/sparse/0"
IMAGES = Path.home() / "slam_benchmarks/tum_freiburg1_xyz/colmap_images"
WS = Path.home() / "slam_benchmarks/tum_freiburg1_xyz/colmap_dense"
OUT = REPO / "results/benchmarks/reconstruction/colmap_dense"
COLMAP = "/usr/bin/colmap"


def run_step(name, cmd, logdir, monitor=None):
    log = logdir / f"{name}.log"
    gpu_csv = logdir / f"{name}_gpu.csv"
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,memory.total",
                            "--format=csv", "-lms", "1000"], stdout=open(gpu_csv, "w"), stderr=subprocess.DEVNULL)
    t0 = time.monotonic()
    with open(log, "w") as f:
        f.write("# " + " ".join(cmd) + "\n"); f.flush()
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        aborted = None
        while True:
            pid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if pid != 0:
                break
            if monitor and aborted is None:
                aborted = monitor(log, time.monotonic() - t0)
                if aborted:
                    os.kill(p.pid, signal.SIGTERM)
            time.sleep(2)
    wall = time.monotonic() - t0
    smi.send_signal(signal.SIGINT); smi.wait()
    util, mem = [], []
    for line in open(gpu_csv).read().splitlines()[1:]:
        parts = [x.strip() for x in line.split(",")]
        try:
            util.append(float(parts[1].split()[0])); mem.append(float(parts[2].split()[0]))
        except (IndexError, ValueError):
            pass
    return {
        "command": cmd, "exit_code": os.waitstatus_to_exitcode(status), "wall_s": round(wall, 2),
        "user_cpu_s": round(ru.ru_utime, 2), "sys_cpu_s": round(ru.ru_stime, 2),
        "peak_rss_mb": round(ru.ru_maxrss / 1024, 1),
        "gpu": {"samples": len(util), "util_mean_pct": round(sum(util) / len(util), 1) if util else None,
                "util_max_pct": max(util) if util else None, "mem_used_max_mib": max(mem) if mem else None},
        "aborted": aborted,
    }


def make_pm_monitor(max_hours, n_images):
    # geom_consistency runs two passes over all images -> 2*n_images "Processing view" lines.
    total = 2 * n_images
    def mon(log, elapsed):
        done = len(re.findall(r"Processing view \d+ / \d+", open(log, errors="ignore").read()))
        if done >= 10 and elapsed > 60:
            proj = elapsed / done * total
            if proj > max_hours * 3600:
                return {"reason": "projected_too_long", "views_done": done, "views_total": total,
                        "elapsed_s": round(elapsed, 1), "projected_total_s": round(proj, 1)}
        return None
    return mon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-image-size", type=int, default=640)
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--workspace", type=Path, default=WS)
    ap.add_argument("--caveat", default="", help="free-text note on machine load during the run, recorded in the meta")
    a = ap.parse_args()
    ws = a.workspace
    if ws.exists() and any(ws.iterdir()):
        sys.exit(f"refusing: workspace {ws} exists and is non-empty")
    ws.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    logdir = OUT / "logs"; logdir.mkdir(exist_ok=True)
    n_images = len(list(IMAGES.iterdir()))
    steps = [
        ("image_undistorter", [COLMAP, "image_undistorter", "--image_path", str(IMAGES), "--input_path", str(SPARSE),
                               "--output_path", str(ws), "--output_type", "COLMAP"], None),
        ("patch_match_stereo", [COLMAP, "patch_match_stereo", "--workspace_path", str(ws), "--workspace_format", "COLMAP",
                                "--PatchMatchStereo.geom_consistency", "true", "--PatchMatchStereo.gpu_index", "0",
                                "--PatchMatchStereo.max_image_size", str(a.max_image_size)],
         make_pm_monitor(a.max_hours, n_images)),
        ("stereo_fusion", [COLMAP, "stereo_fusion", "--workspace_path", str(ws), "--workspace_format", "COLMAP",
                           "--input_type", "geometric", "--output_path", str(ws / "fused.ply")], None),
    ]
    meta = {"colmap": subprocess.run([COLMAP, "version"], capture_output=True, text=True).stdout.strip()
                      or subprocess.run([COLMAP, "help"], capture_output=True, text=True).stdout.splitlines()[0],
            "sparse_model": str(SPARSE), "images": str(IMAGES), "n_images": n_images, "workspace": str(ws),
            "max_image_size": a.max_image_size, "max_hours": a.max_hours,
            "frame": "COLMAP arbitrary-scale sparse-model frame (same as colmap/sparse/0 and colmap/trajectory.txt); not metric, not TUM GT frame",
            "caveat": a.caveat,
            "steps": {}}
    for name, cmd, mon in steps:
        r = run_step(name, cmd, logdir, mon)
        meta["steps"][name] = r
        print(name, json.dumps({k: r[k] for k in ("exit_code", "wall_s", "peak_rss_mb", "aborted")}), flush=True)
        if r["exit_code"] != 0 or r["aborted"]:
            meta["status"] = f"stopped_at_{name}"; break
    else:
        meta["status"] = "ok"
        ply = ws / "fused.ply"
        size = ply.stat().st_size
        meta["fused_ply_bytes"] = size
        hdr = open(ply, "rb").read(512).split(b"end_header")[0].decode(errors="ignore")
        m = re.search(r"element vertex (\d+)", hdr); meta["fused_points"] = int(m.group(1)) if m else None
        if size < 300 * 1024 ** 2:
            shutil.copy2(ply, OUT / "fused.ply"); meta["fused_ply_copied"] = True
        else:
            meta["fused_ply_copied"] = False
    json.dump({"script": "results/benchmarks/reconstruction/scripts/colmap_dense.py", "args": vars(a) | {"workspace": str(ws)},
               "commands": {n: c for n, c, _ in steps}}, open(OUT / "colmap_dense_config.json", "w"), indent=1, default=str)
    json.dump(meta, open(OUT / "colmap_dense_meta.json", "w"), indent=1, default=str)
    return 0 if meta["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
