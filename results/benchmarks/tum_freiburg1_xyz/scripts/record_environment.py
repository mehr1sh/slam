#!/usr/bin/env python3
"""Write config/benchmark_config.json: machine, software, build and benchmark parameters (read from the system and
from the recorded run files; nothing is hard-coded except the documented benchmark parameters)."""

import argparse
import json
import platform
import re
import subprocess
from pathlib import Path


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--build-dir", required=True, help="build dir of the instrumented scratch_pipeline")
    ap.add_argument("--runs-dir", required=True)
    a = ap.parse_args()
    B, build = Path(a.bench), Path(a.build_dir)
    cache = (build / "CMakeCache.txt").read_text() if (build / "CMakeCache.txt").exists() else ""
    get = lambda k: (re.search(rf"^{k}:[A-Z]+=(.*)$", cache, re.M) or [None, None])[1]
    cxx = get("CMAKE_CXX_COMPILER")
    ninja = (build / "build.ninja").read_text() if (build / "build.ninja").exists() else ""
    flags = sorted(set(re.findall(r"^\s*FLAGS = (.*)$", ninja, re.M)))
    runs = json.loads((Path(a.runs_dir) / "runs.json").read_text())
    cm = json.loads((B / "colmap" / "colmap_config.json").read_text())
    assoc = json.loads((B / "dataset" / "association_stats.json").read_text())
    cfg = {
        "machine": {
            "cpu": sh("lscpu | sed -n 's/^Model name:\\s*//p'"),
            "logical_cpus": sh("nproc"),
            "ram": sh("free -h | awk '/Mem:/{print $2}'"),
            "gpu": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
            "cuda_runtime_linked_by_colmap": sh("ldd /usr/bin/colmap | grep -o 'libcudart[^ ]*' | head -1"),
            "cuda_toolkit": sh("/opt/cuda/bin/nvcc --version | tail -2 | head -1"),
            "kernel": platform.release(), "os": sh("grep PRETTY_NAME /etc/os-release | cut -d= -f2"),
        },
        "rgbd_odometry": {
            "binary": "scratch_pipeline (production) + stage-timing instrumentation (instrumentation/stage_timing.patch)",
            "source_commit": sh(f"git -C {a.repo} rev-parse 5ad0e3b"),
            "note_on_commit": "benchmarked at 5ad0e3b (before the later merge of origin/main, which added no "
                              "built sources); instrumented copy built in a separate worktree",
            "compiler": sh(f"{cxx} --version | head -1") if cxx else None,
            "cmake_build_type": get("CMAKE_BUILD_TYPE"), "compile_flags": flags,
            "generator": get("CMAKE_GENERATOR"),
            "parameters": {"defaults": "ApplyImprovedDefaults (T0): Harris on, 1400 features, FAST 10, mutual ratio "
                                       "0.87, depth_edge 0.012 m, Huber 2 px, reselect, PnP RANSAC 650 it / 3 px, "
                                       "8-level pyramid x1.2, essential RANSAC 2000 it / 2 px (diagnostic), "
                                       "validity gate evaluated not enforced",
                           "seed": 12345, "intrinsics_fx_fy_cx_cy": [517.3, 516.5, 318.6, 255.3],
                           "distortion": "none (pipeline is pinhole-only)", "depth_scale": 5000,
                           "threads": 1, "gpu": "not used"},
            "runs": [{k: r[k] for k in ("run", "exit_code", "wall_s", "peak_rss_mb")} for r in runs],
            "command": runs[-1]["command"],
            "timer": "std::chrono::steady_clock inside the binary; wall clock by the runner (time.perf_counter)",
        },
        "colmap": cm,
        "dataset": {"sequence": "TUM RGB-D freiburg1_xyz", "path": assoc["sequence"],
                    "association": {k: assoc[k] for k in ("max_dt_s", "max_gt_gap_s", "associated_pairs",
                                                          "frames_with_valid_gt", "abs_dt_ms")},
                    "ground_truth": "linear position + SLERP rotation at t_rgb (dataset/groundtruth_interp.txt)"},
        "evaluation": {"rgbd_alignment": "rigid SE(3) (Umeyama, no scale)",
                       "colmap_alignment": "Sim(3) (Umeyama with scale)", "rpe": "Sturm et al. 2012, 1 frame and 1 s",
                       "python": sh(f"{a.repo}/.pixi/envs/results/bin/python -V"),
                       "numpy_matplotlib": sh(f"{a.repo}/.pixi/envs/results/bin/python -c 'import numpy,matplotlib;"
                                              f"print(numpy.__version__, matplotlib.__version__)'")},
    }
    (B / "config").mkdir(exist_ok=True)
    (B / "config" / "benchmark_config.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps(cfg["machine"], indent=1), cfg["rgbd_odometry"]["compiler"], flags)


if __name__ == "__main__":
    main()
