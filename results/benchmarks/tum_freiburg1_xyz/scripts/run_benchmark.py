#!/usr/bin/env python3
"""Run scratch_pipeline (production algorithm, timing-instrumented build) on a TUM frames.csv:
one warm-up run, then N measured runs with fixed parameters.

Per run it records end-to-end wall time (process start to exit, time.perf_counter), peak resident memory
(os.wait4 rusage ru_maxrss of the child) and GPU samples (nvidia-smi, 200 ms) taken while the run is active.
The pipeline itself writes timing.csv (per-frame std::chrono::steady_clock stage timings) and its usual outputs.
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def gpu_sampler(path):
    return subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
                             "--format=csv,noheader,nounits", "-lms", "200"],
                            stdout=open(path, "w"), stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--frames-csv", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--intrinsics", default="517.3,516.5,318.6,255.3")
    ap.add_argument("--seed", default="12345")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ["warmup"] + [f"run{k}" for k in range(1, a.runs + 1)]:
        run_dir = out / name
        cmd = [a.binary, "--repo", a.repo, "--tum-frames", a.frames_csv, "--tum-sequence", a.sequence,
               "--intrinsics", a.intrinsics, "--seed", a.seed, "--out", str(run_dir)]
        smi = gpu_sampler(out / f"{name}_gpu.csv")
        t0 = time.perf_counter()
        with open(out / f"{name}_stdout.txt", "w") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            _, status, ru = os.wait4(proc.pid, 0)
        wall = time.perf_counter() - t0
        smi.terminate()
        smi.wait()
        code = os.waitstatus_to_exitcode(status)
        rows.append({"run": name, "exit_code": code, "wall_s": wall, "peak_rss_mb": ru.ru_maxrss / 1024.0,
                     "user_cpu_s": ru.ru_utime, "sys_cpu_s": ru.ru_stime, "command": cmd})
        print(f"{name}: exit {code}, {wall:.1f} s wall, peak RSS {ru.ru_maxrss / 1024:.0f} MB", flush=True)
    (out / "runs.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
