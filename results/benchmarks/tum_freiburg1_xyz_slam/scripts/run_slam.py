#!/usr/bin/env python3
"""Run one scratch_pipeline configuration and record wall time, CPU time and peak RSS (wait4 rusage).

usage: run_slam.py --name NAME --out-root DIR -- <scratch_pipeline command ... (without --out)>
Writes DIR/runs/NAME/ (the program's outputs, via --out), DIR/logs/NAME.log (stdout+stderr) and
DIR/runs/NAME/run_meta.json. Never overwrites an existing non-empty run directory.
"""
import argparse
import json
import os
import subprocess
import sys
import time


def main():
    if "--" not in sys.argv:
        sys.exit("usage: run_slam.py --name NAME --out-root DIR -- command ...")
    k = sys.argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args(sys.argv[1:k])
    cmd = sys.argv[k + 1:]
    run_dir = os.path.join(a.out_root, "runs", a.name)
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        sys.exit(f"refusing to overwrite non-empty {run_dir}")
    os.makedirs(os.path.join(a.out_root, "logs"), exist_ok=True)
    cmd = cmd + ["--out", run_dir]
    log_path = os.path.join(a.out_root, "logs", a.name + ".log")
    with open(log_path, "w") as log:
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.perf_counter() - t0
    meta = {
        "name": a.name,
        "command": cmd,
        "exit_code": os.waitstatus_to_exitcode(status),
        "wall_s": wall,
        "user_cpu_s": ru.ru_utime,
        "sys_cpu_s": ru.ru_stime,
        "cpu_pct_of_one_core": 100.0 * (ru.ru_utime + ru.ru_stime) / wall if wall > 0 else None,
        "peak_rss_mb": ru.ru_maxrss / 1024.0,
        "started_unix": time.time() - wall,
    }
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))
    sys.exit(0 if meta["exit_code"] == 0 else 1)


if __name__ == "__main__":
    main()
