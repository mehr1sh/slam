#!/usr/bin/env python3
"""Run the frozen scratch_pipeline over the multi-dataset evaluation matrix (orchestration only).

Each job is one (sequence, config, seed). Outputs go OUTSIDE Git:
  <out-root>/runs/<sequence>/<config>/s<seed>/   pipeline outputs (--out) + run_meta.json
  <out-root>/logs/<sequence>/<config>_s<seed>.log
run_meta.json records the exact command, the binary's SHA-256, the exit code, wall and CPU time and the peak RSS
(os.wait4 rusage), and how many jobs ran at the same time (wall time under concurrency is not a clean runtime; see
--jobs 1 for the timing pass). A job whose run_meta.json shows exit code 0 is never rerun or overwritten. A job deferred by the pause stub
(exit code 75, nothing but run_meta.json in its directory) is run in place on the next invocation.

Usage:
  run_matrix.py --config config/sequences.json --out-root DIR --binary BIN [--binary-depth-scale BIN2]
                [--sequences a,b] [--configs a,b] [--seeds 12345,2] [--jobs N] [--dry-run]
--binary-depth-scale is used for sequences whose depth_scale is not 5000 (it adds only --depth-scale).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

LOCK = threading.Lock()
# Exit code of the pause stub (sysexits EX_TEMPFAIL): the job was deferred, not run. See RESUME.md.
DEFERRED = 75
RUNNING = [0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def expand(p):
    return os.path.expanduser(p)


def build_jobs(cfg, args):
    seqs = [s for s in cfg["sequences"] if not args.sequences or s["name"] in args.sequences.split(",")]
    confs = [c for c in cfg["configs"] if not args.configs or c in args.configs.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else cfg["seeds"]
    jobs = []
    for s in seqs:
        for c in confs:
            extra = []
            for a in cfg["configs"][c]["args"]:
                if a == "@distortion":
                    if not s.get("distortion"):
                        extra = None
                        break
                    extra += ["--distortion", s["distortion"]]
                else:
                    extra.append(a)
            if extra is None:
                continue  # e.g. no distortion configuration for fr3 (images already undistorted)
            for seed in seeds:
                jobs.append((s, c, seed, extra))
    return jobs


def run_job(job, args, bins):
    s, c, seed, extra = job
    run_dir = os.path.join(args.out_root, "runs", s["name"], c, f"s{seed}")
    meta_path = os.path.join(run_dir, "run_meta.json")
    if os.path.exists(meta_path):
        rc = json.load(open(meta_path)).get("returncode")
        if rc == 0:
            return s["name"], c, seed, "done-before"
        if rc == DEFERRED and set(os.listdir(run_dir)) == {"run_meta.json"}:
            # a job deferred by the pause stub never ran: its placeholder holds no results
            os.remove(meta_path)
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        # an interrupted run: keep it aside, never delete it
        os.rename(run_dir, run_dir + f".incomplete.{int(time.time())}")
    os.makedirs(run_dir, exist_ok=True)  # may exist, empty, after removing a deferred placeholder
    binary = bins["default"] if s["depth_scale"] == 5000 else bins["depth_scale"]
    cmd = [binary, "--repo", args.repo, "--tum-frames", expand(s["frames_csv"]), "--tum-sequence",
           expand(s["sequence_dir"]), "--intrinsics", s["intrinsics"]]
    if s["depth_scale"] != 5000:
        cmd += ["--depth-scale", str(s["depth_scale"])]
    cmd += extra + ["--seed", str(seed), "--out", run_dir]
    log_dir = os.path.join(args.out_root, "logs", s["name"])
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{c}_s{seed}.log")
    with LOCK:
        RUNNING[0] += 1
        concurrent = RUNNING[0]
    t0 = time.time()
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=args.repo)
        _, status, ru = os.wait4(p.pid, 0)
    wall = time.time() - t0
    with LOCK:
        RUNNING[0] -= 1
    meta = {
        "sequence": s["name"], "role": s["role"], "config": c, "seed": seed, "command": cmd,
        "binary_sha256": bins["sha"][binary], "returncode": os.waitstatus_to_exitcode(status),
        "wall_s": wall, "cpu_user_s": ru.ru_utime, "cpu_sys_s": ru.ru_stime, "peak_rss_mb": ru.ru_maxrss / 1024.0,
        "concurrent_jobs_at_start": concurrent, "max_jobs": args.jobs, "log": log_path,
        "started_unix": t0,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    return s["name"], c, seed, f"rc={meta['returncode']} wall={wall:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--binary-depth-scale")
    ap.add_argument("--repo", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
    ap.add_argument("--sequences")
    ap.add_argument("--configs")
    ap.add_argument("--seeds")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    bins = {"default": os.path.abspath(args.binary),
            "depth_scale": os.path.abspath(args.binary_depth_scale or args.binary)}
    bins["sha"] = {b: sha256(b) for b in {bins["default"], bins["depth_scale"]}}
    jobs = build_jobs(cfg, args)
    # longest sequences first so the pool stays busy
    jobs.sort(key=lambda j: -sum(1 for _ in open(expand(j[0]["frames_csv"]))))
    print(f"{len(jobs)} jobs, {args.jobs} at a time", flush=True)
    if args.dry_run:
        for j in jobs:
            print(j[0]["name"], j[1], j[2], " ".join(j[3]))
        return
    with ThreadPoolExecutor(args.jobs) as ex:
        for r in ex.map(lambda j: run_job(j, args, bins), jobs):
            print(*r, flush=True)


if __name__ == "__main__":
    sys.exit(main())
