#!/usr/bin/env python3
"""Rebuild summary/run_manifest.csv from what is actually on disk (offline bookkeeping; no run is executed).

Every <out-root>/runs/<sequence>/<config>/s<seed>/run_meta.json becomes one row. Status:
  complete            returncode 0 and trajectory.txt present
  not_run_by_design   returncode 75 placeholder (deferred when the TUM plan was restructured; deliberately omitted)
  other:<rc>          anything else (reported, never hidden)
The previous manifest is preserved as run_manifest.pre_reconcile.csv (written once, never overwritten).
Each row records whether the run appears in summary/run_metrics.csv.
Usage: reconcile_manifest.py --out-root ~/slam_benchmarks/multi_dataset
"""
import argparse, csv, glob, json, os, shutil, sys

ap = argparse.ArgumentParser()
ap.add_argument("--out-root", required=True)
a = ap.parse_args()
root = os.path.expanduser(a.out_root)
here = os.path.dirname(os.path.abspath(__file__))
summ = os.path.join(here, "..", "summary")
man = os.path.join(summ, "run_manifest.csv")
backup = os.path.join(summ, "run_manifest.pre_reconcile.csv")
if os.path.exists(man) and not os.path.exists(backup):
    shutil.copy2(man, backup)

metrics = set()
with open(os.path.join(summ, "run_metrics.csv")) as f:
    for r in csv.DictReader(f):
        metrics.add((r["sequence"], r["config"], str(r["seed"])))

rows = []
for meta in sorted(glob.glob(os.path.join(root, "runs", "*", "*", "s*", "run_meta.json"))):
    d = json.load(open(meta))
    rd = os.path.dirname(meta)
    rc = d.get("returncode")
    if rc == 0 and os.path.exists(os.path.join(rd, "trajectory.txt")):
        status = "complete"
    elif rc == 75:
        status = "not_run_by_design"
    else:
        status = f"other:{rc}"
    key = (d["sequence"], d["config"], str(d["seed"]))
    rows.append({
        "run_id": f'{d["sequence"]}/{d["config"]}/s{d["seed"]}', "sequence": d["sequence"], "config": d["config"],
        "seed": d["seed"], "role": d.get("role", ""), "status": status, "returncode": rc,
        "in_run_metrics": int(key in metrics), "binary_sha256": d.get("binary_sha256", ""),
        "wall_s": d.get("wall_s", ""), "peak_rss_mb": d.get("peak_rss_mb", ""), "started_unix": d.get("started_unix", ""),
        "run_dir": rd, "log": d.get("log", ""), "command": " ".join(d.get("command", [])),
    })
with open(man, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
from collections import Counter
c = Counter(r["status"] for r in rows)
print(f"{len(rows)} runs on disk: {dict(c)}")
print("complete but missing from run_metrics:", [r["run_id"] for r in rows if r["status"] == "complete" and not r["in_run_metrics"]])
print("in run_metrics but not complete on disk:",
      sorted({k for k in metrics} - {(r["sequence"], r["config"], str(r["seed"])) for r in rows if r["status"] == "complete"}))
print("not_run_by_design:", sorted(Counter((r["sequence"], r["config"]) for r in rows if r["status"] == "not_run_by_design").items()))
sys.exit(0 if all(not s.startswith("other") for s in c) else 1)
