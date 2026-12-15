#!/usr/bin/env python3
"""Summarise a scratch_experiments sweep per (config, pair): match statistics (matchsets.csv, seed-independent)
and per-seed pose results (runs.csv). Usage: summarize_matcher_experiment.py <run_dir> <out.json>
bad / gross as tools/pipeline_analysis/integration_analysis.py: rot > 2 deg or trans > 5 cm / rot > 5 deg."""
import csv, json, statistics as st, sys

d, out = sys.argv[1], sys.argv[2]
names = {r["name"]: r for r in csv.DictReader(open("tests/fixtures/stage3_pairs.csv"))}
pair_name = {str(i): n for i, n in enumerate(names)}
ms = {(r["config"], r["pair"]): r for r in csv.DictReader(open(f"{d}/matchsets.csv"))}
runs = list(csv.DictReader(open(f"{d}/runs.csv")))
f = lambda x: float(x) if x not in ("", "nan", "NaN") else float("nan")
res = {}
for (cfg, pair), m in sorted(ms.items()):
    R = [r for r in runs if r["config"] == cfg and r["pair"] == pair]
    rot = [f(r["eval_rot_err_deg"]) for r in R]; tr = [f(r["eval_trans_err_m"]) for r in R]
    acc = [int(r["accepted"]) for r in R]
    bad = [a and (x > 2 or y > .05) for a, x, y in zip(acc, rot, tr)]
    res.setdefault(pair_name[pair], {})[cfg] = {
        "filtered_matches": int(m["filtered"]), "unique_src": int(m["uniq_src_kp"]), "unique_dst": int(m["uniq_dst_kp"]),
        "many_to_one": int(m["many_to_one"]), "pnp_inputs": int(m["pnp_inputs"]),
        "correct_input_share": f(m["eval_correct_input_share"]),
        "seeds": len(R), "accepted": sum(acc), "good_accepted": sum(a and not b for a, b in zip(acc, bad)),
        "bad_accepted": sum(bad), "gross_accepted": sum(a and x > 5 for a, x in zip(acc, rot)),
        "rot_median_deg": st.median(rot), "rot_p95_deg": sorted(rot)[int(.95 * (len(rot) - 1))], "rot_max_deg": max(rot),
        "trans_median_m": st.median(tr), "trans_max_m": max(tr),
        "inlier_rows_median": st.median(int(r["inlier_rows"]) for r in R),
        "inlier_ratio_median": st.median(f(r["inlier_ratio"]) for r in R),
        "loc_dst_median": st.median(int(r["loc_dst"]) for r in R), "cells_dst_median": st.median(int(r["cells_dst"]) for r in R),
        "seconds_median": st.median(f(r["seconds"]) for r in R),
        "per_seed": [{"seed": int(r["seed"]), "accepted": int(r["accepted"]), "rot_deg": f(r["eval_rot_err_deg"]),
                      "trans_m": f(r["eval_trans_err_m"]), "inlier_rows": int(r["inlier_rows"])} for r in R]}
json.dump(res, open(out, "w"), indent=1)
for p, v in res.items():
    for c, s in v.items():
        print(f"{p:24s} {c}: match {s['filtered_matches']:5d} src {s['unique_src']:5d} dst {s['unique_dst']:5d} pnp {s['pnp_inputs']:5d} "
              f"correct {s['correct_input_share']:.3f} | acc {s['accepted']:2d} good {s['good_accepted']:2d} bad {s['bad_accepted']:2d} gross {s['gross_accepted']:2d} "
              f"| rot med {s['rot_median_deg']:.2f} max {s['rot_max_deg']:.2f} trans med {s['trans_median_m']:.4f} | rows {s['inlier_rows_median']:.0f} "
              f"ratio {s['inlier_ratio_median']:.3f} loc {s['loc_dst_median']:.0f} cells {s['cells_dst_median']:.0f} | {s['seconds_median']:.2f}s")
