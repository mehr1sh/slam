#!/usr/bin/env python3
"""Per-seed comparison of two scratch_experiments sweeps (same fixtures, same seeds).
Usage: compare_seed_sweeps.py <before/runs.csv> <before_config> <after/runs.csv> <after_config> <out_prefix>
Writes <out_prefix>.csv (one row per pair and seed) and <out_prefix>.json (per-pair summary); prints a summary.
'refit_inliers' is the support of the DLT refit CANDIDATE (the archived pre-fix code always returned it);
'final_rows' is the inlier count of the returned pose after LM refinement (inlier_rows)."""
import csv, json, statistics as st, sys
# "bad" / "gross" exactly as tools/pipeline_analysis/integration_analysis.py (archived analysis_final2.md)
BAD_DEG, BAD_M, GROSS_DEG = 2.0, 0.05, 5.0

def load(path, cfg):
    return {(r["pair"], int(r["seed"])): r for r in csv.DictReader(open(path)) if r["config"] == cfg}

b, a = load(sys.argv[1], sys.argv[2]), load(sys.argv[3], sys.argv[4])
out = sys.argv[5]
keys = sorted(set(b) & set(a), key=lambda k: (k[0], k[1]))
f = lambda r, k: float(r[k]) if r[k] not in ("", "nan", "NaN") else float("nan")
rows = []
for k in keys:
    rb, ra = b[k], a[k]
    rows.append({"pair": k[0], "seed": k[1], "inputs_identical": rb["pnp_inputs"] == ra["pnp_inputs"],
                 "before_sample_inliers": int(rb["sample_inliers"]), "before_refit_inliers": int(rb["refit_inliers"]),
                 "before_accepted": int(rb["accepted"]), "before_rot_deg": f(rb, "eval_rot_err_deg"), "before_trans_m": f(rb, "eval_trans_err_m"),
                 "after_sample_inliers": int(ra["sample_inliers"]), "after_refit_inliers": int(ra["refit_inliers"]),
                 "after_refit_accepted": int(ra["refit_inliers"]) >= int(ra["sample_inliers"]),
                 "after_final_rows": int(ra["inlier_rows"]), "after_accepted": int(ra["accepted"]),
                 "after_rot_deg": f(ra, "eval_rot_err_deg"), "after_trans_m": f(ra, "eval_trans_err_m"),
                 "after_trace_ok": ra["trace_ok"]})
with open(out + ".csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary = {}
for p in sorted({r["pair"] for r in rows}):
    R = [r for r in rows if r["pair"] == p]
    s = {}
    for side in ("before", "after"):
        rot = [r[f"{side}_rot_deg"] for r in R]
        s[side] = {"accepted": sum(r[f"{side}_accepted"] for r in R), "seeds": len(R),
                   "rot_median_deg": st.median(rot), "rot_max_deg": max(rot),
                   "trans_median_m": st.median(r[f"{side}_trans_m"] for r in R), "gt2deg": sum(x > 2 for x in rot),
                   "bad_accepted": sum(r[f"{side}_accepted"] and (r[f"{side}_rot_deg"] > BAD_DEG or r[f"{side}_trans_m"] > BAD_M) for r in R),
                   "gross_accepted": sum(r[f"{side}_accepted"] and r[f"{side}_rot_deg"] > GROSS_DEG for r in R),
                   "good_accepted": sum(r[f"{side}_accepted"] and r[f"{side}_rot_deg"] <= BAD_DEG and r[f"{side}_trans_m"] <= BAD_M for r in R)}
    s["refits_rejected_after"] = sum(not r["after_refit_accepted"] for r in R)
    s["refit_lost_support_before"] = sum(r["before_refit_inliers"] < r["before_sample_inliers"] for r in R)
    s["seeds_changed"] = sum(abs(r["after_rot_deg"] - r["before_rot_deg"]) > 1e-9 for r in R)
    s["seeds_worse_by_0.1deg"] = sum(r["after_rot_deg"] > r["before_rot_deg"] + 0.1 for r in R)
    s["inputs_identical"] = all(r["inputs_identical"] for r in R)
    s["trace_ok_all"] = all(r["after_trace_ok"] == "1" for r in R)
    summary[p] = s
json.dump({"before": sys.argv[1] + ":" + sys.argv[2], "after": sys.argv[3] + ":" + sys.argv[4], "pairs": summary},
          open(out + ".json", "w"), indent=1)
for p, s in summary.items():
    print(f"{p:3s} good-acc {s['before']['good_accepted']}->{s['after']['good_accepted']} bad-acc {s['before']['bad_accepted']}->{s['after']['bad_accepted']} gross-acc {s['before']['gross_accepted']}->{s['after']['gross_accepted']} |", end=" ")
    print(f"acc {s['before']['accepted']}->{s['after']['accepted']}/20  rot med {s['before']['rot_median_deg']:.3f}->{s['after']['rot_median_deg']:.3f}"
          f"  max {s['before']['rot_max_deg']:.2f}->{s['after']['rot_max_deg']:.2f}  >2deg {s['before']['gt2deg']}->{s['after']['gt2deg']}"
          f"  refit lost support (before) {s['refit_lost_support_before']}  rejected (after) {s['refits_rejected_after']}"
          f"  changed {s['seeds_changed']}  worse>0.1deg {s['seeds_worse_by_0.1deg']}  inputs_same {s['inputs_identical']}")
