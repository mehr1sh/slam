#!/usr/bin/env python3
"""Three-way TUM fr1_xyz comparison: frame-to-frame odometry (historical baseline) vs RGB-D SLAM (--mode slam)
vs COLMAP (historical baseline). Reads ONLY existing result files; runs nothing and modifies no existing file.
Writes evaluation/three_way/{three_way.json,three_way.md} and figures/tum_three_way_comparison.png.
usage: make_three_way.py"""
import collections, csv, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RB = os.path.abspath(os.path.join(HERE, ".."))
BENCH = os.path.abspath(os.path.join(RB, ".."))
SLAMB = os.path.join(BENCH, "tum_freiburg1_xyz_slam")
OUT = os.path.join(RB, "evaluation", "three_way")
os.makedirs(OUT, exist_ok=True)
J = lambda *p: json.load(open(os.path.join(*p)))

traj = J(SLAMB, "evaluation", "tum_fr1_xyz.json")["runs"]
colmap_ev = J(BENCH, "tum_freiburg1_xyz", "colmap", "evaluation.json")
colmap_dg = J(BENCH, "tum_freiburg1_xyz", "colmap", "diagnostics.json")


def run_stats(run):
    d = os.path.join(SLAMB, "runs", "tum_fr1_xyz", run)
    s = J(d, "slam_summary.json")
    ba = [r for r in csv.DictReader(open(os.path.join(d, "ba_log.csv"))) if r["ran"] == "1"]
    loops = list(csv.DictReader(open(os.path.join(d, "loops.csv"))))
    pg = [r for r in csv.DictReader(open(os.path.join(d, "pose_graph_log.csv"))) if r["ran"] == "1"]
    reasons = collections.Counter(r["reason"].split("(")[0].strip() for r in loops)
    ic = sum(float(r["initial_cost"]) for r in ba); fc = sum(float(r["final_cost"]) for r in ba)
    red = sorted(1 - float(r["final_cost"]) / float(r["initial_cost"]) for r in ba if float(r["initial_cost"]) > 0)
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    return {
        "command": open(os.path.join(d, "command.txt")).read().strip(),
        "ba": {"runs_logged": len(ba), "runs_ran": len(ba), "summary_ba_runs": s["ba_runs"],
               "iterations_total": sum(int(r["iterations"]) for r in ba), "summary_ba_iterations": s["ba_iterations"],
               "converged": sum(r["converged"] == "1" for r in ba),
               "stop_reasons": dict(collections.Counter(r["reason"] for r in ba)),
               "sum_initial_cost": ic, "sum_final_cost": fc, "total_cost_reduction": 1 - fc / ic if ic else None,
               "median_per_run_cost_reduction": med(red),
               "median_initial_rms_px": med([float(r["initial_rms_px"]) for r in ba]),
               "median_final_rms_px": med([float(r["final_rms_px"]) for r in ba]),
               "outliers_removed": sum(int(r["outliers_removed"]) for r in ba)},
        "loops": {"proposed": len(loops),
                  "geometrically_verified": reasons.get("accepted", 0) + reasons.get("verified; not selected", 0),
                  "accepted": sum(r["accepted"] == "1" for r in loops), "summary_accepted": s["loops_accepted"],
                  "rejection_reasons": {k: v for k, v in reasons.items() if k != "accepted"},
                  "pose_graph_runs": len(pg),
                  "pose_graph_converged": sum(r["converged"] == "1" for r in pg)},
        "keyframes": s["keyframes"], "landmarks": s["landmarks"], "lost": s["lost"], "relocalised": s["relocalised"],
        "seconds_total": s["seconds_total"],
    }


def cloud(name):
    d = J(RB, "evaluation", "compare", name + ".json")
    p5 = [x for x in d["prf"] if abs(x["threshold"] - 0.05) < 1e-9][0]
    return {"source": f"evaluation/compare/{name}.json", "n_points": d["n_a"],
            "accuracy_median_m": d["accuracy_a_to_b"]["median"], "completeness_median_m": d["completeness_b_to_a"]["median"],
            "chamfer_sum_of_means_m": d["chamfer_sum_of_means"], "precision_5cm": p5["precision"],
            "recall_5cm": p5["recall"], "fscore_5cm": p5["fscore"], "ref_voxels_covered": d["coverage"]["b_covered_by_a"]}


ate = lambda m: {"rmse_m": m["rmse"], "median_m": m["median"], "max_m": m["max"], "n": m["n"]}
res = {
    "note": "Assembled from existing result files only. Odometry and COLMAP are historical baselines, unchanged. "
            "SLAM = scratch_pipeline --mode slam (runs in tum_freiburg1_xyz_slam/runs/tum_fr1_xyz). "
            "Dense/sparse metrics vs the GT-pose RGB-D pseudo-reference (dense_tum_gt_reference_eval_only.ply). "
            "COLMAP aligned by trajectory Sim(3) (all frames); the excl-758 rows are diagnostic only.",
    "trajectory": {
        "odometry (SE3)": ate(traj["odometry"]["metrics"]["ate_se3_m"]),
        "slam_default (SE3)": ate(traj["slam_default"]["metrics"]["ate_se3_m"]),
        "slam_distortion (SE3)": ate(traj["slam_distortion"]["metrics"]["ate_se3_m"]),
        "colmap (Sim3, all frames)": ate(colmap_ev["ate_sim3_m"]),
        "colmap (Sim3, excl. frame 758, diagnostic)": ate(colmap_dg["ate_sim3_excluding_gross_m"]),
    },
    "slam_runs": {r: run_stats(r) for r in ("slam_default", "slam_distortion", "slam_no_ba", "slam_no_loop", "slam_no_ba_no_loop")},
    "dense": {
        "odometry": cloud("tum_dense_odometry__vs_gtref"),
        "slam_default": cloud("tum_dense_slam__vs_gtref"),
        "colmap (Sim3, all frames)": cloud("tum_dense_colmap_sim3_all__vs_gtref"),
        "colmap (Sim3, excl. 758, diagnostic)": cloud("tum_dense_colmap_sim3_excl758_diagnostic__vs_gtref"),
    },
    "sparse": {
        "slam_default landmarks": cloud("tum_sparse_slam__vs_gtref"),
        "colmap (Sim3, all frames)": cloud("tum_sparse_colmap_sim3_all__vs_gtref"),
        "colmap (Sim3, excl. 758, diagnostic)": cloud("tum_sparse_colmap_sim3_excl758_diagnostic__vs_gtref"),
    },
}
json.dump(res, open(os.path.join(OUT, "three_way.json"), "w"), indent=1)

L = ["# TUM fr1_xyz: odometry vs RGB-D SLAM vs COLMAP (generated by scripts/make_three_way.py)", "", res["note"], "",
     "## Trajectory (ATE vs TUM ground truth, 788 GT frames)", "", "| method | alignment | ATE RMSE [cm] | median [cm] | max [cm] |", "|---|---|---|---|---|"]
for k, v in res["trajectory"].items():
    L.append(f"| {k.split(' (')[0]} | {k.split(' (')[1][:-1]} | {v['rmse_m']*100:.2f} | {v['median_m']*100:.2f} | {v['max_m']*100:.2f} |")
L += ["", "## SLAM internals (from each run's ba_log.csv, loops.csv, pose_graph_log.csv)", "",
      "| run | BA runs | BA iters | BA converged | total BA cost reduction | median per-run reduction | median reproj RMS px before->after | loops proposed / verified / accepted | pose-graph runs | keyframes | landmarks |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for k, v in res["slam_runs"].items():
    b, l = v["ba"], v["loops"]
    pct = lambda x: "-" if x is None else f"{x*100:.1f}%"
    rms = "-" if b["median_initial_rms_px"] is None else f"{b['median_initial_rms_px']:.3f}->{b['median_final_rms_px']:.3f}"
    L.append(f"| {k} | {b['runs_ran']} | {b['iterations_total']} | {b['converged']} | {pct(b['total_cost_reduction'])} | {pct(b['median_per_run_cost_reduction'])} | {rms} | {l['proposed']} / {l['geometrically_verified']} / {l['accepted']} | {l['pose_graph_runs']} | {v['keyframes']} | {v['landmarks']} |")
for sec, title in (("dense", "Dense clouds vs GT-pose pseudo-reference"), ("sparse", "Sparse clouds vs GT-pose pseudo-reference")):
    L += ["", f"## {title}", "", "| cloud | points | acc. median [cm] | compl. median [cm] | Chamfer [cm] | P / R / F @5cm | ref. voxels covered |", "|---|---|---|---|---|---|---|"]
    for k, v in res[sec].items():
        L.append(f"| {k} | {v['n_points']} | {v['accuracy_median_m']*100:.2f} | {v['completeness_median_m']*100:.2f} | {v['chamfer_sum_of_means_m']*100:.2f} | {v['precision_5cm']:.3f} / {v['recall_5cm']:.3f} / {v['fscore_5cm']:.3f} | {v['ref_voxels_covered']:.3f} |")
open(os.path.join(OUT, "three_way.md"), "w").write("\n".join(L) + "\n")

# figure: ATE and dense F@5cm / Chamfer, baselines vs SLAM; diagnostic bars hatched
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
tk = list(res["trajectory"]); tv = [res["trajectory"][k]["rmse_m"] * 100 for k in tk]
cols = ["#888888", "#1f77b4", "#6baed6", "#d62728", "#f4a3a3"]
lab = ["odometry", "SLAM", "SLAM+distortion", "COLMAP\n(Sim3 all)", "COLMAP\n(excl.758,\ndiagnostic)"]
b = ax[0].bar(lab, tv, color=cols); b[-1].set_hatch("//")
ax[0].set_ylabel("ATE RMSE [cm]"); ax[0].set_title("Trajectory vs TUM GT")
dk = list(res["dense"]); dl = ["odometry", "SLAM", "COLMAP\n(Sim3 all)", "COLMAP\n(excl.758,\ndiagnostic)"]; dc = ["#888888", "#1f77b4", "#d62728", "#f4a3a3"]
for i, (key, yl, t) in enumerate((("fscore_5cm", "F-score @5 cm", "Dense: F-score vs pseudo-ref"), ("chamfer_sum_of_means_m", "Chamfer [cm]", "Dense: Chamfer vs pseudo-ref"))):
    vals = [res["dense"][k][key] * (100 if "chamfer" in key else 1) for k in dk]
    bb = ax[i + 1].bar(dl, vals, color=dc); bb[-1].set_hatch("//")
    ax[i + 1].set_ylabel(yl); ax[i + 1].set_title(t)
for a in ax:
    for p in a.patches:
        a.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
    a.tick_params(axis="x", labelsize=8)
fig.suptitle("TUM fr1_xyz: odometry (baseline) vs RGB-D SLAM vs COLMAP (baseline). Hatched = diagnostic alignment, not the protocol result.", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(RB, "figures", "tum_three_way_comparison.png"), dpi=130)
print(open(os.path.join(OUT, "three_way.md")).read())
