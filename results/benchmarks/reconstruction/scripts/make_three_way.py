#!/usr/bin/env python3
"""Three-way TUM fr1_xyz comparison: frame-to-frame odometry (historical baseline) vs RGB-D SLAM (--mode slam)
vs COLMAP: the historical benchmark model (misconfigured, kept but labelled invalid) and the user-configured COLMAP
project (evaluation/colmap_project/, from eval_colmap_project.py). Reads ONLY existing result files; runs nothing.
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
# Independent evaluation from the 2026-12-12 audit (scripts/eval_colmap_project.py): identical 788-frame set.
proj = J(RB, "evaluation", "colmap_project", "evaluation.json")
pa = lambda k: {"rmse_m": proj["ate"][k]["stats_m"]["rmse"], "median_m": proj["ate"][k]["stats_m"]["median"],
                "max_m": proj["ate"][k]["stats_m"]["max"], "n": proj["ate"][k]["stats_m"]["n"], "scale": proj["ate"][k]["scale"],
                "source": "evaluation/colmap_project/evaluation.json"}
INVALID = ("INVALID for a fair COLMAP comparison: benchmark COLMAP model built with a misconfigured camera "
           "(OPENCV without fr1 k3 = 1.1633, intrinsic refinement disabled; tum_freiburg1_xyz/scripts/colmap_baseline.py:33,83-84,91-92). Kept as historical.")
CHAMFER_DEF = ("'Chamfer' here = mean(min(d(a->B), 1 m)) + mean(min(d(b->A), 1 m)): the SUM of the two directional means, each "
               "distance capped at max_dist = 1 m (src/recon/cloud_compare.cpp:315,331). It is not the half-sum used by some papers "
               "(that is chamfer_half_sum_of_means), and the 1 m cap makes it saturate for grossly misaligned clouds "
               "(47% of reference points are capped for the historical COLMAP dense cloud), so large values are lower bounds.")


def tag(d, valid, why=None):
    d = dict(d); d["valid_for_fair_comparison"] = valid
    if why: d["validity_note"] = why
    return d


res = {
    "note": "Assembled from existing result files only; nothing re-run. Revised after the 2026-12-12 audit (report.md section 10). "
            "Odometry and the benchmark COLMAP model are historical baselines, unchanged. SLAM = scratch_pipeline --mode slam "
            "(tum_freiburg1_xyz_slam/runs/tum_fr1_xyz/slam_default). colmap_project = the user's independently configured COLMAP 4.2.0 "
            "project (/home/mehirizz/colmap_projects/tum), trajectory only (no dense reconstruction exists for it). "
            "Use Sim(3) rows to compare across methods (COLMAP is scale-free). Dense/sparse metrics are vs the GT-pose RGB-D pseudo-reference. "
            "Pre-audit outputs are kept in evaluation/three_way/historical_pre_audit_2026-12-12/.",
    "chamfer_definition": CHAMFER_DEF,
    "trajectory": {
        "odometry (SE3)": tag(ate(traj["odometry"]["metrics"]["ate_se3_m"]), True),
        "odometry (Sim3)": tag(pa("odometry__sim3"), True),
        "slam_default (SE3)": tag(ate(traj["slam_default"]["metrics"]["ate_se3_m"]), True),
        "slam_default (Sim3)": tag(pa("slam_default__sim3"), True),
        "slam_distortion (SE3)": tag(ate(traj["slam_distortion"]["metrics"]["ate_se3_m"]), True),
        "colmap_project (Sim3, all frames)": tag(pa("colmap_project__sim3"), True,
                                                 "User's independently configured COLMAP project: per-image SIMPLE_RADIAL, focal + radial refined."),
        "colmap_benchmark_historical (Sim3, all frames)": tag(ate(colmap_ev["ate_sim3_m"]), False, INVALID),
        "colmap_benchmark_historical (Sim3, excl. frame 758, diagnostic)": tag(ate(colmap_dg["ate_sim3_excluding_gross_m"]), False, INVALID),
    },
    "slam_runs": {r: run_stats(r) for r in ("slam_default", "slam_distortion", "slam_no_ba", "slam_no_loop", "slam_no_ba_no_loop")},
    "dense": {
        "odometry": tag(cloud("tum_dense_odometry__vs_gtref"), True),
        "slam_default": tag(cloud("tum_dense_slam__vs_gtref"), True),
        "colmap_benchmark_historical dense (Sim3, all frames)": tag(cloud("tum_dense_colmap_sim3_all__vs_gtref"), False, INVALID),
        "colmap_benchmark_historical dense (Sim3, excl. 758, diagnostic)": tag(cloud("tum_dense_colmap_sim3_excl758_diagnostic__vs_gtref"), False, INVALID),
    },
    "sparse": {
        "slam_default landmarks": tag(cloud("tum_sparse_slam__vs_gtref"), True),
        "colmap_benchmark_historical sparse (Sim3, all frames)": tag(cloud("tum_sparse_colmap_sim3_all__vs_gtref"), False, INVALID),
        "colmap_benchmark_historical sparse (Sim3, excl. 758, diagnostic)": tag(cloud("tum_sparse_colmap_sim3_excl758_diagnostic__vs_gtref"), False, INVALID),
    },
    "not_available": ["Dense and sparse cloud metrics for colmap_project: it has no dense reconstruction, and its sparse cloud has not been evaluated (needs an approved rerun/evaluation)."],
}
json.dump(res, open(os.path.join(OUT, "three_way.json"), "w"), indent=1)

V = lambda v: "yes" if v["valid_for_fair_comparison"] else "**NO (historical, misconfigured COLMAP)**"
L = ["# TUM fr1_xyz: odometry vs RGB-D SLAM vs COLMAP (generated by scripts/make_three_way.py; revised after the 2026-12-12 audit)", "", res["note"], "",
     "## Trajectory (ATE vs TUM ground truth, identical 788 GT frames, frame 758 included)", "",
     "Compare across methods with the Sim(3) rows: COLMAP has no metric scale, so it can only be aligned with Sim(3).", "",
     "| method | alignment | ATE RMSE [cm] | median [cm] | max [cm] | valid for fair COLMAP comparison |", "|---|---|---|---|---|---|"]
for k, v in res["trajectory"].items():
    L.append(f"| {k.split(' (')[0]} | {k.split(' (', 1)[1][:-1]} | {v['rmse_m']*100:.2f} | {v['median_m']*100:.2f} | {v['max_m']*100:.2f} | {V(v)} |")
L += ["", "RGB-D SLAM (Sim3 1.66 cm) and the independently configured COLMAP project (Sim3 1.87 cm) are approximately comparable on this sequence. "
      "They use different sensor inputs (RGB-D vs RGB only); one sequence, one run each. No ranking is claimed.", "",
      "## SLAM internals (from each run's ba_log.csv, loops.csv, pose_graph_log.csv)", "",
      "| run | BA runs | BA iters | BA converged | total BA cost reduction | median per-run reduction | median reproj RMS px before->after | loops proposed / verified / accepted | pose-graph runs | keyframes | landmarks |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for k, v in res["slam_runs"].items():
    b, l = v["ba"], v["loops"]
    pct = lambda x: "-" if x is None else f"{x*100:.1f}%"
    rms = "-" if b["median_initial_rms_px"] is None else f"{b['median_initial_rms_px']:.3f}->{b['median_final_rms_px']:.3f}"
    L.append(f"| {k} | {b['runs_ran']} | {b['iterations_total']} | {b['converged']} | {pct(b['total_cost_reduction'])} | {pct(b['median_per_run_cost_reduction'])} | {rms} | {l['proposed']} / {l['geometrically_verified']} / {l['accepted']} | {l['pose_graph_runs']} | {v['keyframes']} | {v['landmarks']} |")
for sec, title in (("dense", "Dense clouds vs GT-pose pseudo-reference"), ("sparse", "Sparse clouds vs GT-pose pseudo-reference")):
    L += ["", f"## {title}", "", "| cloud | points | acc. median [cm] | compl. median [cm] | capped Chamfer* [cm] | P / R / F @5cm | ref. voxels covered | valid for fair COLMAP comparison |", "|---|---|---|---|---|---|---|---|"]
    for k, v in res[sec].items():
        L.append(f"| {k} | {v['n_points']} | {v['accuracy_median_m']*100:.2f} | {v['completeness_median_m']*100:.2f} | {v['chamfer_sum_of_means_m']*100:.2f} | {v['precision_5cm']:.3f} / {v['recall_5cm']:.3f} / {v['fscore_5cm']:.3f} | {v['ref_voxels_covered']:.3f} | {V(v)} |")
L += ["", "No dense or sparse cloud metrics exist for the COLMAP project model (no dense run; not evaluated).", "",
      "\\* " + CHAMFER_DEF,
      "", "The pseudo-reference is fused from the same TUM depth images with the same fusion code as the odometry and SLAM clouds (only the poses differ), "
      "so it favours RGB-D clouds and cannot fairly score an RGB-only reconstruction."]
open(os.path.join(OUT, "three_way.md"), "w").write("\n".join(L) + "\n")

# figure: left = trajectory ATE (Sim(3) for every method, the only alignment valid across methods) + SLAM SE3 for reference;
# right = dense metrics, with the historical COLMAP bars greyed + hatched and labelled INVALID.
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.5, 1, 1]})
T = res["trajectory"]
tk = ["odometry (Sim3)", "slam_default (Sim3)", "slam_default (SE3)", "colmap_project (Sim3, all frames)", "colmap_benchmark_historical (Sim3, all frames)"]
lab = ["odometry\nSim3", "RGB-D SLAM\nSim3", "RGB-D SLAM\nSE3", "COLMAP project\n(user-configured)\nSim3", "COLMAP benchmark\nmodel (historical)\nINVALID: misconfigured"]
cols = ["#888888", "#1f77b4", "#9ecae1", "#2ca02c", "#d9d9d9"]
b = ax[0].bar(lab, [T[k]["rmse_m"] * 100 for k in tk], color=cols, edgecolor="black", linewidth=0.5)
b[-1].set_hatch("xx")
ax[0].set_ylabel("ATE RMSE [cm]"); ax[0].set_title("Trajectory vs TUM GT (788 frames, frame 758 included)")
dk = ["odometry", "slam_default", "colmap_benchmark_historical dense (Sim3, all frames)"]
dl = ["odometry", "RGB-D SLAM", "COLMAP benchmark\nmodel (historical)\nINVALID"]
dc = ["#888888", "#1f77b4", "#d9d9d9"]
for i, (key, yl, t) in enumerate((("fscore_5cm", "F-score @5 cm", "Dense vs GT-pose pseudo-reference"),
                                    ("chamfer_sum_of_means_m", "capped Chamfer (sum of means, 1 m cap) [cm]", "Dense vs GT-pose pseudo-reference"))):
    bb = ax[i + 1].bar(dl, [res["dense"][k][key] * (100 if "chamfer" in key else 1) for k in dk], color=dc, edgecolor="black", linewidth=0.5)
    bb[-1].set_hatch("xx")
    ax[i + 1].set_ylabel(yl, fontsize=8); ax[i + 1].set_title(t, fontsize=10)
for a in ax:
    for p in a.patches:
        a.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
    a.tick_params(axis="x", labelsize=7.5)
fig.suptitle("TUM fr1_xyz. Grey hatched bars: historical benchmark COLMAP model, built with a misconfigured camera (k3 dropped, "
             "intrinsics fixed). Invalid for a fair comparison.\nNo dense cloud exists for the user-configured COLMAP project. "
             "Our SLAM uses RGB-D; COLMAP uses RGB only.", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(RB, "figures", "tum_three_way_comparison.png"), dpi=130)
print(open(os.path.join(OUT, "three_way.md")).read())
