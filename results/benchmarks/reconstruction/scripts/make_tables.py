#!/usr/bin/env python3
"""Build markdown tables (evaluation/tables.md) from evaluation/compare/*.json and evaluation/runtime/*.json."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RB = os.path.abspath(os.path.join(HERE, ".."))
EV = os.path.join(RB, "evaluation")
idx = json.load(open(os.path.join(EV, "compare", "index.json")))
rt = {f[:-5]: json.load(open(os.path.join(EV, "runtime", f))) for f in os.listdir(os.path.join(EV, "runtime")) if f.endswith(".json")}
RUNTIME_OF = {"bunny_sparse_slam": "sparse_slam_bunny", "tum_sparse_slam": "sparse_slam_tum",
              "bunny_dense_slam": "dense_bunny_slam", "bunny_dense_odometry": "dense_bunny_odometry",
              "bunny_dense_gt_reference": "dense_bunny_gt_reference", "tum_dense_slam": "dense_tum_slam",
              "tum_dense_odometry": "dense_tum_odometry"}
out = []


def table(scene, kind, unit, uname):
    names = [n for n in sorted(idx) if n.startswith(scene) and idx[n]["kind"] == kind]
    if not names:
        return
    first = json.load(open(os.path.join(EV, "compare", names[0] + ".json")))
    thr = [p["threshold"] for p in first["prf"]]
    hdr = (["cloud (A)", "reference (B)", "n_A", "n_B", f"acc mean/med/p90 [{uname}]", f"comp mean/med/p90 [{uname}]",
            f"Chamfer (sum of means) [{uname}]"] + [f"P/R/F @{t*unit:g}{uname}" for t in thr]
           + ["vox A/B/both", "IoU", "B covered by A"])
    out.append("| " + " | ".join(hdr) + " |"); out.append("|" + "---|" * len(hdr))
    for n in names:
        d = json.load(open(os.path.join(EV, "compare", n + ".json")))
        a, c, cv = d["accuracy_a_to_b"], d["completeness_b_to_a"], d["coverage"]
        f = lambda s: f"{s['mean']*unit:.2f}/{s['median']*unit:.2f}/{s['p90']*unit:.2f}"
        A, B = n.split("__")[0].replace(scene + "_", ""), n.split("__", 1)[1].strip("_")
        row = [A, B, d["n_a"], d["n_b"], f(a), f(c), f"{d['chamfer_sum_of_means']*unit:.2f}"]
        row += [f"{p['precision']:.3f}/{p['recall']:.3f}/{p['fscore']:.3f}" for p in d["prf"]]
        row += [f"{cv['voxels_a']}/{cv['voxels_b']}/{cv['voxels_both']}", f"{cv['iou']:.3f}", f"{cv['b_covered_by_a']:.3f}"]
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    out.append("")


for scene, unit, uname in (("bunny", 1e3, "mm"), ("tum", 1e2, "cm")):
    for kind in ("sparse", "dense", "sparse_vs_sparse"):
        out.append(f"### {scene} / {kind}  (source: evaluation/compare/{scene}_*.json)\n")
        table(scene, kind, unit, uname)
out.append("### runtime / memory of producing each cloud (source: evaluation/runtime/*.json; os.wait4)\n")
out.append("| run | wall [s] | user CPU [s] | sys CPU [s] | peak RSS [MB] | exit |"); out.append("|---|---|---|---|---|---|")
for k in sorted(rt):
    r = rt[k]
    out.append(f"| {k} | {r['wall_s']:.2f} | {r['user_cpu_s']:.2f} | {r['sys_cpu_s']:.2f} | {r['peak_rss_mb']:.1f} | {r['exit_code']} |")
open(os.path.join(EV, "tables.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
