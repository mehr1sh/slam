#!/usr/bin/env python3
"""Copy experiment outputs into the website (the only bridge between experiments/ and website/).

Usage (repository root): python3 experiments/baselines/scripts/export_website_data.py
Reads   experiments/baselines/runs/{eval/full/metrics.json, fusion/fusion_metrics.json,
        eval/modality/ours_rgb_vs_rgbd_pairwise.json, colmap/diag_pinhole/colmap_stats.json, ours/*/audit.json,
        orbslam3/*/run.log, figures/*.png}
Writes  website/src/data/results.json   (every number the page shows; nothing is typed by hand)
        website/public/figures/*.png    (copies; figure captions live in website/src/data/figures.json)
Re-run after any experiment; the page rebuilds from these files."""
import csv, json, os, re, shutil

B = "experiments/baselines/runs"
W = "website"
os.makedirs(f"{W}/public/figures", exist_ok=True)
for f in sorted(os.listdir(f"{B}/figures")):
    if f.endswith(".png"):
        shutil.copy2(f"{B}/figures/{f}", f"{W}/public/figures/{f}")

ev = json.load(open(f"{B}/eval/full/metrics.json"))
def row(m):
    p = m["primary_alignment"]
    return {"key": m["key"], "label": m["label"], "system": m["system"], "input": m["input"], "group": m.get("group"),
            "alignment": "SE(3)" if p == "se3" else "Sim(3)", "frames_in": m["frames_in"], "associated": m["associated"],
            "untracked": m.get("untracked_frames"), "coverage": m.get("coverage"),
            "ate_rmse_m": m[f"ate_{p}"]["rmse_m"], "ate_max_m": m[f"ate_{p}"]["max_m"], "ate_rot_deg": m[f"ate_{p}"]["rot_rmse_deg"],
            "ate_se3_m": m["ate_se3"]["rmse_m"], "ate_sim3_m": m["ate_sim3"]["rmse_m"], "sim3_scale": m["ate_sim3"]["scale"],
            "anchored_rmse_m": m.get("ate_anchored", {}).get("rmse_m"), "anchored_final_m": m.get("ate_anchored", {}).get("final_m"),
            "rpe1s_t_m": m["rpe_1s"]["trans_rmse_m"], "rpe1s_r_deg": m["rpe_1s"]["rot_rmse_deg"], "rpe1s_pairs": m["rpe_1s"]["pairs"],
            "rpe1f_t_m": m["rpe_1frame"]["trans_rmse_m"], "rpe1f_r_deg": m["rpe_1frame"]["rot_rmse_deg"],
            "runtime_s": m.get("runtime_s"), "ms_per_frame": 1000 * m["runtime_s"] / m["frames_in"] if m.get("runtime_s") else None,
            "tracking_ms_mean": m.get("tracking_ms_mean")}
rows = [row(m) for m in ev["methods"] if m.get("status") == "evaluated"]
fus = json.load(open(f"{B}/fusion/fusion_metrics.json"))
fusion_rows = [{"key": k, **v} for k, v in fus["methods"].items()]
out = {
    "_generated_by": "experiments/baselines/scripts/export_website_data.py",
    "dataset": {"name": "TUM RGB-D freiburg1_xyz", "rgb_images": 798, "depth_images": 798, "associated_frames": ev["input_frames"],
                "input_gaps_s": ev["input_gaps_s"], "duration_s": None,
                "intrinsics": "fx 517.3, fy 516.5, cx 318.6, cy 255.3 (TUM freiburg1)",
                "distortion": "k1 0.2624, k2 -0.9531, p1 -0.0054, p2 0.0026, k3 1.1633"},
    "trajectory": {g: [r for r in rows if r["group"] == g] for g in dict.fromkeys(r["group"] for r in rows)},
    "fusion": {"settings": {k: fus[k] for k in fus if k != "methods"}, "rows": fusion_rows},
    "modality_pairwise": json.load(open(f"{B}/eval/modality/ours_rgb_vs_rgbd_pairwise.json")),
    "colmap": json.load(open(f"{B}/colmap/diag_pinhole/colmap_stats.json")),
    "audit": {k: json.load(open(f"{B}/ours/{k}/audit.json")) for k in sorted(os.listdir(f"{B}/ours"))
              if os.path.exists(f"{B}/ours/{k}/audit.json")},
}
ts = [float(l.split()[0]) for l in open(f"{B}/data/fr1_xyz/rgb.txt") if l.strip() and l[0] != "#"]
out["dataset"]["duration_s"] = ts[-1] - ts[0]
orb = {}
for k in sorted(os.listdir(f"{B}/orbslam3")):
    log = open(f"{B}/orbslam3/{k}/run.log").read()
    orb[k] = {"images": int(re.search(r"Images in the sequence: (\d+)", log).group(1)),
              "maps_created": len(re.findall(r"Creation of new map with id", log)),
              "initial_map_points": int(re.search(r"New Map created with (\d+) points", log).group(1)),
              "mean_tracking_s": float(re.search(r"mean tracking time: ([\d.]+)", log).group(1)),
              "median_tracking_s": float(re.search(r"median tracking time: ([\d.]+)", log).group(1)) if "median tracking" in log else None,
              "keyframes": sum(1 for l in open(f"{B}/orbslam3/{k}/KeyFrameTrajectory.txt") if l.strip() and l[0] != "#"),
              "wall_s": float(re.search(r"wall_seconds ([\d.]+)", log).group(1))}
out["orbslam3"] = orb
# ---- RANSAC refit guard (before = archived 2026-11-04 sweeps, after = same harness/command with the fix) ----
pair_names = [r["name"] for r in csv.DictReader(open("tests/fixtures/stage3_pairs.csv"))]
rg = {}
for cfg in ("M0", "T0", "T0C"):
    p = f"{B}/refit_guard/compare_{cfg}.json"
    if os.path.exists(p):
        js = json.load(open(p))["pairs"]
        rg[cfg] = [{"pair": pair_names[int(k)], **v} for k, v in sorted(js.items(), key=lambda kv: int(kv[0]))]
seed_rows = []
p = f"{B}/refit_guard/compare_M0.csv"
if os.path.exists(p):
    for r in csv.DictReader(open(p)):
        if pair_names[int(r["pair"])] == "tum_xyz_stride4_46_47":
            seed_rows.append({k: (float(v) if k.endswith(("_deg", "_m")) else v) for k, v in r.items()})
full = {}
for side, path in (("before", "results/archive/integration_2026-11/raw/full_3seeds/ate.csv"),
                   ("after", f"{B}/refit_guard/full_3seeds_M0_T0/ate.csv")):
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            if r["config"] in ("M0", "T0"):
                full.setdefault(r["config"], {}).setdefault(side, []).append(
                    {"seed": int(r["seed"]), "ate_raw_m": float(r["eval_ate_raw_rmse_m"]), "final_pos_m": float(r["eval_final_pos_err_m"]),
                     "rpe_trans_m": float(r["eval_rpe_trans_rmse_m"]), "accepted": int(r["accepted"])})
out["refit_guard"] = {"fixtures_20seeds": rg, "pair_46_47_M0_seeds": seed_rows, "full_sequence_3seeds": full}
p = f"{B}/m1_mutual/summary.json"
if os.path.exists(p):
    out["m1_mutual"] = json.load(open(p))
dense = f"{B}/colmap/diag_pinhole/dense/fused.ply"
if os.path.exists(dense):
    with open(dense, "rb") as fh:
        hdr = fh.read(400).decode("latin1")
    out["colmap"]["dense_points"] = int(re.search(r"element vertex (\d+)", hdr).group(1))
json.dump(out, open(f"{W}/src/data/results.json", "w"), indent=1)
print("results.json + figures exported")
