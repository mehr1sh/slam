#!/usr/bin/env python3
"""Result tables (CSV + Markdown) from existing outputs only: runs/eval/full/metrics.json, runs/fusion/fusion_metrics.json,
runs/colmap/diag_pinhole/{colmap_stats.json,timing.csv}, runs/orbslam3/*/run.log, runs/ours/*/summary.txt."""
import csv, glob, json, os, re
OUT = "presentation_results/tables"
M = {m["key"]: m for m in json.load(open("runs/eval/full/metrics.json"))["methods"] if m.get("status") == "evaluated"}
KEYS = [("ours_T0", "runs/ours/T0_full"), ("orb_rgbd", "runs/orbslam3/rgbd_full"), ("orb_mono", "runs/orbslam3/mono_full"),
        ("colmap", None)]
def write(name, header, rows, note=""):
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    md = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)
    open(f"{OUT}/{name}.md", "w").write(md + (f"\n{note}\n" if note else ""))
    print(md)
r2 = lambda x, k=2: "" if x is None else round(x, k)
rows = []
for k, _ in KEYS:
    m = M[k]
    se3 = r2(100 * m["ate_se3"]["rmse_m"]) if m["kind"] == "metric" else "n/a (arbitrary scale)"
    rows.append([m["label"], m["input"], m["associated"], se3, r2(100 * m["ate_sim3"]["rmse_m"]),
                 r2(m["ate_sim3"]["scale"], 3), "SE(3)" if m["primary_alignment"] == "se3" else "Sim(3)",
                 r2(1000 * m["rpe_1frame"]["trans_rmse_m"]), r2(m["rpe_1frame"]["rot_rmse_deg"], 3),
                 r2(100 * m["rpe_1s"]["trans_rmse_m"]), r2(m["rpe_1s"]["rot_rmse_deg"]),
                 r2(100 * m["ate_anchored"]["final_m"]) if "ate_anchored" in m else "n/a (scale-free)"])
write("trajectory_accuracy", ["Method", "Input", "Associated poses (of 788)", "ATE SE(3) [cm]", "ATE Sim(3) [cm]", "Sim(3) scale",
      "Primary alignment", "RPE 1 frame trans [mm]", "RPE 1 frame rot [deg]", "RPE 1 s trans [cm]", "RPE 1 s rot [deg]",
      "Anchored final error [cm]"], rows,
      "ATE: RMSE after one Umeyama alignment to TUM ground truth (nearest GT sample within 20 ms). The primary metric is SE(3) for "
      "metric RGB-D methods and Sim(3) for scale-free RGB methods (SE(3) ATE of an RGB-only method is not meaningful: its scale is "
      "arbitrary). RPE uses the Sim(3) scale for scale-free methods. Source: runs/eval/full/metrics.json.")
perf = []
for k, d in KEYS:
    m = M[k]; tracked = m["associated"]; failed_note = ""
    if k == "ours_T0":
        s = open(f"{d}/summary.txt").read(); held = int(re.search(r"(\d+) failed", s).group(1))
        failed_note = f"{held} failed pairs (pose held)"; track = ""
    elif k.startswith("orb"):
        log = open(f"{d}/run.log").read()
        track = round(1000 * float(re.search(r"mean tracking time: ([\d.]+)", log).group(1)), 1)
        failed_note = f"{m['untracked_frames']} untracked" + (" (monocular initialisation)" if m["untracked_frames"] else "")
    else:
        track = ""; failed_note = "0 unregistered"
    perf.append([m["label"], round(m["runtime_s"], 1), round(1000 * m["runtime_s"] / 788, 1), track, tracked, failed_note])
write("performance", ["Method", "Wall-clock [s]", "Wall-clock per frame [ms]", "Tracking-only mean [ms/frame]",
      "Frames with a pose (of 788)", "Failed / untracked"], perf,
      "Wall-clock = whole run on one laptop (24-thread CPU, RTX 4060); ORB-SLAM3 includes Docker start-up and vocabulary loading; "
      "ours is single-threaded and unoptimised; COLMAP = feature extraction + matching + incremental mapping (the 55-min mapper "
      "dominates), excluding the three failed FULL_OPENCV mapper attempts and dense MVS.")
cs = json.load(open("runs/colmap/diag_pinhole/colmap_stats.json"))
t = dict(l.strip().split(",") for l in open("runs/colmap/diag_pinhole/timing.csv") if not l.startswith("stage"))
dm = glob.glob("runs/colmap/diag_pinhole/dense/stereo/depth_maps/*.geometric.bin")
fused = os.path.exists("runs/colmap/diag_pinhole/dense/fused.ply")
crow = [["Images input / registered", f"{cs['images_input']} / {cs['images_registered']}"],
        ["Sparse 3D points", cs["points3D"]], ["Observations", cs["observations"]],
        ["Mean track length [images]", round(cs["mean_track_length"], 2)],
        ["Mean reprojection error [px]", round(cs["mean_reprojection_error_px"], 3)],
        ["Verified image pairs (planar/panoramic)", f"{cs['verified_pairs']} ({cs['pairs_planar_or_panoramic']})"],
        ["Camera model", "PINHOLE fx 517.3 fy 516.5 cx 318.6 cy 255.3, fixed (distortion ignored)"],
        ["Time: feature extraction [s]", cs["timing_s"]["feature_extractor"]], ["Time: sequential matching [s]", cs["timing_s"]["sequential_matcher"]],
        ["Time: incremental mapping [s]", round(cs["timing_s"]["mapper_pinhole"], 1)],
        ["Time: image undistortion (dense) [s]", t.get("image_undistorter", "")],
        ["Time: PatchMatch stereo, photometric + geometric (dense) [s]", t.get("patch_match_stereo", "not finished")],
        ["Time: stereo fusion (dense) [s]", t.get("stereo_fusion", "not finished")],
        ["Dense MVS status", "complete" if fused else f"NOT COMPLETE: PatchMatch geometric depth maps {len(dm)}/788, no fusion yet"],
        ["Dense depth maps (geometric)", len(dm)],
        ["Dense fused points", "unavailable" if not fused else int(re.search(rb"element vertex (\d+)", open("runs/colmap/diag_pinhole/dense/fused.ply", "rb").read(400)).group(1))],
        ["Failed attempts (FULL_OPENCV, fixed TUM distortion)", "incremental 16 deg & 4 deg init angle: no model; global mapper: all tracks filtered"]]
write("colmap", ["Quantity", "Value"], crow, "Source: runs/colmap/diag_pinhole/{colmap_stats.json,timing.csv,dense/fused.ply}, runs/colmap/fr1_xyz/logs. "
      "Dense: max_image_size 640, geometric consistency on, fusion with COLMAP defaults (min 5 views, 2 px, 10 deg). The PatchMatch "
      "time is inflated: it ran concurrently with other CPU/GPU jobs.")
fu = json.load(open("runs/fusion/fusion_metrics.json"))["methods"]
frows = [[v.get("label", "Ground truth (reference)"), v.get("alignment", "-").upper(), v["frames_fused"], v["points_1cm"],
          r2(100 * v["accuracy_mean_m"]) if "accuracy_mean_m" in v else "-", r2(100 * v["completeness_2cm"], 1) if "completeness_2cm" in v else "-",
          r2(100 * v["outlier_share_5cm"], 1) if "outlier_share_5cm" in v else "-"] for k, v in fu.items()]
write("rgbd_fusion", ["Poses used", "Alignment", "Frames fused", "Points (1 cm grid)", "Accuracy [cm]", "Completeness @2 cm [%]",
      "Points >5 cm off [%]"], frows, "Same 788 TUM depth maps for every row (Open3D TSDF, 1.25 cm voxels); only the poses differ. "
      "Compared with the fusion built from ground-truth poses. RGB-only poses were scaled with the GT Sim(3) first.")
