#!/usr/bin/env python3
"""Derive the common frame list for every baseline from one association file.

Input  : the project's tracked association tests/fixtures/stage1_ate_runs/scratch/
         rgbd_dataset_freiburg1_xyz/full/frames.csv (788 frames, |t_rgb - t_depth| <= 20 ms,
         ground truth interpolated at t_rgb by the project evaluator), and the TUM sequence (read-only).
Output : <out>/rgb.txt               ORB-SLAM3 monocular list (the same 788 frames)
         <out>/associations.txt      ORB-SLAM3 RGB-D list  (t_rgb rgb t_depth depth)
         <out>/groundtruth_frames.tum ground truth T_wc at the 788 t_rgb, TUM format
         <out>/colmap_images/<t_rgb>.png  symlinks to the original RGB files (COLMAP input)
         <out>/rgb, <out>/depth      symlinks to the sequence directories (so the lists resolve)
The original dataset is never written.
"""
import csv, os, sys

seq, frames_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(os.path.join(out, "colmap_images"), exist_ok=True)
rows = list(csv.DictReader(open(frames_csv)))
for d in ("rgb", "depth"):
    link = os.path.join(out, d)
    if not os.path.lexists(link):
        os.symlink(os.path.join(seq, d), link)
with open(os.path.join(out, "rgb.txt"), "w") as f, open(os.path.join(out, "associations.txt"), "w") as a, \
        open(os.path.join(out, "groundtruth_frames.tum"), "w") as g:
    f.write("# 788 frames of fr1_xyz from frames.csv (same set for every system)\n# timestamp filename\n#\n")
    g.write("# timestamp tx ty tz qx qy qz qw  (ground truth T_wc at t_rgb, from frames.csv)\n")
    for r in rows:
        f.write(f"{r['t_rgb']} {r['rgb']}\n")
        a.write(f"{r['t_rgb']} {r['rgb']} {r['t_depth']} {r['depth']}\n")
        g.write(" ".join([r["t_rgb"]] + [r[k] for k in ("gt_x", "gt_y", "gt_z", "gt_qx", "gt_qy", "gt_qz", "gt_qw")]) + "\n")
        link = os.path.join(out, "colmap_images", r["t_rgb"] + ".png")
        if not os.path.lexists(link):
            os.symlink(os.path.join(seq, r["rgb"]), link)
print(f"{len(rows)} frames -> {out}")
