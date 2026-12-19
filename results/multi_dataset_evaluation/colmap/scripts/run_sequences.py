#!/usr/bin/env python3
"""Run run_colmap.py for the named sequences ONE AT A TIME (single GPU), with calibration from config/sequences.json.
Usage: run_sequences.py NAME [NAME ...]   (outputs: ~/slam_benchmarks/multi_dataset/colmap/<name>/)"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(os.path.join(HERE, "..", "..", "config", "sequences.json")))
seqs = {s["name"]: s for s in cfg["sequences"]}
for name in sys.argv[1:]:
    s = seqs[name]
    fx, fy, cx, cy = s["intrinsics"].split(",")
    # fixed PINHOLE with the published intrinsics; distorted datasets are pre-undistorted with the published
    # k1 k2 p1 p2 k3 (undistort_images.py; COLMAP's fixed FULL_OPENCV camera failed to initialise on TUM fr1)
    model, params = "PINHOLE", ",".join([fx, fy, cx, cy])
    image_dir = s["sequence_dir"]
    if s.get("distortion"):
        image_dir = os.path.expanduser(f"~/slam_benchmarks/multi_dataset/colmap_images/{name}")
        subprocess.check_call(["/usr/bin/python3", os.path.join(HERE, "undistort_images.py"), s["frames_csv"],
                               s["sequence_dir"], image_dir, s["intrinsics"], s["distortion"]])
    out = os.path.expanduser(f"~/slam_benchmarks/multi_dataset/colmap/{name}")
    if os.path.exists(os.path.join(out, "colmap_run.json")):
        print(name, "done before, reused"); continue
    if os.path.isdir(out) and os.listdir(out):
        os.rename(out, out + ".incomplete." + str(int(os.path.getmtime(out))))
    rc = subprocess.call([sys.executable, os.path.join(HERE, "run_colmap.py"), "--name", name,
                          "--frames-csv", s["frames_csv"], "--sequence-dir", image_dir,
                          "--camera-model", model, "--camera-params", params, "--out", out])
    print(name, "rc", rc, flush=True)
