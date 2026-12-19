#!/usr/bin/env python3
"""Undistort the RGB frames of one sequence for COLMAP (offline comparison tooling; not part of the estimator).

Model: OpenCV / Brown-Conrady k1 k2 p1 p2 k3 (the same interpretation our --distortion flag uses), output camera =
the SAME pinhole K (fx fy cx cy) and image size, so COLMAP then runs with a fixed PINHOLE camera of the published
intrinsics. Pixels that map outside the source image are black. Bilinear interpolation (cv2.remap).

Why: COLMAP 4.2's mapper failed to initialise on TUM fr1 with the equivalent fixed FULL_OPENCV camera (every initial
pair discarded) while the same database with PINHOLE initialised normally; pre-undistortion is the standard,
equivalent remedy. Undistortion changes pixel coordinates only, not camera poses.

Usage: undistort_images.py FRAMES_CSV SEQUENCE_DIR OUT_DIR fx,fy,cx,cy k1,k2,p1,p2,k3
Writes OUT_DIR/<rgb path from frames.csv> (same relative names) and OUT_DIR/undistortion.json.
"""
import csv
import json
import os
import sys

import cv2
import numpy as np


def main():
    frames_csv, seq, out, kk, dd = sys.argv[1:6]
    fx, fy, cx, cy = map(float, kk.split(","))
    D = np.array(list(map(float, dd.split(","))))
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    rows = list(csv.DictReader(open(os.path.expanduser(frames_csv))))
    seq = os.path.expanduser(seq)
    maps = None
    for r in rows:
        dst = os.path.join(out, r["rgb"])
        if os.path.exists(dst):
            continue
        img = cv2.imread(os.path.join(seq, r["rgb"]), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise SystemExit(f"cannot read {r['rgb']}")
        if maps is None:
            h, w = img.shape[:2]
            maps = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_32FC1)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not cv2.imwrite(dst, cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR)):
            raise SystemExit(f"cannot write {dst}")
    json.dump({"frames": len(rows), "K": K.tolist(), "D_k1k2p1p2k3": D.tolist(), "output_K": "same as K",
               "interpolation": "bilinear", "opencv": cv2.__version__}, open(os.path.join(out, "undistortion.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
