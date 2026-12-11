#!/usr/bin/env python3
"""Derived fr1_xyz sequences with degraded depth (the original dataset is only read).

Usage: make_depth_variants.py <sequence_dir> <associations.txt> <out_root>
Creates <out_root>/<variant>/{rgb -> original rgb (symlink), depth/<same names>.png} for the 788 associated
depth frames, so every frames.csv / associations.txt path ("depth/<t>.png") resolves unchanged.
  noise    : additive Gaussian depth noise, sigma = 0.01 * z^2 metres (about 4x the axial noise model of
             Khoshelham & Elberink 2012 at 1 m), seed 0, invalid (0) pixels stay invalid.
  dropout  : 50% of each depth map removed in random 16x16-pixel blocks (set to 0 = missing), seed 0.
"""
import os, sys
import numpy as np
import open3d as o3d

seq, assoc, root = sys.argv[1:4]
rows = [l.split() for l in open(assoc) if l.strip() and l[0] != "#"]
rng = np.random.default_rng(0)
for v in ("noise", "dropout"):
    d = os.path.join(root, v)
    os.makedirs(os.path.join(d, "depth"), exist_ok=True)
    if not os.path.lexists(os.path.join(d, "rgb")):
        os.symlink(os.path.join(seq, "rgb"), os.path.join(d, "rgb"))
for r in rows:
    src = np.asarray(o3d.io.read_image(os.path.join(seq, r[3]))).astype(np.float64)
    valid = src > 0
    z = src / 5000.0
    noisy = np.where(valid, z + rng.normal(0, 1, z.shape) * 0.01 * z ** 2, 0)
    noisy = np.clip(np.round(noisy * 5000), 0, 65535).astype(np.uint16) * valid
    o3d.io.write_image(os.path.join(root, "noise", r[3]), o3d.geometry.Image(noisy.astype(np.uint16)))
    mask = rng.random((480 // 16, 640 // 16)) < 0.5
    drop = src.copy()
    drop[np.kron(mask, np.ones((16, 16), bool))] = 0
    o3d.io.write_image(os.path.join(root, "dropout", r[3]), o3d.geometry.Image(drop.astype(np.uint16)))
print(len(rows), "frames per variant ->", root)
