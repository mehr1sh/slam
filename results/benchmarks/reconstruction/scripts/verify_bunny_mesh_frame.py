#!/usr/bin/env python3
"""Verify that data/meshes/bunny/bun_zipper.ply is in the Bunny ground-truth world frame:
project every mesh vertex with the GT pose (T_wc, TUM order tx ty tz qx qy qz qw) of several frames using
intrinsics.txt and compare its camera-frame z with the rendered depth (value/5000 m) at the rounded pixel.
For visible vertices residual = depth - z should be ~0; occluded vertices have depth < z.
Also tests the wrong convention (pose used as T_cw) as a control."""
import json, os, sys
import numpy as np
from PIL import Image
from common import REPO, read_tum, read_ply, xyz

ds = os.path.join(REPO, "data", "synthetic_bunny")
V = xyz(read_ply(os.path.join(REPO, "data", "meshes", "bunny", "bun_zipper.ply")))
W, H, fx, fy, cx, cy = [float(x) for x in open(os.path.join(ds, "intrinsics.txt")).read().split()]
t, P, Rs = read_tum(os.path.join(ds, "groundtruth.txt"))
out = {"mesh_vertices": int(len(V)), "intrinsics": [W, H, fx, fy, cx, cy], "frames": {}}
allres = {"T_wc": [], "T_cw_control": []}
dmin, dmax = 1e9, 0
for i in range(len(t)):
    D = np.array(Image.open(os.path.join(ds, "%06d_depth.png" % int(t[i])))).astype(float) / 5000.0
    v = D[D > 0]; dmin, dmax = min(dmin, v.min()), max(dmax, v.max())
    if i % 6:
        continue
    fr = {}
    for conv in ("T_wc", "T_cw_control"):
        R, p = Rs[i], P[i]
        Xc = (V - p) @ R if conv == "T_wc" else V @ R.T + p   # T_wc: Xc = R^T (Xw - t)
        z = Xc[:, 2]; ok = z > 1e-6
        u = np.rint(fx * Xc[ok, 0] / z[ok] + cx).astype(int); vv = np.rint(fy * Xc[ok, 1] / z[ok] + cy).astype(int)
        inb = (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
        d = D[vv[inb], u[inb]]; zz = z[ok][inb]
        has = d > 0
        res = d[has] - zz[has]
        vis = np.abs(res) < 0.005
        fr[conv] = {"projected_in_image": int(inb.sum()), "on_valid_depth": int(has.sum()),
                    "visible_abs_res_lt_5mm": int(vis.sum()),
                    "median_abs_residual_visible_m": float(np.median(np.abs(res[vis]))) if vis.any() else None,
                    "frac_abs_res_lt_1mm_of_valid": float(np.mean(np.abs(res) < 0.001)) if has.any() else None}
        allres[conv].extend(np.abs(res[vis]).tolist())
    out["frames"][str(int(t[i]))] = fr
out["summary"] = {c: {"n_visible": len(r), "median_abs_m": float(np.median(r)) if r else None,
                      "p90_abs_m": float(np.percentile(r, 90)) if r else None} for c, r in allres.items()}
out["depth_range_all_frames_m"] = [float(dmin), float(dmax)]
b = V.max(0) - V.min(0)
out["mesh_bbox_extent_m"] = b.tolist()
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out["summary"], indent=1), out["depth_range_all_frames_m"], b)
