#!/usr/bin/env python3
"""Map a COLMAP point cloud (sparse points.ply or dense fused.ply, SfM frame) into the ground-truth frame with the
SAME Sim(3) that eval_trajectories.py fits to COLMAP's camera positions (so it is GT-scaled), then render it with
the ground-truth fusion's axis limits.  Usage: cloud_to_gt_frame.py <eval_dir> <method_key> <in.ply> <out.ply>"""
import json, os, sys
import numpy as np
import open3d as o3d
sys.path.insert(0, os.path.dirname(__file__))
import eval_trajectories as E

ev, key, src, dst = sys.argv[1:5]
meta = json.load(open(os.path.join(ev, "metrics.json")))
m = next(x for x in meta["methods"] if x["key"] == key)
tg, Tg = E.load_tum(meta["groundtruth"]); te, Te = E.load_tum(m["file"]); pr = E.associate(te, tg)
s, R, t = E.umeyama(Te[pr[:, 0], :3, 3], Tg[pr[:, 1], :3, 3], True)
pc = o3d.io.read_point_cloud(src)
P = np.asarray(pc.points)
pc.points = o3d.utility.Vector3dVector((s * (R @ P.T)).T + t)
o3d.io.write_point_cloud(dst, pc)
print(f"{len(P)} points, Sim(3) scale {s:.4f} -> {dst}")
