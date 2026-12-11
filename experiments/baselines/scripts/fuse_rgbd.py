#!/usr/bin/env python3
"""RGB-D TSDF fusion of fr1_xyz with a given set of camera poses (Open3D), and a cloud-to-cloud comparison
against the fusion made with ground-truth poses.

Usage: fuse_rgbd.py <sequence_dir> <associations.txt> <eval_dir> <out_dir>
For every evaluated method in <eval_dir>/series.json, the poses used are the method's ALIGNED poses
(SE(3) for metric methods, Sim(3) for scale-free ones -- the Sim(3) alignment uses ground truth, so a
fused COLMAP / monocular model is "metric only after GT scale alignment"), at the associated frames only.
Ground-truth fusion uses the GT poses at the same frames of the method with the most associations.
Same depth maps, intrinsics (TUM freiburg1, depth registered to RGB, factor 5000, no undistortion),
truncation 3 m and voxel size for every method: differences come from the poses alone.
Metrics vs GT fusion (points sampled from both meshes' vertices, voxel-downsampled to 1 cm):
  accuracy_mean_m   mean distance estimate -> reference;  completeness_2cm  share of reference within 2 cm
"""
import json, os, sys
import numpy as np
import open3d as o3d

seq, assoc, ev, out = sys.argv[1:5]
voxel = float(sys.argv[5]) if len(sys.argv) > 5 else 0.01
os.makedirs(out, exist_ok=True)
rows = [l.split() for l in open(assoc) if l.strip() and l[0] != "#"]
by_t = {round(float(r[0]), 6): r for r in rows}
S = json.load(open(os.path.join(ev, "series.json")))
M = {m["key"]: m for m in json.load(open(os.path.join(ev, "metrics.json")))["methods"] if m.get("status") == "evaluated"}
K = o3d.camera.PinholeCameraIntrinsic(640, 480, 517.3, 516.5, 318.6, 255.3)

def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def load_poses(path):  # TUM T_wc after alignment, written by this script below
    P = {}
    for l in open(path):
        if l[0] == "#":
            continue
        v = [float(x) for x in l.split()]
        T = np.eye(4); T[:3, :3] = quat_R(v[4:8]); T[:3, 3] = v[1:4]
        P[round(v[0], 6)] = T
    return P

ORIGIN = None  # set from the ground-truth camera path (same cube for every method)
CUBE_M, RES = 5.0, 400  # 5 m cube, 400^3 voxels -> 1.25 cm. (Open3D 0.20's ScalableTSDFVolume returned empty
                        #  volumes in this build even for one valid frame; UniformTSDFVolume works.)

def fuse(poses, name):
    vol = o3d.pipelines.integration.UniformTSDFVolume(length=CUBE_M, resolution=RES, sdf_trunc=4 * CUBE_M / RES,
                                                      color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
                                                      origin=ORIGIN)
    n = 0
    for t, T in sorted(poses.items()):
        r = by_t.get(t)
        if r is None:
            continue
        color = o3d.io.read_image(os.path.join(seq, r[1])); depth = o3d.io.read_image(os.path.join(seq, r[3]))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(color, depth, depth_scale=5000.0, depth_trunc=3.0,
                                                                  convert_rgb_to_intensity=False)
        vol.integrate(rgbd, K, np.linalg.inv(T)); n += 1
    mesh = vol.extract_triangle_mesh(); mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(os.path.join(out, f"{name}_mesh.ply"), mesh)
    pc = vol.extract_point_cloud().voxel_down_sample(0.01)
    o3d.io.write_point_cloud(os.path.join(out, f"{name}_cloud.ply"), pc)
    return pc, n, len(mesh.vertices), len(mesh.triangles)

def aligned_full_poses(key):
    """Recompute aligned full poses (R and t) for a method, using the same association + Umeyama as eval."""
    sys.path.insert(0, os.path.dirname(__file__))
    import eval_trajectories as E
    m = M[key]; gt_t, gt_T = E.load_tum(json.load(open(os.path.join(ev, "metrics.json")))["groundtruth"])
    te, Te = E.load_tum(m["file"]); pr = E.associate(te, gt_t)
    Pe, Qg = Te[pr[:, 0]], gt_T[pr[:, 1]]
    s, R, t = E.umeyama(Pe[:, :3, 3], Qg[:, :3, 3], m["primary_alignment"] == "sim3")
    A = E.apply_sim3(Pe, s, R, t)
    return {round(x, 6): A[k] for k, x in enumerate(te[pr[:, 0]])}, {round(x, 6): Qg[k] for k, x in enumerate(te[pr[:, 0]])}

results = {}
ref_key = max(M, key=lambda k: M[k]["associated"])
_, gt_poses = aligned_full_poses(ref_key)
ORIGIN = np.mean([T[:3, 3] for T in gt_poses.values()], axis=0) - CUBE_M / 2
ref_pc, n, nv, nt = fuse(gt_poses, "groundtruth")
results["groundtruth"] = {"frames_fused": n, "mesh_vertices": nv, "mesh_triangles": nt, "points_1cm": len(ref_pc.points),
                          "poses": f"ground truth at the {n} frames associated with {ref_key}"}
for key in M:
    est, _ = aligned_full_poses(key)
    pc, n, nv, nt = fuse(est, key)
    d_est = np.asarray(pc.compute_point_cloud_distance(ref_pc)); d_ref = np.asarray(ref_pc.compute_point_cloud_distance(pc))
    results[key] = {"label": M[key]["label"], "alignment": M[key]["primary_alignment"], "frames_fused": n,
                    "mesh_vertices": nv, "mesh_triangles": nt, "points_1cm": len(pc.points),
                    "accuracy_mean_m": float(d_est.mean()), "accuracy_median_m": float(np.median(d_est)),
                    "completeness_2cm": float((d_ref < 0.02).mean()), "outlier_share_5cm": float((d_est > 0.05).mean())}
    print(key, results[key])
json.dump({"voxel_m": CUBE_M / RES, "volume": f"uniform TSDF, {CUBE_M} m cube, {RES}^3", "depth_trunc_m": 3.0, "reference": "groundtruth", "methods": results},
          open(os.path.join(out, "fusion_metrics.json"), "w"), indent=1)
