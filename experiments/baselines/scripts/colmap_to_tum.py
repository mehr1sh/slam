#!/usr/bin/env python3
"""COLMAP text model -> TUM trajectory (T_wc).  Usage: colmap_to_tum.py <sparse_txt_dir> <out.txt>
COLMAP images.txt stores, per registered image, QW QX QY QZ TX TY TZ with x_cam = R(q) X_world + t
(world -> camera). TUM needs camera -> world: R_wc = R^T, t_wc = -R^T t. Image names are '<t_rgb>.png'.
The trajectory is in COLMAP's arbitrary SfM frame and scale (scale-free; evaluate with Sim(3))."""
import os, sys
import numpy as np

def q2R(w, x, y, z):
    n = np.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def R2q(R):  # returns x y z w (robust branch selection)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2; return [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = [0, 0, 0, 0]; q[i] = s / 4; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s; return q

lines = [l for l in open(os.path.join(sys.argv[1], "images.txt")) if l.strip() and l[0] != "#"]
out = []
for l in lines[0::2]:  # every image uses two lines; the second holds its 2D points
    v = l.split()
    R = q2R(*map(float, v[1:5])); t = np.array(list(map(float, v[5:8])))
    Rwc, twc = R.T, -R.T @ t
    out.append((float(os.path.splitext(v[9])[0]), twc, R2q(Rwc)))
out.sort()
with open(sys.argv[2], "w") as f:
    f.write("# COLMAP registered images, T_wc (inverted from COLMAP world->camera), SfM frame, arbitrary scale\n")
    for ts, p, q in out:
        f.write(f"{ts:.6f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
print(len(out), "poses ->", sys.argv[2])
