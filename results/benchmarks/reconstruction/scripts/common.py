"""Shared helpers for the reconstruction benchmark (read-only use of traj_metrics)."""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
BENCH = os.path.join(REPO, "results", "benchmarks")
sys.path.insert(0, os.path.join(BENCH, "tum_freiburg1_xyz", "scripts"))
import traj_metrics as tm  # noqa: E402,F401


def read_tum(path):
    t, p, R = [], [], []
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            v = [float(x) for x in line.split()]
            t.append(v[0]); p.append(v[1:4]); R.append(tm.quat_to_R(*v[4:8]))
    return np.array(t), np.array(p), R


def associate(te, tg, tol):
    ie, ig = [], []
    for k, t in enumerate(te):
        j = int(np.argmin(np.abs(tg - t)))
        if abs(tg[j] - t) <= tol:
            ie.append(k); ig.append(j)
    return ie, ig


def read_ply(path):
    """Minimal PLY reader (ascii / binary_little_endian, vertex element only). Returns dict of arrays."""
    with open(path, "rb") as f:
        hdr = []
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            hdr.append(line)
            if line == "end_header":
                break
        fmt = [l for l in hdr if l.startswith("format")][0].split()[1]
        elems, cur = [], None
        for l in hdr:
            s = l.split()
            if s and s[0] == "element":
                cur = [s[1], int(s[2]), []]; elems.append(cur)
            elif s and s[0] == "property" and cur is not None:
                cur[2].append((s[-1], s[1:-1]))
        tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
                "char": "i1", "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4", "short": "<i2",
                "ushort": "<u2", "int64": "<i8", "uint64": "<u8"}
        name, n, props = elems[0]
        assert name == "vertex"
        if fmt == "ascii":
            rows = [f.readline().split() for _ in range(n)]
            arr = np.array(rows, dtype=float) if n else np.zeros((0, len(props)))
            return {p[0]: arr[:, i] for i, p in enumerate(props)}
        dt = np.dtype([(p[0], tmap[p[1][0]]) for p in props])
        data = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
        return {k: data[k].astype(float) for k in dt.names}


def xyz(d):
    return np.stack([d["x"], d["y"], d["z"]], 1)


def rgb(d):
    if "red" in d:
        return np.stack([d["red"], d["green"], d["blue"]], 1) / 255.0
    return None


def write_transform(path, s, R, t, comment):
    T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = t
    with open(path, "w") as f:
        f.write("# " + comment + "\n")
        for r in T:
            f.write(" ".join("%.12g" % v for v in r) + "\n")
    return T
