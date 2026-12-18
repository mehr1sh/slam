#!/usr/bin/env python3
"""Odometry vs full SLAM vs ground truth (TUM fr1_xyz), both trajectories in the top-down panel.

Corrects final_figures.fig_odometry_drift, whose left panel never plotted the SLAM trajectory (code omission;
the data was loaded and used only in the right panel). Writes a NEW file; the original is left untouched.

Inputs (saved outputs, no estimator rerun):
  - interactive/data/scenes.js: per-frame raw poses of `vo` and `full` (positions rounded to 0.1 mm) and ground
    truth, written by build_interactive.py from the same runs as tum_ablations.csv.
  - trajectories/tum_{vo,full}_ate_per_frame.csv: per-frame errors saved by the ablation evaluator, used only as a
    cross-check that the re-derived errors match.
Alignment: SE(3) Umeyama (no scale), fitted separately per trajectory on the identical 788 frames with ground truth.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results/optimisation_audit")
OUT = os.path.join(RES, "visual_inspection/final_comparisons/odometry_vs_slam_vs_ground_truth.png")


def load_scenes():
    s = open(os.path.join(RES, "visual_inspection/interactive/data/scenes.js")).read()
    s = s[s.index("window.VI.scenes =") + len("window.VI.scenes ="):].strip().rstrip(";")
    return json.loads(s)["tum"]["methods"]


def rows(m):  # frame -> (t, position)
    return {int(r[0]): (float(r[1]), np.array(r[2:5], float)) for r in m["raw"]}


def umeyama_se3(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - md).T @ (src - ms))
    S = np.eye(3)
    S[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ S @ Vt
    return R, md - R @ ms


def main():
    m = load_scenes()
    gt, vo, full = rows(m["gt"]), rows(m["vo"]), rows(m["full"])
    frames = sorted(set(gt) & set(vo) & set(full))
    assert len(frames) == 788, len(frames)
    G = np.array([gt[f][1] for f in frames])
    t = np.array([gt[f][0] for f in frames]); t -= t[0]
    est, err = {}, {}
    for name, tr in (("vo", vo), ("full", full)):
        P = np.array([tr[f][1] for f in frames])
        R, tt = umeyama_se3(P, G)
        est[name] = P @ R.T + tt
        err[name] = 1e3 * np.linalg.norm(est[name] - G, axis=1)

    # cross-check against the evaluator's saved per-frame errors
    for name in ("vo", "full"):
        ref = np.loadtxt(os.path.join(RES, f"trajectories/tum_{name}_ate_per_frame.csv"), delimiter=",", skiprows=1)
        d = np.abs(ref[:, 1] - err[name])
        print(f"{name}: RMSE {np.sqrt(np.mean(err[name]**2)):.2f} mm (saved {np.sqrt(np.mean(ref[:,1]**2)):.2f}); "
              f"max |diff| per frame {d.max():.3f} mm; time diff {np.abs(ref[:,0]-t).max():.2e} s")

    col = {"gt": "#111111", "vo": "#0f766e", "full": "#2563eb"}
    lab = {"vo": "our frame-to-frame odometry (RGB-D)", "full": "our full SLAM (RGB-D)"}
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e7eb"})
    fig = plt.figure(figsize=(13.33, 7.5))
    ax = fig.add_axes([0.05, 0.13, 0.42, 0.76]); bx = fig.add_axes([0.55, 0.13, 0.42, 0.76])
    ax.plot(G[:, 0], G[:, 1], color=col["gt"], lw=2.6, label="ground truth (motion capture)", zorder=3)
    ax.plot(est["vo"][:, 0], est["vo"][:, 1], color=col["vo"], lw=1.3, ls="--", label=lab["vo"], zorder=2)
    ax.plot(est["full"][:, 0], est["full"][:, 1], color=col["full"], lw=1.5, label=lab["full"], zorder=4)
    ax.set_aspect("equal", "datalim"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Top-down camera path (all three, same frames)", loc="left")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=10.5)
    for name, ls in (("vo", "--"), ("full", "-")):
        bx.plot(t, err[name], color=col[name], lw=1.6, ls=ls,
                label=f"{lab[name]}: RMSE {np.sqrt(np.mean(err[name]**2)):.1f} mm")
    bx.set_xlabel("time [s]"); bx.set_ylabel("position error after alignment [mm]")
    bx.set_title("Per-frame position error after alignment", loc="left")
    bx.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=10.5)
    fig.suptitle("A persistent map keeps the trajectory on ground truth; odometry drifts", x=0.05, ha="left", fontsize=16, weight="bold")
    fig.text(0.01, 0.01, "TUM RGB-D fr1_xyz, the same 788 frames with ground truth (of 792) for all curves. Black = ground truth, "
             "teal dashed = odometry, blue solid = full SLAM. Each estimate SE(3) Umeyama-aligned to ground truth separately "
             "(rotation + translation, no scale). Single runs (seed 1), both RGB-D. Ground truth used only for alignment and scoring.",
             fontsize=9.5, color="#4b5563", wrap=True)
    if os.path.exists(OUT):
        sys.exit(f"refusing to overwrite {OUT}")
    fig.savefig(OUT, dpi=150)
    print(OUT)


if __name__ == "__main__":
    main()
