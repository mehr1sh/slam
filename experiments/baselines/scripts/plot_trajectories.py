#!/usr/bin/env python3
"""Figures from eval_trajectories.py output.  Usage: plot_trajectories.py <eval_dir> <fig_dir> [group] [prefix]
group: only methods whose methods.json "group" equals it; prefix: prepended to every figure file name.
Every figure plots the aligned trajectory of each method (primary alignment: SE(3) for metric methods,
Sim(3) for scale-free ones) against ground truth; nothing is smoothed or interpolated."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ev, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
M = json.load(open(os.path.join(ev, "metrics.json")))["methods"]
S = json.load(open(os.path.join(ev, "series.json")))
M = [m for m in M if m.get("status") == "evaluated"]
if len(sys.argv) > 3:
    M = [m for m in M if m.get("group") == sys.argv[3]]
PFX = sys.argv[4] if len(sys.argv) > 4 else ""
COL = {"ours_T0C": "#5dade2", "ours_T0_noise_noedge": "#5dade2", "ours_T0_noise": "#8e44ad", "ours_T0_dropout": "#16a085",
       "ours": "#1b6ca8", "orb_rgbd_noise": "#e74c3c", "orb_rgbd_dropout": "#f1948a", "orb_rgbd": "#c0392b",
       "orb_mono": "#e67e22", "colmap": "#27ae60"}
def col(k):
    if k in COL:
        return COL[k]
    for p, c in COL.items():
        if k.startswith(p):
            return c
    return "#7f8c8d"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "savefig.dpi": 160})
gt_key = max(S, key=lambda k: len(S[k]["t"]))
gt = np.array(S[gt_key]["gt"]); tgt = np.array(S[gt_key]["t"]); t0 = tgt[0]
def P(m):
    return np.array(S[m["key"]][m["primary_alignment"] + "_pos"])
def lab(m):
    return f"{m['label']} ({m['primary_alignment'].upper().replace('SE3','SE(3)').replace('SIM3','Sim(3)')})"

fig = plt.figure(figsize=(7, 6)); ax = fig.add_subplot(projection="3d")
ax.plot(*gt.T, "k-", lw=2, label="Ground truth")
for m in M:
    ax.plot(*P(m).T, "-", lw=1, color=col(m["key"]), label=lab(m))
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]"); ax.legend(fontsize=7)
ax.set_title("fr1_xyz: aligned trajectories (3D)"); fig.tight_layout(); fig.savefig(f"{out}/{PFX}traj_3d.png"); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
for ax, (a, b, n) in zip(axs, [(0, 1, "XY (top-down)"), (0, 2, "XZ"), (1, 2, "YZ")]):
    ax.plot(gt[:, a], gt[:, b], "k-", lw=2, label="Ground truth")
    for m in M:
        p = P(m); ax.plot(p[:, a], p[:, b], "-", lw=.9, color=col(m["key"]), label=lab(m))
    ax.set_xlabel("xyz"[a] + " [m]"); ax.set_ylabel("xyz"[b] + " [m]"); ax.set_title(n); ax.axis("equal")
axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{out}/{PFX}traj_projections.png"); plt.close(fig)

for kind, key, ylab, fn in (("pos", "_err", "position error [m]", "error_position.png"),
                            ("rot", "_rot_err", "orientation error [deg]", "error_orientation.png")):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for m in M:
        t = np.array(S[m["key"]]["t"]) - t0
        ax.plot(t, S[m["key"]][m["primary_alignment"] + key], lw=.9, color=col(m["key"]), label=lab(m))
    ax.set_xlabel("time since first frame [s]"); ax.set_ylabel(ylab); ax.legend(fontsize=7)
    ax.set_title(f"Per-frame {ylab.split(' [')[0]} after alignment"); fig.tight_layout(); fig.savefig(f"{out}/{PFX}{fn}"); plt.close(fig)

anch = [m for m in M if "anchored_err" in S[m["key"]]]
if anch:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for m in anch:
        t = np.array(S[m["key"]]["t"]) - t0
        ax.plot(t, S[m["key"]]["anchored_err"], lw=.9, color=col(m["key"]), label=m["label"])
    ax.set_xlabel("time since first frame [s]"); ax.set_ylabel("position error [m]"); ax.legend(fontsize=7)
    ax.set_title("Drift without alignment (first pose = ground truth; metric methods only)")
    fig.tight_layout(); fig.savefig(f"{out}/{PFX}error_anchored.png"); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
names = [m["label"] for m in M]; cs = [col(m["key"]) for m in M]
axs[0].barh(names, [m["ate_" + m["primary_alignment"]]["rmse_m"] * 100 for m in M], color=cs)
axs[0].set_xlabel("ATE RMSE [cm] (SE(3) metric / Sim(3) scale-free)")
axs[1].barh(names, [(m["rpe_1s"]["trans_rmse_m"] or 0) * 100 for m in M], color=cs); axs[1].set_xlabel("RPE trans. RMSE, Δ = 1 s [cm]")
axs[2].barh(names, [m["rpe_1s"]["rot_rmse_deg"] or 0 for m in M], color=cs); axs[2].set_xlabel("RPE rot. RMSE, Δ = 1 s [deg]")
for ax in axs[1:]:
    ax.set_yticklabels([])
fig.tight_layout(); fig.savefig(f"{out}/{PFX}metrics_bars.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 0.5 + 0.45 * len(M)))
for y, m in enumerate(M):
    t = np.array(S[m["key"]]["t"]) - t0
    ax.plot(t, np.full_like(t, y), "|", ms=8, color=col(m["key"]))
    for a, b, *_ in m["lost_intervals"]:
        ax.axvspan(a - t0, b - t0, ymin=(y + .1) / len(M), ymax=(y + .9) / len(M), color="red", alpha=.3)
ax.set_yticks(range(len(M))); ax.set_yticklabels([f"{m['label']} ({m['associated']}/{m.get('frames_in') or '?'})" for m in M])
ax.set_xlabel("time since first frame [s]"); ax.set_title("Input frames with an estimated pose (red: untracked input frames)")
fig.tight_layout(); fig.savefig(f"{out}/{PFX}coverage.png"); plt.close(fig)

rt = [m for m in M if m.get("runtime_s")]
if rt:
    fig, ax = plt.subplots(figsize=(7, 0.6 + 0.45 * len(rt)))
    ax.barh([m["label"] for m in rt], [1000 * m["runtime_s"] / (m.get("frames_in") or 1) for m in rt], color=[col(m["key"]) for m in rt])
    ax.set_xlabel("wall-clock time per input frame [ms] (whole run / frames)"); fig.tight_layout(); fig.savefig(f"{out}/{PFX}runtime.png"); plt.close(fig)
print("figures ->", out)
