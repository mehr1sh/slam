#!/usr/bin/env python3
"""Offline fr1_room error plots. Usage: plot_fr1_room.py <out.png> <label>=<trajectory>[@<log>] ...

Per frame (global SE(3) alignment, as in the ATE): position error (mm) and orientation error (deg).
Also the alignment-free drift from the first frame, |(G_0^-1 G_k)^-1 (P_0^-1 P_k)|, for where drift grows.
Loop closures (from the optional run log) are marked on the time axis.
"""
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import evaluate as ev

gt = ev.gt_of('fr1_room')
fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
colors = ['#8a8a8a', '#1f6fb4', '#d1495b']
for n, spec in enumerate(sys.argv[2:]):
    label, rest = spec.split('=', 1)
    path, log = (rest.split('@') + [None])[:2]
    est = ev.read_poses(path)
    _, _, pairs, R, t = ev.ate(est, gt)
    frames = {s: k for k, s in enumerate(sorted(est))}
    f = np.array([frames[a] for a, _ in pairs])
    pos = [1000 * np.linalg.norm(R @ est[a][:3, 3] + t.ravel() - gt[b][:3, 3]) for a, b in pairs]
    rot = [ev.angle_deg((R @ est[a][:3, :3]).T @ gt[b][:3, :3]) for a, b in pairs]
    a0, b0 = pairs[0]
    drift = [1000 * np.linalg.norm((np.linalg.inv(np.linalg.inv(gt[b0]) @ gt[b]) @ (np.linalg.inv(est[a0]) @ est[a]))[:3, 3])
             for a, b in pairs]
    c = colors[n % len(colors)]
    axes[0].plot(f, pos, color=c, lw=1.2, label=label)
    axes[1].plot(f, rot, color=c, lw=1.2, label=label)
    axes[2].plot(f, drift, color=c, lw=1.2, label=label)
    if log:
        loops = [int(m.group(1)) for l in open(log) if (m := re.match(r'frame (\d+): loop closed', l))]
        for ax in axes:
            ax.vlines(loops, 0, 1, transform=ax.get_xaxis_transform(), color=c, lw=0.6, alpha=0.35)
axes[0].set_ylabel('position error (mm)')
axes[1].set_ylabel('orientation error (deg)')
axes[2].set_ylabel('drift from frame 0 (mm)')
axes[2].set_xlabel('frame (vertical lines: accepted loop closures)')
axes[0].set_title('fr1_room: per-frame error after one global SE(3) alignment')
for ax in axes:
    ax.grid(alpha=0.25)
    ax.legend(loc='upper left', frameon=False)
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=120)
