#!/usr/bin/env python3
"""Figures for the Evaluation page, generated ONLY from completed result files (no estimator is run).

  tum_multisequence.png  <- results/multi_dataset_evaluation/summary/per_sequence.csv (3 seeds per config; mean,
                            min-max bars; ATE Sim(3) over every ground-truth frame, lost frames at their held pose)
Writes site/assets/img/ and prints every plotted number with its source.
Usage: python3 site/tools/make_eval_figures.py
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "site" / "assets" / "img"
SRC = REPO / "results/multi_dataset_evaluation/summary/per_sequence.csv"
SEQ = [("tum_fr1_xyz", "fr1_xyz\n(development)"), ("tum_fr2_xyz", "fr2_xyz"),
       ("tum_fr3_long_office_household", "fr3_long_office\n_household"), ("tum_fr1_desk", "fr1_desk"),
       ("tum_fr1_room", "fr1_room")]
rows = {(r["sequence"], r["config"]): r for r in csv.DictReader(open(SRC))}
f = lambda r, k: float(r[k])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
x = range(len(SEQ)); w = 0.38
for off, cfg, col, lab in ((-w / 2, "odometry", "#8d99ae", "Frame-to-frame RGB-D odometry"),
                           (w / 2, "slam_full", "#1d3557", "Full RGB-D SLAM")):
    m = [f(rows[(s, cfg)], "ate_sim3_mm_mean") for s, _ in SEQ]
    lo = [m[i] - f(rows[(s, cfg)], "ate_sim3_mm_min") for i, (s, _) in enumerate(SEQ)]
    hi = [f(rows[(s, cfg)], "ate_sim3_mm_max") - m[i] for i, (s, _) in enumerate(SEQ)]
    b = ax[0].bar([i + off for i in x], m, w, yerr=[lo, hi], color=col, label=lab, capsize=3)
    for i, v in enumerate(m):
        ax[0].text(i + off, v * 1.12, f"{v:.1f}", ha="center", fontsize=7.5)
        print(f"{SEQ[i][0]} {cfg} ATE Sim3 mean {v:.2f} mm [{v-lo[i]:.2f}, {v+hi[i]:.2f}]")
ax[0].set_yscale("log"); ax[0].set_ylabel("ATE RMSE, Sim(3) alignment [mm] (log scale)")
ax[0].set_xticks(list(x)); ax[0].set_xticklabels([l for _, l in SEQ], fontsize=8)
ax[0].legend(fontsize=8, loc="upper left"); ax[0].set_ylim(3, 3000)
ax[0].set_title("ATE over every ground-truth frame (lost frames at their held pose)", fontsize=9)
cov = [100 * f(rows[(s, "slam_full")], "tracking_coverage_mean") for s, _ in SEQ]
ax[1].bar(list(x), cov, 0.6, color=["#2a9d8f" if c > 99 else "#e63946" for c in cov])
for i, c in enumerate(cov):
    ax[1].text(i, c + 1.5, f"{c:.1f}%", ha="center", fontsize=8)
    print(f"{SEQ[i][0]} slam_full coverage mean {c:.2f}%")
ax[1].set_ylim(0, 110); ax[1].set_ylabel("Frames tracked by full SLAM [%]")
ax[1].set_xticks(list(x)); ax[1].set_xticklabels([l for _, l in SEQ], fontsize=8)
ax[1].set_title("Tracking coverage (mean of 3 seeds)", fontsize=9)
fig.suptitle("TUM RGB-D, 3 seeds per configuration: mean, bars = min–max over seeds", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "tum_multisequence.png", dpi=130)
for s, _ in SEQ:
    r = rows[(s, "slam_full")]
    print(s, "slam_full tracked-only Sim3", r["ate_sim3_mm_tracked_mean"], "SE3", r["ate_se3_mm_mean"],
          "RPE", r["rpe1s_t_mm_mean"], "failed_frames", r["failed_frames_mean"])
