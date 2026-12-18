#!/usr/bin/env python3
"""Build the optimisation-audit figures, CSVs and HTML dashboard from SLAM run directories.

Usage: make_dashboard.py RUNS_ROOT OUT_DIR [COLMAP_JSON]
  RUNS_ROOT/{tum,bunny}/<config>/ holds trajectory.txt, ba_log.csv, loops.csv, trajectory_states.csv,
  slam_summary.json, run.log.json (timed.py) and eval.json (evaluate_slam.py). COLMAP_JSON = fair_eval.py output.
Ground truth is read only here, after estimation, to score trajectories.
"""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "results/benchmarks/tum_freiburg1_xyz/scripts"))
import traj_metrics as tm  # noqa: E402

GT = {"tum": os.path.join(REPO, "results/benchmarks/tum_freiburg1_xyz/dataset/groundtruth_interp.txt"),
      "bunny": os.path.join(REPO, "data/synthetic_bunny/groundtruth.txt")}
ORDER = ["vo", "slam_noba_noloop", "slam_noba", "slam_noloop", "loop_detect_only", "loop_pgo_only",
         "loop_fusion_only", "loop_baafter_only", "ba_no_depth", "distortion", "full", "full_bil"]
LABEL = {"vo": "VO (frame-to-frame)", "slam_noba_noloop": "SLAM, no BA, no loop", "slam_noba": "SLAM, no BA",
         "slam_noloop": "SLAM, BA, no loop", "loop_detect_only": "loop: detect+verify only",
         "loop_pgo_only": "loop: + PGO only", "loop_fusion_only": "loop: + fusion only",
         "loop_baafter_only": "loop: + BA-after only", "ba_no_depth": "full, BA without depth residual",
         "distortion": "full + lens distortion", "full": "full (current defaults)",
         "full_bil": "full + bilinear landmark depth"}
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
BLUE, ORANGE, GREEN, RED = "#2563eb", "#ea580c", "#16a34a", "#dc2626"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110})


def read_traj(path):
    t, p, R = [], [], []
    for l in open(path):
        if l.startswith("#") or not l.strip():
            continue
        v = list(map(float, l.split()))
        t.append(v[0]); p.append(v[1:4]); R.append(tm.quat_to_R(*v[4:8]))
    return np.array(t), np.array(p), R


def associate(te, tg, tol):
    j = np.searchsorted(tg, te)
    out = []
    for i, x in enumerate(te):
        best = None
        for k in (j[i] - 1, j[i]):
            if 0 <= k < len(tg) and abs(tg[k] - x) <= tol and (best is None or abs(tg[k] - x) < abs(tg[best] - x)):
                best = k
        if best is not None:
            out.append((i, best))
    return out


def per_frame(run_dir, ds):
    te, pe, _ = read_traj(os.path.join(run_dir, "trajectory.txt"))
    tg, pg, _ = read_traj(GT[ds])
    pairs = associate(te, tg, 0.02 if ds == "tum" else 1e-3)
    ie, ig = zip(*pairs)
    _, err, _, aligned = tm.ate(pe[list(ie)], pg[list(ig)], "se3")
    return te[list(ie)] - te[0], err, aligned, pg[list(ig)]


def csv_rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def summarise(run_dir, name):
    ev = json.load(open(os.path.join(run_dir, "eval.json")))["runs"][name] if os.path.exists(
        os.path.join(run_dir, "eval.json")) else None
    if ev is None:
        return None
    m = ev["metrics"]
    st = ev.get("slam_stats", {}) or {}
    ba = csv_rows(os.path.join(run_dir, "ba_log.csv"))
    its = np.array([int(r["iterations"]) for r in ba]) if ba else np.array([])
    cap = 15
    timing = json.load(open(os.path.join(run_dir, "run.log.json"))) if os.path.exists(
        os.path.join(run_dir, "run.log.json")) else {}
    na = "N/A"
    return {
        "config": name, "label": LABEL.get(name, name),
        "ate_se3_mm": round(1e3 * m["ate_se3_m"]["rmse"], 2),
        "ate_sim3_mm": round(1e3 * m["ate_sim3_m_diagnostic"]["rmse"], 2),
        "sim3_scale": round(m["ate_sim3_m_diagnostic"]["scale"], 4),
        "rot_rmse_deg": round(m["rotation_error_after_se3_deg"]["rmse"], 3),
        "rpe1s_t_mm": round(1e3 * m["rpe_1s"]["trans_m"]["rmse"], 2) if m.get("rpe_1s") else na,
        "rpe1s_r_deg": round(m["rpe_1s"]["rot_deg"]["rmse"], 3) if m.get("rpe_1s") else na,
        "frames_with_gt": m["frames_with_gt"], "tracked": st.get("tracked", na), "lost": st.get("lost", na),
        "keyframes": st.get("keyframes", na), "landmarks": st.get("landmarks", na),
        "loops_accepted": st.get("loops_accepted", na), "loop_candidates": st.get("loop_candidates", na),
        "ba_calls": len(ba) if ba else na,
        "ba_iter_mean": round(float(its.mean()), 2) if its.size else na,
        "ba_iter_median": float(np.median(its)) if its.size else na,
        "ba_pct_at_cap": round(100.0 * float((its >= cap).mean()), 1) if its.size else na,
        "ba_chi2_depth_per_res_initial": round(float(np.median([float(r["initial_chi2_depth"]) / max(1, int(r["initial_n_depth"])) for r in ba])), 2) if ba and "initial_chi2_depth" in ba[0] else na,
        "ba_chi2_depth_per_res_final": round(float(np.median([float(r["final_chi2_depth"]) / max(1, int(r["final_n_depth"])) for r in ba])), 2) if ba and "final_chi2_depth" in ba[0] else na,
        "ba_chi2_px_per_obs_final": round(float(np.median([float(r["final_chi2_px"]) / max(1, int(r["observations"])) for r in ba])), 3) if ba and "final_chi2_px" in ba[0] else na,
        "wall_s": round(timing.get("wall_s", float("nan")), 1) if timing else na,
        "peak_rss_mb": round(timing.get("peak_rss_mb", float("nan")), 1) if timing else na,
    }


def bar(ax, rows, key, title, colour):
    rows = [r for r in rows if isinstance(r[key], (int, float))]
    ax.barh([r["label"] for r in rows], [r[key] for r in rows], color=[
        ORANGE if r["config"] == "full" else colour for r in rows])
    for i, r in enumerate(rows):
        ax.text(r[key], i, f" {r[key]:.2f}", va="center", fontsize=8, color=INK)
    ax.invert_yaxis(); ax.set_title(title, loc="left", color=INK); ax.grid(axis="y", visible=False)


def main(root, out, colmap_json=None):
    for sub in ("tum", "bunny", "ablations", "trajectories", "residuals", "convergence", "comparisons"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    tables = {}
    for ds in ("tum", "bunny"):
        names = [n for n in ORDER if os.path.isdir(os.path.join(root, ds, n))]
        rows = [r for r in (summarise(os.path.join(root, ds, n), n) for n in names) if r]
        tables[ds] = rows
        with open(os.path.join(out, "ablations", f"{ds}_ablations.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        fig, axs = plt.subplots(1, 3, figsize=(15, 0.42 * len(rows) + 1.2), sharey=True)
        bar(axs[0], rows, "ate_se3_mm", "ATE SE(3) RMSE [mm]", BLUE)
        bar(axs[1], rows, "rot_rmse_deg", "Rotation RMSE [deg]", BLUE)
        bar(axs[2], rows, "rpe1s_t_mm", "RPE 1 s translation [mm]", BLUE)
        fig.suptitle(f"{ds.upper()} ablations (orange = current defaults)", x=0.01, ha="left", color=INK)
        fig.tight_layout(); fig.savefig(os.path.join(out, "ablations", f"{ds}_ablations.png")); plt.close(fig)

        # trajectories + error over time for the key configurations
        key = [n for n in ("vo", "slam_noloop", "full", "full_bil") if n in names]
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
        cols = {"vo": MUTED, "slam_noloop": RED, "full": BLUE, "full_bil": GREEN}
        gt_drawn = False
        for n in key:
            t, err, al, gp = per_frame(os.path.join(root, ds, n), ds)
            if not gt_drawn:
                axs[0].plot(gp[:, 0], gp[:, 1], color=INK, lw=2.2, label="ground truth"); gt_drawn = True
            axs[0].plot(al[:, 0], al[:, 1], color=cols[n], lw=1.1, label=LABEL[n])
            axs[1].plot(t, 1e3 * err, color=cols[n], lw=1.1, label=LABEL[n])
            np.savetxt(os.path.join(out, "trajectories", f"{ds}_{n}_ate_per_frame.csv"),
                       np.c_[t, 1e3 * err], delimiter=",", header="t_s,ate_se3_mm", comments="")
        axs[0].set_title("Trajectory, x-y (SE(3)-aligned)", loc="left"); axs[0].set_aspect("equal", "datalim")
        axs[0].set_xlabel("x [m]"); axs[0].set_ylabel("y [m]"); axs[0].legend(fontsize=7, frameon=False)
        axs[1].set_title("ATE per frame [mm]", loc="left"); axs[1].set_xlabel("time [s]" if ds == "tum" else "frame")
        fig.tight_layout(); fig.savefig(os.path.join(out, "trajectories", f"{ds}_trajectories.png")); plt.close(fig)

        # error distributions
        fig, ax = plt.subplots(figsize=(7, 3.6))
        data = [1e3 * per_frame(os.path.join(root, ds, n), ds)[1] for n in names]
        ax.boxplot(data, orientation="horizontal", tick_labels=[LABEL[n] for n in names], showfliers=False)
        ax.invert_yaxis(); ax.set_title(f"{ds.upper()} ATE distribution [mm]", loc="left")
        fig.tight_layout(); fig.savefig(os.path.join(out, ds, f"{ds}_ate_distribution.png")); plt.close(fig)

        # BA convergence and residuals
        conv = [n for n in ("slam_noloop", "full", "full_bil", "ba_no_depth") if n in names]
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
        for n in conv:
            ba = csv_rows(os.path.join(root, ds, n, "ba_log.csv"))
            if not ba:
                continue
            its = [int(r["iterations"]) for r in ba]
            axs[0].hist(its, bins=np.arange(0.5, 16.5), histtype="step", lw=1.5, label=LABEL[n])
            if "initial_chi2_depth" in ba[0]:
                i0 = [float(r["initial_chi2_depth"]) / max(1, int(r["initial_n_depth"])) for r in ba if int(r["initial_n_depth"]) > 0]
                i1 = [float(r["final_chi2_depth"]) / max(1, int(r["final_n_depth"])) for r in ba if int(r["final_n_depth"]) > 0]
                axs[1].plot(i0, lw=1, label=LABEL[n] + " initial"); axs[1].plot(i1, lw=1, ls="--", label=LABEL[n] + " final")
            axs[2].plot([float(r["final_rms_px"]) for r in ba], lw=1, label=LABEL[n])
        axs[0].set_title("BA iterations per call (cap 15)", loc="left"); axs[0].legend(fontsize=7, frameon=False)
        axs[1].set_title("BA depth χ² per residual (initial / final)", loc="left"); axs[1].set_yscale("log")
        axs[1].set_xlabel("BA call"); axs[1].legend(fontsize=6, frameon=False)
        axs[2].set_title("BA final reprojection RMS [px]", loc="left"); axs[2].set_xlabel("BA call")
        fig.tight_layout(); fig.savefig(os.path.join(out, "convergence", f"{ds}_ba_convergence.png")); plt.close(fig)

        # loops and pose uncertainty
        if "full" in names:
            fig, axs = plt.subplots(1, 2, figsize=(13, 3.6))
            lp = csv_rows(os.path.join(root, ds, "full", "loops.csv"))
            acc = [r for r in lp if r["accepted"] == "1"]; rej = [r for r in lp if r["accepted"] != "1"]
            axs[0].scatter([int(r["query"]) for r in rej], [int(r["candidate"]) for r in rej], s=8, color=MUTED, label=f"rejected ({len(rej)})")
            axs[0].scatter([int(r["query"]) for r in acc], [int(r["candidate"]) for r in acc], s=12, color=BLUE, label=f"accepted ({len(acc)})")
            axs[0].set_title("Loop candidates: query vs candidate keyframe", loc="left"); axs[0].legend(fontsize=7, frameon=False)
            stt = csv_rows(os.path.join(root, ds, "full", "trajectory_states.csv"))
            if stt and "pose_std_t_mm" in stt[0]:
                axs[1].plot([int(r["frame"]) for r in stt], [float(r["pose_std_t_mm"]) for r in stt], lw=0.8, color=BLUE)
                axs[1].set_title("Predicted PnP pose σ (translation, worst direction) [mm]", loc="left"); axs[1].set_xlabel("frame")
            fig.tight_layout(); fig.savefig(os.path.join(out, ds, f"{ds}_loops_uncertainty.png")); plt.close(fig)

    if colmap_json and os.path.exists(colmap_json):
        cj = json.load(open(colmap_json))
        with open(os.path.join(out, "comparisons", "colmap_vs_slam.csv"), "w", newline="") as f:
            keys = ["frames", "ate_se3_mm", "ate_sim3_mm", "sim3_scale", "rot_rmse_deg", "rpe1s_t_mm", "rpe1s_r_deg"]
            w = csv.writer(f); w.writerow(["system"] + keys + ["sim3_diff_vs_colmapA_ci95_mm"])
            for k, v in cj.items():
                row = [k] + [("N/A (monocular, scale-free)" if kk == "ate_se3_mm" and k.startswith("colmap") else round(v[kk], 3)) for kk in keys]
                ci = v.get("vs_colmapA_rmse_diff_ci95_mm")
                w.writerow(row + ([f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"] if ci else ["reference"]))
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(cj) + 1))
        names = list(cj.keys()); vals = [cj[k]["ate_sim3_mm"] for k in names]
        ax.barh(names, vals, color=[MUTED if k.startswith("colmap") else BLUE for k in names])
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
        ax.invert_yaxis(); ax.set_title("TUM fr1_xyz, 788 common frames: ATE Sim(3) RMSE [mm] (grey = COLMAP, RGB only)", loc="left")
        ax.grid(axis="y", visible=False); fig.tight_layout(); fig.savefig(os.path.join(out, "comparisons", "colmap_vs_slam.png")); plt.close(fig)

    write_html(out, tables)


def write_html(out, tables):
    def table(rows):
        keys = list(rows[0].keys())
        h = "<table><thead><tr>" + "".join(f"<th>{k}</th>" for k in keys) + "</tr></thead><tbody>"
        for r in rows:
            h += f"<tr class='{'cur' if r['config'] == 'full' else ''}'>" + "".join(f"<td>{r[k]}</td>" for k in keys) + "</tr>"
        return h + "</tbody></table>"
    imgs = {
        "TUM": ["ablations/tum_ablations.png", "trajectories/tum_trajectories.png", "tum/tum_ate_distribution.png",
                "convergence/tum_ba_convergence.png", "tum/tum_loops_uncertainty.png"],
        "Bunny": ["ablations/bunny_ablations.png", "trajectories/bunny_trajectories.png", "bunny/bunny_ate_distribution.png",
                  "convergence/bunny_ba_convergence.png", "bunny/bunny_loops_uncertainty.png"],
        "COLMAP": ["comparisons/colmap_vs_slam.png"],
    }
    ba = {ds: {r["config"]: r for r in rows} for ds, rows in tables.items()}
    ba_json = json.dumps(ba)
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Optimisation audit dashboard</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;color:#1f2328;max-width:1400px;margin:24px auto;padding:0 16px}}
h1{{font-size:22px}}nav button{{margin-right:6px;padding:6px 12px;border:1px solid #d0d7de;background:#fff;border-radius:6px;cursor:pointer}}
nav button.on{{background:#1f2328;color:#fff}}section{{display:none}}section.on{{display:block}}img{{max-width:100%;margin:10px 0;border:1px solid #eee}}
table{{border-collapse:collapse;font-size:12px;margin:10px 0;display:block;overflow-x:auto}}td,th{{border-bottom:1px solid #eee;padding:3px 7px;text-align:right;white-space:nowrap}}
th{{position:sticky;top:0;background:#fafafa}}tr.cur{{background:#fff7ed}}.ba{{display:flex;gap:16px;align-items:center;margin:12px 0}}
.card{{border:1px solid #d0d7de;border-radius:8px;padding:10px 14px;min-width:260px}}.card b{{font-size:18px}}</style></head><body>
<h1>SLAM optimisation audit: TUM fr1_xyz and synthetic Bunny</h1>
<p>One configuration change per run; N/A = metric not meaningful for that configuration. Runtimes were measured while COLMAP ran
on the same machine (shared load) and are indicative only. Single sequence per dataset: differences are evidence, not proof.</p>
<nav>{''.join(f'<button data-t="{k}">{k}</button>' for k in list(imgs) + ['Before/after'])}</nav>
{''.join(f'<section id="{k}">' + (table(tables[k.lower()]) if k.lower() in tables else '') + ''.join(f'<img src="{p}" alt="{p}">' for p in v) + '</section>' for k, v in imgs.items())}
<section id="Before/after"><p>Pick a dataset and two configurations to compare.</p>
<div class="ba"><select id="ds"><option>tum</option><option>bunny</option></select>
<select id="a"></select> → <select id="b"></select></div><div id="cmp"></div></section>
<script>
const D={ba_json};
const q=s=>document.querySelector(s);
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{{document.querySelectorAll('nav button,section').forEach(e=>e.classList.remove('on'));b.classList.add('on');document.getElementById(b.dataset.t).classList.add('on')}});
document.querySelector('nav button').click();
function fill(){{const ks=Object.keys(D[q('#ds').value]);for(const id of ['#a','#b']){{q(id).innerHTML=ks.map(k=>`<option>${{k}}</option>`).join('')}}
q('#a').value=ks.includes('full')?'full':ks[0];q('#b').value=ks.includes('full_bil')?'full_bil':ks[ks.length-1];cmp()}}
function cmp(){{const A=D[q('#ds').value][q('#a').value],B=D[q('#ds').value][q('#b').value];let h='<table><tr><th>metric</th><th>'+A.config+'</th><th>'+B.config+'</th><th>Δ</th></tr>';
for(const k in A){{if(k=='config'||k=='label')continue;const d=(typeof A[k]=='number'&&typeof B[k]=='number')?(B[k]-A[k]).toFixed(3):'N/A';h+=`<tr><td>${{k}}</td><td>${{A[k]}}</td><td>${{B[k]}}</td><td>${{d}}</td></tr>`}}q('#cmp').innerHTML=h+'</table>'}}
q('#ds').onchange=fill;q('#a').onchange=cmp;q('#b').onchange=cmp;fill();
</script></body></html>"""
    open(os.path.join(out, "dashboard.html"), "w").write(html)


if __name__ == "__main__":
    main(*sys.argv[1:])
