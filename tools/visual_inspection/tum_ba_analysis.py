#!/usr/bin/env python3
"""Why is BA inconclusive on TUM fr1_xyz? Metrics, CSVs and figures from saved, traced SLAM runs.

Usage: tum_ba_analysis.py RUNS_DIR OUT_DIR
  RUNS_DIR/{noba_noloop,noloop,noba,full}/          scratch_pipeline --mode slam runs with --trace-dir trace/
        noba_noloop = --no-ba --no-loop-closure     noloop = --no-loop-closure
        noba        = --no-ba                       full   = defaults
      all: same binary, frames.csv (792 frames), intrinsics 517.3,516.5,318.6,255.3 (no distortion model), depth/5000,
      default RANSAC seed (no --seed), i.e. the invocation of results/optimisation_audit/ablations/tum_ablations.csv.
  RUNS_DIR/{noba_noloop,noloop}_s{2,3}/              same with --seed 2 / 3 (no trace)

Visualisation and evaluation only; nothing is re-estimated. Ground truth (frames.csv gt_*) is used only for alignment,
scoring and the timing-offset diagnostic, never as an input to anything that is plotted as an estimate.
"""
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from render_tum import gt_poses, traj_by_frame  # noqa: E402

plt.rcParams.update({"font.size": 10, "savefig.bbox": "tight"})
K = C.K_TUM
CFG = ["noba_noloop", "noloop", "noba", "full"]
NAME = {"noba_noloop": "No BA, no loop", "noloop": "BA, no loop", "noba": "No BA, loops", "full": "Full SLAM (BA + loops)"}
COL = {"noba_noloop": "#f08c00", "noloop": "#e03131", "noba": "#9c36b5", "full": "#1971c2", "gt": "#111111"}
LS = {"noba_noloop": "-", "noloop": "-", "noba": "--", "full": "--"}
# BA depth noise model, defaults of BundleAdjustmentOptions (kKinectAxial + gradient term, sigma_px = 1)
KA, KB, KZ0, SPX = 0.0012, 0.0019, 0.4, 1.0
DEPTH_SCALE = 5000.0


def sigma_z(z, grad):
    s = KA + KB * (z - KZ0) ** 2
    return np.where(np.isfinite(grad) & (grad >= 0), np.hypot(s, SPX * np.nan_to_num(grad)), s)


def save(fig, path, dpi=170):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(path))


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


_DEPTH = {}


def depth_img(frames, f):
    if f not in _DEPTH:
        _DEPTH[f] = np.asarray(Image.open(frames[f]["depth"]), dtype=np.float64)
    return _DEPTH[f]


def grad_at(D, x, y):
    """|grad Z| [m/px] exactly as detail::SampleKeypointDepth (central differences at the truncated pixel)."""
    xi, yi = int(x), int(y)
    if xi < 1 or yi < 1 or xi + 1 >= D.shape[1] or yi + 1 >= D.shape[0]:
        return np.nan
    zl, zr, zu, zd = D[yi, xi - 1], D[yi, xi + 1], D[yi - 1, xi], D[yi + 1, xi]
    if min(zl, zr, zu, zd) <= 0:
        return np.nan
    return 0.5 * np.hypot(zr - zl, zd - zu) / DEPTH_SCALE


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def umeyama(A, B, scale=False):
    s, R, t = C.umeyama_align(list(A), list(B), scale)
    return s, R, t


# ------------------------------------------------------------------ Part 2: trajectories
def part_trajectories(runs, out, frames, gt):
    T = {c: traj_by_frame(os.path.join(runs, c, "trajectory.txt"), frames) for c in CFG}
    common = sorted(set(gt).intersection(*[set(T[c]) for c in CFG]))
    G = np.array([gt[f][1] for f in common])
    res, aligned = {}, {}
    for c in CFG:
        E = np.array([T[c][f][1] for f in common])
        for sc in (False, True):
            s, R, t = umeyama(E, G, sc)
            A = s * E @ R.T + t
            err = np.linalg.norm(A - G, axis=1)
            key = "sim3" if sc else "se3"
            res.setdefault(c, {})[key] = {"ate_mm": 1e3 * float(np.sqrt((err ** 2).mean())), "scale": float(s),
                                           "median_mm": 1e3 * float(np.median(err)), "max_mm": 1e3 * float(err.max())}
            aligned[(c, key)] = (A, err)
    # seeds
    seeds = {}
    for c in ("noba_noloop", "noloop"):
        for tag, d in (("default", c), ("2", f"{c}_s2"), ("3", f"{c}_s3")):
            p = os.path.join(runs, d, "trajectory.txt")
            if not os.path.exists(p):
                continue
            Tr = traj_by_frame(p, frames)
            ks = [f for f in common if f in Tr]
            E = np.array([Tr[f][1] for f in ks]); Gs = np.array([gt[f][1] for f in ks])
            s, R, t = umeyama(E, Gs, False)
            seeds.setdefault(c, {})[tag] = 1e3 * float(np.sqrt(((E @ R.T + t - Gs) ** 2).sum(1).mean()))
    rows = [[c, f, *[f"{1e3 * aligned[(c, k)][1][i]:.3f}" for k in ("se3", "sim3")]] for c in CFG for i, f in enumerate(common)]
    write_csv(os.path.join(out, "data", "trajectory_errors.csv"), ["config", "frame", "err_se3_mm", "err_sim3_mm"], rows)

    for key in ("se3", "sim3"):
        fig = plt.figure(figsize=(20, 10.5))
        gs = fig.add_gridspec(2, 4, hspace=0.25, wspace=0.22)
        lo = np.min([aligned[(c, key)][0].min(0) for c in CFG] + [G.min(0)], axis=0) - 0.02
        hi = np.max([aligned[(c, key)][0].max(0) for c in CFG] + [G.max(0)], axis=0) + 0.02
        for j, c in enumerate(CFG):
            A, err = aligned[(c, key)]
            for i, (a, b, la, lb) in enumerate(((0, 1, "x [m]", "y [m]"), (0, 2, "x [m]", "z [m]"))):
                ax = fig.add_subplot(gs[i, j])
                ax.plot(G[:, a], G[:, b], color=COL["gt"], lw=1.2, label="ground truth (mocap)")
                ax.plot(A[:, a], A[:, b], color=COL[c], lw=1.0, alpha=0.9, label=f"{NAME[c]} (RGB-D estimate)")
                ax.set_xlim(lo[a], hi[a]); ax.set_ylim(lo[b], hi[b]); ax.set_aspect("equal"); ax.grid(alpha=0.3)
                ax.set_xlabel(la); ax.set_ylabel(lb)
                if i == 0:
                    r = res[c][key]
                    ax.set_title(f"{NAME[c]}\nATE {r['ate_mm']:.1f} mm" + (f", scale {r['scale']:.3f}" if key == "sim3" else ""),
                                 fontsize=11)
                    ax.legend(fontsize=7, loc="lower left")
        fig.suptitle(f"TUM fr1_xyz: estimated vs ground-truth camera path, {key.upper()} alignment, {len(common)} frames, identical axes",
                     fontsize=15, y=0.97)
        fig.text(0.5, 0.925, "Top row: top-down (x-y). Bottom row: side view (x-z). Each run is aligned to GT with its own "
                 f"{'SE(3)' if key == 'se3' else 'Sim(3)'} Umeyama fit over the same frames. Default seed: single runs.",
                 ha="center", fontsize=9, color="#495057")
        save(fig, os.path.join(out, "trajectories", f"tum_trajectories_{key}.png"))

    # frame-by-frame: error curves + RGB at the frames where BA / no-BA (no loop) diverge most
    eb = aligned[("noloop", "se3")][1]; en = aligned[("noba_noloop", "se3")][1]
    diff = eb - en
    sm = np.convolve(diff, np.ones(15) / 15, mode="same")
    picks = sorted({int(np.argmax(sm)), int(np.argmin(sm)), int(np.argmax(np.abs(np.gradient(sm))))})
    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(3, len(picks), height_ratios=[1.1, 0.8, 1.2], hspace=0.35)
    ax = fig.add_subplot(gs[0, :])
    for c in CFG:
        ax.plot(common, 1e3 * aligned[(c, "se3")][1], color=COL[c], ls=LS[c], lw=1.2, label=f"{NAME[c]} (ATE {res[c]['se3']['ate_mm']:.1f} mm)")
    for p in picks:
        ax.axvline(common[p], color="k", lw=0.6, ls=":")
    ax.set_ylabel("position error after SE(3) alignment [mm]"); ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=4)
    ax.set_xlim(common[0], common[-1])
    ax = fig.add_subplot(gs[1, :])
    ax.plot(common, 1e3 * diff, color="#495057", lw=0.8, label="BA - no BA (no loop), per frame")
    ax.plot(common, 1e3 * sm, color="k", lw=1.5, label="15-frame mean")
    ax.axhline(0, color="k", lw=0.5); ax.grid(alpha=0.3); ax.legend(fontsize=8); ax.set_xlim(common[0], common[-1])
    ax.set_ylabel("error difference [mm]"); ax.set_xlabel("frame")
    for j, p in enumerate(picks):
        f = common[p]
        ax = fig.add_subplot(gs[2, j])
        ax.imshow(Image.open(frames[f]["rgb"])); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"frame {f}: BA {1e3 * eb[p]:.0f} mm, no BA {1e3 * en[p]:.0f} mm", fontsize=10)
    fig.suptitle("Where the BA and no-BA trajectories (both without loop closure) diverge", fontsize=15, y=0.95)
    save(fig, os.path.join(out, "trajectories", "tum_frame_by_frame_divergence.png"))

    # 3D
    fig = plt.figure(figsize=(18, 8))
    for j, key in enumerate(("se3", "sim3")):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        ax.plot(*G.T, color=COL["gt"], lw=1.6, label="ground truth")
        for c in CFG:
            ax.plot(*aligned[(c, key)][0].T, color=COL[c], ls=LS[c], lw=0.9, label=f"{NAME[c]} {res[c][key]['ate_mm']:.1f} mm")
        ax.view_init(elev=25, azim=-60); ax.set_box_aspect(np.ptp(G, 0) + 0.05)
        ax.set_title(f"{key.upper()} alignment", fontsize=12); ax.legend(fontsize=8, loc="upper left")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    fig.suptitle("TUM fr1_xyz trajectories in 3-D (same viewpoint for both alignments)", fontsize=14)
    save(fig, os.path.join(out, "trajectories", "tum_trajectories_3d.png"))
    return res, seeds, common


# ------------------------------------------------------------------ BA events
def ba_events(trace):
    st = trace.stages
    ev = []
    for a, b in zip(st, st[1:]):
        if a["stage"] in ("ba_before", "final_ba_before") and b["stage"] == a["stage"].replace("before", "after"):
            ev.append((int(a["id"]), int(b["id"]), [int(x) for x in a["window"].split(";")], a["stage"].startswith("final")))
    return ev


def residuals_state(kfs, lms, obs, kps, frames, sel_kf=None):
    """Per observation (lm, kf, kp, frame, u, v, reproj_px, du, dv, z_c, z_meas, dz, sigma, grad)."""
    out = []
    for l, kf, kp in obs:
        if l not in lms or kf not in kfs or (sel_kf is not None and kf not in sel_kf):
            continue
        fr = kfs[kf][0]
        if fr not in kps:
            continue
        x, y, zm = kps[fr][kp, 1], kps[fr][kp, 2], kps[fr][kp, 5]
        uv, z = C.project(K, kfs[kf][2], kfs[kf][3], lms[l][0][None])
        if z[0] <= 0:
            continue
        du, dv = uv[0, 0] - x, uv[0, 1] - y
        g = grad_at(depth_img(frames, fr), x, y) if zm > 0 else np.nan
        sz = float(sigma_z(zm, g)) if zm > 0 else np.nan
        out.append((l, kf, kp, fr, x, y, float(np.hypot(du, dv)), du, dv, z[0], zm, z[0] - zm if zm > 0 else np.nan, sz, g))
    return out


def window_rpe(kfs, win, gt):
    """Alignment-free: RMS relative translation error [mm] and rotation error [deg] between consecutive window keyframes."""
    ws = sorted([k for k in win if k in kfs and kfs[k][0] in gt], key=lambda k: kfs[k][0])
    et, er = [], []
    for a, b in zip(ws, ws[1:]):
        Ra, ta = kfs[a][2], kfs[a][3]; Rb, tb = kfs[b][2], kfs[b][3]
        Ga, ga = gt[kfs[a][0]]; Gb, gb = gt[kfs[b][0]]
        rel_e = (Ra.T @ Rb, Ra.T @ (tb - ta)); rel_g = (Ga.T @ Gb, Ga.T @ (gb - ga))
        et.append(np.linalg.norm(rel_e[1] - rel_g[1])); er.append(rot_deg(rel_g[0].T @ rel_e[0]))
    if not et:
        return np.nan, np.nan
    return 1e3 * float(np.sqrt(np.mean(np.square(et)))), float(np.sqrt(np.mean(np.square(er))))


def analyse_events(runs, out, cfg, frames, gt):
    tr = C.Trace(os.path.join(runs, cfg, "trace"))
    kps = tr.keypoints()
    log = list(csv.DictReader(open(os.path.join(runs, cfg, "ba_log.csv"))))
    evs = ba_events(tr)
    rows, cache = [], {}
    for i, (sb, sa, win, final) in enumerate(evs):
        kb, lb, ob = tr.stage_data(sb); ka, la, oa = tr.stage_data(sa)
        kept = {(l, kf) for l, kf, kp in oa}
        wset = set(win)
        rb = residuals_state(kb, lb, ob, kps, frames, wset)
        ra = residuals_state(ka, la, oa, kps, frames, wset)
        rb_k = [r for r in rb if (r[0], r[1]) in kept]
        cm = [np.linalg.norm(ka[k][3] - kb[k][3]) for k in win if k in ka and k in kb]
        cr = [rot_deg(kb[k][2].T @ ka[k][2]) for k in win if k in ka and k in kb]
        common_l = [l for l in lb if l in la]
        lm_mv = np.array([np.linalg.norm(la[l][0] - lb[l][0]) for l in common_l]) if common_l else np.zeros(1)
        rpe_b = window_rpe(kb, win, gt); rpe_a = window_rpe(ka, win, gt)

        def nz(rr):
            d = np.array([r[11] / r[12] for r in rr if np.isfinite(r[11]) and np.isfinite(r[12])])
            return float(np.median(d ** 2)) if len(d) else np.nan, float(np.median(np.abs([r[11] for r in rr if np.isfinite(r[11])]))) * 1e3 if rr else np.nan
        c2b, dzb = nz(rb_k); c2a, dza = nz(ra)
        L = log[i] if i < len(log) else {}
        rows.append([i, "final" if final else "local", ";".join(map(str, win)), len(win), kb[win[-1]][0] if win[-1] in kb else -1,
                     L.get("iterations", ""), L.get("reason", ""), len(rb), len(ra), len(rb) - len(ra),
                     float(np.median([r[6] for r in rb_k])) if rb_k else np.nan, float(np.median([r[6] for r in ra])) if ra else np.nan,
                     dzb, dza, c2b, c2a, 1e3 * float(np.mean(cm)) if cm else np.nan, 1e3 * float(np.max(cm)) if cm else np.nan,
                     float(np.mean(cr)) if cr else np.nan, 1e3 * float(np.median(lm_mv)), rpe_b[0], rpe_a[0], rpe_b[1], rpe_a[1]])
        cache[i] = (sb, sa, win, final)
    hdr = ["event", "kind", "window", "n_kf", "newest_frame", "iterations", "reason", "obs_before", "obs_after", "obs_removed",
           "reproj_med_before_kept_px", "reproj_med_after_px", "absdz_med_before_kept_mm", "absdz_med_after_mm",
           "depth_chi2_med_before", "depth_chi2_med_after", "kf_move_mean_mm", "kf_move_max_mm", "kf_rot_mean_deg",
           "lm_move_median_mm", "win_rpe_t_before_mm", "win_rpe_t_after_mm", "win_rpe_r_before_deg", "win_rpe_r_after_deg"]
    write_csv(os.path.join(out, "data", f"ba_events_{cfg}.csv"), hdr, rows)
    return tr, kps, rows, hdr, cache, log


def pick_examples(rows, hdr):
    H = {h: i for i, h in enumerate(hdr)}
    cand = [r for r in rows if r[H["kind"]] == "local" and r[H["n_kf"]] >= 4 and r[H["obs_after"]] >= 150
            and np.isfinite(r[H["win_rpe_t_before_mm"]]) and np.isfinite(r[H["win_rpe_t_after_mm"]])]
    d = lambda r: r[H["win_rpe_t_after_mm"]] - r[H["win_rpe_t_before_mm"]]  # noqa: E731
    best = min(cand, key=d); worst = max(cand, key=d)
    neutral = min(cand, key=lambda r: abs(d(r)) + 0.0 * r[0])
    out = [("improves", best)]
    out.append(("little_difference", neutral))
    if d(worst) > 0:
        out.append(("worse", worst))
    return [(t, r[H["event"]], d(r)) for t, r in out]


# ------------------------------------------------------------------ Parts 3-6 for one event
def frustum(ax, R, t, col, size=0.04, lw=0.9, dims=(0, 1, 2)):
    fx, fy, cx, cy = K
    c = np.array([[(0 - cx) / fx, (0 - cy) / fy, 1], [(640 - cx) / fx, (0 - cy) / fy, 1],
                  [(640 - cx) / fx, (480 - cy) / fy, 1], [(0 - cx) / fx, (480 - cy) / fy, 1]]) * size
    P = c @ R.T + t
    for p in P:
        ax.plot(*[np.r_[t[d], p[d]] for d in dims], color=col, lw=lw)
    L = np.vstack([P, P[:1]])
    ax.plot(*[L[:, d] for d in dims], color=col, lw=lw)


def event_figures(out, cfg, tr, kps, ev, tag, drpe, frames, gt):
    sb, sa, win, final = ev
    kb, lb, ob = tr.stage_data(sb); ka, la, oa = tr.stage_data(sa)
    wset = set(win)
    ws = sorted([k for k in win if k in kb], key=lambda k: kb[k][0])
    newest = max(ws, key=lambda k: kb[k][0]); fr = kb[newest][0]
    # GT placed in the SLAM frame by an SE(3) fit to the BEFORE state of the window keyframes (favours "before")
    s, Rg, tg = umeyama(np.array([gt[kb[k][0]][1] for k in ws]), np.array([kb[k][3] for k in ws]), False)
    Gk = {k: (Rg @ gt[kb[k][0]][0], Rg @ gt[kb[k][0]][1] + tg) for k in ws}
    gerr_b = [1e3 * np.linalg.norm(kb[k][3] - Gk[k][1]) for k in ws]
    gerr_a = [1e3 * np.linalg.norm(ka[k][3] - Gk[k][1]) for k in ws]
    win_lms = sorted({l for l, kf, kp in ob if kf in wset and l in lb})
    kept_obs = {(l, kf) for l, kf, kp in oa}
    lm_kept = [l for l in win_lms if l in la]
    lm_rem = [l for l in win_lms if l not in la]
    Pb = np.array([lb[l][0] for l in lm_kept]); Pa = np.array([la[l][0] for l in lm_kept])
    mv = 1e3 * np.linalg.norm(Pa - Pb, axis=1)
    Cb = np.array([kb[k][3] for k in ws]); Ca = np.array([ka[k][3] for k in ws])
    cmove = 1e3 * np.linalg.norm(Ca - Cb, axis=1); crot = [rot_deg(kb[k][2].T @ ka[k][2]) for k in ws]
    lo = np.percentile(np.vstack([Pb, Cb]), 3, axis=0); hi = np.percentile(np.vstack([Pb, Cb]), 97, axis=0)
    lo = np.minimum(lo, Cb.min(0) - 0.05); hi = np.maximum(hi, Cb.max(0) + 0.05)
    base = os.path.join(out, f"{cfg}_event{ev[0] if False else ''}")
    label = f"{NAME[cfg]}, local BA #{tag_id(ev)} over keyframes {ws[0]}-{ws[-1]} (frames {kb[ws[0]][0]}-{fr})"
    ttl = {"improves": "BA improves the window", "little_difference": "BA makes little difference", "worse": "BA makes the window worse"}[tag]

    # ---- Part 3: poses
    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.18)
    sub = np.random.default_rng(0).choice(len(Pb), size=min(2500, len(Pb)), replace=False)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    ax.scatter(*Pb[sub].T, s=0.5, c="#ced4da", depthshade=False)
    for k in ws:
        frustum(ax, Gk[k][0], Gk[k][1], "#111111", lw=0.6)
        frustum(ax, kb[k][2], kb[k][3], "#e03131")
        frustum(ax, ka[k][2], ka[k][3], "#1971c2")
    ax.plot(*Cb.T, "o-", color="#e03131", ms=3, lw=1, label="before BA")
    ax.plot(*Ca.T, "o-", color="#1971c2", ms=3, lw=1, label="after BA")
    ax.plot(*np.array([Gk[k][1] for k in ws]).T, "o-", color="k", ms=2, lw=0.8, label="ground truth (SE(3)-fit to before)")
    cc = (Cb.min(0) + Cb.max(0)) / 2; r = max(np.ptp(Cb, 0).max(), 0.05) * 0.9
    ax.set_xlim(cc[0] - r, cc[0] + r); ax.set_ylim(cc[1] - r, cc[1] + r); ax.set_zlim(cc[2] - r, cc[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=-30, azim=-80); ax.legend(fontsize=8, loc="upper left")
    ax.set_title("3-D: keyframe frusta before (red) / after (blue) / GT (black)", fontsize=10)
    ax = fig.add_subplot(gs[0, 1])
    ax.scatter(Pb[sub, 0], Pb[sub, 2], s=0.5, c="#ced4da")
    G2 = np.array([Gk[k][1] for k in ws])
    ax.plot(Cb[:, 0], Cb[:, 2], "o-", color="#e03131", ms=4, label="before")
    ax.plot(Ca[:, 0], Ca[:, 2], "o-", color="#1971c2", ms=4, label="after")
    ax.plot(G2[:, 0], G2[:, 2], "o-", color="k", ms=3, lw=0.8, label="GT")
    pad = max(np.ptp(np.vstack([Cb, Ca, G2]), 0)[[0, 2]].max(), 0.02) * 0.8
    m = np.vstack([Cb, Ca, G2]).mean(0)
    ax.set_xlim(m[0] - pad, m[0] + pad); ax.set_ylim(m[2] - pad, m[2] + pad); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("x (SLAM frame) [m]"); ax.set_ylabel("z (SLAM frame, optical axis of kf 0) [m]"); ax.legend(fontsize=8)
    ax.set_title("Top-down (x-z) camera centres, zoomed to the window", fontsize=10)
    ax = fig.add_subplot(gs[0, 2])
    ex = 5
    ax.plot(G2[:, 0], G2[:, 1], "o-", color="k", ms=3, lw=0.8, label="GT")
    ax.plot(Cb[:, 0], Cb[:, 1], "o", color="#e03131", ms=4, label="before")
    ax.quiver(Cb[:, 0], Cb[:, 1], ex * (Ca - Cb)[:, 0], ex * (Ca - Cb)[:, 1], angles="xy", scale_units="xy", scale=1,
              color="#1971c2", width=0.004, label=f"BA displacement x{ex}")
    m2 = np.vstack([Cb, G2]).mean(0); pad2 = max(np.ptp(np.vstack([Cb, Ca, G2]), 0)[:2].max(), 0.02) * 0.8
    ax.set_xlim(m2[0] - pad2, m2[0] + pad2); ax.set_ylim(m2[1] + pad2, m2[1] - pad2); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m] (down)"); ax.legend(fontsize=8)
    ax.set_title(f"Displacement vectors (x-y), exaggerated x{ex}", fontsize=10)
    ax = fig.add_subplot(gs[1, 1])
    xs = np.arange(len(ws))
    ax.bar(xs - 0.2, cmove, 0.4, color="#495057", label="BA position change [mm]")
    ax2 = ax.twinx(); ax2.bar(xs + 0.2, crot, 0.4, color="#adb5bd", label="BA rotation change [deg]")
    ax.set_xticks(xs, [f"kf{k}\nf{kb[k][0]}" for k in ws], fontsize=7); ax.set_ylabel("position change [mm]"); ax2.set_ylabel("rotation change [deg]")
    ax.set_title("Per-keyframe pose change introduced by BA", fontsize=10)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8)
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(xs, gerr_b, "o-", color="#e03131", label=f"before (RMS {np.sqrt(np.mean(np.square(gerr_b))):.1f} mm)")
    ax.plot(xs, gerr_a, "o-", color="#1971c2", label=f"after (RMS {np.sqrt(np.mean(np.square(gerr_a))):.1f} mm)")
    ax.set_xticks(xs, [f"kf{k}" for k in ws], fontsize=7); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_ylabel("distance to GT [mm]")
    ax.set_title("Position error vs GT, window-local SE(3) fit to the before state\n(this fit favours 'before'; alignment-free RPE in the header)", fontsize=9)
    rb_, ra_ = window_rpe(kb, win, gt), window_rpe(ka, win, gt)
    fig.suptitle(f"{ttl}: {label}", fontsize=14, y=0.98)
    fig.text(0.5, 0.94, f"Alignment-free window RPE (consecutive keyframes vs GT): translation {rb_[0]:.2f} -> {ra_[0]:.2f} mm, rotation "
             f"{rb_[1]:.3f} -> {ra_[1]:.3f} deg. Selected automatically: {tag.replace('_', ' ')} of the RPE change "
             f"({drpe:+.2f} mm) among local BA calls with >= 4 keyframes. Poses are the saved optimiser states (trace).",
             ha="center", fontsize=9, color="#495057")
    p3 = os.path.join(out, "camera_poses", f"{cfg}_{tag}_frame{fr:03d}_poses.png")
    save(fig, p3)

    # ---- Part 4: landmarks
    rb = {(r[0], r[1]): r for r in residuals_state(kb, lb, ob, kps, frames, wset)}
    ra = {(r[0], r[1]): r for r in residuals_state(ka, la, oa, kps, frames, wset)}
    D = depth_img(frames, fr); fx, fy, cx, cy = K
    yy, xx = np.mgrid[0:480:4, 0:640:4]; z = D[yy, xx] / DEPTH_SCALE; ok = z > 0
    Xc = np.c_[(xx[ok] - cx) / fx * z[ok], (yy[ok] - cy) / fy * z[ok], z[ok]]
    Xw = Xc @ kb[newest][2].T + kb[newest][3]  # observed geometry: newest keyframe's depth map at its BEFORE pose
    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.2)
    for j, (P, title) in enumerate(((Pb, "before BA"), (Pa, "after BA"))):
        ax = fig.add_subplot(gs[0, j], projection="3d")
        ax.scatter(*Xw[::3].T, s=0.2, c="#dee2e6", depthshade=False)
        sc = ax.scatter(*P.T, s=2, c=np.minimum(mv, 20), cmap="viridis", norm=Normalize(0, 20), depthshade=False)
        if j == 0 and lm_rem:
            R_ = np.array([lb[l][0] for l in lm_rem]); ax.scatter(*R_.T, s=10, marker="x", c="#e03131", label=f"removed by BA ({len(lm_rem)})")
            ax.legend(fontsize=8, loc="upper left")
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(hi - lo)
        ax.view_init(elev=-70, azim=-90)
        ax.set_title(f"Window landmarks {title} (colour = BA displacement)\ngrey = depth map of frame {fr} back-projected", fontsize=10)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6); cb.set_label("landmark displacement by BA [mm] (clipped 20)")
    ax = fig.add_subplot(gs[0, 2], projection="3d")
    big = np.argsort(mv)[-400:]
    for k in big:
        ax.plot(*np.c_[Pb[k], Pb[k] + 5 * (Pa[k] - Pb[k])], color=plt.cm.viridis(min(mv[k], 20) / 20), lw=0.7)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(hi - lo)
    ax.view_init(elev=-70, azim=-90)
    ax.set_title(f"400 largest landmark moves (x5); median {np.median(mv):.1f} mm, p90 {np.percentile(mv, 90):.1f} mm", fontsize=10)
    ax = fig.add_subplot(gs[1, 0])
    keys = [k for k in rb if k in ra]
    eb_ = np.array([rb[k][6] for k in keys]); ea_ = np.array([ra[k][6] for k in keys])
    bins = np.linspace(0, 5, 51)
    ax.hist(eb_, bins, color="#e03131", alpha=0.55, label=f"before: median {np.median(eb_):.2f} px")
    ax.hist(ea_, bins, color="#1971c2", alpha=0.55, label=f"after: median {np.median(ea_):.2f} px")
    rem_e = [rb[k][6] for k in rb if k not in kept_obs]
    ax.set_xlabel("reprojection error [px]"); ax.set_ylabel("observations"); ax.legend(fontsize=8)
    ax.set_title(f"Reprojection, {len(keys)} observations kept (+{len(rem_e)} removed, median {np.median(rem_e) if rem_e else np.nan:.1f} px)", fontsize=10)
    ax = fig.add_subplot(gs[1, 1])
    db = np.array([1e3 * rb[k][11] for k in keys if np.isfinite(rb[k][11])]); da = np.array([1e3 * ra[k][11] for k in keys if np.isfinite(ra[k][11])])
    bins = np.linspace(-30, 30, 61)
    ax.hist(db, bins, color="#e03131", alpha=0.55, label=f"before: median |dz| {np.median(np.abs(db)):.2f} mm")
    ax.hist(da, bins, color="#1971c2", alpha=0.55, label=f"after: median |dz| {np.median(np.abs(da)):.2f} mm")
    ax.set_xlabel("depth residual z_landmark - z_measured [mm]"); ax.legend(fontsize=8)
    ax.set_title("Depth consistency in the observing keyframes", fontsize=10)
    ax = fig.add_subplot(gs[1, 2])
    nb = np.array([(rb[k][11] / rb[k][12]) ** 2 for k in keys if np.isfinite(rb[k][11]) and np.isfinite(rb[k][12])])
    na = np.array([(ra[k][11] / ra[k][12]) ** 2 for k in keys if np.isfinite(ra[k][11]) and np.isfinite(ra[k][12])])
    bins = np.logspace(-4, 2.5, 60)
    ax.hist(nb, bins, color="#e03131", alpha=0.55, label=f"before: median {np.median(nb):.2f}")
    ax.hist(na, bins, color="#1971c2", alpha=0.55, label=f"after: median {np.median(na):.2f}")
    ax.axvline(0.455, color="k", ls="--", lw=1, label="chi2(1) median = 0.455 (calibrated model)")
    ax.axvline(6.635, color="#e03131", ls=":", lw=1, label="depth outlier gate 6.635")
    ax.set_xscale("log"); ax.set_xlabel("normalised depth residual (dz / sigma_z)^2"); ax.legend(fontsize=7)
    ax.set_title("Depth residual against BA's own noise model", fontsize=10)
    fig.suptitle(f"Landmarks: {label}", fontsize=14, y=0.98)
    fig.text(0.5, 0.94, f"{len(lm_kept)} window landmarks kept, {len(lm_rem)} removed. Displacement alone is not evidence of improvement; "
             "the bottom row checks it against the reprojection and depth residuals. TUM has no reference surface: the grey cloud is the "
             "measured depth of the newest keyframe placed at its before-BA pose.", ha="center", fontsize=9, color="#495057")
    p4 = os.path.join(out, "landmark_changes", f"{cfg}_{tag}_frame{fr:03d}_landmarks.png")
    save(fig, p4)

    # ---- Part 5: reprojection on the original RGB of the newest keyframe
    im = np.asarray(Image.open(frames[fr]["rgb"]))
    allk = kps[fr]
    obs_n = [(l, kp) for l, kf, kp in ob if kf == newest and l in lb]
    fig, axs = plt.subplots(1, 2, figsize=(20, 8.2))
    MAG = 5
    stats = {}
    for ax, (name, kfs, lms) in zip(axs, (("before BA", kb, lb), ("after BA", ka, la))):
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        ax.scatter(allk[:, 1], allk[:, 2], s=3, c="#adb5bd", alpha=0.6, label=f"detected keypoints ({len(allk)})")
        acc, rej = [], []
        for l, kp in obs_n:
            x, y = allk[kp, 1], allk[kp, 2]
            keep = (l, newest) in kept_obs and l in la
            L = lms.get(l) if keep or name == "before BA" else lb[l]
            uv, zz = C.project(K, kfs[newest][2], kfs[newest][3], L[0][None])
            if zz[0] <= 0:
                continue
            e = uv[0] - (x, y); col = "#2b8a3e" if keep else "#e03131"
            (acc if keep else rej).append(np.hypot(*e))
            ax.plot([x, x + MAG * e[0]], [y, y + MAG * e[1]], color=col, lw=0.8)
            ax.scatter([uv[0, 0]], [uv[0, 1]], marker="x", s=14, c=col, lw=0.8)
        xs_ = np.array([allk[kp, 1:3] for l, kp in obs_n])
        keepm = np.array([(l, newest) in kept_obs and l in la for l, kp in obs_n])
        ax.scatter(xs_[keepm, 0], xs_[keepm, 1], s=18, facecolors="none", edgecolors="#40c057", lw=0.9, label="observed feature, accepted")
        if (~keepm).any():
            ax.scatter(xs_[~keepm, 0], xs_[~keepm, 1], s=22, facecolors="none", edgecolors="#ff6b6b", lw=1.1, label="observed feature, rejected by this BA")
        ax.scatter([], [], marker="x", c="k", label=f"projected landmark (line = error x{MAG})")
        ax.legend(fontsize=8, loc="lower left", framealpha=0.85)
        stats[name] = (np.median(acc) if acc else np.nan, np.sqrt(np.mean(np.square(acc))) if acc else np.nan, len(acc), len(rej),
                       np.median(rej) if rej else np.nan)
        ax.set_title(f"{name}: accepted median {stats[name][0]:.2f} px, RMS {stats[name][1]:.2f} px (n={stats[name][2]}); "
                     f"rejected n={stats[name][3]}, median {stats[name][4]:.1f} px", fontsize=10)
    fig.suptitle(f"Reprojection on the original RGB of frame {fr} (newest keyframe): {label}", fontsize=13, y=0.99)
    fig.text(0.5, 0.94, "Green = observation kept by BA, red = removed by BA (projected with its before-BA landmark in the after panel). "
             "Circles = observed keypoint, x = projection. Pinhole model without lens distortion, exactly as the estimator.",
             ha="center", fontsize=9, color="#495057")
    p5 = os.path.join(out, "reprojection", f"{cfg}_{tag}_frame{fr:03d}_reprojection.png")
    save(fig, p5)

    # ---- Part 6: depth residuals on the image and the depth map
    obs_d = [(l, kp) for l, kp in obs_n]
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.18, wspace=0.08)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(im); ax.set_title(f"RGB frame {fr} (t_rgb {frames[fr]['t']:.4f})", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[0, 1]); Dm = np.where(D > 0, D / DEPTH_SCALE, np.nan)
    h = ax.imshow(Dm, cmap="magma"); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(h, ax=ax, shrink=0.7, label="depth [m] (black/white = invalid)")
    ax.set_title(f"Depth image (|t_depth - t_rgb| = {abs(frames_dt(fr)):.1f} ms)", fontsize=10)
    ax = fig.add_subplot(gs[0, 2]); ax.imshow(Dm, cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
    xy = np.array([allk[kp, 1:3] for l, kp in obs_d]); zm = np.array([allk[kp, 5] for l, kp in obs_d])
    ax.scatter(allk[:, 1], allk[:, 2], s=2, c="#74c0fc", alpha=0.5, label="all keypoints")
    ax.scatter(xy[zm > 0, 0], xy[zm > 0, 1], s=10, c="#40c057", label="landmark observations with valid depth")
    ax.scatter(xy[zm <= 0, 0], xy[zm <= 0, 1], s=14, marker="x", c="#fa5252", label="no valid depth (edge / hole): no depth residual")
    ax.legend(fontsize=7, loc="lower left"); ax.set_title("Feature locations on the depth map", fontsize=10)
    lim = 20
    nrm = TwoSlopeNorm(0, -lim, lim)
    res_state = {}
    for j, (name, R_, kept_only) in enumerate((("before BA", rb, False), ("after BA", ra, True))):
        ax = fig.add_subplot(gs[1, j]); ax.imshow(Dm, cmap="gray", alpha=0.6); ax.set_xticks([]); ax.set_yticks([])
        pts = [(R_[(l, newest)][4], R_[(l, newest)][5], 1e3 * R_[(l, newest)][11], R_[(l, newest)][11] / R_[(l, newest)][12],
                (l, newest) in kept_obs) for l, kp in obs_d if (l, newest) in R_ and np.isfinite(R_[(l, newest)][11])]
        if not pts:
            continue
        P_ = np.array(pts, dtype=float)
        h = ax.scatter(P_[:, 0], P_[:, 1], c=np.clip(P_[:, 2], -lim, lim), cmap="RdBu_r", norm=nrm, s=16, edgecolors="k", linewidths=0.2)
        out_ = P_[:, 3] ** 2 > 6.635
        ax.scatter(P_[out_, 0], P_[out_, 1], s=60, facecolors="none", edgecolors="#f08c00", lw=1.2, label="(dz/sigma)^2 > 6.635 (depth gate)")
        if j == 0:
            rj = P_[P_[:, 4] == 0]
            ax.scatter(rj[:, 0], rj[:, 1], s=40, marker="x", c="#e03131", label="observation removed by this BA")
        ax.legend(fontsize=7, loc="lower left")
        res_state[name] = P_
        ax.set_title(f"Depth residual {name} [mm]: median |dz| {np.median(np.abs(P_[:, 2])):.2f} mm, "
                     f"median (dz/sigma)^2 {np.median(P_[:, 3] ** 2):.2f}", fontsize=10)
    cax = fig.add_axes([0.355, 0.06, 0.28, 0.012]); fig.colorbar(h, cax=cax, orientation="horizontal", label="z_landmark - z_measured [mm] (common scale +-20, all frames)")
    ax = fig.add_subplot(gs[1, 2])
    if "before BA" in res_state and "after BA" in res_state:
        for name, col in (("before BA", "#e03131"), ("after BA", "#1971c2")):
            P_ = res_state[name]
            ax.scatter(np.hypot(P_[:, 0] - K[2], P_[:, 1] - K[3]), P_[:, 2], s=8, c=col, alpha=0.6, label=name)
        ax.axhline(0, color="k", lw=0.5); ax.set_ylim(-lim * 2, lim * 2); ax.grid(alpha=0.3)
        ax.set_xlabel("distance from principal point [px]"); ax.set_ylabel("depth residual [mm]"); ax.legend(fontsize=8)
        ax.set_title("Depth residual vs image radius (lens distortion is not modelled)", fontsize=10)
    fig.suptitle(f"Depth residuals of the newest keyframe: {label}", fontsize=14, y=0.97)
    p6 = os.path.join(out, "depth_residuals", f"{cfg}_{tag}_frame{fr:03d}_depth_residuals.png")
    save(fig, p6)
    return {"tag": tag, "event": tag_id(ev), "frame": fr, "window": ws, "rpe_t_before_mm": rb_[0], "rpe_t_after_mm": ra_[0],
            "reproj": {k: list(map(float, v)) for k, v in stats.items()}, "lm_move_median_mm": float(np.median(mv)),
            "landmarks_kept": len(lm_kept), "landmarks_removed": len(lm_rem), "figures": [p3, p4, p5, p6]}


_EVID = {}


def tag_id(ev):
    return _EVID.get(ev[0], ev[0])


_DT = {}


def frames_dt(f):
    return _DT.get(f, np.nan)


# ------------------------------------------------------------------ Part 6 aggregate + convergence
def depth_diagnostics(out, cfg, tr, kps, frames, gt, log, tag="final"):
    sid = {s["stage"]: int(s["id"]) for s in tr.stages}
    st = sid.get("final_ba_after", int(tr.stages[-1]["id"]))
    kf, lm, ob = tr.stage_data(st)
    R = residuals_state(kf, lm, ob, kps, frames)
    A = np.array([(r[3], r[4], r[5], r[6], r[10], r[11], r[12], r[13]) for r in R if np.isfinite(r[11]) and np.isfinite(r[12])])
    fr, x, y, rp, zm, dz, sg, gr = A.T
    nr = dz / sg
    # timing-offset prediction: camera velocity along its own optical axis (GT, central difference) x dt
    vz = {}
    for f in sorted(set(fr.astype(int))):
        if f - 1 in gt and f + 1 in gt and f in gt:
            v = (gt[f + 1][1] - gt[f - 1][1]) / (frames[f + 1]["t"] - frames[f - 1]["t"])
            vz[f] = float((gt[f][0].T @ v)[2])
    pf = sorted(set(fr.astype(int)))
    per = np.array([(f, np.median(dz[fr == f]), vz.get(f, np.nan) * _DT.get(f, np.nan) / 1e3, (fr == f).sum()) for f in pf])
    good = np.isfinite(per[:, 2])
    slope = float(np.polyfit(per[good, 2], per[good, 1], 1)[0]) if good.sum() > 5 else np.nan
    corr = float(np.corrcoef(per[good, 2], per[good, 1])[0, 1]) if good.sum() > 5 else np.nan
    write_csv(os.path.join(out, "data", f"depth_residuals_{cfg}_final.csv"),
              ["frame", "u", "v", "reproj_px", "z_meas_m", "dz_m", "sigma_z_m", "grad_m_per_px"], A.tolist())
    write_csv(os.path.join(out, "data", f"timing_offset_{cfg}.csv"), ["frame", "median_dz_m", "vz_times_dt_m", "n_obs"], per.tolist())

    fig = plt.figure(figsize=(20, 11.5))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(-6, 6, 121)
    ax.hist(nr, bins, density=True, color="#1971c2", alpha=0.7, label=f"TUM, final map (n={len(nr):,})")
    xx = np.linspace(-6, 6, 300); ax.plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), "k--", label="N(0,1): calibrated model")
    mad = 1.4826 * np.median(np.abs(nr - np.median(nr)))
    ax.set_xlabel("dz / sigma_z"); ax.legend(fontsize=8)
    ax.set_title(f"Normalised depth residual: median (dz/s)^2 = {np.median(nr ** 2):.2f} (0.455 expected),\nrobust std {mad:.2f} (1 expected), "
                 f"mean dz {1e3 * dz.mean():+.2f} mm", fontsize=10)
    ax = fig.add_subplot(gs[0, 1])
    zb = np.linspace(np.percentile(zm, 1), np.percentile(zm, 99), 12)
    idx = np.digitize(zm, zb)
    emp = [(zm[idx == i].mean(), 1.4826 * np.median(np.abs(dz[idx == i] - np.median(dz[idx == i]))), np.median(sg[idx == i]))
           for i in range(1, len(zb)) if (idx == i).sum() > 30]
    emp = np.array(emp)
    ax.scatter(zm[::5], 1e3 * np.abs(dz[::5]), s=1, c="#adb5bd", alpha=0.3, label="|dz| per observation (1/5 shown)")
    ax.plot(emp[:, 0], 1e3 * emp[:, 1], "o-", color="#e03131", label="empirical robust std of dz")
    ax.plot(emp[:, 0], 1e3 * emp[:, 2], "s--", color="#1971c2", label="median sigma_z used by BA")
    zz = np.linspace(zm.min(), zm.max(), 100); ax.plot(zz, 1e3 * (KA + KB * (zz - KZ0) ** 2), "k:", label="Kinect axial term only")
    ax.set_ylim(0, 40); ax.set_xlabel("measured depth [m]"); ax.set_ylabel("[mm]"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    ax.set_title("Depth residual vs depth: is sigma_z too small?", fontsize=10)
    ax = fig.add_subplot(gs[0, 2])
    gb = np.isfinite(gr)
    qs = np.quantile(gr[gb], np.linspace(0, 1, 9))
    gi = np.digitize(gr, qs[1:-1])
    ax.boxplot([np.abs(nr[gb & (gi == i)]) for i in range(8)], showfliers=False)
    ax.set_xticks(range(1, 9), [f"{1e3 * qs[i]:.1f}-\n{1e3 * qs[i + 1]:.1f}" for i in range(8)], fontsize=7)
    ax.axhline(0.674, color="k", ls="--", lw=0.8, label="|N(0,1)| median")
    ax.set_xlabel("depth gradient at keypoint [mm/px] (octiles)"); ax.set_ylabel("|dz / sigma_z|"); ax.legend(fontsize=8)
    ax.set_title("Normalised residual vs local depth slope", fontsize=10)
    ax = fig.add_subplot(gs[1, 0])
    rad = np.hypot(x - K[2], y - K[3])
    rb_ = np.linspace(0, rad.max(), 10); ri = np.digitize(rad, rb_)
    ax.boxplot([np.abs(nr[ri == i]) for i in range(1, len(rb_)) if (ri == i).sum() > 20], showfliers=False)
    ax.axhline(0.674, color="k", ls="--", lw=0.8)
    ax.set_xlabel("distance from principal point (bins of %.0f px)" % (rb_[1])); ax.set_ylabel("|dz / sigma_z|")
    ax.set_title("Normalised residual vs image radius (unmodelled lens distortion grows with radius)", fontsize=10)
    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(1e3 * per[good, 2], 1e3 * per[good, 1], s=12, c="#1971c2")
    lim_ = max(np.nanmax(np.abs(1e3 * per[good, 2])), 5)
    ax.plot([-lim_, lim_], [-lim_, lim_], "k--", lw=0.8, label="prediction if the offset fully explained dz")
    ax.axhline(0, color="#adb5bd", lw=0.5); ax.axvline(0, color="#adb5bd", lw=0.5)
    ax.set_xlabel("predicted shift v_z(camera) x (t_depth - t_rgb) [mm] (GT velocity)"); ax.set_ylabel("median dz in keyframe [mm]")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title(f"RGB-depth timing offset test, per keyframe: slope {slope:.2f}, r = {corr:.2f}", fontsize=10)
    ax = fig.add_subplot(gs[1, 2])
    it = np.array([int(r["iterations"]) for r in log if r.get("ran", "1") == "1"])
    c0 = np.array([float(r["initial_chi2_depth"]) / max(float(r["initial_n_depth"]), 1) for r in log if r.get("ran", "1") == "1"])
    c1 = np.array([float(r["final_chi2_depth"]) / max(float(r["final_n_depth"]), 1) for r in log if r.get("ran", "1") == "1"])
    ax.scatter(c0, c1, c=it, cmap="viridis", s=18)
    ax.plot([0, max(c0.max(), 1)], [0, max(c0.max(), 1)], "k--", lw=0.6); ax.axhline(1, color="#e03131", ls=":", label="1 = calibrated")
    ax.set_xlabel("depth chi2 per residual, before the call"); ax.set_ylabel("after the call"); ax.legend(fontsize=8)
    ax.set_title(f"{len(it)} BA calls: {100 * (it >= 15).mean():.1f}% hit the 15-iteration cap (colour = iterations)", fontsize=10)
    fig.suptitle(f"Where the TUM depth residual comes from ({NAME[cfg]}, every observation of the final map)", fontsize=15, y=0.97)
    p = os.path.join(out, "depth_residuals", f"{cfg}_depth_residual_diagnostics.png")
    save(fig, p)
    return {"n_obs": int(len(nr)), "median_chi2_per_res": float(np.median(nr ** 2)), "mean_chi2_per_res": float(np.mean(nr ** 2)),
            "robust_std_norm": float(mad), "mean_dz_mm": 1e3 * float(dz.mean()), "median_abs_dz_mm": 1e3 * float(np.median(np.abs(dz))),
            "timing_slope": slope, "timing_corr": corr, "calls": int(len(it)), "pct_at_cap": float(100 * (it >= 15).mean()),
            "iter_mean": float(it.mean()), "depth_chi2_per_res_final_median_over_calls": float(np.median(c1))}


def main(runs, out):
    frames = C.tum_frames()
    for r in csv.DictReader(open(C.TUM_FRAMES)):
        _DT[int(r["frame"])] = float(r["dt_ms"])
    gt = gt_poses()
    M = {}
    M["trajectories"], M["seeds"], common = part_trajectories(runs, out, frames, gt)
    M["n_frames_evaluated"] = len(common)
    for cfg in ("noloop", "full"):
        tr, kps, rows, hdr, cache, log = analyse_events(runs, out, cfg, frames, gt)
        H = {h: i for i, h in enumerate(hdr)}
        loc = [r for r in rows if r[H["kind"]] == "local"]
        d = np.array([r[H["win_rpe_t_after_mm"]] - r[H["win_rpe_t_before_mm"]] for r in loc])
        rp = np.array([r[H["reproj_med_after_px"]] - r[H["reproj_med_before_kept_px"]] for r in loc])
        c2 = np.array([(r[H["depth_chi2_med_before"]], r[H["depth_chi2_med_after"]]) for r in loc])
        M[f"ba_{cfg}"] = {"local_calls": len(loc), "rpe_improved": int(np.nansum(d < 0)), "rpe_worse": int(np.nansum(d > 0)),
                          "rpe_change_median_mm": float(np.nanmedian(d)), "reproj_improved": int(np.nansum(rp < 0)),
                          "reproj_change_median_px": float(np.nanmedian(rp)),
                          "depth_chi2_median_before": float(np.nanmedian(c2[:, 0])), "depth_chi2_median_after": float(np.nanmedian(c2[:, 1]))}
        M[f"depth_{cfg}"] = depth_diagnostics(out, cfg, tr, kps, frames, gt, log)
        if cfg == "noloop":
            ex = pick_examples(rows, hdr)
            M["examples"] = []
            for tag, ei, drpe in ex:
                _EVID[cache[ei][0]] = ei
                M["examples"].append(event_figures(out, cfg, tr, kps, cache[ei], tag, drpe, frames, gt))
            # BA-call overview: local effect over the sequence
            fig, axs = plt.subplots(3, 1, figsize=(18, 10), sharex=True)
            nf = [r[H["newest_frame"]] for r in loc]
            axs[0].bar(nf, d, width=6, color=np.where(d < 0, "#2b8a3e", "#e03131"))
            axs[0].set_ylabel("window RPE change [mm]\n(< 0 = BA better)")
            axs[1].bar(nf, rp, width=6, color=np.where(rp < 0, "#2b8a3e", "#e03131"))
            axs[1].set_ylabel("reprojection median\nchange [px]")
            axs[2].plot(nf, c2[:, 0], "o-", color="#e03131", ms=3, label="before"); axs[2].plot(nf, c2[:, 1], "o-", color="#1971c2", ms=3, label="after")
            axs[2].axhline(0.455, color="k", ls="--", lw=0.8, label="chi2(1) median (calibrated)")
            axs[2].set_ylabel("median (dz/sigma)^2"); axs[2].legend(fontsize=8); axs[2].set_xlabel("newest frame in the BA window")
            for a in axs:
                a.grid(alpha=0.3); a.axhline(0, color="k", lw=0.5)
            for e in M["examples"]:
                for a in axs:
                    a.axvline(e["frame"], color="#495057", ls=":", lw=1)
                axs[0].text(e["frame"], axs[0].get_ylim()[1] * 0.85, e["tag"].replace("_", " "), fontsize=8, ha="center")
            fig.suptitle(f"Every local BA call of '{NAME[cfg]}': local pose accuracy, image residual and depth residual", fontsize=14)
            save(fig, os.path.join(out, "ba_calls", f"{cfg}_ba_calls_overview.png"))
    json.dump(M, open(os.path.join(out, "metrics.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
