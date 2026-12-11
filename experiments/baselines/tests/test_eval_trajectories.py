#!/usr/bin/env python3
"""Synthetic tests with known answers for scripts/eval_trajectories.py.
Run: pixi run --manifest-path experiments/baselines/env/pixi.toml python experiments/baselines/tests/test_eval_trajectories.py"""
import json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import eval_trajectories as E

def R_of(a, b, c):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]); Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]); return Rz @ Ry @ Rx
def quat(R):
    w = np.sqrt(max(1e-12, 1 + np.trace(R))) / 2
    return np.array([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w])
def write(path, t, T):
    with open(path, "w") as f:
        for ti, Ti in zip(t, T):
            f.write(f"{ti:.6f} " + " ".join(f"{v:.9f}" for v in np.r_[Ti[:3, 3], quat(Ti[:3, :3])]) + "\n")

fails = 0
def check(ok, msg, v=None):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + msg + ("" if v is None else f"  ({v:.3g})"))

d = tempfile.mkdtemp()
t = 1000 + np.arange(600) / 30.0
T = np.array([np.r_[np.c_[R_of(.2 * np.sin(k / 50), .1 * np.cos(k / 70), .05 * k / 600), [np.sin(k / 40) * .3, np.cos(k / 55) * .2, k / 1000]], [[0, 0, 0, 1]]] for k in range(600)])
write(f"{d}/gt.txt", t, T)
G = np.eye(4); G[:3, :3] = R_of(.4, -.3, 1.1); G[:3, 3] = [2, -1, .5]
Tse3 = np.array([G @ x for x in T])                       # same motion, different world frame
write(f"{d}/se3.txt", t + 0.005, Tse3)                     # 5 ms timestamp offset (inside 20 ms tolerance)
Tsim = Tse3.copy(); Tsim[:, :3, 3] *= 0.37                 # monocular-style unknown scale
write(f"{d}/sim3.txt", t, Tsim)
keep = np.r_[0:200, 260:600]                               # 60-frame (2 s) tracking gap
write(f"{d}/gap.txt", t[keep], Tse3[keep])
write(f"{d}/late.txt", t + 0.05, Tse3)                     # 50 ms offset: must not associate
drift = Tse3.copy(); drift[:, :3, 3] += np.outer(np.arange(600) / 600, [0.1, 0, 0])  # 10 cm linear drift
write(f"{d}/drift.txt", t, drift)
M = [dict(key=k, label=k, file=f"{d}/{k}.txt", kind=kind, system="test", input="x", frames_in=600)
     for k, kind in (("se3", "metric"), ("sim3", "scale_free"), ("gap", "metric"), ("late", "metric"), ("drift", "metric"))]
tg, Tg = E.load_tum(f"{d}/gt.txt")
r, _ = E.evaluate(M[0], tg, Tg)
check(r["associated"] == 600, "5 ms offset associates all 600 poses")
check(r["ate_se3"]["rmse_m"] < 1e-6, "rigidly transformed trajectory: SE(3) ATE = 0", r["ate_se3"]["rmse_m"])
check(r["ate_se3"]["rot_rmse_deg"] < 1e-4, "orientation error after alignment = 0", r["ate_se3"]["rot_rmse_deg"])
check(r["rpe_1s"]["trans_rmse_m"] < 1e-6 and r["rpe_1s"]["pairs"] > 500, "RPE(1 s) = 0 and uses ~570 pairs", r["rpe_1s"]["pairs"])
check(r["ate_anchored"]["rmse_m"] < 1e-6, "anchored ATE = 0 for an exact trajectory")
r, _ = E.evaluate(M[1], tg, Tg)
check(abs(r["ate_sim3"]["scale"] - 1 / 0.37) < 1e-5 and r["ate_sim3"]["rmse_m"] < 1e-6, "Sim(3) recovers scale 1/0.37 and ATE = 0", r["ate_sim3"]["scale"])
check(r["ate_se3"]["rmse_m"] > 0.05, "SE(3) on a mis-scaled trajectory gives a large ATE", r["ate_se3"]["rmse_m"])
check(r["rpe_1s"]["trans_rmse_m"] < 1e-6, "RPE of scale-free method uses the Sim(3) scale")
r, _ = E.evaluate(M[2], tg, Tg)
check(len(r["lost_intervals"]) == 1 and abs(r["lost_intervals"][0][1] - r["lost_intervals"][0][0] - 61 / 30) < 1e-3,
      "a 2 s gap is reported as one lost interval")
check(abs(r["coverage"] - 540 / 600) < 1e-9, "coverage = 540/600")
tsparse = np.arange(100.0)  # GT every 1 s, so the nearest sample is exactly the offset away
check(len(E.associate(tsparse + 0.025, tsparse)) == 0, "25 ms from every GT sample: not associated (20 ms limit)")
check(len(E.associate(tsparse + 0.015, tsparse)) == 100, "15 ms from GT: associated")
check(len(E.associate(np.r_[10.0, 10.001, 11.0], tsparse)) == 2, "two estimates cannot share one GT sample (one-to-one)")
r, _ = E.evaluate(M[4], tg, Tg)
check(abs(r["ate_anchored"]["final_m"] - 0.1 * 599 / 600) < 1e-6, "anchored final error equals the injected 10 cm drift", r["ate_anchored"]["final_m"])
check(r["ate_se3"]["rmse_m"] < r["ate_anchored"]["rmse_m"], "SE(3) alignment absorbs part of a linear drift (aligned < anchored)")
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
