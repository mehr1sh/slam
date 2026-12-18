#!/usr/bin/env python3
"""Frame-by-frame MP4 playback of TUM fr1_xyz tracking from saved runs (no interpolation, original frame order).

Usage: render_videos.py CONFIG.json      (same config as render_tum.py; keys: out, slam_runs, vo_run, videos)
Each video frame = the original RGB image with the run's own keypoint classification and PnP reprojection residuals,
plus a side panel with the run's trajectory up to this frame (top-down, ground truth grey) and the frame status.
The side-panel path is each frame's FINAL saved pose (trajectory.txt), SE(3)-aligned to ground truth over the whole
run - it is not the online estimate at that instant. Encoded with ffmpeg (libx264), 30 fps (TUM is ~30 Hz).
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import draw  # noqa: E402
from render_tum import align, gt_poses, traj_by_frame, vo_frame, vo_pair  # noqa: E402

FFMPEG = os.environ.get("FFMPEG", os.path.join(C.REPO, ".pixi/envs/default/bin/ffmpeg"))
W, H, PW = 640, 480, 360


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


class Inset:
    def __init__(self, gt, est, colour):
        P = np.array([v[1] for v in gt.values()])
        lo, hi = P[:, :2].min(0) - 0.05, P[:, :2].max(0) + 0.05
        self.s = min((PW - 20) / (hi[0] - lo[0]), 250 / (hi[1] - lo[1]))
        self.lo, self.hi = lo, hi
        self.gt = [self.xy(gt[k][1]) for k in sorted(gt)]
        self.est = est; self.colour = colour

    def xy(self, p):
        return (10 + (p[0] - self.lo[0]) * self.s, 40 + (self.hi[1] - p[1]) * self.s)

    def draw(self, d, frame, keyframes, loops):
        d.line(self.gt, fill=(200, 200, 200), width=2)
        ks = [k for k in sorted(self.est) if k <= frame]
        if len(ks) > 1:
            d.line([self.xy(self.est[k][1]) for k in ks], fill=self.colour, width=2)
        for k in keyframes:
            if k <= frame and k in self.est:
                x, y = self.xy(self.est[k][1]); d.rectangle([x - 1.5, y - 1.5, x + 1.5, y + 1.5], outline=(17, 17, 17))
        for q, c in loops:
            if q <= frame and q in self.est and c in self.est:
                d.line([self.xy(self.est[q][1]), self.xy(self.est[c][1])], fill=(220, 38, 38), width=1)
        if ks:
            x, y = self.xy(self.est[ks[-1]][1]); draw.dot(d, x, y, 5, self.colour, outline=(17, 17, 17), width=2)


def encode(path, size):
    return subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                             "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def states(run_dir):
    rows = C.load_csv(os.path.join(run_dir, "trajectory_states.csv"))
    return {int(r["frame"]): r for r in rows}


def slam_video(name, run_dir, frames, gt, out_path):
    tr = C.Trace(os.path.join(run_dir, "trace"))
    kps, corr = tr.keypoints(), tr.correspondences()
    est, _ = align(traj_by_frame(os.path.join(run_dir, "trajectory.txt"), frames), gt, False)
    st = states(run_dir)
    keyframes = [f for f, r in st.items() if r.get("is_keyframe") == "1"]
    loops = [(int(l["query_frame"]), int(l["cand_frame"])) for l in tr.loops if l["accepted"] == "1"]
    loop_at = {q: c for q, c in loops}
    inset = Inset(gt, est, hexrgb(C.METHOD_COLOURS.get(name, "#2563eb")))
    size = (W + PW, H + 36)
    enc = encode(out_path, size)
    last_loop = None
    for f in sorted(frames):
        if f not in kps and f not in tr.tracking and f != 0:
            continue
        canvas = Image.new("RGB", size, "white")
        im = draw.load_rgb(frames[f]["rgb"], 0.8)
        t = tr.tracking.get(f)
        if f in kps:
            c = corr[f]
            cls = draw.classify(kps[f], c)
            draw.draw_keypoints(im, kps[f], cls, orient=False, r=2)
            d = ImageDraw.Draw(im)
            if t is not None and t["pnp_ok"] == "1":
                for row in c:
                    if int(row[4]) == 0:
                        continue
                    x, y = kps[f][int(row[3]), 1:3]
                    col = (22, 163, 74) if int(row[5]) else (220, 38, 38)
                    d.line([x, y, x + 5 * row[6], y + 5 * row[7]], fill=col, width=1)
        draw.legend(im, draw.LEGEND[:4] + [((234, 179, 8), "unmatched")])
        canvas.paste(im, (0, 36))
        d = ImageDraw.Draw(canvas)
        if f in loop_at:
            last_loop = (f, loop_at[f])
        status = st.get(f, {}).get("state", "")
        kf = st.get(f, {}).get("is_keyframe") == "1"
        d.text((8, 8), f"{C.METHOD_LABELS.get(name, name)}  |  frame {f}  t={frames[f]['t']:.6f}  |  {status}"
                       + ("  |  KEYFRAME" if kf else ""), fill=(17, 17, 17), font=draw.FONT_L)
        pd = ImageDraw.Draw(canvas)
        pd.rectangle([W, 36, W + PW, H + 36], fill=(250, 250, 250))
        sub = Image.new("RGB", (PW, H), (250, 250, 250))
        sd = ImageDraw.Draw(sub)
        sd.text((10, 8), "trajectory (final poses, top-down, aligned)", fill=(17, 17, 17), font=draw.FONT_S)
        inset.draw(sd, f, keyframes, loops)
        y0 = 300
        info = []
        if t is not None:
            info = [f"reference keyframe: frame {t['ref_frame']}", f"matches: {t['raw_matches']} raw / {t['filtered_matches']} kept",
                    f"PnP: {t['inliers']} inliers / {t['pnp_inputs']} inputs", f"inlier rms: {float(t['rms_px']):.2f} px",
                    f"tracking: {'ok' if t['ok'] == '1' else 'weak/failed: ' + t['reason']}"]
        info += ["residual vectors x5 (green inlier, red outlier)", "black squares: keyframes; red lines: loops"]
        if last_loop and f - last_loop[0] < 45:
            info.append(f"LOOP CLOSED at frame {last_loop[0]} -> frame {last_loop[1]}")
        for i, l in enumerate(info):
            sd.text((10, y0 + 19 * i), l, fill=(220, 38, 38) if l.startswith("LOOP") else (17, 17, 17), font=draw.FONT_S)
        canvas.paste(sub, (W, 36))
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close(); enc.wait()


def vo_video(vo_dir, frames, gt, out_path):
    est, _ = align(traj_by_frame(os.path.join(vo_dir, "trajectory.txt"), frames), gt, False)
    inset = Inset(gt, est, hexrgb(C.METHOD_COLOURS["vo"]))
    size = (W + PW, H + 36)
    enc = encode(out_path, size)
    fs = sorted(frames)
    for i, f in enumerate(fs):
        canvas = Image.new("RGB", size, "white")
        im = draw.load_rgb(frames[f]["rgb"], 0.8)
        kp = vo_frame(vo_dir, f)
        d = ImageDraw.Draw(im)
        rows = vo_pair(vo_dir, fs[i - 1], f) if i else []
        matched = set()
        n_in = n_out = 0
        for r in rows:
            j = int(r["train"]); matched.add(j)
            x, y = float(r["u_j"]), float(r["v_j"])
            if r["pnp_used"] == "1":
                col = (22, 163, 74) if r["pnp_inlier"] == "1" else (220, 38, 38)
                n_in += r["pnp_inlier"] == "1"; n_out += r["pnp_inlier"] != "1"
                d.line([float(r["u_i"]), float(r["v_i"]), x, y], fill=col, width=1)
            else:
                col = C.CLASS_COLOURS["no_depth"]
            draw.dot(d, x, y, 2, None, outline=col, width=2)
        if kp is not None:
            for row in kp:
                if int(row[0]) not in matched:
                    draw.dot(d, row[1], row[2], 2, None, outline=(234, 179, 8), width=1)
        draw.legend(im, [((22, 163, 74), "PnP inlier (line = motion from previous frame)"), ((220, 38, 38), "PnP outlier"),
                         (C.CLASS_COLOURS["no_depth"], "matched, no valid depth"), ((234, 179, 8), "unmatched")])
        canvas.paste(im, (0, 36))
        ImageDraw.Draw(canvas).text((8, 8), f"original odometry  |  frame {f}  t={frames[f]['t']:.6f}", fill=(17, 17, 17), font=draw.FONT_L)
        sub = Image.new("RGB", (PW, H), (250, 250, 250)); sd = ImageDraw.Draw(sub)
        sd.text((10, 8), "trajectory (top-down, aligned)", fill=(17, 17, 17), font=draw.FONT_S)
        inset.draw(sd, f, [], [])
        for k, l in enumerate([f"keypoints: {0 if kp is None else len(kp)}", f"filtered matches: {len(rows)}",
                               f"PnP inliers / outliers: {n_in} / {n_out}", "frame-to-frame: no map, no keyframes, no loops"]):
            sd.text((10, 300 + 19 * k), l, fill=(17, 17, 17), font=draw.FONT_S)
        canvas.paste(sub, (W, 36))
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close(); enc.wait()


def main(cfg_path):
    cfg = json.load(open(cfg_path))
    out = os.path.join(cfg["out"], "videos")
    os.makedirs(out, exist_ok=True)
    frames = C.tum_frames(); gt = gt_poses()
    want = cfg.get("videos", ["vo", "slam_noba_noloop", "slam_noba", "slam_noloop", "full"])
    for n in want:
        p = os.path.join(out, f"tum_{n}_tracking.mp4")
        if n == "vo":
            vo_video(cfg["vo_run"], frames, gt, p)
        else:
            slam_video(n, cfg["slam_runs"][n], frames, gt, p)
        print(p, os.path.getsize(p) // 1024, "KiB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
