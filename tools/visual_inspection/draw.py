"""Image overlays drawn with Pillow on the original dataset images (no synthetic content)."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import CLASS_COLOURS

FONT = ImageFont.load_default(size=15)
FONT_S = ImageFont.load_default(size=12)
FONT_L = ImageFont.load_default(size=20)

LEGEND = [
    ("inlier_landmark", "PnP inlier, existing map landmark"),
    ("inlier_new", "PnP inlier, new point from reference depth"),
    ("outlier", "rejected by PnP RANSAC (outlier)"),
    ("no_depth", "matched, no 3-D point (no landmark, invalid ref depth)"),
    ("unmatched", "detected, not matched"),
]


def load_rgb(path, dim=1.0):
    im = Image.open(path).convert("RGB")
    if dim != 1.0:
        im = Image.eval(im, lambda v: int(v * dim))
    return im


def dot(d, x, y, r, fill, outline=None, width=1):
    d.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=outline, width=width)


def square(d, x, y, r, outline, width=2):
    d.rectangle([x - r, y - r, x + r, y + r], outline=outline, width=width)


def cross(d, x, y, r, fill, width=2):
    d.line([x - r, y - r, x + r, y + r], fill=fill, width=width)
    d.line([x - r, y + r, x + r, y - r], fill=fill, width=width)


def classify(kp_cur, corr):
    """Per current-frame keypoint class from the trace correspondences (the algorithm's own decision)."""
    n = len(kp_cur)
    cls = np.array(["unmatched"] * n, dtype=object)
    for row in corr:
        j = int(row[3])
        if j < 0 or j >= n:
            continue
        src, inl = int(row[4]), int(row[5])
        if src == 0:
            cls[j] = "no_depth"
        elif inl:
            cls[j] = "inlier_landmark" if src == 1 else "inlier_new"
        else:
            cls[j] = "outlier"
    return cls


def draw_keypoints(im, kp, cls=None, orient=True, r=3):
    """kp rows: kp, x, y, angle(rad), score, depth."""
    d = ImageDraw.Draw(im)
    for i, row in enumerate(kp):
        x, y = row[1], row[2]
        c = CLASS_COLOURS[cls[i]] if cls is not None else (250, 204, 21)
        if cls is not None and cls[i] == "unmatched" and row[5] <= 0:
            # unmatched AND no valid depth at this keypoint
            dot(d, x, y, r, None, outline=CLASS_COLOURS["no_depth"], width=1)
            continue
        dot(d, x, y, r, None, outline=c, width=2)
        if orient:
            d.line([x, y, x + 2.2 * r * np.cos(row[3]), y + 2.2 * r * np.sin(row[3])], fill=c, width=1)
    return im


def legend(im, items, x=8, y=8, title=None):
    d = ImageDraw.Draw(im, "RGBA")
    lines = ([(None, title)] if title else []) + list(items)
    w = 12 + max(d.textlength(t, font=FONT_S) for _, t in lines) + 24
    h = 8 + 17 * len(lines)
    d.rectangle([x, y, x + w, y + h], fill=(255, 255, 255, 215))
    yy = y + 5
    for key, text in lines:
        if key is None:
            d.text((x + 6, yy), text, fill=(17, 17, 17), font=FONT_S)
        else:
            c = CLASS_COLOURS.get(key, key) if isinstance(key, str) else key
            dot(d, x + 12, yy + 7, 5, None, outline=c, width=3)
            d.text((x + 24, yy), text, fill=(17, 17, 17), font=FONT_S)
        yy += 17
    return im


def caption(im, text, h=28, font=None):
    out = Image.new("RGB", (im.width, im.height + h), "white")
    out.paste(im, (0, h))
    ImageDraw.Draw(out).multiline_text((6, 6), text, fill=(17, 17, 17), font=font or FONT, spacing=3)
    return out


def hstack(ims, gap=6, bg="white"):
    h = max(i.height for i in ims)
    out = Image.new("RGB", (sum(i.width for i in ims) + gap * (len(ims) - 1), h), bg)
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width + gap
    return out


def vstack(ims, gap=6, bg="white"):
    w = max(i.width for i in ims)
    out = Image.new("RGB", (w, sum(i.height for i in ims) + gap * (len(ims) - 1)), bg)
    y = 0
    for i in ims:
        out.paste(i, (0, y))
        y += i.height + gap
    return out


def pair_lines(im_a, im_b, pts_a, pts_b, colours, width=1, dim=0.75):
    """Side-by-side pair with correspondence lines (a on the left, b on the right)."""
    a, b = Image.eval(im_a, lambda v: int(v * dim)), Image.eval(im_b, lambda v: int(v * dim))
    out = hstack([a, b], gap=0)
    d = ImageDraw.Draw(out)
    off = a.width
    for (xa, ya), (xb, yb), c in zip(pts_a, pts_b, colours):
        d.line([xa, ya, xb + off, yb], fill=c, width=width)
        dot(d, xa, ya, 2, c)
        dot(d, xb + off, yb, 2, c)
    return out


def arrows(im, starts, vecs, colour, scale=1.0, width=1):
    d = ImageDraw.Draw(im)
    for (x, y), (u, v) in zip(starts, vecs):
        d.line([x, y, x + scale * u, y + scale * v], fill=colour, width=width)
    return im
