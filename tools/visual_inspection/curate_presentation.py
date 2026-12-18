#!/usr/bin/env python3
"""Copy selected (already rendered, real-data) figures into presentation_tmp/ on a 16:9 canvas with a
provenance strip, build contact sheets and asset_manifest.csv. Sources are never modified.

Usage: curate_presentation.py ASSETS.json REPO_ROOT
ASSETS.json: list of {section, name, src, dataset, configuration, frames, alignment, modality, runs,
                      metrics, finding, use, caveats, essential}
"""
import csv
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

W, H, STRIP = 1920, 1080, 44
FONT = None
for f in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
    if os.path.exists(f):
        FONT = f
        break


def font(sz):
    return ImageFont.truetype(FONT, sz) if FONT else ImageFont.load_default()


def place(src, label):
    im = Image.open(src).convert("RGB")
    box_w, box_h = W - 40, H - STRIP - 30
    s = min(box_w / im.width, box_h / im.height)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    can = Image.new("RGB", (W, H), "white")
    can.paste(im, ((W - im.width) // 2, 15 + (box_h - im.height) // 2))
    d = ImageDraw.Draw(can)
    d.rectangle([0, H - STRIP, W, H], fill=(243, 244, 246))
    d.text((16, H - STRIP + 12), label, fill=(55, 65, 81), font=font(19))
    return can


def contact_sheet(items, out, title, cols=3):
    tw, th, cap = 600, 338, 56
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tw + 20) + 20, 70 + rows * (th + cap + 20)), "white")
    d = ImageDraw.Draw(sheet)
    d.text((20, 20), title, fill="black", font=font(28))
    for i, (path, text) in enumerate(items):
        r, c = divmod(i, cols)
        x, y = 20 + c * (tw + 20), 70 + r * (th + cap + 20)
        sheet.paste(Image.open(path).convert("RGB").resize((tw, th), Image.LANCZOS), (x, y))
        d.rectangle([x, y, x + tw, y + th], outline=(156, 163, 175))
        d.multiline_text((x, y + th + 6), text, fill=(31, 41, 55), font=font(16), spacing=3)
    sheet.save(out)


def main(spec, root):
    assets = json.load(open(spec))
    base = os.path.join(root, "presentation_tmp")
    rows, sheet_items = [], []
    for i, a in enumerate(assets, 1):
        sec_dir = os.path.join(base, "selected_assets", a["section"])
        os.makedirs(sec_dir, exist_ok=True)
        fn = f"{i:02d}_{a['name']}.png"
        label = f"{a['dataset']} | {a['frames']} | {a['configuration']} | {a['alignment']} | {a['modality']} | {a['runs']}"
        place(a["src"], label).save(os.path.join(sec_dir, fn))
        rows.append({"order": i, "filename": f"selected_assets/{a['section']}/{fn}",
                     "source_path": os.path.relpath(a["src"], root) if a["src"].startswith(root) else a["src"],
                     "dataset": a["dataset"], "configuration": a["configuration"], "frame_ids": a["frames"],
                     "alignment": a["alignment"], "modality": a["modality"], "runs": a["runs"],
                     "metrics": a["metrics"], "finding": a["finding"], "suggested_use": a["use"],
                     "caveats": a["caveats"], "essential": "essential" if a["essential"] else "optional"})
        sheet_items.append((os.path.join(sec_dir, fn), f"{i:02d} {a['name']}\n{'ESSENTIAL' if a['essential'] else 'optional'} - {a['section']}"))
    with open(os.path.join(base, "asset_manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cs = os.path.join(base, "contact_sheets")
    os.makedirs(cs, exist_ok=True)
    contact_sheet(sheet_items, os.path.join(cs, "all_selected_assets.png"), "All selected assets, in suggested talk order")
    ess = [it for it, a in zip(sheet_items, assets) if a["essential"]]
    contact_sheet(ess, os.path.join(cs, "essential_only.png"), "Essential assets only (short talk)")
    print(f"{len(rows)} assets, {len(ess)} essential")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
