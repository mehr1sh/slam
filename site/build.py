#!/usr/bin/env python3
"""Assemble the static project website into site/_build/ (or --out DIR).

Standard library only. What it does:
  1. copies site/assets/ and site/data/ into the output;
  2. expands the shared partials ({{HEAD title}}, {{NAV page}}, {{FOOTER}}) in site/pages/*.html;
  3. copies every figure listed in site/data/figures.json from its repository path into figures/
     (the repository artifacts stay where they are; nothing outside the output is written);
  4. copies the trajectory files listed in TRAJECTORIES into data/traj/;
  5. checks that every repository path cited in the JSON files exists (fails otherwise);
  6. writes data/build.json with the trajectory sources.

All links in the output are relative, so the site works under any base path
(https://mehr1sh.github.io/slam/ as well as http://localhost:8000/).

Usage:
  python3 site/build.py                 # -> site/_build/
  python3 site/build.py --out _site     # e.g. in CI
  python3 -m http.server -d site/_build 8000
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent
REPO = SITE.parent

# Tracked trajectory files plotted in the browser (top-down camera centres). Never modified.
TRAJECTORIES: dict[str, str] = {
    # synthetic Bunny trajectories for the interactive chart (gallery.html); lightweight copies kept in the site
    "bunny_groundtruth.txt": "site/assets/data/traj/bunny_groundtruth.txt",
    "bunny_reference_pnp.txt": "site/assets/data/traj/bunny_reference_pnp.txt",
    "bunny_scratch_pnp.csv": "site/assets/data/traj/bunny_scratch_pnp.csv",
    "bunny_icp_pose_graph.txt": "site/assets/data/traj/bunny_icp_pose_graph.txt",
}

PAGES = [
    ("index.html", "Overview"),
    ("timeline.html", "Timeline"),
    ("architecture.html", "Architecture"),
    ("methods.html", "Methods"),
    ("experiments.html", "Experiments"),
    ("evaluation.html", "Evaluation"),
    ("gallery.html", "Gallery"),
    ("roadmap.html", "Progress & roadmap"),
]

GITHUB = "https://github.com/mehr1sh/slam"
MARKER = ".site-build"
LINKS = (
    '<div class="link-buttons">'
    f'<a href="{GITHUB}">Code</a>'
    f'<a href="{GITHUB}#readme">Documentation</a>'
    "</div>"
)


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def load_json(name: str):
    with open(SITE / "data" / name, encoding="utf-8") as f:
        return json.load(f)


def cited_paths(obj, out: set[str]) -> None:
    """Collect every value of a 'path' key (repository paths cited by the content)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "path" and isinstance(v, str):
                out.add(v)
            else:
                cited_paths(v, out)
    elif isinstance(obj, list):
        for v in obj:
            cited_paths(v, out)


def check_paths(errors: list[str]) -> None:
    for name in ("timeline.json", "experiments.json", "roadmap.json", "figures.json"):
        paths: set[str] = set()
        cited_paths(load_json(name), paths)
        for p in sorted(paths):
            target = REPO / p.split("#")[0]
            if not target.exists():
                errors.append(f"{name}: cited path does not exist in the repository: {p}")


def check_figure_refs(errors: list[str], figure_ids: set[str]) -> None:
    for name in ("timeline.json", "experiments.json"):
        data = load_json(name)
        for entry in data["entries"]:
            for fid in entry.get("figures", []):
                if fid not in figure_ids:
                    errors.append(f"{name}: entry '{entry['id']}' references unknown figure '{fid}'")


def render_partials(meta: dict) -> dict[str, str]:
    head = (SITE / "partials" / "head.html").read_text(encoding="utf-8")
    footer = (SITE / "partials" / "footer.html").read_text(encoding="utf-8")
    footer = footer.replace("{{COMMIT}}", meta["commit_short"] or "unknown")
    footer = footer.replace("{{COMMIT_URL}}", f"{GITHUB}/commit/{meta['commit']}" if meta["commit"] else GITHUB)
    footer = footer.replace("{{BUILT}}", meta["built_utc"])
    return {"head": head, "footer": footer}


def nav_html(current: str) -> str:
    items = []
    for href, label in PAGES:
        cur = ' aria-current="page"' if href == current else ""
        items.append(f'<li><a href="{href}"{cur}>{label}</a></li>')
    return (
        '<header class="site-header"><div class="wrap header-inner">'
        # the home page's own <h1> carries the site title, so the brand is only added on other pages
        + ('' if current == "index.html" else '<a class="brand" href="index.html">Building SLAM from Scratch</a>')
        + '<button class="nav-toggle" aria-expanded="false" aria-controls="site-nav">Menu</button>'
        f'<nav id="site-nav" aria-label="Main"><ul>{"".join(items)}</ul></nav>'
        f'<a class="gh-link" href="{GITHUB}">GitHub</a>'
        "</div></header>"
    )


def build(out: Path) -> int:
    errors: list[str] = []
    figures = load_json("figures.json")
    figure_ids = {f["id"] for f in figures["figures"]}
    check_paths(errors)
    check_figure_refs(errors, figure_ids)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(SITE / "assets", out / "assets")
    shutil.copytree(SITE / "data", out / "data")

    # figures: copy from their repository location; record the served file name
    (out / "figures").mkdir()
    for fig in figures["figures"]:
        src = REPO / fig["path"]
        dst_name = fig["id"] + src.suffix.lower()
        shutil.copy2(src, out / "figures" / dst_name)
        fig["file"] = "figures/" + dst_name
    (out / "data" / "figures.json").write_text(json.dumps(figures, indent=1, ensure_ascii=False), encoding="utf-8")

    (out / "data" / "traj").mkdir()
    for dst, src in TRAJECTORIES.items():
        shutil.copy2(REPO / src, out / "data" / "traj" / dst)

    commit = git("rev-parse", "HEAD")
    meta = {
        "commit": commit,
        "commit_short": commit[:7],
        "commit_date": git("log", "-1", "--format=%cs"),
        "built_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "trajectory_sources": TRAJECTORIES,
    }
    # the published file carries no commit or build date; meta stays in memory for the console summary
    (out / "data" / "build.json").write_text(json.dumps({"trajectory_sources": TRAJECTORIES}, indent=1), encoding="utf-8")

    parts = render_partials(meta)
    for page in sorted((SITE / "pages").glob("*.html")):
        html = page.read_text(encoding="utf-8")
        html = re.sub(r"\{\{HEAD ([^}]*)\}\}", lambda m: parts["head"].replace("{{TITLE}}", m.group(1)), html)
        html = html.replace("{{NAV}}", nav_html(page.name))
        html = html.replace("{{LINKS}}", LINKS)
        html = html.replace("{{FOOTER}}", parts["footer"])
        if "{{" in html:
            errors.append(f"{page.name}: unexpanded placeholder")
        (out / page.name).write_text(html, encoding="utf-8")

    (out / ".nojekyll").write_text("", encoding="utf-8")
    (out / MARKER).write_text("output of site/build.py; safe to delete\n", encoding="utf-8")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"site built: {out} ({len(figures['figures'])} figures, commit {meta['commit_short'] or 'unknown'})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(SITE / "_build"), help="output directory (default site/_build)")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    # The output directory is deleted and recreated: only ever do that to a directory this script made.
    if out.exists() and any(out.iterdir()) and not (out / MARKER).exists():
        print(f"refusing to overwrite {out}: it exists, is not empty and was not created by site/build.py",
              file=sys.stderr)
        return 2
    return build(out)


if __name__ == "__main__":
    sys.exit(main())
