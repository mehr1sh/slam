# Project website (`site/`)

Static research log for GitHub Pages: plain HTML, CSS and vanilla JavaScript, with content in JSON.
Published at https://mehr1sh.github.io/slam/ by `.github/workflows/site.yml` on every push to `main`
that touches `site/` or the repository files the site displays.

## Build and preview

```bash
python3 site/build.py                       # -> site/_build/ (ignored); standard library only
python3 -m http.server -d site/_build 8000  # http://localhost:8000/
```

Open it over HTTP, not from disk (the pages fetch `data/*.json`). All links are relative, so the same build
works under `/slam/`.

`build.py` expands the partials in `partials/` into `pages/*.html`, copies `assets/` and `data/`, copies each
figure listed in `data/figures.json` **from its repository path** (nothing is duplicated in Git except the
three generated images in `assets/img/`), copies the plotted trajectory files, writes `data/build.json`
(commit, build time) and **fails if any cited repository `path` does not exist** or a figure id is unknown.

## Layout

| path | content |
|---|---|
| `pages/` | one HTML file per page, with `{{HEAD title}}`, `{{NAV}}`, `{{FOOTER}}` placeholders |
| `data/timeline.json` | chronological development log |
| `data/experiments.json` | experiment records and categories |
| `data/figures.json` | curated figures: repository path, caption, group, experiment |
| `data/roadmap.json` | progress and roadmap items with status and evidence |
| `templates/` | copy-and-fill templates for a timeline entry and an experiment |
| `assets/img/` | images made for the site: depth previews (`tools/depth_preview.py`) and a Blender still |
| `tools/depth_preview.py` | 16-bit depth PNG → viewable 8-bit preview |

## Adding content

- **Experiment:** copy `templates/experiment.json` into the `entries` array of `data/experiments.json`.
  Use category ids from its `categories` list; status one of current, completed, experimental, superseded,
  negative, inconclusive, historical, in-progress. Cite every number's source file under `sources`.
- **Timeline entry:** copy `templates/timeline-entry.json` into `data/timeline.json`, in date order.
  Commits not on GitHub get `"published": false`.
- **Figure:** add an object to `data/figures.json` with the repository `path` of a tracked image; reference its
  `id` from an entry's `figures`.
- **Roadmap:** mark an item `completed` only with an `evidence` path.

Rules: no invented results; label synthetic (Bunny) vs real (TUM) data; keep experimental ICP separate from
production; include negative and superseded results.

Regenerate the Blender still (read-only render of the tracked scene):
`blender -b results/blender/bunny_slam_demo.blend --python tools/figures/render_trajectory_overview.py -- site/assets/img/blender_trajectories_overview.png`
