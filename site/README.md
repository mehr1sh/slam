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
figure listed in `data/figures.json` from its repository path (all figures live in `site/assets/img/`), and
**fails if any cited repository `path` does not exist** or a figure id is unknown. Cite only tracked files: the CI
build checks out the repository and sees nothing else.

## Layout

| path | content |
|---|---|
| `pages/` | one HTML file per page, with `{{HEAD title}}`, `{{NAV}}`, `{{FOOTER}}` placeholders |
| `data/timeline.json` | development log |
| `data/experiments.json` | experiment records and categories |
| `data/figures.json` | figures: repository path, caption, group, experiment |
| `data/roadmap.json` | current limitations, what exists, proposed next steps |
| `templates/` | copy-and-fill templates for a timeline entry and an experiment |
| `assets/img/` | the figures shown on the site |
| `tools/depth_preview.py` | 16-bit depth PNG → viewable 8-bit preview |

## Adding content

- **Experiment:** copy `templates/experiment.json` into the `entries` array of `data/experiments.json`.
  Use category ids from its `categories` list. Cite every number's source file under `sources`.
- **Timeline entry:** copy `templates/timeline-entry.json` into `data/timeline.json`, in order.
- **Figure:** put the image in `assets/img/`, add an object to `data/figures.json` with its `path`, and reference its
  `id` from a page (`<div data-figure="id"></div>`) or from an entry's `figures`.
- **Roadmap:** mark an item `completed` only with an `evidence` path.

Rules: no invented results; state the alignment (SE(3) or Sim(3)), coverage and frame set with every number; report
negative results; use only the TorWIC right-camera streams.
