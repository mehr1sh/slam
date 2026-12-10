/* Renders data/timeline.json into #timeline. */
document.addEventListener("DOMContentLoaded", async () => {
  const S = window.SLAM;
  const root = document.getElementById("timeline");
  const note = document.getElementById("dating-note");
  try {
    const [data, figs] = await Promise.all([S.loadJSON("timeline.json"), S.figureMap()]);
    if (note) note.innerHTML = `<p><strong>About the dates.</strong> ${S.rich(data.dating_note)}</p>`;
    const list = (title, items) => (items && items.length ? `<h4>${title}</h4><ul>${items.map((i) => `<li>${S.rich(i)}</li>`).join("")}</ul>` : "");
    const para = (title, text) => (text ? `<h4>${title}</h4><p>${S.rich(text)}</p>` : "");
    root.innerHTML = data.entries.map((e) => {
      const figures = (e.figures || []).map((id) => figs[id]).filter(Boolean);
      return `<li class="tl-entry ${S.esc(e.kind)}" id="${S.esc(e.id)}">
          <div class="tl-meta"><span class="tl-date">${S.esc(e.date)}</span> · <span class="muted small">${S.esc(e.phase)}</span>
            ${S.badge(e.status)} ${S.badge(e.kind === "reference" ? "reference" : e.kind === "experimental" ? "experimental" : e.kind === "infrastructure" ? "historical" : "independent", e.kind)}</div>
            <h3>${S.rich(e.title)}</h3>
            <p class="summary">${S.rich(e.summary)}</p>
          <div class="tl-body">
            ${e.date_note ? `<p class="small muted">Date: ${S.rich(e.date_note)}</p>` : ""}
            ${para("Objective", e.objective)}
            <div class="grid">
              <div>${list("What was implemented", e.implemented)}${para("Reuse and independence", e.reuse)}${para("Code lineage", e.lineage)}</div>
              <div>${list("Concepts", e.concepts)}${list("Results", e.results)}</div>
            </div>
            ${figures.length ? `<h4>Visual evidence</h4><div class="fig-row">${figures.map((f) => S.figure(f)).join("")}</div>` : ""}
            ${e.sources && e.sources.length ? `<h4>Source files</h4>${S.sourcesList(e.sources)}` : ""}
            ${e.commits && e.commits.length ? `<h4>Commits</h4>${S.commitList(e.commits)}` : ""}
            ${e.caveats && e.caveats.length ? `<div class="note caveat">${e.caveats.map((c) => `<p>${S.rich(c)}</p>`).join("")}</div>` : ""}
          </div>
      </li>`;
    }).join("");
    S.openHashTarget();
  } catch (err) {
    S.fail(root, err);
  }
});
