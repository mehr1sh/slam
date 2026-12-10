/* Renders data/experiments.json into #experiments with category / status filters and text search.
   Filter state is kept in the URL query (?cat=icp&status=negative&q=ransac) so views can be linked. */
document.addEventListener("DOMContentLoaded", async () => {
  const S = window.SLAM;
  const root = document.getElementById("experiments");
  const filters = document.getElementById("exp-filters");
  const count = document.getElementById("exp-count");
  try {
    const [data, figs] = await Promise.all([S.loadJSON("experiments.json"), S.figureMap()]);
    const catLabel = Object.fromEntries(data.categories.map((c) => [c.id, c.label]));
    const statuses = [...new Set(data.entries.map((e) => e.status))];
    const params = new URLSearchParams(location.search);
    const state = { cat: params.get("cat") || "", status: params.get("status") || "", q: params.get("q") || "" };

    filters.innerHTML = `
      <input type="search" id="exp-q" placeholder="Search experiments (e.g. RANSAC, depth edge, timing)" aria-label="Search experiments" value="${S.esc(state.q)}">
      <div class="filters" role="group" aria-label="Category"><span class="filter-label">Category</span>
        <button class="chip" data-cat="" aria-pressed="${!state.cat}">All</button>
        ${data.categories.map((c) => `<button class="chip" data-cat="${c.id}" aria-pressed="${state.cat === c.id}">${S.esc(c.label)}</button>`).join("")}
      </div>
      <div class="filters" role="group" aria-label="Status"><span class="filter-label">Status</span>
        <button class="chip" data-status="" aria-pressed="${!state.status}">Any</button>
        ${statuses.map((s) => `<button class="chip" data-status="${s}" aria-pressed="${state.status === s}">${S.esc(s.replace(/-/g, " "))}</button>`).join("")}
      </div>`;

    const block = (title, html) => (html ? `<dt>${title}</dt><dd>${html}</dd>` : "");
    const paras = (arr) => (arr && arr.length ? `<ul>${arr.map((x) => `<li>${S.rich(x)}</li>`).join("")}</ul>` : "");

    const render = (e) => {
      const figures = (e.figures || []).map((id) => figs[id]).filter(Boolean);
      const res = e.results || {};
      return `<article class="exp" id="${S.esc(e.id)}">
          <span class="meta">${S.esc(e.date)} · ${e.categories.map((c) => S.esc(catLabel[c] || c)).join(", ")}</span> ${S.badge(e.status)}
          <h3>${S.rich(e.title)}</h3>
          <p class="one-line">${S.rich(e.one_line)}</p>
        <div class="exp-body">
          <dl>
            ${block("Objective", S.rich(e.objective))}
            ${block("Motivation", S.rich(e.motivation))}
            ${block("Hypothesis", e.hypothesis ? S.rich(e.hypothesis) : '<span class="muted">Not documented.</span>')}
            ${block("Method", S.rich(e.method))}
            ${block("Dataset", S.rich(e.dataset))}
            ${block("Configuration", S.rich(e.config))}
            ${block("Source", S.sourcesList(e.sources))}
          </dl>
          <h4>Results</h4>
          ${S.table(res.table)}${paras(res.notes)}
          ${figures.length ? `<div class="fig-row">${figures.map((f) => S.figure(f)).join("")}</div>` : ""}
          <dl>
            ${block("Interpretation", S.rich(e.interpretation))}
            ${block("Limitations", paras(e.limitations))}
            ${block("Conclusion", S.rich(e.conclusion))}
          </dl>
          ${e.reproduce && e.reproduce.length ? `<h4>Reproduce</h4><pre><code>${S.esc(e.reproduce.join("\n"))}</code></pre>` : ""}
          ${e.warnings && e.warnings.length ? `<div class="note warn">${e.warnings.map((w) => `<p>${S.rich(w)}</p>`).join("")}</div>` : ""}
          <p class="small"><a href="#${S.esc(e.id)}">Permalink</a></p>
        </div>
      </article>`;
    };

    const text = (e) => JSON.stringify([e.title, e.one_line, e.objective, e.method, e.config, e.interpretation, e.conclusion, e.categories.map((c) => catLabel[c])]).toLowerCase();

    const apply = () => {
      const q = state.q.trim().toLowerCase();
      const shown = data.entries.filter((e) => (!state.cat || e.categories.includes(state.cat)) && (!state.status || e.status === state.status) && (!q || text(e).includes(q)));
      let html = shown.map(render).join("");
      if (!shown.length) {
        html = state.cat === "edge"
          ? `<div class="empty-state">No edge-deployment experiment has been run yet. Target hardware, latency, memory and power measurements are planned; see the <a href="roadmap.html#edge">roadmap</a>.</div>`
          : `<div class="empty-state">No experiment matches these filters.</div>`;
      }
      root.innerHTML = html;
      count.textContent = `${shown.length} of ${data.entries.length} experiments shown`;
      filters.querySelectorAll("[data-cat]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.cat === state.cat)));
      filters.querySelectorAll("[data-status]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.status === state.status)));
      const p = new URLSearchParams();
      if (state.cat) p.set("cat", state.cat);
      if (state.status) p.set("status", state.status);
      if (state.q) p.set("q", state.q);
      const qs = p.toString();
      history.replaceState(null, "", `${location.pathname}${qs ? "?" + qs : ""}${location.hash}`);
    };

    filters.addEventListener("click", (ev) => {
      const b = ev.target.closest("button");
      if (!b) return;
      if ("cat" in b.dataset) state.cat = b.dataset.cat;
      if ("status" in b.dataset) state.status = b.dataset.status;
      apply();
    });
    filters.querySelector("#exp-q").addEventListener("input", (ev) => { state.q = ev.target.value; apply(); });
    apply();
    S.openHashTarget();
  } catch (err) {
    S.fail(root, err);
  }
});
