/* Shared helpers. Vanilla JS, no dependencies. All URLs are relative so the site works under /slam/. */
(function () {
  "use strict";
  const REPO = "https://github.com/mehr1sh/slam";

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  /* Content strings are authored in this repository (data/*.json) and may contain a small set of inline
     tags (<code>, <em>, <strong>, <a>, <sub>, <sup>, <br>). Anything else is escaped. */
  const ALLOWED = /^<\/?(code|em|strong|sub|sup|br|a(\s+href="[^"<>]*")?)\s*\/?>$/i;
  function rich(s) {
    return String(s ?? "").split(/(<[^>]+>)/g).map((part) => (part.startsWith("<") ? (ALLOWED.test(part) ? part : esc(part)) : esc(part).replace(/&amp;([a-z]+|#\d+);/g, "&$1;"))).join("");
  }

  const gh = (path, line) => {
    const clean = String(path).replace(/^\/+/, "");
    const kind = clean.endsWith("/") ? "tree" : "blob";
    return `${REPO}/${kind}/main/${clean}${line ? "#" + line : ""}`;
  };

  function badge(status, label) {
    const text = label || String(status).replace(/-/g, " ");
    return esc(text);
  }



  function table(t) {
    if (!t) return "";
    const num = t.numeric || [];
    const head = t.columns.map((c, i) => `<th${num.includes(i) ? ' class="num"' : ""}>${rich(c)}</th>`).join("");
    const rows = t.rows.map((r) => {
      const hl = Array.isArray(r) ? false : r.highlight;
      const cells = Array.isArray(r) ? r : r.cells;
      return `<tr${hl ? ' class="hl"' : ""}>${cells.map((c, i) => `<td${num.includes(i) ? ' class="num"' : ""}>${rich(c)}</td>`).join("")}</tr>`;
    }).join("");
    return `<div class="table-wrap"><table>${t.caption ? `<caption>${rich(t.caption)}</caption>` : ""}<thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  function figure(fig, opts = {}) {
    if (!fig) return "";
    const src = fig.file || fig.path;
    const origin = fig.generated ? `Generated for this site: ${rich(fig.generated)}` : "";
    return `<figure id="fig-${esc(fig.id)}"><a class="img" href="${esc(src)}"><img src="${esc(src)}" alt="${esc(fig.alt || fig.title)}" loading="lazy"></a>
      ${opts.title ? `<h3>${rich(fig.title)}</h3>` : ""}<figcaption>${opts.title ? "" : `<strong>${rich(fig.title)}.</strong> `}${rich(fig.caption)}${origin ? `<span class="src">${origin}</span>` : ""}</figcaption></figure>`;
  }

  const cache = {};
  function loadJSON(name) {
    if (!cache[name]) {
      cache[name] = fetch(`data/${name}`, { cache: "no-cache" }).then((r) => {
        if (!r.ok) throw new Error(`data/${name}: HTTP ${r.status}`);
        return r.json();
      });
    }
    return cache[name];
  }
  async function figureMap() {
    const data = await loadJSON("figures.json");
    const m = {};
    data.figures.forEach((f) => (m[f.id] = f));
    return m;
  }

  function fail(el, err) {
    if (el) el.innerHTML = `<div class="note caveat"><p><strong>Could not load content.</strong> ${esc(err.message)}. If you opened the file directly from disk, serve the built site over HTTP instead (see the site README).</p></div>`;
    console.error(err);
  }

  function initNav() {
    const btn = document.querySelector(".nav-toggle");
    const nav = document.getElementById("site-nav");
    if (!btn || !nav) return;
    btn.addEventListener("click", () => {
      const open = nav.classList.toggle("open");
      btn.setAttribute("aria-expanded", String(open));
    });
  }


  /* open a <details> targeted by the URL hash (timeline / experiments deep links) */
  function openHashTarget() {
    if (!location.hash) return;
    const el = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (!el) return;
    const d = el.tagName === "DETAILS" ? el : el.querySelector("details") || el.closest("details");
    if (d) d.open = true;
    el.scrollIntoView();
  }

  window.SLAM = { REPO, esc, rich, gh, badge, table, figure, loadJSON, figureMap, fail, openHashTarget };
  document.addEventListener("DOMContentLoaded", () => { initNav(); });
})();
