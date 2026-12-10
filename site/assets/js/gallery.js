/* Renders data/figures.json grouped into #gallery, and any [data-figure] placeholders on other pages. */
document.addEventListener("DOMContentLoaded", async () => {
  const S = window.SLAM;
  const root = document.getElementById("gallery");
  try {
    const data = await S.loadJSON("figures.json");
    const byId = Object.fromEntries(data.figures.map((f) => [f.id, f]));
    const expLink = (f) => (f.experiment ? ` <a class="small" href="experiments.html#${S.esc(f.experiment)}">Experiment →</a>` : "");
    if (root) {
      root.innerHTML = data.groups.map((g) => {
        const figs = data.figures.filter((f) => f.group === g.id);
        if (!figs.length) return "";
        return `<section class="gallery-group" id="${S.esc(g.id)}"><h2>${S.esc(g.title)}</h2>
          <div class="gallery">${figs.map((f) => S.figure(f, { title: true }).replace("</figcaption>", `${expLink(f)}</figcaption>`)).join("")}</div></section>`;
      }).join("");
      S.anchors();
      S.openHashTarget();
    }
    document.querySelectorAll("[data-figure]").forEach((el) => {
      el.outerHTML = S.figure(byId[el.dataset.figure]) || "";
    });
  } catch (err) {
    S.fail(root || document.querySelector("[data-figure]"), err);
  }
});
