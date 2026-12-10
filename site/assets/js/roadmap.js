/* Renders data/roadmap.json into #roadmap and #bottlenecks. */
document.addEventListener("DOMContentLoaded", async () => {
  const S = window.SLAM;
  const root = document.getElementById("roadmap");
  try {
    const data = await S.loadJSON("roadmap.json");
    root.innerHTML = data.groups.map((g) => `<section class="roadmap-group" id="${S.esc(g.id)}"><h3>${S.esc(g.title)}</h3>
      <ul>${g.items.map((i) => {
        const why = i.why ? ` ${S.rich(i.why)}` : "";
        const ev = i.evidence ? ` Evidence: ${i.evidence.map((e) => S.sourceLink(e)).join(", ")}.` : "";
        return `<li>${S.rich(i.what)}.${why}${ev}</li>`;
      }).join("")}</ul>
    </section>`).join("");
    const b = document.getElementById("bottlenecks");
    if (b) b.innerHTML = `<ul>${data.bottlenecks.map((x) => `<li>${S.rich(x)}</li>`).join("")}</ul>`;
    S.openHashTarget();
  } catch (err) {
    S.fail(root, err);
  }
});
