/* Renders data/roadmap.json into #roadmap and #bottlenecks. */
document.addEventListener("DOMContentLoaded", async () => {
  const S = window.SLAM;
  const root = document.getElementById("roadmap");
  try {
    const data = await S.loadJSON("roadmap.json");
    root.innerHTML = data.groups.map((g) => `<section class="roadmap-group" id="${S.esc(g.id)}"><h3>${S.esc(g.title)}</h3>
      ${g.items.map((i) => `<div class="rm-item"><div>${S.badge(i.status)}</div><div class="what">${S.rich(i.what)}</div>
        ${i.why || i.evidence ? `<div class="why">${i.why ? S.rich(i.why) : ""}${i.evidence ? ` Evidence: ${i.evidence.map((e) => S.sourceLink(e)).join(", ")}` : ""}</div>` : ""}</div>`).join("")}
    </section>`).join("");
    const b = document.getElementById("bottlenecks");
    if (b) b.innerHTML = `<ul>${data.bottlenecks.map((x) => `<li>${S.rich(x)}</li>`).join("")}</ul>`;
    S.openHashTarget();
  } catch (err) {
    S.fail(root, err);
  }
});
