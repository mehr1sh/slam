/* Top-down (world X–Z) camera-centre plot and per-frame position error, drawn from the tracked trajectory
   files copied by site/build.py from site/assets/data/traj/ into data/traj/. Read-only; no estimation. */
document.addEventListener("DOMContentLoaded", async () => {
  const S = window.SLAM;
  const el = document.getElementById("traj-chart");
  if (!el) return;
  const series = [
    { key: "gt", file: "bunny_groundtruth.txt", label: "Ground truth", color: "#2f8f3a", src: "site/assets/data/traj/bunny_groundtruth.txt", dash: "5 3" },
    { key: "ref", file: "bunny_reference_pnp.txt", label: "Legacy reference PnP (OpenCV, book)", color: "#e08a00", src: "site/assets/data/traj/bunny_reference_pnp.txt" },
    { key: "t0", file: "bunny_scratch_pnp.csv", label: "Scratch PnP odometry (frozen T0 run)", color: "#1aa6c8", src: "site/assets/data/traj/bunny_scratch_pnp.csv" },
    { key: "icp", file: "bunny_icp_pose_graph.txt", label: "Experimental ICP + pose graph", color: "#c03fb8", src: "site/assets/data/traj/bunny_icp_pose_graph.txt" },
  ];
  const parse = (txt, csv) => {
    const rows = [];
    txt.split(/\r?\n/).forEach((line) => {
      if (!line.trim() || line.startsWith("#") || /^[a-z]/i.test(line)) return;
      const v = line.split(csv ? "," : /\s+/).filter((x) => x !== "").map(Number);
      rows.push({ x: v[1], y: v[2], z: v[3] });
    });
    return rows;
  };
  try {
    for (const s of series) {
      const r = await fetch(`data/traj/${s.file}`);
      if (!r.ok) throw new Error(`data/traj/${s.file}: HTTP ${r.status}`);
      s.pts = parse(await r.text(), s.file.endsWith(".csv"));
    }
    const gt = series[0].pts;
    series.forEach((s) => {
      s.err = s.pts.map((p, i) => Math.hypot(p.x - gt[i].x, p.y - gt[i].y, p.z - gt[i].z));
      s.ate = Math.sqrt(s.err.reduce((a, e) => a + e * e, 0) / s.err.length);
    });

    const W = 640, H = 470, pad = 44;
    const all = series.flatMap((s) => s.pts);
    const xs = all.map((p) => p.x), zs = all.map((p) => p.z);
    const minX = Math.min(...xs), maxX = Math.max(...xs), minZ = Math.min(...zs), maxZ = Math.max(...zs);
    const span = Math.max(maxX - minX, maxZ - minZ) * 1.05;
    const cx = (minX + maxX) / 2, cz = (minZ + maxZ) / 2;
    const sc = (Math.min(W, H) - 2 * pad) / span;
    const X = (x) => W / 2 + (x - cx) * sc, Y = (z) => H / 2 - (z - cz) * sc;
    const ticks = [-0.4, -0.2, 0, 0.2, 0.4];
    const grid = ticks.map((t) => `<line x1="${X(t)}" y1="${pad / 2}" x2="${X(t)}" y2="${H - pad / 2}" stroke="#eee"/><text x="${X(t)}" y="${H - 6}" font-size="11" text-anchor="middle" fill="#777">${t}</text>
      <line x1="${pad / 2}" y1="${Y(t)}" x2="${W - pad / 2}" y2="${Y(t)}" stroke="#eee"/><text x="4" y="${Y(t) + 4}" font-size="11" fill="#777">${t}</text>`).join("");
    const lines = series.map((s) => `<polyline data-k="${s.key}" fill="none" stroke="${s.color}" stroke-width="${s.key === "gt" ? 2.2 : 1.8}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} points="${s.pts.map((p) => `${X(p.x).toFixed(1)},${Y(p.z).toFixed(1)}`).join(" ")}"/>`).join("");
    const start = `<circle cx="${X(gt[0].x)}" cy="${Y(gt[0].z)}" r="4" fill="#222"/><text x="${X(gt[0].x) + 7}" y="${Y(gt[0].z) + 14}" font-size="11" fill="#222">frame 0</text>`;
    const top = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Top-down view of camera trajectories">${grid}${lines}${start}
      <text x="${W - 8}" y="${H - 22}" font-size="11" text-anchor="end" fill="#777">world X (m) →</text><text x="8" y="14" font-size="11" fill="#777">world Z (m)</text></svg>`;

    const EH = 220, maxE = Math.max(...series.flatMap((s) => s.err)) * 1.08;
    const EX = (i) => pad + (i / 35) * (W - pad - 10), EY = (e) => EH - 26 - (e / maxE) * (EH - 40);
    const eticks = [0, 0.1, 0.2, 0.3].filter((t) => t <= maxE);
    const egrid = eticks.map((t) => `<line x1="${pad}" y1="${EY(t)}" x2="${W - 10}" y2="${EY(t)}" stroke="#eee"/><text x="${pad - 6}" y="${EY(t) + 4}" font-size="11" text-anchor="end" fill="#777">${t.toFixed(1)}</text>`).join("")
      + [0, 5, 10, 15, 20, 25, 30, 35].map((f) => `<text x="${EX(f)}" y="${EH - 8}" font-size="11" text-anchor="middle" fill="#777">${f}</text>`).join("");
    const elines = series.slice(1).map((s) => `<polyline data-k="${s.key}" fill="none" stroke="${s.color}" stroke-width="1.8" points="${s.err.map((e, i) => `${EX(i).toFixed(1)},${EY(e).toFixed(1)}`).join(" ")}"/>`).join("");
    const errSvg = `<svg viewBox="0 0 ${W} ${EH}" role="img" aria-label="Position error per frame">${egrid}${elines}<text x="${pad}" y="12" font-size="11" fill="#777">position error vs ground truth (m)</text><text x="${W - 10}" y="${EH - 22}" font-size="11" text-anchor="end" fill="#777">frame →</text></svg>`;

    el.innerHTML = `<div class="controls">${series.map((s) => `<label><input type="checkbox" checked data-k="${s.key}"> <span style="color:${s.color}">■</span> ${S.esc(s.label)}</label>`).join("")}</div>${top}${errSvg}
      <div class="table-wrap"><table class="chart-table"><thead><tr><th>Trajectory</th><th class="num">ATE RMSE (recomputed here)</th><th class="num">Frame-35 error</th><th>File</th></tr></thead><tbody>
      ${series.slice(1).map((s) => `<tr><td><span style="background:${s.color}"></span>${S.esc(s.label)}</td><td class="num">${(s.ate * 1000).toFixed(2)} mm</td><td class="num">${(s.err[35] * 1000).toFixed(1)} mm</td><td><code>${S.esc(s.src)}</code></td></tr>`).join("")}
      </tbody></table></div>`;
    el.querySelectorAll("input[data-k]").forEach((cb) => cb.addEventListener("change", () => {
      el.querySelectorAll(`polyline[data-k="${cb.dataset.k}"]`).forEach((p) => (p.style.display = cb.checked ? "" : "none"));
    }));
  } catch (err) {
    S.fail(el, err);
  }
});
