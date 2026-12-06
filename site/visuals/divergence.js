/* Per-article divergence: a scatter against article properties and a sortable table,
   and the cross-tab of text clusters against link communities. */
(function () {
  "use strict";
  const V = window.V, D = V.D;
  const DREPS = [["sbert", "Sentence-BERT, lead"], ["svd", "TF-IDF, full text"], ["svd_lead", "TF-IDF, lead"], ["sbert_full", "Sentence-BERT, full article"]];
  const XS = {
    degree: { label: "Body links", get: (c, i) => (c.degree[i] > 0 ? Math.log10(c.degree[i]) : null), ticks: [1, 2, 5, 10, 20, 50, 100, 300, 1000].map((v) => ({ v: Math.log10(v), label: String(v) })) },
    part: { label: "Participation coefficient (bridging)", get: (c, i) => c.factors.participation[i], ticks: [0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => ({ v, label: String(v) })) },
    btw: { label: "Betweenness (log)", get: (c, i) => c.factors.log_betweenness[i], ticks: [0, 2, 4, 6, 8, 10, 12, 14].map((v) => ({ v, label: String(v) })) },
    within: { label: "Within-community degree (z)", get: (c, i) => c.factors.within_z[i], ticks: [-2, 0, 2, 4, 6, 8, 10, 14].map((v) => ({ v, label: String(v) })) },
    nav: { label: "Share of links that come from navigation boxes", get: (c, i) => c.factors.nav_share[i], ticks: [0, 0.25, 0.5, 0.75, 1].map((v) => ({ v, label: V.pct(v) })) },
    len: { label: "Article length (log characters)", get: (c, i) => c.factors.log_length[i], ticks: [6, 7, 8, 9, 10, 11, 12].map((v) => ({ v, label: String(v) })) },
    sil: { label: "Text silhouette", get: (c, i) => c.factors.text_silhouette[i], ticks: [-0.4, -0.2, 0, 0.2, 0.4, 0.6].map((v) => ({ v, label: String(v) })) },
  };
  const ROLE = { R1: "ultra-peripheral", R2: "peripheral", R3: "non-hub connector", R4: "non-hub kinless", R5: "provincial hub", R6: "connector hub", R7: "kinless hub" };

  V.register("divergence", "Divergence", function (host) {
    const c = V.corpus(V.p("corpus", "arizona"));
    const S = { rep: V.p("drep", "sbert"), x: V.p("x", "degree"), sort: V.p("sort", "ndi"), dir: -1, sigOnly: V.p("sigonly", "0") === "1", lists: V.p("lists", "0") === "1", q: "", sel: +V.p("sel", -1) };
    const d = () => c.div[S.rep];
    const tested = () => c.div[S.rep].ndi.map((v) => v != null);
    const bar = V.h("div", { class: "controls" }), summary = V.h("div", { class: "tiles" });
    const grid = V.h("div", { class: "div-grid" });
    host.append(bar, summary, grid);

    /* ----- summary tiles ----- */
    function tiles() {
      summary.replaceChildren();
      const n = c.div.sbert.ndi.filter((v) => v != null).length;
      const sig = (k) => c.div[k].sig.filter((s) => s === 1).length;
      const all = c.div.sbert.sig.filter((s, i) => s === 1 && c.div.svd.sig[i] === 1 && c.div.svd_lead.sig[i] === 1 && c.div.sbert_full.sig[i] === 1).length;
      const tile = (big, text) => V.h("div", { class: "tile" }, V.h("b", null, big), V.h("span", null, text));
      summary.append(tile(V.int(n), `articles tested of ${V.int(c.n)} (the rest have too few body links)`),
        ...DREPS.map(([k, t]) => tile(V.int(sig(k)), `significant: ${t}`)), tile(V.int(all), "significant under all four"));
    }

    /* ----- scatter ----- */
    const plot = V.h("div", { class: "surface plot" });
    const plotBox = V.h("div", { class: "map-panel" }, V.h("div", { class: "map-title" }, "Divergence against article properties"), plot);
    let scatter;
    function colours() {
      const dv = d(), col = [], rad = [];
      for (let i = 0; i < c.n; i++) {
        col.push(dv.sig[i] === 1 ? V.palette[1] : "#9dc8f7");
        rad.push(dv.sig[i] === 1 ? 5.4 : 3.3);
      }
      return { col, rad };
    }
    function drawScatter() {
      const dv = d(), X = XS[S.x];
      const x = c.degree.map((_, i) => X.get(c, i)), y = dv.ndi.slice();
      const include = x.map((v, i) => v != null && y[i] != null && (!S.lists || c.list_page[i] === 1));
      const { col, rad } = colours();
      const xs = x.filter((v, i) => include[i]), lo = Math.min(...xs), hi = Math.max(...xs), pad = (hi - lo) * 0.04 || 0.1;
      if (!scatter) {
        scatter = new V.Scatter(plot, { axes: true, label: "Divergence against an article property", xTicks: [], yTicks: [0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => ({ v, label: v.toFixed(1) })), yLabel: "Divergence (percentile of links farther than text neighbours)",
          onHover: (i, e) => { if (i >= 0 && e) V.tip.show(`<b>${V.esc(c.titles[i])}</b><br>Divergence ${V.f2(d().ndi[i])}, q ${V.sci(d().q[i])}${d().sig[i] === 1 ? " · significant" : ""}<br>${c.degree[i]} body links`, e.clientX, e.clientY); else V.tip.hide(); },
          onClick: (i) => { if (i >= 0) pick(i); } });
      }
      scatter.o.xTicks = X.ticks.filter((t) => t.v >= lo - pad && t.v <= hi + pad); scatter.o.xLabel = X.label;
      scatter.setPoints({ x, y, include, color: col, radius: rad, bounds: [lo - pad, hi + pad, 0, 1.02] });
      scatter.setFocus(S.sel >= 0 ? S.sel : null, [], []);
    }

    /* ----- table ----- */
    const COLS = [["title", "Article"], ["degree", "Links"], ["ndi", "Divergence"], ["q", "q"], ["sig", "Significant under"], ["list", "List"], ["part", "Participation"], ["role", "Role"]];
    const tableBox = V.h("div", { class: "tbl-wrap tall" });
    const info = V.h("p", { class: "muted small" });
    function rows() {
      const dv = d(), q = S.q.trim().toLowerCase(), out = [];
      for (let i = 0; i < c.n; i++) {
        if (dv.ndi[i] == null) continue;
        if (S.sigOnly && dv.sig[i] !== 1) continue;
        if (S.lists && c.list_page[i] !== 1) continue;
        if (q && !c.titles[i].toLowerCase().includes(q)) continue;
        out.push(i);
      }
      const val = { title: (i) => c.titles[i], degree: (i) => c.degree[i], ndi: (i) => dv.ndi[i], q: (i) => dv.q[i], sig: (i) => DREPS.filter(([k]) => c.div[k].sig[i] === 1).length, list: (i) => c.list_page[i], part: (i) => c.factors.participation[i] ?? -1, role: (i) => c.role[i] || "" }[S.sort];
      return out.sort((a, b) => { const x = val(a), y = val(b); return (x < y ? -1 : x > y ? 1 : 0) * S.dir; });
    }
    function drawTable() {
      const r = rows(), shown = r.slice(0, 400);
      info.textContent = `${V.int(r.length)} articles${r.length > 400 ? " (first 400 shown)" : ""}. Click a row to mark it on the plot; click a column to sort.`;
      const dv = d();
      const th = COLS.map(([k, t]) => V.h("th", { class: S.sort === k ? "sorted" : "", onclick: () => { S.dir = S.sort === k ? -S.dir : (k === "title" || k === "role" ? 1 : -1); S.sort = k; V.setp("sort", k); drawTable(); } }, t + (S.sort === k ? (S.dir < 0 ? " ▼" : " ▲") : "")));
      const tbody = V.h("tbody", null, shown.map((i) => V.h("tr", { class: i === S.sel ? "on" : "", "data-i": i, onclick: () => pick(i) },
        V.h("td", null, c.titles[i]), V.h("td", null, String(c.degree[i])), V.h("td", null, V.f2(dv.ndi[i])), V.h("td", null, V.sci(dv.q[i])),
        V.h("td", { class: "dots" }, DREPS.map(([k, t]) => V.h("i", { title: t, class: c.div[k].sig[i] === 1 ? "yes" : "" }))),
        V.h("td", null, c.list_page[i] === 1 ? "yes" : ""), V.h("td", null, V.f2(c.factors.participation[i])), V.h("td", null, c.role[i] ? `${c.role[i]} ${ROLE[c.role[i]] || ""}` : "–"))));
      tableBox.replaceChildren(V.h("table", { class: "data sortable" }, V.h("thead", null, V.h("tr", null, th)), tbody));
    }
    const card = V.h("div", { class: "card sel" });
    function pick(i) {
      S.sel = S.sel === i ? -1 : i; V.setp("sel", S.sel >= 0 ? S.sel : null);
      scatter.setFocus(S.sel >= 0 ? S.sel : null, [], []);
      tableBox.querySelectorAll("tr.on").forEach((r) => r.classList.remove("on"));
      const row = tableBox.querySelector(`tr[data-i="${S.sel}"]`);
      if (row) { row.classList.add("on"); row.scrollIntoView({ block: "nearest" }); }
      drawCard();
    }
    function drawCard() {
      card.replaceChildren();
      if (S.sel < 0) { card.append(V.h("h4", null, "Article"), V.h("p", { class: "muted" }, "Click a point or a row.")); return; }
      const i = S.sel;
      card.append(V.h("h4", null, "Article"), V.h("a", { class: "art-title", href: V.wiki(c.ids[i]), target: "_blank", rel: "noopener" }, c.titles[i], " ↗"),
        V.h("dl", null, ...DREPS.flatMap(([k, t]) => [V.h("dt", null, t), V.h("dd", null, c.div[k].ndi[i] == null ? "not tested" : `${V.f2(c.div[k].ndi[i])}, q ${V.sci(c.div[k].q[i])}${c.div[k].sig[i] === 1 ? " ✓" : ""}`)]),
          V.h("dt", null, "Body links"), V.h("dd", null, String(c.degree[i])), V.h("dt", null, "Participation"), V.h("dd", null, V.f2(c.factors.participation[i]))),
        V.h("button", { type: "button", class: "mini", onclick: () => V.go("map", { corpus: c.id, sel: i, color: "link" }) }, "Show on the map"));
    }

    bar.append(V.select("Divergence from", DREPS, S.rep, (v) => { S.rep = v; V.setp("drep", v); tiles(); drawScatter(); drawTable(); }),
      V.select("Plot against", Object.entries(XS).map(([k, v]) => [k, v.label]), S.x, (v) => { S.x = v; V.setp("x", v); drawScatter(); }),
      V.segmented("Show", [["0", "All tested"], ["1", "Significant only"]], S.sigOnly ? "1" : "0", (v) => { S.sigOnly = v === "1"; V.setp("sigonly", v); drawTable(); }),
      V.segmented("Pages", [["0", "All"], ["1", "List pages only"]], S.lists ? "1" : "0", (v) => { S.lists = v === "1"; V.setp("lists", v); drawScatter(); drawTable(); }),
      V.h("label", { class: "ctl" }, V.h("span", null, "Search"), V.h("input", { type: "search", placeholder: "Filter by title…", oninput: (e) => { S.q = e.target.value; drawTable(); } })));
    grid.append(plotBox, V.h("div", { class: "div-side" }, card), V.h("div", { class: "div-table" }, info, tableBox));
    tiles(); drawScatter(); drawTable(); drawCard();
  }, { blurb: "Which articles' links stray farthest from their text neighbours. The divergence score is the share of other articles that are closer in text than a linked one, averaged over the article's links; orange marks the articles that are significant after correcting for testing many." });

  /* ================= text clusters against link communities ================= */
  V.register("crosstab", "Text vs links", function (host) {
    const c = V.corpus(V.p("corpus", "arizona"));
    const S = { rep: V.p("rep", "sbert"), algo: V.p("algo", "kmeans"), ri: +V.p("res", D.resolutions.indexOf(c.selected)), norm: V.p("norm", "count") };
    const bar = V.h("div", { class: "controls" }), out = V.h("div", { class: "cross" }), list = V.h("div", { class: "card cell-list" });
    host.append(bar, out, list);
    const selectedRi = D.resolutions.indexOf(c.selected);

    function compute() {
      const text = c.text[`${S.algo}_${S.rep}`], link = c.comm[D.resolutions[S.ri]];
      const rows = new Map(), cols = new Map(), cell = new Map();
      for (let i = 0; i < c.n; i++) {
        const t = text[i], l = link[i];
        rows.set(t, (rows.get(t) || 0) + 1);
        const lk = l < 0 ? "none" : l;
        cols.set(lk, (cols.get(lk) || 0) + 1);
        const key = t + "|" + lk;
        if (!cell.has(key)) cell.set(key, []);
        cell.get(key).push(i);
      }
      let rowKeys = [...rows.keys()].filter((t) => t >= 0).sort((a, b) => rows.get(b) - rows.get(a));
      if (rows.has(-1)) rowKeys.push(-1);
      let colKeys = [...cols.keys()].filter((l) => l !== "none" && cols.get(l) >= 5);
      const small = [...cols.keys()].filter((l) => l !== "none" && cols.get(l) < 5);
      const best = (l) => { let b = -1, bn = -1; rowKeys.forEach((t, ri) => { const n = (cell.get(t + "|" + l) || []).length; if (n > bn) { bn = n; b = ri; } }); return [b, bn]; };
      colKeys.sort((a, b) => { const [ra, na] = best(a), [rb, nb] = best(b); return ra - rb || nb - na; });
      const colLabel = new Map(colKeys.map((l) => [l, `c${l}`]));
      if (small.length) { colKeys.push("small"); colLabel.set("small", "<5"); cols.set("small", small.reduce((s, l) => s + cols.get(l), 0)); small.forEach((l) => { rowKeys.forEach((t) => { const k2 = t + "|small"; const add = cell.get(t + "|" + l) || []; if (add.length) cell.set(k2, (cell.get(k2) || []).concat(add)); }); }); }
      if (cols.has("none")) { colKeys.push("none"); colLabel.set("none", "none"); }
      return { text, link, rows, cols, cell, rowKeys, colKeys, colLabel };
    }

    function draw() {
      out.replaceChildren(); list.replaceChildren(); list.hidden = true;
      const m = compute();
      const ami = V.ami(m.text, m.link);
      const head = V.h("div", { class: "cross-head" }, V.h("div", { class: "big" }, V.f3(ami)),
        V.h("p", null, "AMI between these text clusters and these link communities, over articles with a body link and a text cluster. Rows are text clusters, columns are link communities (c = community; <5 merges the small ones; none = no body link). Click a cell to list its articles."));
      const cw = 34, rh = 24, lw = 74, th = 28;
      const W = lw + m.colKeys.length * cw + 50, H = th + m.rowKeys.length * rh + 30;
      const svg = V.s("svg", { viewBox: `0 0 ${W} ${H}`, class: "heat", width: W, height: H, role: "img", "aria-label": "Counts of articles by text cluster and link community" });
      const val = (t, l) => { const n = (m.cell.get(t + "|" + l) || []).length; if (!n) return 0; return S.norm === "count" ? n : S.norm === "row" ? n / m.rows.get(t) : n / m.cols.get(l); };
      const maxCount = Math.max(...m.rowKeys.flatMap((t) => m.colKeys.filter((l) => l !== "none").map((l) => (m.cell.get(t + "|" + l) || []).length)));
      const top = S.norm === "count" ? maxCount : 1;
      m.colKeys.forEach((l, j) => svg.append(V.s("text", { x: lw + j * cw + cw / 2, y: th - 8, "text-anchor": "middle", class: "hl" }, m.colLabel.get(l))));
      m.rowKeys.forEach((t, i) => {
        svg.append(V.s("text", { x: lw - 8, y: th + i * rh + rh / 2 + 4, "text-anchor": "end", class: "hl" }, t < 0 ? "noise" : `text ${t}`));
        svg.append(V.s("text", { x: lw + m.colKeys.length * cw + 6, y: th + i * rh + rh / 2 + 4, class: "hl muted" }, V.int(m.rows.get(t))));
        m.colKeys.forEach((l, j) => {
          const items = m.cell.get(t + "|" + l) || [], v = val(t, l);
          const fill = v ? V.seqColor(Math.min(1, 0.08 + 0.92 * Math.sqrt(v / top))) : "#f5f6f8";
          const rect = V.s("rect", { x: lw + j * cw + 1, y: th + i * rh + 1, width: cw - 2, height: rh - 2, rx: 3, fill, class: "cell" });
          rect.addEventListener("mousemove", (e) => V.tip.show(`<b>Text ${t < 0 ? "noise" : "cluster " + t} × ${l === "none" ? "no body link" : l === "small" ? "small communities" : "community " + l}</b><br>${items.length} articles<br>${V.pct(items.length / m.rows.get(t))} of the text cluster · ${V.pct(items.length / m.cols.get(l))} of the link community`, e.clientX, e.clientY));
          rect.addEventListener("mouseleave", () => V.tip.hide());
          rect.addEventListener("click", () => showCell(items, t, l, m));
          svg.append(rect);
          if (items.length && cw > 28) svg.append(V.s("text", { x: lw + j * cw + cw / 2, y: th + i * rh + rh / 2 + 4, "text-anchor": "middle", class: "cell-n", fill: v / top > 0.4 ? "#fff" : "#191919", "pointer-events": "none" }, S.norm === "count" ? String(items.length) : V.pct(v)));
        });
      });
      out.append(head, V.h("div", { class: "heat-wrap" }, svg));
    }
    function showCell(items, t, l, m) {
      list.hidden = false; list.replaceChildren(V.h("h4", null, `Text ${t < 0 ? "noise" : "cluster " + t} × ${l === "none" ? "no body link" : l === "small" ? "small communities" : "community " + l}: ${items.length} articles`),
        V.h("ul", { class: "cols" }, [...items].sort((a, b) => c.degree[b] - c.degree[a]).slice(0, 150).map((i) => V.h("li", null, V.h("a", { href: V.wiki(c.ids[i]), target: "_blank", rel: "noopener" }, c.titles[i]), V.h("span", null, String(c.degree[i]))))),
        items.length > 150 ? V.h("p", { class: "muted small" }, "Showing the 150 with most body links.") : null);
      list.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
    bar.append(V.select("Text representation", [["sbert", "Sentence-BERT"], ["svd", "TF-IDF + SVD"]], S.rep, (v) => { S.rep = v; V.setp("rep", v); draw(); }),
      V.select("Text clustering", [["kmeans", "K-means"], ["hdbscan", "HDBSCAN"]], S.algo, (v) => { S.algo = v; V.setp("algo", v); draw(); }),
      V.slider("Link resolution", D.resolutions.map((r) => `γ = ${r}`), S.ri, (i) => { S.ri = i; V.setp("res", i); draw(); }, selectedRi),
      V.segmented("Cell shows", [["count", "Articles"], ["row", "Share of text cluster"], ["col", "Share of link community"]], S.norm, (v) => { S.norm = v; V.setp("norm", v); draw(); }));
    draw();
  }, { blurb: "How the text clusters spread over the link communities. If the two groupings agreed, each row would be dark in one column only." });
})();
