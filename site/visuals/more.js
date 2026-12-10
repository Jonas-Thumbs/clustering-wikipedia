/* What goes with divergence (regressions, roles), the method comparison, the
   corpora after preprocessing, and the criteria for the number of text clusters. */
(function () {
  "use strict";
  const V = window.V, D = V.D;
  const tbl = (rows, cols) => ({ columns: cols.map((c) => c[0]), rows: rows.map((r) => cols.map((c) => { const v = r[c[1]]; return typeof v === "number" ? +v.toFixed(4) : v; })) });
  const REPS = [["sbert", "Sentence-BERT, lead"], ["svd", "TF-IDF, full text"], ["svd_lead", "TF-IDF, lead"]];
  const FACTORS = [["participation", "Participation (bridging across communities)"], ["log_betweenness", "Betweenness (log)"], ["within_z", "Within-community degree (z)"],
    ["log_degree", "Body links (log)"], ["nav_share", "Navbox share of links"], ["list_page", "List page"], ["community_instability", "Community instability"],
    ["text_silhouette", "Text silhouette"], ["log_length", "Article length (log)"]];
  const ROLE = { R1: "ultra-peripheral", R2: "peripheral", R3: "non-hub connector", R4: "non-hub kinless", R5: "provincial hub", R6: "connector hub", R7: "kinless hub" };

  /* ================= Factors ================= */
  V.register("factors", "What goes with it", function (host) {
    let rep = V.p("frep", "sbert"), roleCorpus = V.p("rcorpus", "arizona");
    const bar = V.h("div", { class: "controls" }), grid = V.h("div", { class: "grid-2" });
    host.append(bar, grid);
    const reg = V.table("divergence/factor_regression");

    const pForest = V.panel("Regression of divergence on nine factors",
      "Rank regression, one fit per corpus and text representation, with bootstrap 95% intervals. A hollow dot means the interval includes zero. Positive: the article diverges more as the factor rises, with the other factors held fixed.",
      (body) => {
        const mine = reg.filter((r) => r.text_vectors === rep);
        const lo = Math.min(...mine.map((r) => r.ci_low)), hi = Math.max(...mine.map((r) => r.ci_high));
        const ext = Math.ceil(Math.max(Math.abs(lo), Math.abs(hi)) * 10) / 10;
        const rows = FACTORS.map(([f, label]) => ({ label, items: D.corpora.map((c, k) => {
          const r = mine.find((x) => x.corpus === c.id && x.factor === f);
          return r ? { x: r.coefficient, lo: r.ci_low, hi: r.ci_high, color: V.corpusColor(c.id), hollow: r.excludes_zero !== 1, dy: (k - 2) * 8.5, name: c.name, r } : null;
        }).filter(Boolean) }));
        V.rowChart(body, { rows, xDomain: [-ext, ext], xTicks: V.ticks(-ext, ext, 8), xLabel: "Rank-regression coefficient", xFormat: (v) => v.toFixed(1), labelWidth: 230, rowHeight: 60,
          vlines: [{ x: 0, color: V.inkSecond }], legend: D.corpora.map((c) => ({ name: c.name, color: V.corpusColor(c.id) })),
          tip: (it, row) => `<b>${row.label}</b><br>${it.name}: ${V.f3(it.r.coefficient)} (${V.f3(it.r.ci_low)} to ${V.f3(it.r.ci_high)})<br>${it.r.excludes_zero === 1 ? "interval excludes zero" : "interval includes zero"} · R² ${V.f2(it.r.r2)}` });
      }, () => tbl(reg, [["corpus", "corpus"], ["text vectors", "text_vectors"], ["factor", "factor"], ["coefficient", "coefficient"], ["low", "ci_low"], ["high", "ci_high"], ["excludes zero", "excludes_zero"], ["R²", "r2"]]));
    pForest.classList.add("wide");

    const pTally = V.panel("How often each factor is significant",
      "Out of the 15 fits (five corpora by three text representations): how many have a positive or a negative interval that excludes zero.",
      (body) => {
        const rows = FACTORS.map(([f, label]) => {
          const mine = reg.filter((r) => r.factor === f);
          const pos = mine.filter((r) => r.excludes_zero === 1 && r.coefficient > 0).length, neg = mine.filter((r) => r.excludes_zero === 1 && r.coefficient < 0).length;
          return { label, items: [{ x: pos, color: V.palette[0], name: "Positive", dy: -6, pos, neg, n: mine.length }, { x: neg, color: V.palette[1], name: "Negative", diamond: true, dy: 6, pos, neg, n: mine.length }] };
        });
        V.rowChart(body, { rows, xDomain: [0, 15], xTicks: [0, 3, 6, 9, 12, 15], xLabel: "Fits out of 15", labelWidth: 230, rowHeight: 38,
          legend: [{ name: "Positive (circle)", color: V.palette[0] }, { name: "Negative (diamond)", color: V.palette[1] }],
          tip: (it, row) => `<b>${row.label}</b><br>positive in ${it.pos}, negative in ${it.neg}, not significant in ${it.n - it.pos - it.neg}` });
      }, () => ({ columns: ["factor", "positive", "negative", "not significant"], rows: FACTORS.map(([f]) => { const m = reg.filter((r) => r.factor === f); const p = m.filter((r) => r.excludes_zero === 1 && r.coefficient > 0).length, n = m.filter((r) => r.excludes_zero === 1 && r.coefficient < 0).length; return [f, p, n, m.length - p - n]; }) }));

    const pFit = V.panel("How much the factors explain",
      "R² of each regression. Most of the variation in divergence is left unexplained.",
      (body) => {
        const rows = D.corpora.map((c) => ({ label: c.name, items: REPS.map(([k, t], i) => { const r = reg.find((x) => x.corpus === c.id && x.text_vectors === k); return r ? { x: r.r2, color: V.measure[i], name: t, dy: (i - 1) * 9 } : null; }).filter(Boolean) }));
        V.rowChart(body, { rows, xDomain: [0, 0.6], xTicks: V.ticks(0, 0.6, 6), xLabel: "R²", xFormat: V.f2, labelWidth: 120, rowHeight: 46,
          legend: REPS.map(([, t], i) => ({ name: t, color: V.measure[i] })), tip: (it, row) => `<b>${row.label}</b><br>${it.name}: R² ${V.f3(it.x)}` });
      }, () => tbl(reg.filter((r) => r.factor === "participation"), [["corpus", "corpus"], ["text vectors", "text_vectors"], ["R²", "r2"], ["articles", "n"]]));

    const pRole = V.panel("Network roles", "", (body) => {
      body.append(V.h("div", { class: "controls" }, V.select("Corpus", D.corpora.map((c) => [c.id, c.name]), roleCorpus, (v) => { roleCorpus = v; V.setp("rcorpus", v); pRole.redraw(); })));
      const rows = V.table("divergence/role_enrichment").filter((r) => r.corpus === roleCorpus);
      body.append(V.h("p", { class: "muted small" }, "Share of articles in each role that are significantly divergent, against the share overall. q is corrected for testing many roles; q (matched) compares with articles of similar degree."));
      body.append(V.dataTable({ columns: ["role", "articles", "divergent", "share", "overall", "odds ratio", "q", "q matched"],
        rows: rows.map((r) => [`${r.role} ${ROLE[r.role] || r.label}`, r.n_role, r.divergent_in_role, +r.share_of_role.toFixed(3), +r.share_overall.toFixed(3), +r.odds_ratio.toFixed(2), +r.q.toFixed(4), +r.q_matched.toFixed(3)]) }));
    }, null);
    pRole.classList.add("wide");

    bar.append(V.segmented("Text representation", REPS.map(([k, t]) => [k, t]), rep, (v) => { rep = v; V.setp("frep", v); pForest.redraw(); }));
    grid.append(pForest, pTally, pFit, pRole);
    [pForest, pTally, pFit, pRole].forEach((p) => p.redraw());
  }, { allCorpora: true, blurb: "Which article properties go with high divergence. These are associations, not causes: bridging across link communities is the only factor that is positive in all 15 fits." });

  /* ================= Methods ================= */
  V.register("methods", "Method choices", function (host) {
    const compact = document.documentElement.classList.contains("embed"), colW = compact ? 106 : 210, labW = compact ? 190 : 215;
    const rows = V.table("methods/method_choices_k15");
    const first = rows.filter((r) => r.corpus === D.corpora[0].id);
    const layout = [];
    for (const g of [...new Set(first.map((r) => r.group))]) {
      layout.push({ header: true, label: g });
      first.filter((r) => r.group === g).forEach((r) => layout.push({ label: r.choice, group: g, choice: r.choice }));
    }
    const legend = V.h("div", { class: "chips static" }, V.h("span", { class: "chip" }, V.h("i", { style: { background: V.palette[0] } }), "clusters agree more than text and links do"),
      V.h("span", { class: "chip" }, V.h("i", { style: { background: V.palette[1], borderRadius: "2px", transform: "rotate(45deg)" } }), "agree as little as text and links, or less"),
      V.h("span", { class: "chip" }, V.h("i", { style: { background: V.ink, width: "3px", height: "12px", borderRadius: 0 } }), "text against links"));
    const row = V.h("div", { class: "methods-row" });
    host.append(V.h("p", { class: "lead" }, "At 15 clusters. Each point is the median AMI between two partitions that differ in only the named choice; a bar spans the lowest to the highest where several options were tried. The vertical line is the median AMI between the text and link clusters of the same corpus."), legend, row);
    D.corpora.forEach((c, ci) => {
      const cell = V.h("div", { class: "methods-cell" + (ci === 0 ? " first" : "") }, V.h("h4", null, c.name));
      row.append(cell);
      const mine = rows.filter((r) => r.corpus === c.id);
      const between = mine[0].text_vs_links;
      const items = layout.map((l) => {
        if (l.header) return { label: l.label, header: true };
        const r = mine.find((x) => x.group === l.group && x.choice === l.choice);
        if (!r) return { label: l.label, items: [] };
        const low = r.median <= between;
        return { label: l.label, r, items: [{ x: r.median, lo: r.low, hi: r.high, color: low ? V.palette[1] : V.palette[0], diamond: low, name: l.label, r }] };
      });
      V.rowChart(cell, { rows: items, xDomain: [0, 1], xTicks: [0, 0.25, 0.5, 0.75, 1], xFormat: (v) => (v === 0 ? "0" : v === 1 ? "1" : String(v).replace("0.", ".")), xLabel: "AMI", labelWidth: ci === 0 ? labW : 0, rowHeight: 21,
        vlines: [{ x: between, color: V.ink }], width: ci === 0 ? labW + colW : colW,
        tip: (it, rw) => `<b>${V.esc(it.name)}</b><br>median AMI ${V.f2(it.r.median)}${it.r.n > 1 ? ` (${V.f2(it.r.low)} to ${V.f2(it.r.high)}, ${it.r.n} pairs)` : ` (${it.r.n} pair)`}<br>text against links: ${V.f2(it.r.text_vs_links)}` });
    });
    host.append(V.h("p", { class: "muted small" }, "Table: data/results/methods/method_choices_k15.tsv."));
  }, { allCorpora: true, blurb: "How far one change of method moves the clusters, set against how far apart the text and link clusters are." });

  /* ================= Corpora ================= */
  V.register("corpora", "Corpus", function (host) {
    const c = V.corpus(V.p("corpus", "arizona"));
    const sum = V.table("corpus/corpus_summary").find((r) => r.corpus === c.id);
    const gs = V.table("links/graph_statistics").filter((r) => r.corpus === c.id);
    const body = gs.find((r) => r.source === "body");
    const tile = (big, text) => V.h("div", { class: "tile" }, V.h("b", null, big), V.h("span", null, text));
    host.append(V.h("div", { class: "tiles" },
      tile(V.int(sum.articles), "articles"), tile(V.int(sum.median_wikitext_chars), "median characters of raw wikitext"),
      tile(V.int(sum.median_full_chars), "median characters after cleaning"), tile(V.pct(sum.cleaned_share_of_wikitext), "of the wikitext characters remain"),
      tile(V.int(sum.body_edges), "body links within the corpus"), tile(V.int(sum.median_body_degree), "median body links per article"),
      tile(V.pct(sum.isolated_share), "articles with no body link"), tile(V.pct(sum.largest_component_share), "in the largest linked component")));
    const grid = V.h("div", { class: "grid-2" }); host.append(grid);

    const bins = (values) => { const out = new Map(); for (const v of values) { if (v > 0) { const b = Math.floor(Math.log10(v) * 10); out.set(b, (out.get(b) || 0) + 1); } } return out; };
    const pLen = V.panel("Article length before and after cleaning", "Characters per article, on a log scale. Cleaning removes markup, references, tables, templates and files.", (b) => {
      const L = c.lengths, lo = 15, hi = 60, ser = (name, color, vals, dash) => { const m = bins(vals); return { name, color, dash, points: Array.from({ length: hi - lo + 1 }, (_, i) => ({ x: (lo + i) / 10 + 0.05, y: m.get(lo + i) || 0 })) }; };
      V.lineChart(b, { markers: false, xTicks: [2, 3, 4, 5, 6].map((v) => ({ v, label: ["100", "1k", "10k", "100k", "1M"][v - 2] })), xDomain: [1.5, 6.05], yDomain: "auto", xLabel: "Characters", yLabel: "Articles",
        series: [ser("Raw wikitext", V.measure[1], L.wikitext), ser("Cleaned full text", V.measure[0], L.full), ser("Cleaned lead", V.measure[2], L.lead, "5 3")],
        tip: (n, vis) => `<b>about ${Math.round(Math.pow(10, n.v)).toLocaleString("en-US")} characters</b>` + vis.map((s) => { const p = s.points.reduce((a, q) => (Math.abs(q.x - n.v) < Math.abs(a.x - n.v) ? q : a)); return `<br><span style="color:${s.color}">●</span> ${s.name}: ${p.y}`; }).join("") });
    }, () => ({ columns: ["characters (log10 bin)", "raw wikitext", "cleaned full", "cleaned lead"], rows: Array.from({ length: 46 }, (_, i) => { const k = 15 + i, m = [bins(c.lengths.wikitext), bins(c.lengths.full), bins(c.lengths.lead)]; return [`10^${(k / 10).toFixed(1)}`, ...m.map((x) => x.get(k) || 0)]; }) }));
    pLen.classList.add("wide");

    const pDeg = V.panel("Body links per article", "Share of articles with at least this many body links, for every corpus (log scale). The selected corpus is drawn thicker.", (b) => {
      const series = D.corpora.map((k) => { const deg = k.degree, n = deg.length, mx = Math.max(...deg), pts = []; for (let d = 1; d <= mx; d = Math.max(d + 1, Math.round(d * 1.08))) pts.push({ x: Math.log10(d), y: deg.filter((v) => v >= d).length / n }); return { name: k.name, color: V.corpusColor(k.id), width: k.id === c.id ? 3.4 : 1.6, points: pts }; });
      V.lineChart(b, { markers: false, series, xTicks: [1, 3, 10, 30, 100, 300, 1000].map((v) => ({ v: Math.log10(v), label: String(v) })), xDomain: [0, 3.2], yDomain: [0, 1], xLabel: "Body links", yLabel: "Share of articles with at least this many", yFormat: V.f2,
        tip: (n, vis) => `<b>at least ${Math.round(Math.pow(10, n.v))} body links</b>` + vis.map((s) => { const p = s.points.reduce((a, q) => (Math.abs(q.x - n.v) < Math.abs(a.x - n.v) ? q : a)); return `<br><span style="color:${s.color}">●</span> ${s.name}: ${V.pct(p.y)}`; }).join("") });
    }, () => tbl(V.table("corpus/corpus_summary"), [["corpus", "corpus"], ["articles", "articles"], ["median body degree", "median_body_degree"], ["isolated share", "isolated_share"]]));

    const pSrc = V.panel("Link sources", "The same articles under the three link sets: body links (typed in the article text), all links, and links that come only from navigation boxes and other templates.", (b) => {
      b.append(V.dataTable({ columns: ["links", "edges", "density", "no link", "largest component", "mean degree", "median degree"], rows: gs.map((r) => [r.source === "body" ? "body" : r.source === "both" ? "all" : "navbox only", r.n_edges, +r.density.toFixed(5), V.pct(r.isolated_frac), V.pct(r.giant_component_frac), +r.mean_degree.toFixed(1), r.median_degree]) }));
    }, null);
    grid.append(pLen, pDeg, pSrc); [pLen, pDeg, pSrc].forEach((p) => p.redraw());
  }, { blurb: "What each corpus looks like after cleaning, and how connected it is." });

  /* ================= Number of text clusters ================= */
  V.register("clusters", "Cluster counts", function (host) {
    const c = V.corpus(V.p("corpus", "arizona"));
    let rep = V.p("crep", "sbert");
    const bar = V.h("div", { class: "controls" }), grid = V.h("div", { class: "grid-2" });
    host.append(bar, V.h("p", { class: "lead" }, "Statistical criteria for the number of text clusters, computed from the text alone on the full vectors before UMAP. The dashed line is the K used for the results; a ringed point is the K a criterion picks."), grid);
    const crit = V.table("clusters/k_criteria"), picks = V.table("clusters/k_choices");
    const used = c.text.kmeans_sbert.reduce((a, v) => Math.max(a, v), -1) + 1;
    const lx = (k) => Math.log10(k);
    const ticks = [2, 5, 10, 15, 20, 30, 50, 100, 150].map((k) => ({ v: lx(k), label: String(k) }));
    function panel(title, note, key, pickKey, fmt, ref) {
      const p = V.panel(title, note, (body) => {
        const mine = crit.filter((r) => r.corpus === c.id && r.representation === rep).sort((a, b) => a.k - b.k), pick = picks.find((r) => r.corpus === c.id && r.representation === rep)[pickKey];
        V.lineChart(body, { markers: false, noLegend: true, margin: { l: 66 }, xTicks: ticks, xDomain: [lx(2) - 0.03, lx(150) + 0.03], yDomain: "auto", xLabel: "Number of clusters K", yFormat: fmt, vlines: [{ x: lx(used), label: `K = ${used}` }],
          series: [{ name: title, color: V.measure[0], points: mine.map((r) => ({ x: lx(r.k), y: r[key], ring: r.k === pick })) }],
          tip: (n) => { const r = mine.reduce((a, q) => (Math.abs(lx(q.k) - n.v) < Math.abs(lx(a.k) - n.v) ? q : a)); return `<b>K = ${r.k}</b><br>${title}: ${fmt(r[key])}${r.k === pick ? "<br>picked by this criterion" : ""}`; } });
      }, () => tbl(crit.filter((r) => r.corpus === c.id && r.representation === rep), [["K", "k"], ["BIC", "bic"], ["ICL", "icl"], ["held-out log-likelihood", "cv_loglik"], ["prediction strength", "prediction_strength"]]));
      return p;
    }
    const num = (v) => (Math.abs(v) >= 1000 ? V.int(v) : v.toFixed(2));
    const panels = [panel("BIC (lower is better)", "Mixture of von Mises–Fisher distributions, the model that spherical K-means approximates.", "bic", "k_bic", num),
      panel("ICL (lower is better)", "BIC plus twice the entropy of the assignments; it penalises overlapping clusters more.", "icl", "k_icl", num),
      panel("Held-out log-likelihood (higher is better)", "Per article, over cross-validation folds. The pick is the smallest K within one standard error of the best.", "cv_loglik", "k_cv", num),
      panel("Prediction strength", "Share of pairs in a cluster that a clustering of the other half of the data also keeps together. The pick is the largest K with at least 0.8.", "prediction_strength", "k_prediction_strength", V.f2)];
    bar.append(V.segmented("Representation", [["sbert", "Sentence-BERT"], ["svd", "TF-IDF + SVD"]], rep, (v) => { rep = v; V.setp("crep", v); panels.forEach((p) => p.redraw()); }));
    grid.append(...panels); panels.forEach((p) => p.redraw());
    const pk = picks.find((r) => r.corpus === c.id && r.representation === rep);
    host.append(V.h("p", { class: "muted small" }, "The criteria do not agree on one number: for each corpus and representation see data/results/clusters/k_choices.tsv. K = " + used + " was fixed in advance, not chosen by these criteria."));
  }, { blurb: "Do statistical criteria support the number of text clusters we used? They disagree with each other, and with the fixed K." });
})();
