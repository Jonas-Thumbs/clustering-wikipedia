/* Agreement between the text clusters and the link communities, and the
   evidence about the link communities themselves. */
(function () {
  "use strict";
  const V = window.V, D = V.D;
  const SOURCES = [["body", "Body links", V.measure[0]], ["both", "All links", V.measure[1]], ["nav", "Navbox links only", V.measure[2]]];
  const ci = (se, sd) => 1.96 * Math.hypot(se || 0, sd || 0);
  const resTicks = D.resolutions.map((r, i) => ({ v: i, label: r }));
  const resIndex = (r) => D.resolutions.findIndex((x) => Number(x) === Number(r));

  function tipList(title, rows) {
    return `<b>${title}</b>` + rows.map((r) => `<br><span style="color:${r.color}">●</span> ${V.esc(r.name)}: ${r.text}`).join("");
  }
  function lineTip(fmtPoint, heading) {
    return (near, visible) => tipList(heading(near), visible.flatMap((s) => {
      const p = s.points.find((q) => q.x === near.v && q.y != null);
      return p ? [{ color: s.color, name: s.name, text: fmtPoint(p) }] : [];
    }));
  }

  const tbl = (rows, cols) => ({ columns: cols.map((c) => c[0]), rows: rows.map((r) => cols.map((c) => { const v = r[c[1]]; return typeof v === "number" ? +v.toFixed(4) : v; })) });

  /* ================= Agreement ================= */
  V.register("agreement", "Agreement", function (host) {
    let evalSet = V.p("set", "common");
    const bar = V.h("div", { class: "controls" });
    const grid = V.h("div", { class: "grid-2" });
    host.append(bar, grid);
    const summary = V.table("agreement/consensus_agreement_summary");
    const label = (s) => (s === "common" ? "Same articles for all four text methods" : "Each method's own articles");
    bar.append(V.segmented("Articles scored", [["common", "Same for all methods"], ["linked", "Each method's own"]], evalSet, (v) => { evalSet = v; V.setp("set", v); panels.forEach((p) => p.redraw()); }));

    const panelA = V.panel("Agreement by link resolution",
      "Consensus link communities against the average of the four text clusterings. Bars are 95% intervals; the ringed point is the resolution chosen from the links alone.",
      (body) => {
        const series = D.corpora.map((c) => ({
          name: c.name, color: V.corpusColor(c.id),
          points: D.resolutions.map((r, i) => {
            const row = summary.find((x) => x.corpus === c.id && x.source === "body" && x.eval_set === evalSet && Number(x.resolution) === Number(r));
            if (!row) return { x: i, y: null };
            const h = ci(row.ami_se, row.ami_build_sd);
            return { x: i, y: row.ami_mean, lo: row.ami_mean - h, hi: row.ami_mean + h, ring: row.selected === 1, h };
          }),
        }));
        V.lineChart(body, { series, xTicks: resTicks, xDomain: [-0.3, 6.3], yDomain: [0, 0.8], xLabel: "Leiden resolution γ", yLabel: "AMI (1 = identical, 0 = chance)",
          yFormat: V.f2, tip: lineTip((p) => `${V.f3(p.y)} ± ${V.f3(p.h)}${p.ring ? " (chosen)" : ""}`, (n) => `γ = ${n.label}`) });
      },
      () => ({ columns: ["corpus", "resolution", "scored", "AMI", "± 95%", "chosen"],
        rows: summary.filter((x) => x.source === "body").map((x) => [V.names[x.corpus], x.resolution, x.eval_set, +x.ami_mean.toFixed(4), +ci(x.ami_se, x.ami_build_sd).toFixed(4), x.selected === 1 ? "yes" : ""]) }));

    const panelB = V.panel("Which links are used",
      "Agreement at each corpus's chosen resolution when the link graph uses body links, all links, or only navigation-box links. Each source scores a different set of articles.",
      (body) => {
        const rows = D.corpora.map((c) => ({
          label: c.name,
          items: SOURCES.map(([src, name, color]) => {
            const r = summary.find((x) => x.corpus === c.id && x.source === src && x.eval_set === evalSet && x.selected === 1);
            if (!r) return null;
            const h = ci(r.ami_se, r.ami_build_sd);
            return { x: r.ami_mean, lo: r.ami_mean - h, hi: r.ami_mean + h, color, name, h, coverage: r.coverage };
          }).filter(Boolean),
        }));
        V.rowChart(body, { rows, xDomain: [0, 0.8], xTicks: V.ticks(0, 0.8, 8), xLabel: "AMI", xFormat: V.f2, labelWidth: 120, rowHeight: 40,
          legend: SOURCES.map(([, name, color]) => ({ name, color })),
          tip: (it, row) => `<b>${row.label}</b><br>${it.name}: ${V.f3(it.x)} ± ${V.f3(it.h)}<br>${V.pct(it.coverage)} of articles scored` });
      }, () => ({ columns: ["corpus", "links", "scored", "AMI", "± 95%", "coverage"],
        rows: summary.filter((x) => x.selected === 1).map((x) => [V.names[x.corpus], x.source, x.eval_set, +x.ami_mean.toFixed(4), +ci(x.ami_se, x.ami_build_sd).toFixed(4), +x.coverage.toFixed(3)]) }));

    const panelC = V.panel("Number of text clusters",
      "AMI of K-means with K clusters (average over 20 seeds) against the chosen link communities. The ringed point is the K used for the results.",
      (body) => {
        let rep = V.p("krep", "sbert");
        const wrap = V.h("div"); body.append(wrap);
        const draw = () => {
          wrap.replaceChildren(V.segmented("Representation", [["sbert", "Sentence-BERT"], ["svd", "TF-IDF + SVD"]], rep, (v) => { rep = v; V.setp("krep", v); draw(); }));
          const rows = V.table("agreement/k_sweep").filter((r) => r.representation === rep);
          const series = D.corpora.map((c) => ({ name: c.name, color: V.corpusColor(c.id),
            points: rows.filter((r) => r.corpus === c.id).sort((a, b) => a.k - b.k).map((r) => ({ x: r.k, y: r.ami_with_links, lo: r.ami_with_links - 1.96 * (r.ami_with_links_sd || 0), hi: r.ami_with_links + 1.96 * (r.ami_with_links_sd || 0), ring: r.pipeline_k === 1, sd: r.ami_with_links_sd })) }));
          V.lineChart(wrap, { series, xTicks: [8, 10, 12, 15, 20, 25, 30].map((v) => ({ v, label: String(v) })), xDomain: [7, 31], yDomain: "auto", xLabel: "Number of text clusters K", yLabel: "AMI with the link communities", yFormat: V.f2,
            tip: lineTip((p) => V.f3(p.y), (n) => `K = ${n.label}`) });
        };
        draw();
      }, () => tbl(V.table("agreement/k_sweep"), [["corpus", "corpus"], ["representation", "representation"], ["K", "k"], ["AMI with links", "ami_with_links"], ["sd", "ami_with_links_sd"], ["silhouette", "silhouette"]]));

    const panelD = V.panel("Text-side random seeds",
      "Refitting UMAP and the clusterings with 20 different seeds. The bar spans the lowest to the highest seed, the dot is the mean, the hollow marker is the seed used for the results.",
      (body) => {
        const rows = D.corpora.map((c) => {
          const r = V.table("agreement/text_seed_summary").find((x) => x.corpus === c.id && x.eval_set === evalSet);
          return { label: c.name, items: r ? [
            { x: r.ami_seed_mean, lo: r.seed_min, hi: r.seed_max, color: V.measure[0], name: "Mean over 20 seeds", r },
            { x: r.ami_pipeline_seed, color: V.measure[1], hollow: true, name: "Seed used for the results", r }] : [] };
        });
        V.rowChart(body, { rows, xDomain: [0.2, 0.7], xTicks: V.ticks(0.2, 0.7, 5), xLabel: "AMI", xFormat: V.f2, labelWidth: 120, rowHeight: 40,
          legend: [{ name: "Mean over 20 seeds, lowest to highest", color: V.measure[0] }, { name: "Seed used for the results", color: V.measure[1] }],
          tip: (it, row) => `<b>${row.label}</b><br>${it.name}: ${V.f3(it.x)}<br>seed range ${V.f3(it.r.seed_min)} to ${V.f3(it.r.seed_max)}<br>interval with seeds: ± ${V.f3(1.96 * it.r.total_se)}` });
      }, () => tbl(V.table("agreement/text_seed_summary"), [["corpus", "corpus"], ["scored", "eval_set"], ["mean", "ami_seed_mean"], ["lowest", "seed_min"], ["highest", "seed_max"], ["results seed", "ami_pipeline_seed"], ["± with seeds", "total_se"]]));

    const panelE = V.panel("Matching the number of groups",
      "At each resolution: K-means with the usual K, and with K set to the number of link communities of five or more articles. AMI corrects for chance but not for unequal numbers of groups.",
      (body) => {
        body.append(V.h("div", { class: "chips static" }, V.h("span", { class: "chip" }, V.h("i", { style: { background: V.measure[0] } }), "Usual K"), V.h("span", { class: "chip" }, V.h("i", { style: { background: V.measure[1] } }), "K = number of link communities (dashed)")));
        const wrap = V.h("div", { class: "minis" }); body.append(wrap);
        const rows = V.table("agreement/granularity");
        for (const c of D.corpora) {
          const mine = rows.filter((r) => r.corpus === c.id);
          const pt = (key) => mine.map((r) => ({ x: resIndex(r.resolution), y: r[key], ring: r.selected === 1, k: r.link_communities }));
          const cell = V.h("div", { class: "mini-chart" }, V.h("h5", null, c.name));
          wrap.append(cell);
          V.lineChart(cell, { noLegend: true, width: 330, height: 230, margin: { l: 38, b: 34, r: 8, t: 8 }, xTicks: resTicks, xDomain: [-0.3, 6.3], yDomain: [0, 0.8], yFormat: V.f2, xLabel: "γ",
            series: [{ name: "Usual K", color: V.measure[0], points: pt("ami_default_k") }, { name: "K = link communities", color: V.measure[1], dash: "5 3", points: pt("ami_matched_k") }],
            tip: lineTip((p) => `${V.f3(p.y)}`, (n) => `γ = ${n.label}`) });
        }
      }, () => tbl(V.table("agreement/granularity"), [["corpus", "corpus"], ["resolution", "resolution"], ["link communities (5+)", "link_communities"], ["usual K", "default_k"], ["AMI usual K", "ami_default_k"], ["AMI matched K", "ami_matched_k"]]));

    const panels = [panelA, panelB, panelC, panelD, panelE];
    panelA.classList.add("wide"); panelE.classList.add("wide");
    grid.append(...panels);
    panels.forEach((p) => p.redraw());
  }, { allCorpora: true,
    blurb: "How closely the text clusters and the link communities agree, and how that changes with the link resolution, the links used, the number of text clusters and the random seeds." });

  /* ================= Link communities ================= */
  V.register("communities", "Link communities", function (host) {
    const c = V.corpus(V.p("corpus", "arizona"));
    const sel = V.table("links/resolution_selection.body").filter((r) => r.corpus === c.id).sort((a, b) => a.resolution - b.resolution);
    const idx = (r) => resIndex(r.resolution);
    const grid = V.h("div", { class: "grid-2" });
    host.append(grid);
    const chosen = sel.find((r) => r.selected === 1);
    host.prepend(V.h("p", { class: "lead" }, `Chosen resolution for ${c.name}: γ = ${chosen.resolution}, ${chosen.communities_ge5} communities of five or more articles, modularity ${V.f2(chosen.q_observed_mean)} against ${V.f2(chosen.q_null_mean)} for random graphs with the same degrees.`));
    const pts = (key, extra) => sel.map((r) => ({ x: idx(r), y: r[key], ring: r.selected === 1, ...(extra ? extra(r) : {}) }));
    const base = { xTicks: resTicks, xDomain: [-0.3, 6.3], xLabel: "Leiden resolution γ" };

    const p1 = V.panel("Modularity against random graphs",
      "Observed modularity beats every one of 50 degree-preserving random rewirings at every resolution that gives more than one community. Bars on the random line run to the highest of the 50.",
      (b) => V.lineChart(b, { ...base, yDomain: [0, 1], yLabel: "Modularity", yFormat: V.f2,
        series: [{ name: "Observed", color: V.measure[0], points: pts("q_observed_mean") },
          { name: "Random graphs (mean, highest)", color: V.other, dash: "5 3", points: pts("q_null_mean", (r) => ({ lo: r.q_null_mean, hi: r.q_null_max })) }],
        tip: lineTip((p) => V.f3(p.y), (n) => `γ = ${n.label}`) }), null);
    const p2 = V.panel("Repeatability",
      "AMI between two runs of Leiden with different seeds, and between two independent consensus builds. The resolution is chosen where single runs agree most among those that clear the random-graph test.",
      (b) => V.lineChart(b, { ...base, yDomain: [0, 1], yLabel: "AMI", yFormat: V.f2,
        series: [{ name: "Two single runs", color: V.measure[0], points: pts("seed_ami") }, { name: "Two consensus builds", color: V.measure[2], points: pts("consensus_repro_ami") }],
        tip: lineTip((p) => V.f3(p.y), (n) => `γ = ${n.label}`) }), null);
    const p3 = V.panel("Number and size of communities",
      "All communities, those with five or more articles, and the share of linked articles in the largest one.",
      (b) => {
        V.lineChart(b, { ...base, yDomain: [0, Math.ceil(Math.max(...sel.map((r) => r.communities)) / 10) * 10], yLabel: "Communities",
          series: [{ name: "All communities", color: V.measure[1], points: pts("communities") }, { name: "Five or more articles", color: V.measure[0], points: pts("communities_ge5") }],
          tip: lineTip((p) => String(p.y), (n) => `γ = ${n.label}`) });
      }, null);
    const p4 = V.panel("Article stability",
      "For each article, how often the 50 runs put it with the same articles as the consensus. Median across articles, and the share of articles below 0.5.",
      (b) => V.lineChart(b, { ...base, yDomain: [0, 1], yLabel: "Stability", yFormat: V.f2,
        series: [{ name: "Median stability", color: V.measure[0], points: pts("stability_median") }, { name: "Share of articles below 0.5", color: V.measure[3], points: pts("share_unstable") }],
        tip: lineTip((p) => V.f3(p.y), (n) => `γ = ${n.label}`) }), null);

    const removal = V.table("links/removal.body").filter((r) => r.corpus === c.id);
    const shares = [...new Set(removal.map((r) => r.share_removed))].sort((a, b) => a - b);
    const p5 = V.panel("Removing links at random",
      "Delete a share of the body links, redo the communities, and compare with the original (AMI over articles that keep a link). Dots are repeats; the line is their mean.",
      (b) => {
        const mean = shares.map((s) => { const v = removal.filter((r) => r.share_removed === s).map((r) => r.ami_with_original); return { x: s, y: v.reduce((a, z) => a + z, 0) / v.length, lo: Math.min(...v), hi: Math.max(...v) }; });
        V.lineChart(b, { xTicks: shares.map((s) => ({ v: s, label: V.pct(s) })), xDomain: [-0.02, Math.max(...shares) + 0.02], yDomain: [0, 1], xLabel: "Share of body links removed", yLabel: "AMI with the original", yFormat: V.f2,
          series: [{ name: `γ = ${removal[0] ? removal[0].resolution : chosen.resolution}`, color: V.measure[0], points: mean }],
          tip: lineTip((p) => `${V.f3(p.y)} (repeats ${V.f3(p.lo)} to ${V.f3(p.hi)})`, (n) => `${n.label} removed`) });
      }, null);

    const survive = V.table("links/community_survival.body").filter((r) => r.corpus === c.id).sort((a, b) => b.size - a.size);
    const levels = [["jaccard_removed_0.05", "5%"], ["jaccard_removed_0.1", "10%"], ["jaccard_removed_0.2", "20%"], ["jaccard_removed_0.4", "40%"]];
    const shade = [0.3, 0.5, 0.72, 0.95].map(V.seqColor);
    const p6 = V.panel("Do the communities survive link removal?",
      "Overlap (Jaccard) of each community with its best match after removing 5%, 10%, 20% or 40% of the body links. 1 means the same articles.",
      (b) => V.rowChart(b, { xDomain: [0, 1], xTicks: V.ticks(0, 1, 5), xLabel: "Jaccard overlap with best match", xFormat: V.f2, labelWidth: 190, rowHeight: 24,
        legend: levels.map(([, t], i) => ({ name: `${t} removed`, color: shade[i] })),
        rows: survive.map((r) => ({ label: `${r.community} · ${r.size} articles`, r, items: levels.map(([k, t], i) => ({ x: r[k], color: shade[i], name: `${t} removed` })) })),
        tip: (it, row) => `<b>Community ${row.r.community}</b> (${row.r.size} articles)<br>${V.esc(row.r.top_articles)}<br>${it.name}: ${V.f2(it.x)}` }), null);

    const nav = V.table("links/navbox_effect");
    const p7 = V.panel("Adding navigation-box links",
      "AMI between the body-link communities and those from all links, against communities after adding the same number of random links (bar: lowest to highest of the controls). Lower means more change.",
      (b) => V.rowChart(b, { xDomain: [0, 1], xTicks: V.ticks(0, 1, 5), xLabel: "AMI with the body-link communities", xFormat: V.f2, labelWidth: 120, rowHeight: 40,
        legend: [{ name: "With the real navbox links", color: V.measure[1] }, { name: "With the same number of random links", color: V.measure[2] }],
        rows: D.corpora.map((k) => { const r = nav.find((x) => x.corpus === k.id); return { label: k.name, r, items: r ? [
          { x: r.ami_body_vs_both, color: V.measure[1], name: "With the real navbox links" },
          { x: r.ami_body_vs_control, lo: r.ami_body_vs_control_min, hi: r.ami_body_vs_control_max, color: V.measure[2], name: "With the same number of random links" }] : [] }; }),
        tip: (it, row) => `<b>${row.label}</b><br>${it.name}: ${V.f3(it.x)}<br>${V.int(row.r.nav_links_placeable)} navbox links placed in the corpus` }), null);
    const panels = [p1, p2, p3, p4, p5, p6, p7];
    p1.setTable(() => tbl(sel, [["resolution", "resolution"], ["observed", "q_observed_mean"], ["random mean", "q_null_mean"], ["random max", "q_null_max"], ["p", "p"]]));
    p2.setTable(() => tbl(sel, [["resolution", "resolution"], ["two runs", "seed_ami"], ["two consensus builds", "consensus_repro_ami"]]));
    p3.setTable(() => tbl(sel, [["resolution", "resolution"], ["communities", "communities"], ["5 or more", "communities_ge5"], ["largest share", "largest_share"]]));
    p4.setTable(() => tbl(sel, [["resolution", "resolution"], ["median stability", "stability_median"], ["share below 0.5", "share_unstable"]]));
    p5.setTable(() => tbl(removal, [["share removed", "share_removed"], ["repeat", "replicate"], ["AMI with original", "ami_with_original"], ["communities (5+)", "communities_ge5"]]));
    p6.setTable(() => tbl(survive, [["community", "community"], ["size", "size"], ["5%", "jaccard_removed_0.05"], ["10%", "jaccard_removed_0.1"], ["20%", "jaccard_removed_0.2"], ["40%", "jaccard_removed_0.4"]]));
    p7.setTable(() => tbl(nav, [["corpus", "corpus"], ["body vs all links", "ami_body_vs_both"], ["body vs random links", "ami_body_vs_control"]]));
    p6.classList.add("wide"); p7.classList.add("wide");
    grid.append(...panels);
    panels.forEach((p) => p.redraw());
  }, { blurb: "The evidence that the link communities are real structure: modularity against random graphs, repeatability, stability and robustness to missing or extra links." });
})();
