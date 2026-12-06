/* The map and the network: the same articles drawn by their text projection or by
   the layout of their body-link graph, coloured by text cluster, link community,
   divergence or graph measures, with live agreement between the two groupings. */
(function () {
  "use strict";
  const V = window.V, D = V.D;
  const adjacencyCache = {};
  function adjacency(c) {
    if (!adjacencyCache[c.id]) {
      const adj = Array.from({ length: c.n }, () => []);
      for (let e = 0; e < c.edges.length; e += 2) { adj[c.edges[e]].push(c.edges[e + 1]); adj[c.edges[e + 1]].push(c.edges[e]); }
      adjacencyCache[c.id] = adj;
    }
    return adjacencyCache[c.id];
  }
  const REPS = [["sbert", "Sentence-BERT (title + lead)"], ["svd", "TF-IDF + SVD (full text)"]];
  const ALGOS = [["kmeans", "K-means"], ["hdbscan", "HDBSCAN"]];
  const DREPS = [["sbert", "Sentence-BERT, lead"], ["svd", "TF-IDF, full text"], ["svd_lead", "TF-IDF, lead"], ["sbert_full", "Sentence-BERT, full article"]];
  const MODES = [["text", "Text cluster"], ["link", "Link community"], ["div", "Divergence"], ["sig", "Significantly divergent"],
    ["degree", "Body links"], ["part", "Bridging (participation)"], ["stab", "Community stability"]];

  function quantile(values, q) {
    const v = values.filter((x) => x != null).sort((a, b) => a - b);
    return v.length ? v[Math.min(v.length - 1, Math.floor(q * v.length))] : 1;
  }

  function mount(host, kind) {
    const c = V.corpus(V.p("corpus", "arizona"));
    const network = kind === "network";
    const adj = adjacency(c);
    const S = {
      rep: V.p("rep", "sbert"), algo: V.p("algo", "kmeans"), mode: V.p("color", network ? "link" : "text"),
      ri: +V.p("res", D.resolutions.indexOf(c.selected)), drep: V.p("drep", "sbert"),
      split: !network && V.p("split", "0") === "1", sel: +V.p("sel", -1), group: null,
    };
    const selectedRi = D.resolutions.indexOf(c.selected);
    const xy = network ? c.net : (S.rep === "sbert" ? c.sbert : c.svd);
    const coords = () => { const a = network ? c.net : (S.rep === "sbert" ? c.sbert : c.svd); return { x: a.filter((_, i) => i % 2 === 0), y: a.filter((_, i) => i % 2 === 1) }; };

    const bar = V.h("div", { class: "controls" });
    const side = V.h("aside", { class: "side" });
    const stage = V.h("div", { class: "stage" });
    const grid = V.h("div", { class: "map-grid" }, stage, side);
    host.append(bar, grid);

    /* ---------- panels ---------- */
    let panels = [];
    function modeOf(p, i) { return S.split ? (i === 0 ? "text" : "link") : S.mode; }

    function colouring(mode) {
      const text = c.text[`${S.algo}_${S.rep}`], link = c.comm[D.resolutions[S.ri]], div = c.div[S.drep];
      const n = c.n, radius = new Array(n).fill(network ? 0 : 3.1);
      if (network) for (let i = 0; i < n; i++) radius[i] = 2.2 + 1.5 * Math.sqrt(c.degree[i]) / Math.sqrt(Math.max(...c.degree));
      let colors, legend = null, labels = null, ramp = null;
      if (mode === "text") {
        const r = V.categorical(text, "noise (HDBSCAN)");
        colors = r.colors; legend = r.legend.map((l) => ({ ...l, label: l.key === "other" || l.key === "none" ? l.label : `Cluster ${l.key}` })); labels = text;
      } else if (mode === "link") {
        const r = V.categorical(link, "no body link");
        colors = r.colors; legend = r.legend.map((l) => ({ ...l, label: l.key === "other" || l.key === "none" ? l.label : `Community ${l.key}` })); labels = link;
      } else if (mode === "sig") {
        colors = div.sig.map((s, i) => (div.ndi[i] == null ? V.none : s === 1 ? V.palette[1] : "#9dc8f7"));
        for (let i = 0; i < n; i++) if (div.sig[i] === 1) radius[i] = network ? radius[i] + 2 : 5.2;
        const cnt = (f) => div.ndi.reduce((a, v, i) => a + (f(i) ? 1 : 0), 0);
        legend = [{ key: "s", label: "Significantly divergent", color: V.palette[1], count: cnt((i) => div.sig[i] === 1) },
          { key: "t", label: "Tested, not significant", color: "#9dc8f7", count: cnt((i) => div.ndi[i] != null && div.sig[i] !== 1) },
          { key: "n", label: "Not tested (too few links)", color: V.none, count: cnt((i) => div.ndi[i] == null) }];
        labels = div.ndi.map((v, i) => (v == null ? 2 : div.sig[i] === 1 ? 0 : 1));
        legend.forEach((l, i) => { l.key = i; });
      } else {
        let values, label, fmt = V.f2, lo = 0, hi = 1;
        if (mode === "div") { values = div.ndi; label = "Divergence percentile"; hi = quantile(values, 0.99) || 1; }
        else if (mode === "degree") { values = c.degree.map((d) => (d > 0 ? Math.log1p(d) : null)); label = "Body links (log scale)"; hi = Math.log1p(Math.max(...c.degree)); fmt = (v) => V.int(Math.expm1(v)); }
        else if (mode === "part") { values = c.factors.participation; label = "Participation coefficient"; hi = 1; }
        else { values = link.map((l, i) => (l < 0 ? null : c.stab[D.resolutions[S.ri]][i])); label = "Community stability"; hi = 1; }
        colors = values.map((v) => (v == null ? V.none : V.seqColor((v - lo) / (hi - lo))));
        ramp = { label, lo, hi, fmt, none: values.filter((v) => v == null).length };
      }
      return { colors, legend, labels, ramp, radius };
    }

    function describe(i) {
      const text = c.text[`${S.algo}_${S.rep}`][i], link = c.comm[D.resolutions[S.ri]][i], d = c.div[S.drep];
      const rows = [`<b>${V.esc(c.titles[i])}</b>`,
        `Text cluster: ${text < 0 ? "noise" : text}`,
        `Link community: ${link < 0 ? "none (no body link)" : link}`,
        `Body links: ${c.degree[i]}`];
      if (d.ndi[i] != null) rows.push(`Divergence: ${V.f2(d.ndi[i])} (q ${V.sci(d.q[i])})${d.sig[i] === 1 ? " · significant" : ""}`);
      return rows.join("<br>");
    }

    function makePanel(i) {
      const box = V.h("div", { class: "map-panel" });
      const title = V.h("div", { class: "map-title" });
      const surface = V.h("div", { class: "surface" });
      const legendHost = V.h("div", { class: "legend" });
      box.append(title, surface);
      const p = { box, title, surface, legendHost, mode: null };
      p.scatter = new V.Scatter(surface, {
        label: network ? "Body-link network of the articles" : "Text map of the articles",
        onHover: (j, e) => { panels.forEach((q) => q !== p && q.scatter.setHover(j)); hoverFocus(j); j >= 0 && e ? V.tip.show(describe(j), e.clientX, e.clientY) : V.tip.hide(); },
        onClick: (j) => select(j === S.sel ? -1 : j),
        onView: (v) => panels.forEach((q) => q !== p && q.scatter.setView(v)),
      });
      return p;
    }

    function hoverFocus(j) {
      if (S.sel >= 0) return;
      const nb = j >= 0 ? adj[j] : [];
      panels.forEach((p) => p.scatter.setFocus(j >= 0 && (network || nb.length) ? j : null, nb, nb.map((b) => [j, b])));
    }

    function build() {
      stage.replaceChildren();
      panels = (S.split ? [0, 1] : [0]).map(makePanel);
      stage.classList.toggle("two", S.split);
      panels.forEach((p) => stage.append(p.box));
      refresh(true);
    }

    function refresh(initial) {
      const { x, y } = coords();
      const include = null;
      panels.forEach((p, i) => {
        const mode = modeOf(p, i);
        const col = colouring(mode);
        p.col = col; p.mode = mode;
        p.scatter.setPoints({ x, y, color: col.colors, radius: col.radius, include });
        if (network) p.scatter.setEdges(c.edges, "rgba(25,25,25,0.10)");
        p.title.textContent = S.split ? (i === 0 ? `Text clusters (${REPS.find((r) => r[0] === S.rep)[1]}, ${ALGOS.find((a) => a[0] === S.algo)[1]})` : `Link communities (γ = ${D.resolutions[S.ri]})`) : "";
        p.title.hidden = !S.split;
      });
      S.group = null;
      panels.forEach((p) => p.scatter.setEmphasis(null));
      drawSide();
      applySelection();
    }

    /* ---------- side panel ---------- */
    function agreementBlock() {
      const text = c.text[`${S.algo}_${S.rep}`], link = c.comm[D.resolutions[S.ri]];
      let n = 0, nt = 0;
      for (let i = 0; i < c.n; i++) { if (link[i] >= 0 && text[i] >= 0) n++; if (text[i] >= 0) nt++; }
      const ami = V.ami(text, link);
      const head = V.table("agreement/consensus_agreement_summary").find((r) => r.corpus === c.id && r.source === "body" && r.eval_set === "common" && Number(r.resolution) === Number(D.resolutions[S.ri]));
      return V.h("div", { class: "card read" },
        V.h("h4", null, "Agreement between the groupings"),
        V.h("div", { class: "big" }, V.f3(ami)),
        V.h("p", null, `AMI between the text clusters and the link communities shown, over the ${V.int(n)} articles that have a body link and a text cluster (${V.pct(n / c.n)} of ${c.n.toLocaleString("en-US")}).`),
        head ? V.h("p", { class: "muted" }, `Headline for γ = ${D.resolutions[S.ri]}: ${V.f3(head.ami_mean)}, the average over four text clusterings.`) : null);
    }

    function legendBlock() {
      const wrap = V.h("div", { class: "card" });
      panels.forEach((p, i) => {
        const col = p.col;
        if (S.split) wrap.append(V.h("h4", null, i === 0 ? "Text clusters" : "Link communities"));
        else wrap.append(V.h("h4", null, MODES.find((m) => m[0] === p.mode)[1]));
        if (col.legend) {
          const host = V.h("div", { class: "legend" });
          wrap.append(host);
          V.legend(host, col.legend, col.labels, (set) => { S.group = set; panels.forEach((q) => q.scatter.setEmphasis(set)); });
          if (col.legend.length >= V.palette.length) wrap.append(V.h("p", { class: "muted small" }, "Only the largest groups get a colour; click a row to isolate a group, including the grey ones."));
        } else if (col.ramp) {
          const r = col.ramp;
          wrap.append(V.h("div", { class: "ramp", style: { background: V.rampCss } }),
            V.h("div", { class: "ramp-labels" }, V.h("span", null, r.fmt(r.lo)), V.h("span", null, r.fmt(r.hi))),
            r.none ? V.h("p", { class: "muted small" }, `Grey: ${V.int(r.none)} articles without a value.`) : null);
        }
      });
      return wrap;
    }

    const selBox = V.h("div", { class: "card sel" });
    function selectedBlock() {
      selBox.replaceChildren();
      if (S.sel < 0) {
        selBox.append(V.h("h4", null, "Article"), V.h("p", { class: "muted" }, network ? "Click a node to pin it. Hover shows its links." : "Click a point to pin it and see its body links."));
        return;
      }
      const i = S.sel, text = c.text[`${S.algo}_${S.rep}`], link = c.comm[D.resolutions[S.ri]], nb = adj[i], d = c.div[S.drep];
      const sameLink = nb.filter((j) => link[j] === link[i] && link[i] >= 0).length;
      const sameText = nb.filter((j) => text[j] === text[i] && text[i] >= 0).length;
      selBox.append(
        V.h("h4", null, "Article"),
        V.h("a", { class: "art-title", href: V.wiki(c.ids[i]), target: "_blank", rel: "noopener" }, c.titles[i], " ↗"),
        V.h("dl", null,
          V.h("dt", null, "Text cluster"), V.h("dd", null, text[i] < 0 ? "noise" : String(text[i])),
          V.h("dt", null, "Link community"), V.h("dd", null, link[i] < 0 ? "none" : String(link[i])),
          V.h("dt", null, "Body links"), V.h("dd", null, String(c.degree[i])),
          d.ndi[i] != null ? [V.h("dt", null, "Divergence"), V.h("dd", null, `${V.f2(d.ndi[i])}, q ${V.sci(d.q[i])}${d.sig[i] === 1 ? " (significant)" : ""}`)] : null,
          c.factors.participation[i] != null ? [V.h("dt", null, "Participation"), V.h("dd", null, V.f2(c.factors.participation[i]))] : null),
        nb.length ? V.h("p", { class: "muted" }, `${sameLink} of ${nb.length} linked articles share its link community; ${sameText} share its text cluster.`) : V.h("p", { class: "muted" }, "No body links within this corpus."),
        nb.length ? V.h("ul", { class: "nbrs" }, [...nb].sort((a, b) => c.degree[b] - c.degree[a]).slice(0, 40).map((j) =>
          V.h("li", null, V.h("button", { type: "button", onclick: () => select(j) }, c.titles[j]),
            V.h("span", null, `t${text[j] < 0 ? "–" : text[j]} · c${link[j] < 0 ? "–" : link[j]}`)))) : null,
        nb.length > 40 ? V.h("p", { class: "muted small" }, `Showing 40 of ${nb.length}.`) : null);
    }

    function drawSide() {
      side.replaceChildren(agreementBlock(), legendBlock(), selBox);
      selectedBlock();
    }
    function applySelection() {
      const j = S.sel;
      panels.forEach((p) => p.scatter.setFocus(j >= 0 ? j : null, j >= 0 ? adj[j] : [], j >= 0 ? adj[j].map((b) => [j, b]) : []));
      selectedBlock();
    }
    function select(j) { S.sel = j; V.setp("sel", j >= 0 ? j : null); applySelection(); }

    /* ---------- controls ---------- */
    function set(key, value, param) {
      S[key] = value; V.setp(param || key, value);
      refresh();
    }
    const resSlider = V.slider("Link resolution", D.resolutions.map((r) => `γ = ${r}`), S.ri, (i) => { S.ri = i; V.setp("res", i); refresh(); }, selectedRi);
    const search = V.h("input", { type: "search", placeholder: "Find an article…", list: "titles", "aria-label": "Find an article",
      onchange: () => { const i = c.titles.findIndex((t) => t.toLowerCase() === search.value.toLowerCase()); if (i >= 0) select(i); } });
    const datalist = V.h("datalist", { id: "titles" }, c.titles.map((t) => V.h("option", { value: t })));
    bar.append(...[
      network ? null : V.select("Text representation", REPS, S.rep, (v) => set("rep", v)),
      V.select("Text clustering", ALGOS, S.algo, (v) => set("algo", v)),
      network ? null : V.segmented("Layout", [["0", "One map"], ["1", "Side by side"]], S.split ? "1" : "0", (v) => { S.split = v === "1"; V.setp("split", v); build(); }),
      V.select("Colour by", MODES, S.mode, (v) => { S.mode = v; V.setp("color", v); if (!S.split) refresh(); }),
      V.select("Divergence from", DREPS, S.drep, (v) => set("drep", v)),
      resSlider, V.h("label", { class: "ctl" }, V.h("span", null, "Search"), search), datalist,
      V.h("button", { type: "button", class: "mini", onclick: () => panels.forEach((p) => p.scatter.resetView()) }, "Reset zoom")].filter(Boolean));
    build();
  }

  V.register("map", "Map", (host) => mount(host, "map"),
    { blurb: "Every article at its position in the text projection. Colour it by text cluster, by link community, or by how far its links stray from its text, and see how the two groupings overlap." });
  V.register("network", "Network", (host) => mount(host, "network"),
    { blurb: "The body-link graph of the corpus, laid out by its links. Node size is the number of body links. Articles with no body link sit in the strip below." });
})();
