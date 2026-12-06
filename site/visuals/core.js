/* Shared helpers for the result views: data access, colours, DOM and SVG
   builders, tooltip, legend, chart panels with a table view, and the adjusted
   mutual information used by the live agreement readouts. */
(function () {
  "use strict";
  const D = window.VISUAL_DATA;
  const V = (window.V = { D, views: {}, tabs: [] });

  /* ---------- colours (validated categorical order, blue sequential ramp) ---------- */
  V.palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
  V.measure = [V.palette[6], V.palette[7], V.palette[5], "#666666"]; /* colours for measures, apart from the corpus colours */
  V.other = "#b8bcc4";
  V.none = "#dfe2e7";
  V.ink = "#191919";
  V.inkSecond = "#666666";
  V.grid = "#e7e7e7";
  V.axis = "#c2c2c2";
  const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0f4a96", "#0e3d7e"];
  const toRgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const RAMP_RGB = RAMP.map(toRgb);
  V.seqColor = function (t) {
    t = Math.max(0, Math.min(1, t)) * (RAMP.length - 1);
    const i = Math.min(RAMP.length - 2, Math.floor(t)), f = t - i;
    const c = RAMP_RGB[i].map((v, k) => Math.round(v + (RAMP_RGB[i + 1][k] - v) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  };
  V.rampCss = `linear-gradient(90deg, ${RAMP.join(", ")})`;

  /* ---------- data ---------- */
  V.corpus = (id) => D.corpora.find((c) => c.id === id);
  const tableCache = {};
  V.table = function (name) {
    if (!tableCache[name]) {
      const t = D.tables[name];
      tableCache[name] = t.rows.map((r) => Object.fromEntries(t.columns.map((c, i) => [c, r[i]])));
    }
    return tableCache[name];
  };
  V.names = Object.fromEntries(D.corpora.map((c) => [c.id, c.name]));
  V.corpusColor = (id) => V.palette[D.corpora.findIndex((c) => c.id === id)];
  V.wiki = (pageId) => `https://en.wikipedia.org/?curid=${pageId}`;

  /* ---------- formatting ---------- */
  V.f2 = (v) => (v == null ? "–" : v.toFixed(2));
  V.f3 = (v) => (v == null ? "–" : v.toFixed(3));
  V.int = (v) => (v == null ? "–" : Math.round(v).toLocaleString("en-US"));
  V.sci = (v) => {
    if (v == null) return "–";
    if (v === 0) return "0";
    if (v >= 0.001) return v.toFixed(3);
    const [m, e] = v.toExponential(1).split("e");
    const sup = [...String(Math.abs(+e))].map((d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]).join("");
    return `${m}×10${+e < 0 ? "⁻" : ""}${sup}`;
  };
  V.pct = (v) => (v == null ? "–" : `${(100 * v).toFixed(0)}%`);
  V.esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  /* ---------- DOM and SVG builders ---------- */
  function build(node, props, children) {
    for (const [k, v] of Object.entries(props || {})) {
      if (v == null || v === false) continue;
      if (k === "class") node.setAttribute("class", v);
      else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else if (k === "html") node.innerHTML = v;
      else node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
      if (c == null || c === false) continue;
      node.append(c.nodeType ? c : document.createTextNode(c));
    }
    return node;
  }
  V.h = (tag, props, ...children) => build(document.createElement(tag), props, children);
  V.s = (tag, props, ...children) => build(document.createElementNS("http://www.w3.org/2000/svg", tag), props, children);

  /* ---------- URL parameters (so a view can be linked to) ---------- */
  V.params = new URLSearchParams(location.hash.slice(1));
  V.p = (key, fallback) => (V.params.has(key) ? V.params.get(key) : fallback);
  V.setp = function (key, value) {
    value == null ? V.params.delete(key) : V.params.set(key, value);
    history.replaceState(null, "", "#" + V.params.toString());
  };

  /* ---------- controls ---------- */
  V.select = function (label, options, value, onChange, opts) {
    const sel = V.h("select", { onchange: () => onChange(sel.value), title: opts && opts.title },
      options.map(([v, text]) => V.h("option", { value: v, selected: String(v) === String(value) }, text)));
    return V.h("label", { class: "ctl" }, V.h("span", null, label), sel);
  };
  V.segmented = function (label, options, value, onChange) {
    const wrap = V.h("div", { class: "seg", role: "group", "aria-label": label });
    const buttons = options.map(([v, text]) => {
      const b = V.h("button", { type: "button", "data-v": v, class: String(v) === String(value) ? "on" : "",
        onclick: () => { buttons.forEach((x) => x.classList.toggle("on", x === b)); onChange(v); } }, text);
      return b;
    });
    wrap.append(...buttons);
    return V.h("div", { class: "ctl" }, V.h("span", null, label), wrap);
  };
  V.slider = function (label, labels, index, onChange, mark) {
    const out = V.h("output", null, labels[index]);
    const input = V.h("input", { type: "range", min: 0, max: labels.length - 1, step: 1, value: index,
      oninput: () => { out.textContent = labels[input.value] + (mark != null && +input.value === mark ? " (chosen)" : ""); onChange(+input.value); } });
    out.textContent = labels[index] + (mark != null && index === mark ? " (chosen)" : "");
    const node = V.h("label", { class: "ctl slider" }, V.h("span", null, label), input, out);
    node.set = (i) => { input.value = i; out.textContent = labels[i] + (mark != null && i === mark ? " (chosen)" : ""); };
    return node;
  };

  /* ---------- tooltip ---------- */
  const tip = V.h("div", { id: "tip", role: "tooltip" });
  document.body.append(tip);
  V.tip = {
    show(html, x, y) {
      tip.innerHTML = html;
      tip.style.display = "block";
      const w = tip.offsetWidth, h = tip.offsetHeight;
      const left = x + 14 + w > innerWidth ? x - w - 14 : x + 14;
      const top = y + 14 + h > innerHeight ? Math.max(4, y - h - 14) : y + 14;
      tip.style.left = Math.max(4, left) + "px";
      tip.style.top = top + "px";
    },
    hide() { tip.style.display = "none"; },
  };

  /* ---------- categorical colouring with an Other class ---------- */
  /* labels: integer group per article (negative = no group). Returns the colour
     of each article, a legend of the largest groups, and the group key of each. */
  V.categorical = function (labels, noneLabel, maxGroups) {
    maxGroups = maxGroups || V.palette.length;
    const counts = new Map();
    labels.forEach((g) => { if (g >= 0) counts.set(g, (counts.get(g) || 0) + 1); });
    const order = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
    const slot = new Map(order.slice(0, maxGroups).map(([g], i) => [g, i]));
    const colors = labels.map((g) => (g < 0 ? V.none : slot.has(g) ? V.palette[slot.get(g)] : V.other));
    const legend = order.slice(0, maxGroups).map(([g, n], i) => ({ key: g, label: `Group ${g}`, color: V.palette[i], count: n }));
    const rest = order.slice(maxGroups);
    if (rest.length) legend.push({ key: "other", label: `${rest.length} smaller groups`, color: V.other, count: rest.reduce((a, [, n]) => a + n, 0), keys: new Set(rest.map(([g]) => g)) });
    const none = labels.filter((g) => g < 0).length;
    if (none) legend.push({ key: "none", label: noneLabel, color: V.none, count: none, keys: new Set([...labels].filter((g) => g < 0)) });
    return { colors, legend, groups: order.length };
  };

  /* legend with click-to-isolate: onToggle receives the Set of article indices to
     emphasise, or null for all */
  V.legend = function (container, legend, labels, onIsolate) {
    container.replaceChildren();
    let active = null;
    const rows = legend.map((item) => {
      const members = item.keys ? (g) => item.keys.has(g) : (g) => g === item.key;
      const row = V.h("button", { type: "button", class: "lg-row", title: "Click to isolate this group",
        onclick: () => {
          active = active === item ? null : item;
          rows.forEach((r, i) => r.classList.toggle("on", legend[i] === active));
          container.classList.toggle("isolating", !!active);
          onIsolate(active ? new Set(labels.flatMap((g, i) => (members(g) ? [i] : []))) : null);
        } },
        V.h("i", { style: { background: item.color } }), V.h("span", null, item.label), V.h("b", null, V.int(item.count)));
      return row;
    });
    container.append(...rows);
  };

  /* ---------- chart panel with a table view ---------- */
  /* draw(body) renders the chart into body; tableData = {columns, rows} */
  V.panel = function (title, note, draw, tableData, extraClass) {
    const tableOf = () => (typeof tableData === "function" ? tableData() : tableData);
    const body = V.h("div", { class: "panel-body" });
    const tableBox = V.h("div", { class: "panel-table", hidden: true });
    let showing = false;
    const toggle = V.h("button", { type: "button", class: "mini", "aria-pressed": "false",
      onclick: () => {
        showing = !showing;
        body.hidden = showing; tableBox.hidden = !showing;
        toggle.textContent = showing ? "Show chart" : "Show table";
        toggle.setAttribute("aria-pressed", String(showing));
        if (showing && !tableBox.firstChild) tableBox.append(V.dataTable(tableOf()));
      } }, "Show table");
    toggle.hidden = !tableData;
    const node = V.h("section", { class: "panel " + (extraClass || "") },
      V.h("header", null, V.h("div", null, V.h("h3", null, title), note ? V.h("p", null, note) : null), toggle),
      body, tableBox);
    node.body = body;
    node.setTable = (t) => { tableData = t; toggle.hidden = false; };
    node.redraw = () => { body.replaceChildren(); draw(body); if (!tableBox.hidden) { tableBox.replaceChildren(V.dataTable(tableOf())); } };
    return node;
  };
  V.dataTable = function (t) {
    const fmt = (v) => (v == null ? "–" : typeof v === "number" ? (Number.isInteger(v) ? String(v) : (Math.abs(v) < 0.001 && v !== 0 ? v.toExponential(1) : String(+v.toFixed(4)))) : V.esc(v));
    return V.h("div", { class: "tbl-wrap" }, V.h("table", { class: "data" },
      V.h("thead", null, V.h("tr", null, t.columns.map((c) => V.h("th", null, c)))),
      V.h("tbody", null, t.rows.map((r) => V.h("tr", { html: r.map((v) => `<td>${fmt(v)}</td>`).join("") })))));
  };

  /* ---------- SVG chart scaffolding ---------- */
  V.linear = function (d0, d1, r0, r1) {
    const f = (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
    f.invert = (p) => d0 + ((p - r0) / (r1 - r0 || 1)) * (d1 - d0);
    f.domain = [d0, d1]; f.range = [r0, r1];
    return f;
  };
  V.ticks = function (lo, hi, n) {
    const span = hi - lo, step0 = span / Math.max(n, 1), mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
    const out = [];
    for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
    return out;
  };
  /* a chart: returns {svg, g, w, h, x, y} with margins applied */
  V.chart = function (host, width, height, m) {
    m = Object.assign({ t: 12, r: 14, b: 38, l: 46 }, m || {});
    const svg = V.s("svg", { viewBox: `0 0 ${width} ${height}`, width, height, class: "chart", role: "img" });
    const g = V.s("g", { transform: `translate(${m.l},${m.t})` });
    svg.append(g);
    host.append(svg);
    return { svg, g, w: width - m.l - m.r, h: height - m.t - m.b, m, W: width, H: height };
  };
  V.axisX = function (c, scale, ticks, label, format) {
    const ax = V.s("g", { class: "axis", transform: `translate(0,${c.h})` });
    ax.append(V.s("line", { x1: 0, x2: c.w, y1: 0, y2: 0, stroke: V.axis }));
    ticks.forEach((t) => ax.append(V.s("line", { x1: scale(t), x2: scale(t), y1: 0, y2: 4, stroke: V.axis }),
      V.s("text", { x: scale(t), y: 17, "text-anchor": "middle" }, format ? format(t) : String(t))));
    if (label) ax.append(V.s("text", { x: c.w / 2, y: 33, "text-anchor": "middle", class: "axis-title" }, label));
    c.g.append(ax);
  };
  V.axisY = function (c, scale, ticks, label, format, gridlines) {
    const ax = V.s("g", { class: "axis" });
    ticks.forEach((t) => {
      if (gridlines !== false) ax.append(V.s("line", { x1: 0, x2: c.w, y1: scale(t), y2: scale(t), stroke: V.grid }));
      ax.append(V.s("text", { x: -7, y: scale(t) + 3.5, "text-anchor": "end" }, format ? format(t) : String(t)));
    });
    if (label) ax.append(V.s("text", { transform: `translate(${-c.m.l + 12},${c.h / 2}) rotate(-90)`, "text-anchor": "middle", class: "axis-title" }, label));
    c.g.prepend(ax);
  };
  V.gridX = function (c, scale, ticks) {
    ticks.forEach((t) => c.g.prepend(V.s("line", { x1: scale(t), x2: scale(t), y1: 0, y2: c.h, stroke: V.grid })));
  };

  /* ---------- adjusted mutual information (arithmetic average, as scikit-learn) ---------- */
  const logFact = [0];
  V.ami = function (a, b, mask) {
    const idx = [];
    for (let i = 0; i < a.length; i++) if (mask ? mask[i] : a[i] >= 0 && b[i] >= 0) idx.push(i);
    const N = idx.length;
    if (N < 2) return null;
    for (let k = logFact.length; k <= N; k++) logFact.push(logFact[k - 1] + Math.log(k));
    const ra = new Map(), rb = new Map(), cells = new Map();
    for (const i of idx) {
      ra.set(a[i], (ra.get(a[i]) || 0) + 1);
      rb.set(b[i], (rb.get(b[i]) || 0) + 1);
      const key = a[i] + "," + b[i];
      cells.set(key, (cells.get(key) || 0) + 1);
    }
    const A = [...ra.values()], B = [...rb.values()];
    if (A.length === 1 && B.length === 1) return 1;
    const H = (v) => -v.reduce((s, x) => s + (x / N) * Math.log(x / N), 0);
    let mi = 0;
    for (const [key, nij] of cells) {
      const [x, y] = key.split(",").map(Number);
      mi += (nij / N) * Math.log((N * nij) / (ra.get(x) * rb.get(y)));
    }
    let emi = 0;
    const lf = logFact;
    for (const ai of A) for (const bj of B) {
      const lo = Math.max(1, ai + bj - N), hi = Math.min(ai, bj);
      for (let n = lo; n <= hi; n++) {
        const term = (n / N) * Math.log((N * n) / (ai * bj));
        const lp = lf[ai] + lf[bj] + lf[N - ai] + lf[N - bj] - lf[N] - lf[n] - lf[ai - n] - lf[bj - n] - lf[N - ai - bj + n];
        emi += term * Math.exp(lp);
      }
    }
    const denom = (H(A) + H(B)) / 2 - emi;
    return Math.abs(denom) < 1e-12 ? 0 : (mi - emi) / denom;
  };

  /* ---------- tabs ---------- */
  V.register = function (id, title, render, opts) {
    V.tabs.push({ id, title, render, ...(opts || {}) });
  };
})();
