/* Two reusable SVG charts: a line chart over a few x positions with intervals and a
   shared hover, and a row chart (dots and ranges on one axis, one row per item). */
(function () {
  "use strict";
  const V = window.V;

  function legendChips(host, series, hidden, onToggle) {
    const wrap = V.h("div", { class: "chips" }, series.map((s) =>
      V.h("button", { type: "button", class: "chip" + (hidden.has(s.name) ? " off" : ""), title: "Click to hide or show",
        onclick: () => onToggle(s.name) }, V.h("i", { style: { background: s.color } }), s.name)));
    host.append(wrap);
  }

  /* o: {series: [{name, color, dash, points: [{x, y, lo, hi, ring}]}], xTicks: [{v, label}],
         xDomain, yDomain, xLabel, yLabel, yFormat, tip(x, visibleSeries) -> html, width, height} */
  V.lineChart = function (host, o) {
    const hidden = new Set();
    const wrap = V.h("div");
    host.append(wrap);
    function draw() {
      wrap.replaceChildren();
      if (o.series.length > 1 && !o.noLegend) legendChips(wrap, o.series, hidden, (name) => { hidden.has(name) ? hidden.delete(name) : hidden.add(name); draw(); });
      const width = o.width || Math.max(300, host.clientWidth || 640);
      const c = V.chart(wrap, width, o.height || Math.round(Math.min(380, Math.max(230, width * 0.46))), o.margin);
      let yd = o.yDomain;
      if (yd === "auto") {
        const all = o.series.filter((s) => !hidden.has(s.name)).flatMap((s) => s.points.flatMap((p) => [p.y, p.lo, p.hi])).filter((v) => v != null);
        const lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * 0.12 || 0.05;
        const t = V.ticks(lo - pad, hi + pad, 6);
        yd = [Math.min(t[0], lo - pad), Math.max(t[t.length - 1], hi + pad)];
      }
      const x = V.linear(o.xDomain[0], o.xDomain[1], 0, c.w), y = V.linear(yd[0], yd[1], c.h, 0);
      V.axisY(c, y, V.ticks(yd[0], yd[1], 6), o.yLabel, o.yFormat);
      V.axisX(c, x, o.xTicks.map((t) => t.v), o.xLabel, (v) => (o.xTicks.find((t) => t.v === v) || {}).label);
      for (const v of o.vlines || []) c.g.append(V.s("line", { x1: x(v.x), x2: x(v.x), y1: 0, y2: c.h, stroke: V.inkSecond, "stroke-dasharray": "4 3" }), V.s("text", { x: x(v.x) + 4, y: 10, class: "vl-label" }, v.label || ""));
      const visible = o.series.filter((s) => !hidden.has(s.name));
      for (const s of visible) {
        const pts = s.points.filter((p) => p.y != null);
        c.g.append(V.s("path", { d: pts.map((p, i) => `${i ? "L" : "M"}${x(p.x)},${y(p.y)}`).join(""), fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash || null, "stroke-linejoin": "round" }));
        for (const p of pts) {
          if (p.lo != null && p.hi != null) c.g.append(V.s("line", { x1: x(p.x), x2: x(p.x), y1: y(p.lo), y2: y(p.hi), stroke: s.color, "stroke-width": 1.4, opacity: 0.55 }));
          if (o.markers !== false || p.ring) c.g.append(V.s("circle", { cx: x(p.x), cy: y(p.y), r: p.ring ? 5.5 : 3.4, fill: p.ring ? "#fff" : s.color, stroke: s.color, "stroke-width": p.ring ? 2.2 : 1.4 }));
        }
      }
      const cross = V.s("line", { y1: 0, y2: c.h, stroke: V.inkSecond, "stroke-dasharray": "3 3", visibility: "hidden" });
      const hit = V.s("rect", { width: c.w, height: c.h, fill: "transparent" });
      c.g.append(cross, hit);
      hit.addEventListener("mousemove", (e) => {
        const r = c.svg.getBoundingClientRect(), px = (e.clientX - r.left) * (c.W / r.width) - c.m.l;
        const near = o.xTicks.reduce((a, t) => (Math.abs(x(t.v) - px) < Math.abs(x(a.v) - px) ? t : a));
        cross.setAttribute("x1", x(near.v)); cross.setAttribute("x2", x(near.v)); cross.setAttribute("visibility", "visible");
        V.tip.show(o.tip(near, visible), e.clientX, e.clientY);
      });
      hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); V.tip.hide(); });
    }
    draw();
  };

  /* o: {rows: [{label, header, items: [{x, lo, hi, color, name, diamond}]}], xDomain, xTicks, xLabel,
         vlines: [{x, color, label}], labelWidth, width, rowHeight, tip(item, row) -> html, legend: [{name, color}]} */
  V.rowChart = function (host, o) {
    const rh = o.rowHeight || 22, lw = o.labelWidth == null ? 150 : o.labelWidth;
    if (o.legend) host.append(V.h("div", { class: "chips static" }, o.legend.map((l) => V.h("span", { class: "chip" }, V.h("i", { style: { background: l.color } }), l.name))));
    const H = o.rows.length * rh + 40;
    const c = V.chart(host, o.width || Math.max(300, host.clientWidth || 640), H, { t: 6, r: 12, b: 34, l: lw });
    const x = V.linear(o.xDomain[0], o.xDomain[1], 0, c.w);
    V.gridX(c, x, o.xTicks);
    V.axisX(c, x, o.xTicks, o.xLabel, o.xFormat);
    o.rows.forEach((r, i) => {
      const cy = i * rh + rh / 2;
      if (lw) c.g.append(V.s("text", { x: -8, y: cy + 4, "text-anchor": "end", class: r.header ? "row-head" : "row-label" }, r.label));
      if (!r.header) c.g.append(V.s("line", { x1: 0, x2: c.w, y1: cy, y2: cy, stroke: V.grid }));
    });
    for (const v of o.vlines || []) c.g.append(V.s("line", { x1: x(v.x), x2: x(v.x), y1: 0, y2: c.h, stroke: v.color || V.ink, "stroke-width": 1.2 }));
    o.rows.forEach((r, i) => {
      const row = i * rh + rh / 2;
      for (const it of r.items || []) {
        if (it.x == null) continue;
        const cy = row + (it.dy || 0);
        if (it.lo != null && it.hi != null && it.hi > it.lo) c.g.append(V.s("line", { x1: x(it.lo), x2: x(it.hi), y1: cy, y2: cy, stroke: it.color, "stroke-width": 2.4, "stroke-linecap": "round" }));
        const m = it.diamond
          ? V.s("path", { d: `M${x(it.x)},${cy - 6}L${x(it.x) + 6},${cy}L${x(it.x)},${cy + 6}L${x(it.x) - 6},${cy}Z`, fill: it.color, stroke: "#fff", "stroke-width": 1.2 })
          : V.s("circle", { cx: x(it.x), cy, r: 5, fill: it.hollow ? "#fff" : it.color, stroke: it.hollow ? it.color : "#fff", "stroke-width": it.hollow ? 2 : 1.2 });
        m.addEventListener("mousemove", (e) => V.tip.show(o.tip(it, r), e.clientX, e.clientY));
        m.addEventListener("mouseleave", () => V.tip.hide());
        c.g.append(m);
      }
    });
    return c;
  };
})();
