/* Canvas scatter plot with zoom and pan, hover, click, per-point colour and
   size, optional edges, a focus article with its neighbours, and optional axes.
   Several instances can be linked through setHover and setView. */
(function () {
  "use strict";
  const V = window.V;

  class Scatter {
    constructor(host, opts) {
      this.o = Object.assign({ axes: false, pad: 18, onHover() {}, onClick() {}, onView() {}, xTicks: [], yTicks: [] }, opts);
      this.host = host;
      this.canvas = V.h("canvas", { tabindex: 0, role: "img", "aria-label": this.o.label || "Scatter plot" });
      host.classList.add("scatter-host");
      host.append(this.canvas);
      this.ctx = this.canvas.getContext("2d");
      this.view = { k: 1, x: 0, y: 0 };
      this.pts = null;
      this.hover = -1;
      this.focus = null;
      this.emphasis = null;
      this.edges = null;
      this.margin = this.o.axes ? { l: 54, r: 14, t: 12, b: 40 } : { l: this.o.pad, r: this.o.pad, t: this.o.pad, b: this.o.pad };
      this.bind();
      new ResizeObserver(() => this.resize()).observe(host);
      this.resize();
    }

    resize() {
      const r = this.host.getBoundingClientRect();
      if (!r.width || !r.height) return;
      const dpr = window.devicePixelRatio || 1;
      this.W = r.width; this.H = r.height;
      this.canvas.width = Math.round(r.width * dpr);
      this.canvas.height = Math.round(r.height * dpr);
      this.canvas.style.width = r.width + "px";
      this.canvas.style.height = r.height + "px";
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.fitBase();
      this.draw();
    }

    /* pts: {x, y, color: [css], radius: number|[number], include: [bool]|null, bounds?: [x0,x1,y0,y1]} */
    setPoints(pts) {
      this.pts = pts;
      const inc = (i) => !pts.include || pts.include[i];
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let i = 0; i < pts.x.length; i++) {
        if (!inc(i) || pts.x[i] == null || pts.y[i] == null) continue;
        x0 = Math.min(x0, pts.x[i]); x1 = Math.max(x1, pts.x[i]);
        y0 = Math.min(y0, pts.y[i]); y1 = Math.max(y1, pts.y[i]);
      }
      this.bounds = pts.bounds || [x0, x1, y0, y1];
      this.fitBase();
      this.draw();
    }
    setColors(color, radius) { this.pts.color = color; if (radius) this.pts.radius = radius; this.draw(); }
    setEdges(flat, color) { this.edges = flat ? { flat, color: color || "rgba(25,25,25,0.09)" } : null; this.draw(); }
    setEmphasis(set) { this.emphasis = set; this.draw(); }
    setFocus(center, neighbours, lines) { this.focus = center == null || center < 0 ? null : { center, ring: new Set(neighbours || []), lines: lines || [] }; this.draw(); }
    setHover(i) { if (this.hover !== i) { this.hover = i; this.draw(); } }
    setView(v) { this.view = { ...v }; this.draw(); }
    resetView() { this.view = { k: 1, x: 0, y: 0 }; this.draw(); this.o.onView(this.view); }

    fitBase() {
      if (!this.bounds || !this.W) return;
      const m = this.margin, [x0, x1, y0, y1] = this.bounds;
      const w = this.W - m.l - m.r, h = this.H - m.t - m.b;
      const sx = w / ((x1 - x0) || 1), sy = h / ((y1 - y0) || 1);
      const iso = this.o.axes ? null : Math.min(sx, sy);
      this.base = {
        ax: iso || sx, ay: iso || sy,
        ox: m.l + (iso ? (w - (x1 - x0) * iso) / 2 : 0) - x0 * (iso || sx),
        oy: m.t + (iso ? (h - (y1 - y0) * iso) / 2 : 0) + y1 * (iso || sy),
      };
    }

    /* data -> css pixels, with zoom and pan about the plot centre */
    px(x, y) {
      if (!this.base) return [0, 0];
      const b = this.base, v = this.view, cx = this.W / 2, cy = this.H / 2;
      const X = b.ox + x * b.ax, Y = b.oy - y * b.ay;
      return [(X - cx) * v.k + cx + v.x, (Y - cy) * v.k + cy + v.y];
    }

    bind() {
      const c = this.canvas;
      let drag = null;
      const pos = (e) => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
      c.addEventListener("mousedown", (e) => { if (this.o.axes) return; drag = { sx: e.clientX, sy: e.clientY, vx: this.view.x, vy: this.view.y, moved: false }; });
      window.addEventListener("mouseup", () => { drag = null; });
      c.addEventListener("mousemove", (e) => {
        if (drag) {
          const dx = e.clientX - drag.sx, dy = e.clientY - drag.sy;
          if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
          if (drag.moved) { this.view.x = drag.vx + dx; this.view.y = drag.vy + dy; this.draw(); this.o.onView(this.view); V.tip.hide(); return; }
        }
        const [mx, my] = pos(e);
        const i = this.nearest(mx, my);
        if (i !== this.hover) { this.hover = i; this.draw(); }
        this.o.onHover(i, e);
        c.style.cursor = i >= 0 ? "pointer" : (this.o.axes ? "default" : "grab");
      });
      c.addEventListener("mouseleave", () => { this.hover = -1; this.draw(); this.o.onHover(-1, null); });
      c.addEventListener("click", (e) => {
        if (drag && drag.moved) return;
        const [mx, my] = pos(e);
        this.o.onClick(this.nearest(mx, my), e);
      });
      c.addEventListener("wheel", (e) => {
        if (this.o.axes) return;
        e.preventDefault();
        const [mx, my] = pos(e), v = this.view, cx = this.W / 2, cy = this.H / 2;
        const k = Math.max(0.6, Math.min(24, v.k * Math.exp(-e.deltaY * 0.0015)));
        const f = k / v.k;
        v.x = (mx - cx) - (mx - cx - v.x) * f;
        v.y = (my - cy) - (my - cy - v.y) * f;
        v.k = k;
        this.draw(); this.o.onView(this.view);
      }, { passive: false });
      c.addEventListener("dblclick", () => this.resetView());
    }

    nearest(mx, my) {
      if (!this.pts || !this.base) return -1;
      const p = this.pts;
      let best = -1, bd = 1e9;
      const reach = 11;
      for (let i = 0; i < p.x.length; i++) {
        if ((p.include && !p.include[i]) || p.x[i] == null || p.y[i] == null) continue;
        if (this.emphasis && !this.emphasis.has(i)) continue;
        const [x, y] = this.px(p.x[i], p.y[i]);
        const d = (x - mx) * (x - mx) + (y - my) * (y - my);
        if (d < bd && d < reach * reach) { bd = d; best = i; }
      }
      return best;
    }

    radiusOf(i) {
      const r = this.pts.radius, base = Array.isArray(r) ? r[i] : (r || 3.2);
      return base * Math.min(1.6, 0.85 + 0.25 * this.view.k);
    }

    draw() {
      const ctx = this.ctx;
      if (!ctx || !this.W) return;
      ctx.clearRect(0, 0, this.W, this.H);
      if (this.o.axes) this.drawAxes();
      if (!this.pts || !this.base) return;
      const p = this.pts, ok = (i) => (!p.include || p.include[i]) && p.x[i] != null && p.y[i] != null;
      if (this.edges) {
        const f = this.edges.flat;
        ctx.strokeStyle = this.edges.color; ctx.lineWidth = 0.7;
        ctx.beginPath();
        for (let e = 0; e < f.length; e += 2) {
          const a = f[e], b = f[e + 1];
          if (!ok(a) || !ok(b)) continue;
          if (this.emphasis && !(this.emphasis.has(a) && this.emphasis.has(b))) continue;
          const [x1, y1] = this.px(p.x[a], p.y[a]), [x2, y2] = this.px(p.x[b], p.y[b]);
          ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
        }
        ctx.stroke();
      }
      const em = this.emphasis;
      for (const pass of em ? [0, 1] : [1]) {
        for (let i = 0; i < p.x.length; i++) {
          if (!ok(i)) continue;
          const on = !em || em.has(i);
          if ((pass === 1) !== on) continue;
          const [x, y] = this.px(p.x[i], p.y[i]);
          ctx.globalAlpha = on ? 0.9 : 0.14;
          ctx.fillStyle = p.color[i];
          ctx.beginPath(); ctx.arc(x, y, this.radiusOf(i), 0, 6.2832); ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
      if (this.focus) {
        const f = this.focus;
        ctx.strokeStyle = "rgba(25,25,25,0.55)"; ctx.lineWidth = 1;
        ctx.beginPath();
        for (const [a, b] of f.lines) {
          if (!ok(a) || !ok(b)) continue;
          const [x1, y1] = this.px(p.x[a], p.y[a]), [x2, y2] = this.px(p.x[b], p.y[b]);
          ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
        }
        ctx.stroke();
        ctx.lineWidth = 1.6; ctx.strokeStyle = V.ink;
        for (const i of f.ring) if (ok(i)) { const [x, y] = this.px(p.x[i], p.y[i]); ctx.beginPath(); ctx.arc(x, y, this.radiusOf(i) + 2, 0, 6.2832); ctx.stroke(); }
        if (ok(f.center)) {
          const [x, y] = this.px(p.x[f.center], p.y[f.center]);
          ctx.fillStyle = p.color[f.center]; ctx.lineWidth = 2.6;
          ctx.beginPath(); ctx.arc(x, y, this.radiusOf(f.center) + 3, 0, 6.2832); ctx.fill(); ctx.stroke();
        }
      }
      if (this.hover >= 0 && ok(this.hover)) {
        const [x, y] = this.px(p.x[this.hover], p.y[this.hover]);
        ctx.lineWidth = 2; ctx.strokeStyle = V.ink; ctx.fillStyle = p.color[this.hover];
        ctx.beginPath(); ctx.arc(x, y, this.radiusOf(this.hover) + 2.5, 0, 6.2832); ctx.fill(); ctx.stroke();
      }
    }

    drawAxes() {
      const ctx = this.ctx, m = this.margin, o = this.o;
      if (!this.base) return;
      ctx.font = "11px system-ui, sans-serif";
      ctx.strokeStyle = V.grid; ctx.fillStyle = V.inkSecond; ctx.lineWidth = 1;
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      for (const t of o.yTicks) {
        const [, y] = this.px(0, t.v);
        ctx.beginPath(); ctx.moveTo(m.l, y); ctx.lineTo(this.W - m.r, y); ctx.stroke();
        ctx.fillText(t.label, m.l - 7, y);
      }
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      for (const t of o.xTicks) {
        const [x] = this.px(t.v, 0);
        ctx.beginPath(); ctx.moveTo(x, this.H - m.b); ctx.lineTo(x, this.H - m.b + 4); ctx.strokeStyle = V.axis; ctx.stroke();
        ctx.fillText(t.label, x, this.H - m.b + 6);
      }
      ctx.strokeStyle = V.axis;
      ctx.beginPath(); ctx.moveTo(m.l, this.H - m.b); ctx.lineTo(this.W - m.r, this.H - m.b); ctx.stroke();
      ctx.fillStyle = V.inkSecond; ctx.textBaseline = "alphabetic"; ctx.font = "12px system-ui, sans-serif";
      if (o.xLabel) ctx.fillText(o.xLabel, m.l + (this.W - m.l - m.r) / 2, this.H - 4);
      if (o.yLabel) { ctx.save(); ctx.translate(13, m.t + (this.H - m.t - m.b) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(o.yLabel, 0, 0); ctx.restore(); }
    }
  }
  V.Scatter = Scatter;
})();
