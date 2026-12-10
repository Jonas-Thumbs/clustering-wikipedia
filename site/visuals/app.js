/* Tab routing and the corpus selector. Each view registers itself with
   V.register and is rebuilt when the tab or the corpus changes. */
(function () {
  "use strict";
  const V = window.V, D = V.D;
  const tabsHost = document.getElementById("tabs"), view = document.getElementById("view"),
    blurb = document.getElementById("blurb"), corpusSel = document.getElementById("corpus"),
    corpusCtl = document.getElementById("corpus-ctl");
  D.corpora.forEach((c) => corpusSel.append(V.h("option", { value: c.id }, `${c.name} (${c.n.toLocaleString("en-US")})`)));
  corpusSel.value = V.p("corpus", "arizona");

  let current = null;
  function show(id) {
    const tab = V.tabs.find((t) => t.id === id) || V.tabs[0];
    current = tab;
    V.setp("tab", tab.id);
    [...tabsHost.children].forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === tab.id)));
    corpusCtl.style.visibility = tab.allCorpora ? "hidden" : "visible";
    blurb.textContent = tab.blurb || "";
    view.replaceChildren();
    V.tip.hide();
    tab.render(view);
  }
  const embedded = document.documentElement.classList.contains("embed");
  if (embedded) {
    const toggle = V.h("button", { type: "button", class: "embed-opt", onclick: () => {
      toggle.textContent = document.documentElement.classList.toggle("show-controls") ? "Hide options" : "Options";
    } }, "Options");
    document.body.append(toggle);
  }
  V.go = function (tab, params) {
    if (embedded) {
      const q = new URLSearchParams(V.params);
      q.delete("embed"); q.set("tab", tab);
      Object.entries(params || {}).forEach(([k, v]) => q.set(k, v));
      open(location.pathname + "#" + q.toString(), "_blank");
      return;
    }
    Object.entries(params || {}).forEach(([k, v]) => V.setp(k, v));
    if (params && params.corpus) corpusSel.value = params.corpus;
    show(tab);
    scrollTo(0, 0);
  };
  V.tabs.forEach((t) => tabsHost.append(V.h("button", { type: "button", "data-id": t.id, onclick: () => { ["sel", "color", "res", "split"].forEach((k) => V.setp(k, null)); show(t.id); } }, t.title)));
  corpusSel.addEventListener("change", () => { V.setp("corpus", corpusSel.value); ["sel", "res"].forEach((k) => V.setp(k, null)); show(current.id); });
  let lastWidth = innerWidth, timer = null;
  addEventListener("resize", () => {
    clearTimeout(timer);
    timer = setTimeout(() => { if (Math.abs(innerWidth - lastWidth) > 80) { lastWidth = innerWidth; show(current.id); } }, 300);
  });
  show(V.p("tab", V.tabs[0].id));
})();
