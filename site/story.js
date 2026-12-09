// Fills the tables and the agreement bars from results.js, and wires the pipeline overview to the steps.
(function () {
  "use strict";
  const r = window.PROJECT_RESULTS;
  const $ = (id) => document.getElementById(id);

  if (r) {
    $("corpora-tbody").innerHTML = r.corpora.map((c) => `
      <tr>
        <td><strong>${c.name}</strong></td>
        <td class="num">${c.articles}</td>
        <td>${c.construction}</td>
        <td class="num">${c.edgesBoth}</td>
        <td class="num">${c.densityBoth}</td>
        <td class="num">${c.isolatedBoth}</td>
      </tr>`).join("");

    $("baseline-tbody").innerHTML = r.baselineAgreement.map((b) => `
      <tr>
        <td><strong>${b.corpus}</strong></td>
        <td class="num"><code>${b.consensusAmi}</code></td>
        <td>${b.linkSourceEffect}</td>
        <td>${b.resolutionNote}</td>
      </tr>`).join("");

    $("sensitivity-tbody").innerHTML = r.methodSensitivity.map((s) => `
      <tr>
        <td><strong>${s.comparison}</strong></td>
        <td><code>${s.amiRange}</code></td>
        <td>${s.interpretation}</td>
      </tr>`).join("");

    $("regression-tbody").innerHTML = r.regressionPredictors.map((p) => `
      <tr>
        <td><strong>${p.predictor}</strong></td>
        <td><code>${p.consistency}</code></td>
        <td>${p.role}</td>
      </tr>`).join("");

    $("examples-tbody").innerHTML = r.arizonaExamples.map((e) => `
      <tr>
        <td><strong>${e.title}</strong></td>
        <td>${e.pattern}</td>
        <td>${e.note}</td>
      </tr>`).join("");

    const rows = r.baselineAgreement.map((b) => ({ name: b.corpus, value: parseFloat(b.consensusAmi) }));
    $("ami-bars").innerHTML = rows.map((x) => `
      <div class="row"><span>${x.name}</span>
        <div class="track"><div class="fill" style="width:${(x.value * 100).toFixed(1)}%"></div></div>
        <span class="val">${x.value.toFixed(2)}</span></div>`).join("") +
      '<div class="axis"><span>0 (chance)</span><span>1 (identical)</span></div>';
  }

  function openStep(id) {
    const step = $(id);
    if (!step) return;
    const d = step.querySelector("details.main");
    if (d) d.open = true;
    step.scrollIntoView({ behavior: "smooth", block: "start" });
    history.replaceState(null, "", "#" + id);
  }
  document.querySelectorAll(".flow a").forEach((a) =>
    a.addEventListener("click", (e) => { e.preventDefault(); openStep(a.dataset.step); }));
  if (/^#s\d$/.test(location.hash)) {
    const d = document.querySelector(location.hash + " details.main");
    if (d) d.open = true;
  }
})();
