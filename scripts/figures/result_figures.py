"""Result figures, drawn from the tables in data/results/ alone (see
export_results.py).

Writes to docs/figures/:
  corpus_overview.png             text lengths and link degrees after
                                  preprocessing
  agreement_by_resolution.png     text-link AMI across Leiden resolutions
  agreement_by_link_source.png    the same for body, all and navbox links
  text_seed_variation.png         agreement over seeds of the text pipeline
  cluster_count.png               K-means at other numbers of clusters
  k_criteria.png                  statistical criteria for the number of text
                                  clusters
  granularity.png                 matching the number of text clusters to the
                                  number of link communities
  significant_articles.png        articles diverging beyond chance, per text
                                  representation
  divergent_participation.png     their participation against that of
                                  degree-matched articles
  factor_coefficients.png         what goes with divergence

Usage: python scripts/figures/result_figures.py [name ...]
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from corpora import CORPUS_FILES

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data" / "results"
FIGURES = ROOT / "docs" / "figures"

CORPORA = list(CORPUS_FILES)
NAMES = {"arizona": "Arizona", "computer_science": "Computer science", "literature": "Literature",
         "vital_level_3": "Vital level 3", "vital_level_4": "Vital level 4"}
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#00b894"
INK, SECOND, MUTED, GRID = "#191919", "#666666", "#bdbdbd", "#e6e6e6"
RESOLUTIONS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
# representation -> (label, colour: text model, filled: reads the full article)
REPRESENTATIONS = {
    "sbert": ("Sentence-BERT, title and lead", BLUE, False),
    "sbert_full": ("Sentence-BERT, full article", BLUE, True),
    "svd_lead": ("TF-IDF/SVD, title and lead", ORANGE, False),
    "svd": ("TF-IDF/SVD, full text", ORANGE, True),
}
FACTOR_NAMES = {
    "participation": "participation (bridge)", "log_betweenness": "betweenness",
    "log_degree": "degree", "within_z": "within-community degree", "list_page": "list page",
    "nav_share": "navbox-only share", "community_instability": "community instability",
    "text_silhouette": "text silhouette", "log_length": "text length",
}


def read(path: str) -> list[dict]:
    with (RESULTS / path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def style(axis, grid: str = "y") -> None:
    axis.tick_params(length=0, colors=SECOND)
    for spine in axis.spines.values():
        spine.set_visible(False)
    if grid:
        axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def finish(figure, name: str, title: str, subtitle: str, handles: list | None = None,
           columns: int = 4) -> None:
    height = figure.get_figheight()
    figure.text(0.012, 1 - 0.12 / height, title, fontsize=13, fontweight="bold", va="top")
    figure.text(0.012, 1 - 0.43 / height, subtitle, fontsize=9, color=SECOND, va="top",
                linespacing=1.4)
    top = 0.47 + 0.19 * (subtitle.count("\n") + 1)
    if handles:
        figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.004, 1 - top / height),
                      ncols=columns, frameon=False, borderaxespad=0.2)
        top += 0.23 * int(np.ceil(len(handles) / columns)) + 0.08
    figure.tight_layout(rect=(0, 0, 1, 1 - (top + 0.05) / height))
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png", dpi=160)
    plt.close(figure)
    print(FIGURES / f"{name}.png")


def key(colour: str, label: str, marker: str = "o", filled: bool = True, line: bool = False):
    return plt.Line2D([], [], color=colour, label=label, marker=marker, markersize=7,
                      markerfacecolor=colour if filled else "white", markeredgecolor=colour,
                      linestyle="-" if line else "")


def corpus_overview() -> None:
    articles = read("corpus/articles.tsv")
    summary = {r["corpus"]: r for r in read("corpus/corpus_summary.tsv")}
    figure, axes = plt.subplots(2, 5, figsize=(13, 6), sharey="row")
    length_bins = np.logspace(1, np.log10(2e5), 36)
    degree_bins = [(0, 0, "0"), (1, 2, "1-2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 19, "10-19"),
                   (20, 49, "20-49"), (50, 10 ** 9, "50+")]
    for column, corpus in enumerate(CORPORA):
        mine = [r for r in articles if r["corpus"] == corpus]
        top, bottom = axes[0, column], axes[1, column]
        for field, colour in (("lead_chars", ORANGE), ("full_chars", BLUE)):
            values = np.maximum([int(r[field]) for r in mine], 10)
            weights = np.full(len(values), 100 / len(values))
            top.hist(values, bins=length_bins, weights=weights, color=colour, alpha=0.55)
            top.axvline(np.median(values), color=colour, linewidth=1.4)
        top.set_xscale("log")
        top.set_xticks([1e2, 1e3, 1e4, 1e5], ["100", "1K", "10K", "100K"])
        top.minorticks_off()
        row = summary[corpus]
        top.set_title(f"{NAMES[corpus]}\n{int(row['articles']):,} articles", fontsize=10)
        degrees = np.array([int(r["body_degree"]) for r in mine])
        shares = [100 * ((degrees >= low) & (degrees <= high)).mean() for low, high, _ in degree_bins]
        bottom.bar(range(len(shares)), shares, width=0.8,
                   color=[MUTED] + [BLUE] * (len(shares) - 1))
        bottom.set_xticks(range(len(shares)), [label for *_, label in degree_bins], rotation=45)
        bottom.set_title(f"{int(row['body_edges']):,} links, median degree {row['median_body_degree']}",
                         fontsize=9, color=SECOND)
        style(top)
        style(bottom)
        top.set_xlabel("characters after cleaning", color=SECOND)
        bottom.set_xlabel("body links within corpus", color=SECOND)
    axes[0, 0].set_ylabel("% of articles", color=SECOND)
    axes[1, 0].set_ylabel("% of articles", color=SECOND)
    finish(figure, "corpus_overview", "The corpora after preprocessing",
           "Above: length of the cleaned text (vertical lines: medians). Below: links each article "
           "keeps within its corpus; grey = no link, so left out of the link side.",
           [key(BLUE, "full article", "s"), key(ORANGE, "lead section", "s"),
            key(MUTED, "isolated article", "s")])


def agreement_rows(eval_set: str, source: str = "body") -> dict:
    return {(r["corpus"], float(r["resolution"])): r
            for r in read("agreement/consensus_agreement_summary.tsv")
            if r["eval_set"] == eval_set and r["source"] == source}


def half_width(row: dict) -> float:
    return 1.96 * float(np.hypot(float(row["ami_se"]), float(row["ami_build_sd"] or 0)))


def agreement_by_resolution() -> None:
    rows = agreement_rows("common")
    figure, axes = plt.subplots(1, 5, figsize=(13, 3.9), sharey=True)
    for axis, corpus in zip(axes, CORPORA):
        for other in CORPORA:
            if other != corpus:
                axis.plot(RESOLUTIONS, [float(rows[other, r]["ami_mean"]) for r in RESOLUTIONS],
                          color=MUTED, linewidth=1, zorder=1)
        values = np.array([float(rows[corpus, r]["ami_mean"]) for r in RESOLUTIONS])
        errors = np.array([half_width(rows[corpus, r]) for r in RESOLUTIONS])
        axis.fill_between(RESOLUTIONS, values - errors, values + errors, color=BLUE, alpha=0.14,
                          linewidth=0)
        axis.plot(RESOLUTIONS, values, color=BLUE, linewidth=2, zorder=3)
        for r, v in zip(RESOLUTIONS, values):
            chosen = rows[corpus, r]["selected"] == "1"
            axis.scatter(r, v, s=70 if chosen else 22, color=BLUE, zorder=4,
                         edgecolors="white", linewidths=1.5 if chosen else 0.8)
            if chosen:
                axis.annotate(f"{v:.2f}", (r, v), xytext=(0, 11), textcoords="offset points",
                              ha="center", fontsize=9, fontweight="bold")
        axis.set_title(NAMES[corpus], fontsize=10)
        axis.set_xticks([0.5, 1.0, 1.5, 2.0], ["0.5", "1", "1.5", "2"])
        axis.set_ylim(0.1, 0.75)
        axis.set_xlabel("Leiden resolution", color=SECOND)
        style(axis)
    axes[0].set_ylabel("text-link agreement (AMI)", color=SECOND)
    finish(figure, "agreement_by_resolution", "Text-link agreement depends on the resolution",
           "Body links, consensus communities, mean over four text methods on the same articles. "
           "Band: approximate 95% interval (a lower bound). Large point: selected resolution.\n"
           "Grey: the other four corpora.",
           [key(BLUE, "named corpus", line=True), key(MUTED, "other corpora", line=True, marker="")])


def agreement_by_link_source() -> None:
    sources = [("body", "body links", BLUE, "o"), ("both", "all links", ORANGE, "s"),
               ("nav", "navbox links only", AQUA, "D")]
    tables = {s: agreement_rows("common", s) for s, *_ in sources}
    chosen = {c: r for (c, r), row in tables["body"].items() if row["selected"] == "1"}
    order = sorted(CORPORA, key=lambda c: -float(tables["body"][c, chosen[c]]["ami_mean"]))
    # on the common set every text method scores the same articles
    coverage = {(r["corpus"], r["source"], float(r["resolution"])): float(r["coverage"])
                for r in read("agreement/consensus_agreement.tsv") if r["eval_set"] == "common"}
    figure, axis = plt.subplots(figsize=(9, 5))
    for y, corpus in enumerate(order):
        for offset, (source, _, colour, marker) in zip((-0.24, 0.0, 0.24), sources):
            row = tables[source][corpus, chosen[corpus]]
            value = float(row["ami_mean"])
            axis.errorbar(value, y + offset, xerr=half_width(row), color=colour, marker=marker,
                          markersize=7, markeredgecolor="white", linewidth=1.5, linestyle="")
            axis.annotate(f"{value:.2f}  ({coverage[corpus, source, chosen[corpus]]:.0%} of articles)",
                          (0.645, y + offset), fontsize=8, color=SECOND, va="center",
                          annotation_clip=False)
        axis.axhline(y + 0.5, color=GRID, linewidth=0.8)
    axis.set_yticks(range(len(order)), [f"{NAMES[c]}\nresolution {chosen[c]:g}" for c in order])
    axis.set_ylim(len(order) - 0.5, -0.5)
    axis.set_xlim(0.2, 0.8)
    axis.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6])
    axis.set_xlabel("text-link agreement (AMI)", color=SECOND)
    style(axis, "x")
    finish(figure, "agreement_by_link_source", "The link source changes the order of the corpora",
           "Consensus communities at the body graph's selected resolution; mean over four text "
           "methods on the same articles.\nBars: approximate 95% interval.",
           [key(colour, label, marker) for _, label, colour, marker in sources], 3)


def text_seed_variation() -> None:
    runs = read("agreement/text_seed_runs.tsv")
    summary = {(r["corpus"], r["eval_set"]): r for r in read("agreement/text_seed_summary.tsv")}
    order = sorted(CORPORA, key=lambda c: -float(summary[c, "common"]["ami_seed_mean"]))
    rng = np.random.default_rng(1)
    figure, axis = plt.subplots(figsize=(9, 4.4))
    for y, corpus in enumerate(order):
        row = summary[corpus, "common"]
        values = [float(r["ami"]) for r in runs if r["corpus"] == corpus and r["eval_set"] == "common"]
        mean, width = float(row["ami_seed_mean"]), 1.96 * float(row["total_se"])
        axis.plot([mean - width, mean + width], [y + 0.22] * 2, color=INK, linewidth=1.5)
        axis.plot([mean, mean], [y + 0.14, y + 0.30], color=INK, linewidth=2)
        axis.scatter(values, y - 0.08 + rng.uniform(-0.09, 0.09, len(values)), s=26, color=BLUE,
                     alpha=0.75, edgecolors="white", linewidths=0.6)
        axis.scatter(float(row["ami_pipeline_seed"]), y - 0.08, s=80, facecolors="none",
                     edgecolors=ORANGE, linewidths=2, marker="D", zorder=4)
        axis.annotate(f"{mean:.2f} ± {width:.2f}", (0.66, y), fontsize=9, va="center",
                      annotation_clip=False)
    axis.set_yticks(range(len(order)), [NAMES[c] for c in order])
    axis.set_ylim(len(order) - 0.5, -0.5)
    axis.set_xlim(0.25, 0.7)
    axis.set_xticks([0.3, 0.4, 0.5, 0.6])
    axis.set_xlabel("text-link agreement (AMI)", color=SECOND)
    style(axis, "x")
    seeds = len({r["seed"] for r in runs})
    finish(figure, "text_seed_variation", "Agreement across seeds of the text pipeline",
           f"{seeds} refits of UMAP and the clusterings; body links, selected resolution, same "
           "articles for all four methods of a seed.\nBar: mean with a 95% interval combining "
           "seed, consensus build and sampling of articles.",
           [key(BLUE, "one seed"), key(ORANGE, "the pipeline's seed", "D", False),
            key(INK, "mean and interval", "|", line=True)], 3)


def cluster_count() -> None:
    rows = read("agreement/k_sweep.tsv")
    measures = [("ami_with_links", "agreement with\nlink communities (AMI)"),
                ("silhouette", "silhouette in the\n10-d text space"),
                ("ami_between_seeds", "agreement between\ntwo seeds (AMI)")]
    figure, axes = plt.subplots(len(measures), 5, figsize=(13, 7.2), sharex=True, sharey="row")
    for column, corpus in enumerate(CORPORA):
        for row, (field, label) in enumerate(measures):
            axis = axes[row, column]
            for name, colour, marker in (("sbert", BLUE, "o"), ("svd", ORANGE, "s")):
                mine = [r for r in rows if r["corpus"] == corpus and r["representation"] == name]
                axis.plot([int(r["k"]) for r in mine], [float(r[field]) for r in mine], color=colour,
                          marker=marker, markersize=5, markeredgecolor="white", linewidth=2)
            pipeline = next(int(r["k"]) for r in rows if r["corpus"] == corpus and r["pipeline_k"] == "1")
            axis.axvline(pipeline, color=SECOND, linewidth=0.9)
            style(axis)
            if column == 0:
                axis.set_ylabel(label, color=SECOND)
        axes[0, column].set_title(NAMES[corpus], fontsize=10)
        axes[-1, column].set_xlabel("number of clusters K", color=SECOND)
        axes[-1, column].set_xticks([10, 15, 20, 25, 30])
    finish(figure, "cluster_count", "K-means at other numbers of clusters",
           "Mean over seeds of the text pipeline; links: body, selected resolution, all linked "
           "articles. Vertical line: the pipeline's K.",
           [key(BLUE, "Sentence-BERT", line=True), key(ORANGE, "TF-IDF/SVD", "s", line=True)])


def k_criteria() -> None:
    rows = read("clusters/k_criteria.tsv")
    choices = {(r["corpus"], r["representation"]): r for r in read("clusters/k_choices.tsv")}
    pipeline = {r["corpus"]: int(r["k"]) for r in read("agreement/k_sweep.tsv") if r["pipeline_k"] == "1"}
    measures = [("bic", "k_bic", "BIC above its minimum,\nper article", 40),
                ("cv_loglik", "k_cv", "held-out log-likelihood\nbelow its best, per article", 25),
                ("prediction_strength", "k_prediction_strength", "prediction strength", 1.0)]
    figure, axes = plt.subplots(len(measures), 5, figsize=(13, 7.4), sharex=True, sharey="row")
    for column, corpus in enumerate(CORPORA):
        for row, (field, chosen, label, limit) in enumerate(measures):
            axis = axes[row, column]
            for name, colour, marker in (("sbert", BLUE, "o"), ("svd", ORANGE, "s")):
                mine = [r for r in rows if r["corpus"] == corpus and r["representation"] == name]
                k = np.array([int(r["k"]) for r in mine])
                values = np.array([float(r[field]) for r in mine])
                if field == "bic":
                    values = (values - values.min()) / int(choices[corpus, name]["n"])
                elif field == "cv_loglik":
                    values = values.max() - values
                axis.plot(k, values, color=colour, linewidth=1.8)
                picked = int(choices[corpus, name][chosen])
                if picked in k:
                    axis.scatter(picked, values[k == picked][0], s=60, color=colour, marker=marker,
                                 edgecolors="white", linewidths=1.2, zorder=4, clip_on=False)
                    if name == "svd" and picked == int(choices[corpus, "sbert"][chosen]):
                        continue  # one number for both
                    axis.annotate(str(picked), (picked, values[k == picked][0]), fontsize=8,
                                  fontweight="bold", color=INK, textcoords="offset points",
                                  xytext=(0, 8 if name == "sbert" else 19), ha="center")
            if field == "prediction_strength":
                axis.axhline(0.8, color=INK, linewidth=0.9, linestyle="--")
            axis.axvline(pipeline[corpus], color=MUTED, linewidth=1.2, zorder=0)
            axis.set_ylim(0, limit)
            style(axis)
            if column == 0:
                axis.set_ylabel(label, color=SECOND)
        axes[0, column].set_title(NAMES[corpus], fontsize=10)
        axes[-1, column].set_xlabel("number of clusters K", color=SECOND)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xticks([2, 5, 15, 40, 150], ["2", "5", "15", "40", "150"])
    axes[0, 0].minorticks_off()
    finish(figure, "k_criteria", "Statistical criteria for the number of text clusters",
           "von Mises-Fisher mixtures and spherical K-means on the text vectors before UMAP; no "
           "link data. Marker and number: the K the criterion picks.\nBIC and likelihood: lower "
           "is better (cut off above the axis); likelihood picks the smallest K within one standard "
           "error of its best.\nPrediction strength: largest K above the dashed 0.8 (no marker: "
           "none). Grey line: the pipeline's K.",
           [key(BLUE, "Sentence-BERT", line=True), key(ORANGE, "TF-IDF/SVD", "s", line=True)])


def granularity() -> None:
    rows = read("agreement/granularity.tsv")
    figure, axes = plt.subplots(1, 5, figsize=(13, 3.9), sharey=True)
    for axis, corpus in zip(axes, CORPORA):
        mine = [r for r in rows if r["corpus"] == corpus and float(r["resolution"]) in RESOLUTIONS]
        x = [float(r["resolution"]) for r in mine]
        for field, colour, marker in (("ami_default_k", BLUE, "o"), ("ami_matched_k", ORANGE, "s")):
            axis.plot(x, [float(r[field]) for r in mine], color=colour, marker=marker, markersize=5,
                      markeredgecolor="white", linewidth=2)
        counts = [int(r["link_communities"]) for r in mine]
        axis.set_title(f"{NAMES[corpus]}\n{min(counts)}-{max(counts)} link communities, "
                       f"K = {mine[0]['default_k']}", fontsize=9)
        axis.set_xticks([0.5, 1.0, 1.5, 2.0], ["0.5", "1", "1.5", "2"])
        axis.set_xlabel("Leiden resolution", color=SECOND)
        style(axis)
    axes[0].set_ylabel("text-link agreement (AMI)", color=SECOND)
    finish(figure, "granularity", "Matching the number of clusters to the number of communities",
           "K-means on both text representations, mean over seeds; body links, all linked articles. "
           "Matched: K equals the number of link communities of 5 or more articles.",
           [key(BLUE, "pipeline's K", line=True), key(ORANGE, "matched K", "s", line=True)])


def significant_articles() -> None:
    summary = {r["corpus"]: r for r in read("divergence/full_article_summary.tsv")}
    figure, axes = plt.subplots(1, 5, figsize=(13, 3.4), sharey=True)
    for axis, corpus in zip(axes, CORPORA):
        row = summary[corpus]
        total = [int(row[f"significant_{r}"]) for r in REPRESENTATIONS]
        lists = [int(row[f"list_pages_significant_{r}"]) for r in REPRESENTATIONS]
        y = range(len(total))
        limit = max(total) * 1.28
        axis.barh(y, [t - n for t, n in zip(total, lists)], height=0.62, color=BLUE)
        axis.barh(y, lists, left=[t - n for t, n in zip(total, lists)], height=0.62, color=ORANGE,
                  edgecolor="white", linewidth=1)
        for at, value in zip(y, total):
            axis.annotate(str(value), (value, at), xytext=(4, 0), textcoords="offset points",
                          va="center", fontsize=9)
        axis.set_xlim(0, limit)
        axis.set_title(f"{NAMES[corpus]}\nof {int(row['n_tested']):,} linked", fontsize=10)
        axis.set_xlabel("articles", color=SECOND)
        style(axis, "x")
    axes[0].set_yticks(range(len(REPRESENTATIONS)), [label for label, *_ in REPRESENTATIONS.values()])
    axes[0].invert_yaxis()
    finish(figure, "significant_articles", "Which articles diverge depends on the text that is read",
           "Articles whose links are textually farther than random links of their corpus (body "
           "links, false discovery rate 0.05). Scales differ between corpora.\nSentence-BERT on the "
           "full article reads at most its first 7,200 words, less where a 180-word piece exceeds the token limit.",
           [key(BLUE, "other articles", "s"), key(ORANGE, "list pages", "s")])


def divergent_participation() -> None:
    rows = {(r["corpus"], r["text_vectors"]): r for r in read("divergence/full_article_groups.tsv")}
    figure, axes = plt.subplots(1, len(REPRESENTATIONS), figsize=(13, 3.8), sharex=True, sharey=True)
    for axis, (name, (label, *_)) in zip(axes, REPRESENTATIONS.items()):
        for y, corpus in enumerate(CORPORA):
            row = rows[corpus, name]
            axis.axhline(y, color=GRID, linewidth=0.8, zorder=0)
            matched = float(row["participation_degree_matched"])
            significant = float(row["participation_significant"])
            clear = float(row["q_matched"]) < 0.05
            axis.plot([matched, significant], [y, y], color=INK if clear else MUTED,
                      linewidth=2 if clear else 1.5, zorder=1)
            axis.scatter(matched, y, s=55, color="white", edgecolors=SECOND, linewidths=1.5, zorder=2)
            axis.scatter(significant, y, s=65, color=BLUE, edgecolors="white", linewidths=1, zorder=3)
            axis.annotate(f"n = {row['n_significant']}" + (" *" if clear else ""), (0.9, y),
                          fontsize=8, color=INK if clear else SECOND, va="center",
                          annotation_clip=False)
        axis.set_title(label.replace(", ", ",\n"), fontsize=10)
        axis.set_xlim(0, 1.12)
        axis.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", ".2", ".4", ".6", ".8"])
        axis.set_xlabel("mean participation", color=SECOND)
        style(axis, "")
    axes[0].set_yticks(range(len(CORPORA)), [NAMES[c] for c in CORPORA])
    axes[0].set_ylim(len(CORPORA) - 0.5, -0.5)
    finish(figure, "divergent_participation", "Do divergent articles bridge more communities?",
           "Mean participation of the significantly divergent articles against its expectation for "
           "articles of the same degree.\n* and dark line: q < 0.05 (permutation within degree bins, "
           "corrected over corpora and representations).",
           [key(BLUE, "significantly divergent"), key(SECOND, "degree-matched expectation", filled=False)])


def factor_coefficients() -> None:
    rows = read("divergence/factor_regression.tsv") + read("divergence/full_article_regression.tsv")
    found = {(r["corpus"], r["text_vectors"], r["factor"]): r for r in rows}
    factors = list(FACTOR_NAMES)
    offsets = np.linspace(-0.3, 0.3, len(REPRESENTATIONS))
    figure, axes = plt.subplots(1, 5, figsize=(13, 8), sharex=True, sharey=True)
    for axis, corpus in zip(axes, CORPORA):
        axis.axvline(0, color=INK, linewidth=1)
        for y, factor in enumerate(factors):
            axis.axhline(y + 0.5, color=GRID, linewidth=0.8)
            for offset, (name, (_, colour, filled)) in zip(offsets, REPRESENTATIONS.items()):
                row = found[corpus, name, factor]
                if factor == "list_page" and float(row["ci_low"]) == float(row["ci_high"]) == 0:
                    continue  # no list pages in this corpus
                axis.plot([float(row["ci_low"]), float(row["ci_high"])], [y + offset] * 2,
                          color=colour, linewidth=1.2)
                axis.scatter(float(row["coefficient"]), y + offset, s=26, zorder=3,
                             color=colour if filled else "white", edgecolors=colour, linewidths=1.3,
                             marker="o" if colour == BLUE else "s")
        axis.set_title(NAMES[corpus], fontsize=10)
        axis.set_xlim(-0.9, 0.9)
        axis.set_xticks([-0.5, 0, 0.5], ["-.5", "0", ".5"])
        axis.set_xlabel("coefficient", color=SECOND)
        style(axis, "x")
    axes[0].set_yticks(range(len(factors)), [FACTOR_NAMES[f] for f in factors])
    axes[0].set_ylim(len(factors) - 0.5, -0.5)
    finish(figure, "factor_coefficients", "What goes with text-link divergence",
           "Standardized rank regression of each article's divergence on nine factors, all fitted "
           "together; bootstrap 95% intervals.\nPositive: the factor goes with more divergence. "
           "No list pages in the Vital corpora.",
           [key(colour, label, "o" if colour == BLUE else "s", filled)
            for label, colour, filled in REPRESENTATIONS.values()])


FIGURE_FUNCTIONS = {f.__name__: f for f in (
    corpus_overview, agreement_by_resolution, agreement_by_link_source, text_seed_variation,
    cluster_count, k_criteria, granularity, significant_articles, divergent_participation, factor_coefficients,
)}


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK})
    wanted = sys.argv[1:] or list(FIGURE_FUNCTIONS)
    for name in wanted:
        FIGURE_FUNCTIONS[name]()


if __name__ == "__main__":
    main()
