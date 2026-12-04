"""One figure from the method comparisons at 15 clusters: how far one change of
method moves the clusters, against how far apart text and link clusters are.
Run method_comparison.py, method_extension_comparison.py and
method_blockmodels.py compare first.

Each point is a median AMI between partitions that differ only in the named
choice (usable partitions only; the block model row uses every fit). The line
is the median AMI between text and link partitions of the same corpus. Rows
with several new options show their median, with a bar from lowest to highest.

Writes docs/figures/method_choices_k15.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from corpora import CORPUS_FILES
from leiden_stability import read_tsv
from method_features import METHODS_DIR

K = "15"
FIGURE = Path(__file__).resolve().parents[2] / "docs" / "figures" / "method_choices_k15.png"
NAMES = {"arizona": "Arizona", "computer_science": "Computer science", "literature": "Literature",
         "vital_level_3": "Vital level 3", "vital_level_4": "Vital level 4"}
ABOVE, BELOW = "#2a78d6", "#eb6834"
INK, SECOND, GRID = "#191919", "#666666", "#e6e6e6"
FURTHER = ["gmm", "spherical_kmeans", "vmf", "spectral_clustering"]


def core(side, factor):
    return ("core", side, factor)


def new(side, choice, *options):
    return ("new", side, choice, options)


ROWS = [
    ("Same method, new random seed", [
        ("text", core("text", "seed")), ("links", core("link", "seed"))]),
    ("One change on the text side", [
        ("clustering algorithm", core("text", "algorithm")),
        ("4 further algorithms", new("text", "algorithm", *FURTHER)),
        ("reduction", core("text", "reduction")),
        ("autoencoder reduction", new("text", "reduction", "ae10")),
        ("diffusion-map reduction", new("text", "reduction", "diffusion10")),
        ("random projection", new("text", "reduction", "rp10")),
        ("PCA to 2 dimensions, not 10", ("dims", "text")),
        ("tokenisation", core("text", "tokens")),
        ("BM25 term weights", new("text", "term weighting", "bm25")),
        ("phrase detection", new("text", "phrases", "lsa_phrase")),
        ("representation", core("text", "representation")),
        ("lead section or full article", core("text", "input")),
        ("LDA instead of NMF", new("text", "topic model", "lda")),
        ("LDA fitted again", new("text", "LDA refit", "lda2"))]),
    ("One change on the link side", [
        ("clustering algorithm", core("link", "algorithm")),
        ("4 further algorithms", new("link", "algorithm", *FURTHER)),
        ("block model instead of Leiden", ("block",)),
        ("reduction", core("link", "reduction")),
        ("autoencoder reduction", new("link", "reduction", "ae10")),
        ("diffusion-map reduction", new("link", "reduction", "diffusion10")),
        ("random projection", new("link", "reduction", "rp10")),
        ("PCA to 2 dimensions, not 10", ("dims", "link")),
        ("spectral or NetMF embedding", core("link", "embedding")),
        ("node2vec variants (3)", new("link", "node embedding", "deepwalk", "n2v_outward", "n2v_local")),
        ("edge weighting", core("link", "weighting")),
        ("hub down-weighting (2)", new("link", "hub down-weighting", "adamic_adar", "hub_penalty")),
        ("add navigation-box links", core("link", "links")),
        ("directed links", new("link", "link direction", "directed")),
        ("bibliographic coupling", new("link", "link direction", "coupling")),
        ("co-citation", new("link", "link direction", "cocitation"))]),
]


def values(corpus: str, spec: tuple, tables: dict) -> list[float]:
    def pick(name, column, **match):
        return [float(r[column]) for r in tables[name]
                if r["corpus"] == corpus and r["k"] == K and r[column] and all(r[f] == v for f, v in match.items())]

    if spec[0] == "core":
        return pick("factor_effects", "median", filter="usable", side=spec[1], factor=spec[2])
    if spec[0] == "dims":
        return pick("dimensions", f"vs_10_{spec[1]}", filter="usable", reduction="pca", dimensions="2")
    if spec[0] == "block":
        return pick("block_models", "link_with_leiden", kind="flat", side="link", variant="undirected")
    _, side, choice, options = spec
    return [v for o in options for v in pick("choices", "vs_baseline", filter="usable", side=side,
                                             choice=choice, option=o)]


def main() -> None:
    folders = {"factor_effects": METHODS_DIR, "separation": METHODS_DIR,
               "choices": METHODS_DIR / "extensions", "dimensions": METHODS_DIR / "extensions",
               "block_models": METHODS_DIR / "blockmodel"}
    tables = {name: read_tsv(folder / f"{name}.tsv") for name, folder in folders.items()}
    layout, y = [], 0.0
    for header, rows in ROWS:
        layout.append((y, header, None))
        y += 1
        for label, spec in rows:
            layout.append((y, label, spec))
            y += 1
        y += 0.4

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK})
    figure, axes = plt.subplots(1, len(CORPUS_FILES), figsize=(13, 10.5), sharey=True)
    for axis, corpus in zip(axes, CORPUS_FILES):
        between = next(float(r["between_median"]) for r in tables["separation"]
                       if r["corpus"] == corpus and r["k"] == K and r["filter"] == "usable")
        axis.axvline(between, color=INK, linewidth=1.2, zorder=1)
        for row, _, spec in layout:
            if spec is None:
                continue
            axis.axhline(row, color=GRID, linewidth=0.8, zorder=0)
            found = values(corpus, spec, tables)
            if not found:
                continue
            middle = float(np.median(found))
            low = middle <= between
            colour = BELOW if low else ABOVE
            if len(found) > 1:
                axis.plot([min(found), max(found)], [row, row], color=colour, linewidth=2,
                          solid_capstyle="round", zorder=2)
            axis.scatter(middle, row, s=48, color=colour, marker="D" if low else "o",
                         edgecolors="white", linewidths=1.2, zorder=3)
        axis.set_title(f"{NAMES[corpus]}\ntext vs links: {between:.2f}", fontsize=10, color=INK)
        axis.set_xlim(0, 1)
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
        axis.tick_params(length=0, colors=SECOND)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_ylim(y - 0.6, -0.8)
    axes[0].set_yticks([r for r, _, _ in layout], [label for _, label, _ in layout])
    for tick, (_, _, spec) in zip(axes[0].get_yticklabels(), layout):
        tick.set_color(INK if spec is None else SECOND)
        tick.set_fontweight("bold" if spec is None else "normal")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=ABOVE, markersize=7,
                   label="clusters agree more than text and links do"),
        plt.Line2D([], [], marker="D", linestyle="", color=BELOW, markersize=7,
                   label="agree as little as text and links, or less"),
        plt.Line2D([], [], color=INK, linewidth=1.2, label="text vs links"),
    ]
    figure.suptitle("How far one change of method moves the clusters (15 clusters)", x=0.01, ha="left",
                    fontsize=13, fontweight="bold")
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.962), ncols=3, frameon=False)
    figure.supxlabel("agreement between the two groupings (AMI; 1 = identical, 0 = chance)",
                     fontsize=9, color=SECOND)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE, dpi=150)
    print(FIGURE)


if __name__ == "__main__":
    main()
