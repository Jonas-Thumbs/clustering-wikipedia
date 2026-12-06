"""Write the three tables that the interactive visuals need and that data/results/
does not yet hold, from data/derived/ (not committed), so that
scripts/interactive_explorer/build_visuals.py reads data/results/ alone.

Writes to data/results/:
  corpus/article_map.tsv       per article: 2-d text projections (TF-IDF/SVD and
                               Sentence-BERT), the four text cluster labels, the
                               body-link degree, a 2-d layout of the body-link
                               graph, and the consensus link community and its
                               stability at every resolution (-1: no body link)
  links/body_edges.tsv         the undirected body-link edges, by page ID
  methods/method_choices_k15.tsv
                               the numbers behind docs/figures/method_choices_k15.png:
                               per corpus and change of method, the median AMI
                               between partitions that differ only in that choice,
                               with the lowest and highest where several options
                               were tried
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import igraph as ig
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links", "methods")]
from corpora import CORPUS_FILES
from leiden_stability import read_tsv, write_tsv
from method_features import METHODS_DIR
from method_figure import K, ROWS, values

ROOT = Path(__file__).resolve().parents[2]
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "data" / "results"
RESOLUTIONS = ["0.25", "0.5", "0.75", "1.0", "1.25", "1.5", "2.0"]
LAYOUT_SEED = 42


def layout(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    """Fruchterman-Reingold positions: the largest component fills [-1, 1]; the other
    linked components sit in a row below it, and the unlinked articles in a grid
    below that."""
    g = ig.Graph(n=n, edges=edges)
    random.seed(LAYOUT_SEED)
    coords = np.zeros((n, 2))
    parts = sorted((p for p in g.connected_components() if len(p) > 1), key=len, reverse=True)
    giant, rest = parts[0], parts[1:]
    pos = np.array(g.subgraph(giant).layout_fruchterman_reingold(niter=800).coords)
    pos -= (pos.max(0) + pos.min(0)) / 2
    pos /= np.abs(pos).max()
    coords[giant] = pos
    x, y, row_height = -1.0, -1.3, 0.0
    for part in rest:
        size = 0.06 * np.sqrt(len(part))
        p = np.array(g.subgraph(part).layout_fruchterman_reingold(niter=300).coords)
        p = (p - (p.max(0) + p.min(0)) / 2) / (np.abs(p - (p.max(0) + p.min(0)) / 2).max() or 1) * size
        if x + 2 * size > 1.0:
            x, y, row_height = -1.0, y - row_height - 0.1, 0.0
        coords[part] = p + (x + size, y)
        x += 2 * size + 0.08
        row_height = max(row_height, 2 * size)
    alone = [i for i in range(n) if g.degree(i) == 0]
    if alone:
        top = y - row_height - 0.15 if rest else -1.3
        columns = max(1, int(np.ceil(np.sqrt(len(alone) * 6))))
        for j, i in enumerate(alone):
            coords[i] = (-1 + 2 * (j % columns) / max(columns - 1, 1), top - 0.045 * (j // columns))
    return coords


def article_map(corpus: str) -> tuple[list[dict], list[tuple[int, int]]]:
    clusters = list(csv.DictReader((DERIVED / "clusters" / f"{corpus}_clusters.csv").open(encoding="utf-8")))
    svd = np.load(DERIVED / "projections" / f"{corpus}_umap_svd.npy")
    sbert = np.load(DERIVED / "projections" / f"{corpus}_umap_sbert.npy")
    consensus = {r["page_id"]: r for r in read_tsv(DERIVED / "links" / f"{corpus}.consensus.body.tsv")}
    if set(consensus) != {r["page_id"] for r in clusters}:
        raise ValueError(f"{corpus}: text and link sides cover different articles")
    index = {r["page_id"]: i for i, r in enumerate(clusters)}
    edge_rows = read_tsv(DERIVED / "links" / f"{corpus}.edges.body.tsv")
    edges = sorted({tuple(sorted((index[r["from_page_id"]], index[r["to_page_id"]])))
                    for r in edge_rows if r["from_page_id"] != r["to_page_id"]})
    coords = layout(len(clusters), edges)
    rows = []
    for i, r in enumerate(clusters):
        c = consensus[r["page_id"]]
        row = {"corpus": corpus, "page_id": r["page_id"], "title": r["title"],
               "svd_x": f"{svd[i, 0]:.4f}", "svd_y": f"{svd[i, 1]:.4f}",
               "sbert_x": f"{sbert[i, 0]:.4f}", "sbert_y": f"{sbert[i, 1]:.4f}",
               **{k: r[k] for k in ("kmeans_svd", "kmeans_sbert", "hdbscan_svd", "hdbscan_sbert")},
               "body_degree": c["degree"], "net_x": f"{coords[i, 0]:.4f}", "net_y": f"{coords[i, 1]:.4f}"}
        for res in RESOLUTIONS:
            row[f"community_{res}"] = c[f"community_res{res}"] or "-1"
            row[f"stability_{res}"] = c[f"stability_res{res}"] or ""
        rows.append(row)
    return rows, [(int(clusters[a]["page_id"]), int(clusters[b]["page_id"])) for a, b in edges]


def method_choices() -> list[dict]:
    folders = {"factor_effects": METHODS_DIR, "separation": METHODS_DIR,
               "choices": METHODS_DIR / "extensions", "dimensions": METHODS_DIR / "extensions",
               "block_models": METHODS_DIR / "blockmodel"}
    tables = {name: read_tsv(folder / f"{name}.tsv") for name, folder in folders.items()}
    rows = []
    for corpus in CORPUS_FILES:
        between = next(float(r["between_median"]) for r in tables["separation"]
                       if r["corpus"] == corpus and r["k"] == K and r["filter"] == "usable")
        for group, items in ROWS:
            for label, spec in items:
                found = values(corpus, spec, tables)
                if found:
                    rows.append({"corpus": corpus, "group": group, "choice": label, "n": len(found),
                                 "median": f"{np.median(found):.4f}", "low": f"{min(found):.4f}",
                                 "high": f"{max(found):.4f}", "text_vs_links": f"{between:.4f}"})
    return rows


def main() -> None:
    articles, edges = [], []
    for corpus in CORPUS_FILES:
        rows, pairs = article_map(corpus)
        articles += rows
        edges += [{"corpus": corpus, "from_page_id": a, "to_page_id": b} for a, b in pairs]
        print(f"{corpus}: {len(rows)} articles, {len(pairs)} body edges")
    columns = list(articles[0])
    for path, cols, rows in (
        (RESULTS / "corpus" / "article_map.tsv", columns, articles),
        (RESULTS / "links" / "body_edges.tsv", ["corpus", "from_page_id", "to_page_id"], edges),
        (RESULTS / "methods" / "method_choices_k15.tsv",
         ["corpus", "group", "choice", "n", "median", "low", "high", "text_vs_links"], method_choices()),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_tsv(path, cols, rows)
        print(path.relative_to(ROOT), len(rows), "rows")


if __name__ == "__main__":
    main()
