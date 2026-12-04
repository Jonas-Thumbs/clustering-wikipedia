"""Text-link divergence of each article, one corpus at a time (default:
Arizona, the case study), with the hub baselines it has to beat.

For article i, with k = its number of link neighbors in the chosen graph,
and "linked articles" = those with k > 0 (the only universe used here):

  ndi_neighbors   1 - Jaccard(link neighbors, k nearest articles by SBERT
                  cosine similarity). Both sets have size k.
  ndi_partition   1 - Jaccard(other members of i's text cluster, other
                  members of i's link community), averaged over the consensus
                  partitions. Text clusters: --text-method (K-means, so that every
                  article has a cluster).
  ndi_percentile  for each link neighbor j, the share of other articles that
                  are closer to i in SBERT space than j is; averaged over
                  neighbors. 0 = linked articles are the most similar ones,
                  about 0.5 = no better than random whatever k is.

All three run from 0 (text and links agree) towards 1 (they disagree).
ndi_percentile's chance level does not depend on degree.

Link communities are consensus partitions: all builds from consensus_builds.py
at the corpus's selected resolution, or with --resolution the one stored
consensus partition at another resolution (body links only).

Baselines: degree, betweenness and participation coefficient (averaged over
the same partitions). An index that is largely predictable from these has only
rediscovered hubs and connectors.

Writes to data/derived/divergence/:
  - {corpus}.divergence.{source}.tsv   per linked article
  - {corpus}.baselines.{source}.tsv    per index: Spearman correlation with
        each baseline, the R^2 of a linear fit of its ranks on all three, and
        the overlap of its top 50 with each baseline's top 50
  - {corpus}.top_divergent.{source}.tsv  top articles per index
A non-default --resolution, --text-method or --min-degree is appended to
{source} in these names.
Only articles with k >= --min-degree are ranked; with one or two links the
Jaccard-based indices can only take a few extreme values.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from corpora import CORPUS_FILES
from link_graph import build_symmetrized_graph, read_edges_tsv
from roles import participation
from consensus_builds import link_partitions, selected_resolutions

ROOT = Path(__file__).resolve().parents[2]
DERIVED = ROOT / "data" / "derived"
PROCESSED = ROOT / "data" / "processed"
OUT_DIR = DERIVED / "divergence"

EDGE_FILE_SUFFIX = {"both": "", "body": ".body", "nav": ".nav"}
INDICES = ["ndi_neighbors", "ndi_partition", "ndi_percentile"]
BASELINES = ["degree", "betweenness", "participation"]
TOP_N = 50
TEXT_METHOD = "kmeans_sbert"
MIN_DEGREE = 5


def jaccard_distance(a: set, b: set) -> float:
    union = len(a | b)
    return 1.0 - len(a & b) / union if union else 0.0


def neighbor_divergence(
    neighbors: list[list[int]], similarity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(ndi_neighbors, ndi_percentile) for every node. neighbors[i] lists
    positions into similarity; every node must have at least one."""
    n = len(neighbors)
    nearest = np.zeros(n)
    percentile = np.zeros(n)
    for i, linked in enumerate(neighbors):
        k = len(linked)
        others = np.delete(np.arange(n), i)
        order = others[np.argsort(-similarity[i, others], kind="stable")]
        nearest[i] = jaccard_distance(set(linked), set(order[:k].tolist()))
        if n > 2:
            rank = np.empty(n)
            rank[order] = np.arange(n - 1)  # 0 = most similar other article
            percentile[i] = rank[linked].mean() / (n - 2)
    return nearest, percentile


def partition_divergence(text: list[int], partitions: list[list[int]]) -> np.ndarray:
    """1 - Jaccard of the text co-member and link co-member sets, per node,
    averaged over the link partitions."""
    t = np.asarray(text)
    total = np.zeros(len(t))
    for membership in partitions:
        m = np.asarray(membership)
        same_text = t[:, None] == t[None, :]
        same_link = m[:, None] == m[None, :]
        both = (same_text & same_link).sum(axis=1) - 1
        either = (same_text | same_link).sum(axis=1) - 1
        # a node alone on both sides has nothing to disagree about
        total += np.where(either > 0, 1.0 - both / np.maximum(either, 1), 0.0)
    return total / len(partitions)


def rank_r_squared(y: np.ndarray, predictors: list[np.ndarray]) -> float:
    ry = rankdata(y)
    X = np.column_stack([np.ones(len(ry))] + [rankdata(p) for p in predictors])
    coef, *_ = np.linalg.lstsq(X, ry, rcond=None)
    residual = ry - X @ coef
    return float(1.0 - (residual ** 2).sum() / ((ry - ry.mean()) ** 2).sum())


def read_tsv(path: Path, delimiter: str = "\t") -> dict[int, dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return {int(r["page_id"]): r for r in csv.DictReader(f, delimiter=delimiter)}


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows):,} rows -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", choices=list(CORPUS_FILES), default="arizona")
    ap.add_argument("--source", choices=list(EDGE_FILE_SUFFIX), default="body")
    ap.add_argument("--resolution", type=float, help="Leiden resolution (default: the selected one)")
    ap.add_argument("--text-method", choices=["kmeans_sbert", "kmeans_svd"], default=TEXT_METHOD)
    ap.add_argument("--min-degree", type=int, default=MIN_DEGREE)
    args = ap.parse_args()
    corpus, source = args.corpus, args.source

    page_ids = sorted(int(x) for x in (PROCESSED / CORPUS_FILES[corpus]).read_text().split())
    edges = read_edges_tsv(DERIVED / "links" / f"{corpus}.edges{EDGE_FILE_SUFFIX[source]}.tsv")
    g = build_symmetrized_graph(page_ids, edges)
    linked = [i for i, d in enumerate(g.degree()) if d > 0]
    position = {v: p for p, v in enumerate(linked)}
    ids = [page_ids[i] for i in linked]
    neighbors = [[position[j] for j in g.neighbors(i)] for i in linked]

    features = DERIVED / "features"
    rows_of = {int(p): n for n, p in enumerate(np.load(features / f"{corpus}_page_ids.npy"))}
    titles = json.loads((features / f"{corpus}_titles.json").read_text(encoding="utf-8"))
    sbert = np.load(features / f"{corpus}_sbert.npy")[[rows_of[p] for p in ids]]
    sbert = sbert / np.linalg.norm(sbert, axis=1, keepdims=True)

    clusters = read_tsv(DERIVED / "clusters" / f"{corpus}_clusters.csv", delimiter=",")
    metrics = read_tsv(DERIVED / "links" / f"{corpus}.node_metrics.{source}.tsv")
    selected = selected_resolutions()[corpus]
    resolution = selected if args.resolution is None else args.resolution
    variant = source
    if resolution != selected:
        variant += f".res{resolution}"
    if args.text_method != TEXT_METHOD:
        variant += f".{args.text_method}"
    if args.min_degree != MIN_DEGREE:
        variant += f".mindegree{args.min_degree}"
    partitions = link_partitions(corpus, source, page_ids, linked, resolution)

    nearest, percentile = neighbor_divergence(neighbors, sbert @ sbert.T)
    partition = partition_divergence([int(clusters[p][args.text_method]) for p in ids], partitions)
    values = {
        "ndi_neighbors": nearest,
        "ndi_partition": partition,
        "ndi_percentile": percentile,
        "degree": np.array([len(x) for x in neighbors], dtype=float),
        "betweenness": np.array([float(metrics[p]["betweenness"]) for p in ids]),
        "participation": np.mean([participation(neighbors, m) for m in partitions], axis=0),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = [
        {"page_id": p, "title": titles[rows_of[p]],
         **{name: f"{values[name][i]:.6g}" for name in BASELINES + INDICES},
         "ranked": int(values["degree"][i] >= args.min_degree)}
        for i, p in enumerate(ids)
    ]
    write_tsv(OUT_DIR / f"{corpus}.divergence.{variant}.tsv", table)

    ranked = np.flatnonzero(values["degree"] >= args.min_degree)
    print(f"{corpus} [{source}] res={resolution}: {len(page_ids):,} articles, {len(ids):,} linked, "
          f"{len(ranked):,} with degree >= {args.min_degree}")
    top = {name: ranked[np.argsort(-values[name][ranked], kind="stable")][:TOP_N]
           for name in BASELINES + INDICES}

    report = []
    for name in INDICES:
        row = {"index": name, "n_ranked": len(ranked),
               "mean": f"{values[name][ranked].mean():.4f}"}
        for base in BASELINES:
            row[f"spearman_{base}"] = f"{spearmanr(values[name][ranked], values[base][ranked]).statistic:.3f}"
        row["r2_all_baselines"] = f"{rank_r_squared(values[name][ranked], [values[b][ranked] for b in BASELINES]):.3f}"
        for base in BASELINES:
            row[f"top{TOP_N}_shared_{base}"] = len(set(top[name].tolist()) & set(top[base].tolist()))
        for other in INDICES:
            row[f"spearman_{other}"] = f"{spearmanr(values[name][ranked], values[other][ranked]).statistic:.3f}"
        report.append(row)
    write_tsv(OUT_DIR / f"{corpus}.baselines.{variant}.tsv", report)

    write_tsv(OUT_DIR / f"{corpus}.top_divergent.{variant}.tsv", [
        {"index": name, "rank": r + 1, "page_id": ids[i], "title": titles[rows_of[ids[i]]],
         "score": f"{values[name][i]:.4f}", "degree": int(values["degree"][i]),
         "participation": f"{values['participation'][i]:.3f}"}
        for name in INDICES for r, i in enumerate(top[name])
    ])


if __name__ == "__main__":
    main()
