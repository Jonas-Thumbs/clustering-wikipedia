"""How much do the divergence rankings move when the settings change?

Baseline setting: body links, the consensus builds at the corpus's selected
resolution, SBERT text vectors, minimum degree 5. Each variation changes one
thing:

  link source        both, nav
  minimum degree     3, 10, 20
  Leiden resolution  the stored consensus partition at 0.5 to 2.0 (only
                     ndi_partition depends on it)
  text vectors       TF-IDF/SVD in place of SBERT
  consensus build    each other build against build 0 (ndi_partition only)

Run divergence_index.py first (its baseline output is checked against the
recomputation here).

Writes to data/derived/divergence/:
  - {corpus}.sensitivity.tsv  per variation and index, on the articles ranked
    in BOTH settings: Spearman correlation, how many of the top 50 are shared,
    and the number expected by chance. For minimum degree the scores do not
    change, so the two full top 50s are compared and there is no
    correlation. Ties at the top-50 boundary are counted as if broken at
    random.
  - {corpus}.reliability.tsv  split-half reliability of ndi_percentile: each
    article's links are split at random into two halves, the index is
    computed on each, and the two are correlated (Spearman, averaged over
    splits, with the Spearman-Brown correction to full length)
  - {corpus}.robust_top.tsv   articles in the ndi_percentile top 50 under the
    baseline, all links, or SVD text vectors, with how many of the three
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from corpora import CORPUS_FILES
from link_graph import build_symmetrized_graph, read_edges_tsv
from consensus_builds import link_partitions, selected_resolutions
from divergence_index import (
    DERIVED, EDGE_FILE_SUFFIX, INDICES, OUT_DIR, PROCESSED, TOP_N,
    neighbor_divergence, partition_divergence, read_tsv, write_tsv,
)

MIN_DEGREE = 5
OTHER_MIN_DEGREES = [3, 10, 20]
# 0.25 leaves the Vital graphs in one community
COMPARED_RESOLUTIONS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
# text vectors -> the k-means run on the same representation
TEXT_METHOD = {"sbert": "kmeans_sbert", "svd100": "kmeans_svd"}
N_SPLITS = 100
SEED = 5724


def top_weights(values: np.ndarray, n: int) -> np.ndarray:
    """Probability of each item being in the n largest when ties are broken
    at random. Sums to min(n, len(values))."""
    if len(values) <= n:
        return np.ones(len(values))
    cut = np.sort(values)[-n]
    above = values > cut
    tied = values == cut
    weights = above.astype(float)
    weights[tied] = (n - above.sum()) / tied.sum()
    return weights


def compare(a: dict[int, float], b: dict[int, float]) -> dict:
    """Agreement of two {page_id: score} rankings on their shared articles."""
    common = sorted(set(a) & set(b))
    x = np.array([a[p] for p in common])
    y = np.array([b[p] for p in common])
    n = min(TOP_N, len(common))
    return {
        "n_common": len(common),
        "spearman": f"{spearmanr(x, y).statistic:.3f}",
        "top_n": n,
        "top_shared": f"{float(top_weights(x, n) @ top_weights(y, n)):.1f}",
        "top_shared_by_chance": f"{n * n / len(common):.1f}",
    }


def split_half_reliability(
    per_neighbor: list[np.ndarray], rng: np.random.Generator
) -> tuple[float, float]:
    """(half-length correlation, Spearman-Brown full-length estimate) for a
    score that is the mean of per_neighbor[i]; every array needs 2+ values."""
    correlations = []
    for _ in range(N_SPLITS):
        first, second = [], []
        for values in per_neighbor:
            order = rng.permutation(len(values))
            half = len(values) // 2
            first.append(values[order[:half]].mean())
            second.append(values[order[half:]].mean())
        correlations.append(spearmanr(first, second).statistic)
    r = float(np.mean(correlations))
    return r, 2 * r / (1 + r)


def neighbor_percentiles(neighbors: list[list[int]], similarity: np.ndarray) -> list[np.ndarray]:
    """The per-link values whose mean is ndi_percentile."""
    n = len(neighbors)
    out = []
    for i, linked in enumerate(neighbors):
        others = np.delete(np.arange(n), i)
        order = others[np.argsort(-similarity[i, others], kind="stable")]
        rank = np.empty(n)
        rank[order] = np.arange(n - 1)
        out.append(rank[linked] / (n - 2))
    return out


class Corpus:
    def __init__(self, name: str):
        self.name = name
        self.page_ids = sorted(int(x) for x in (PROCESSED / CORPUS_FILES[name]).read_text().split())
        features = DERIVED / "features"
        self.row = {int(p): n for n, p in enumerate(np.load(features / f"{name}_page_ids.npy"))}
        self.titles = json.loads((features / f"{name}_titles.json").read_text(encoding="utf-8"))
        self.clusters = read_tsv(DERIVED / "clusters" / f"{name}_clusters.csv", delimiter=",")

    def setting(self, source: str = "body", representation: str = "sbert") -> dict:
        edges = read_edges_tsv(DERIVED / "links" / f"{self.name}.edges{EDGE_FILE_SUFFIX[source]}.tsv")
        g = build_symmetrized_graph(self.page_ids, edges)
        linked = [i for i, d in enumerate(g.degree()) if d > 0]
        position = {v: p for p, v in enumerate(linked)}
        ids = [self.page_ids[i] for i in linked]
        neighbors = [[position[j] for j in g.neighbors(i)] for i in linked]
        vectors = np.load(DERIVED / "features" / f"{self.name}_{representation}.npy")
        vectors = vectors[[self.row[p] for p in ids]]
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        similarity = vectors @ vectors.T
        nearest, percentile = neighbor_divergence(neighbors, similarity)
        text = [int(self.clusters[p][TEXT_METHOD[representation]]) for p in ids]
        out = {
            "ids": ids, "neighbors": neighbors, "similarity": similarity,
            "degree": {p: len(x) for p, x in zip(ids, neighbors)},
            "partitions": link_partitions(self.name, source, self.page_ids, linked), "text": text,
            "ndi_neighbors": dict(zip(ids, nearest.tolist())),
            "ndi_percentile": dict(zip(ids, percentile.tolist())),
        }
        out["ndi_partition"] = self.partition_index(out, out["partitions"])
        return out

    def body_partition(self, resolution: float) -> list[int]:
        """The stored body-link consensus partition at any resolution."""
        edges = read_edges_tsv(DERIVED / "links" / f"{self.name}.edges{EDGE_FILE_SUFFIX['body']}.tsv")
        degrees = build_symmetrized_graph(self.page_ids, edges).degree()
        linked = [i for i, d in enumerate(degrees) if d > 0]
        rows = read_tsv(DERIVED / "links" / f"{self.name}.consensus.body.tsv")
        return [int(rows[self.page_ids[i]][f"community_res{resolution}"]) for i in linked]

    @staticmethod
    def partition_index(setting: dict, partitions: list[list[int]]) -> dict[int, float]:
        return dict(zip(setting["ids"], partition_divergence(setting["text"], partitions).tolist()))


def ranked(setting: dict, index: str | dict, min_degree: int) -> dict[int, float]:
    scores = setting[index] if isinstance(index, str) else index
    return {p: v for p, v in scores.items() if setting["degree"][p] >= min_degree}


def check_baseline(corpus: str, base: dict) -> None:
    saved = read_tsv(OUT_DIR / f"{corpus}.divergence.body.tsv")
    if set(saved) != set(base["ids"]):
        raise ValueError("saved divergence table covers other articles; rerun divergence_index.py")
    for index in INDICES:
        worst = max(abs(float(saved[p][index]) - base[index][p]) for p in saved)
        if worst > 1e-5:
            raise ValueError(f"{index} differs from the saved table by {worst}; rerun divergence_index.py")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", choices=list(CORPUS_FILES), default="arizona")
    args = ap.parse_args()
    corpus = Corpus(args.corpus)

    base = corpus.setting()
    check_baseline(args.corpus, base)
    both = corpus.setting(source="both")
    nav = corpus.setting(source="nav")
    svd = corpus.setting(representation="svd100")

    rows = []

    def add(varied: str, value: str, index: str, a: dict, b: dict) -> None:
        rows.append({"varied": varied, "value": value, "index": index, **compare(a, b)})

    for index in INDICES:
        reference = ranked(base, index, MIN_DEGREE)
        for name, other in [("both", both), ("nav", nav)]:
            add("link_source", name, index, reference, ranked(other, index, MIN_DEGREE))
        add("text_vectors", "svd100", index, reference, ranked(svd, index, MIN_DEGREE))
        for degree in OTHER_MIN_DEGREES:
            # a cutoff changes who competes, not anyone's score, so compare the
            # two full top 50s; a correlation would be trivially 1
            other = ranked(base, index, degree)
            ids = sorted(set(reference) | set(other))
            wa = dict(zip(reference, top_weights(np.array(list(reference.values())), TOP_N)))
            wb = dict(zip(other, top_weights(np.array(list(other.values())), TOP_N)))
            rows.append({
                "varied": "min_degree", "value": str(degree), "index": index,
                "n_common": len(set(reference) & set(other)), "spearman": "",
                "top_n": TOP_N,
                "top_shared": f"{sum(wa.get(p, 0.0) * wb.get(p, 0.0) for p in ids):.1f}",
                "top_shared_by_chance": f"{TOP_N * TOP_N / max(len(reference), len(other)):.1f}",
            })

    reference = ranked(base, "ndi_partition", MIN_DEGREE)
    chosen = selected_resolutions()[args.corpus]
    for resolution in COMPARED_RESOLUTIONS:
        if resolution != chosen:
            other = corpus.partition_index(base, [corpus.body_partition(resolution)])
            add("resolution", str(resolution), "ndi_partition", reference, ranked(base, other, MIN_DEGREE))
    single = [ranked(base, corpus.partition_index(base, [m]), MIN_DEGREE) for m in base["partitions"]]
    for k in range(1, len(single)):
        add("build", f"{k}_vs_0", "ndi_partition", single[0], single[k])
    write_tsv(OUT_DIR / f"{args.corpus}.sensitivity.tsv", rows)

    per_link = neighbor_percentiles(base["neighbors"], base["similarity"])
    for p, values in zip(base["ids"], per_link):
        assert abs(values.mean() - base["ndi_percentile"][p]) < 1e-9
    rng = np.random.default_rng(SEED)
    reliability = []
    for degree in sorted([MIN_DEGREE, *OTHER_MIN_DEGREES]):
        chosen = [v for v in per_link if len(v) >= degree]
        half, full = split_half_reliability(chosen, rng)
        reliability.append({
            "min_degree": degree, "n_ranked": len(chosen),
            "half_correlation": f"{half:.3f}", "reliability": f"{full:.3f}",
        })
    write_tsv(OUT_DIR / f"{args.corpus}.reliability.tsv", reliability)

    variants = {"baseline": base, "all_links": both, "svd_vectors": svd}
    eligible = set(ranked(base, "ndi_percentile", MIN_DEGREE))
    tops, positions = {}, {}
    for name, setting in variants.items():
        scores = {p: setting["ndi_percentile"][p] for p in eligible}
        order = sorted(scores, key=lambda p: (-scores[p], p))
        tops[name] = set(order[:TOP_N])
        positions[name] = {p: r + 1 for r, p in enumerate(order)}
    robust = [
        {"page_id": p, "title": corpus.titles[corpus.row[p]], "degree": base["degree"][p],
         "n_settings_in_top": sum(p in t for t in tops.values()),
         **{f"rank_{name}": positions[name][p] for name in variants}}
        for p in set().union(*tops.values())
    ]
    robust.sort(key=lambda r: (-r["n_settings_in_top"], sum(r[f"rank_{n}"] for n in variants)))
    write_tsv(OUT_DIR / f"{args.corpus}.robust_top.tsv", robust)


if __name__ == "__main__":
    main()
