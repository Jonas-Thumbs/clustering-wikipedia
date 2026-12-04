"""Checks for method_features.py, method_partitions.py and method_comparison.py
on inputs whose answer is known."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import igraph as ig
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "methods"))
from method_comparison import (
    ami, cogrouping, describe, explained, factor_values, one_choice_apart, separation, together, usable,
)
from method_features import CHUNK_WORDS, MAX_CHUNKS, chunks
from method_partitions import (
    cluster_vectors, embed, hdbscan_all, leiden_to_k, major, similarity_weights,
)


def row(side, source, representation, reduction, algorithm, **more) -> dict:
    return {"side": side, "input": source, "representation": representation,
            "reduction": reduction, "algorithm": algorithm, **more}


def main() -> None:
    random.seed(1)
    block = np.array([i // 40 for i in range(160)])
    planted = ig.Graph.SBM([[0.4 if a == b else 0.01 for b in range(4)] for a in range(4)], [40] * 4)

    pieces = chunks("Title", " ".join(["w"] * (CHUNK_WORDS * 2)))
    assert [len(p.split()) for p in pieces] == [CHUNK_WORDS, CHUNK_WORDS, 1] and pieces[0].startswith("Title.")
    assert len(chunks("T", " ".join(["w"] * CHUNK_WORDS * (MAX_CHUNKS + 5)))) == MAX_CHUNKS
    print("text pieces: OK")

    triangle_and_tail = ig.Graph(n=4, edges=[(0, 1), (0, 2), (1, 2), (2, 3)])
    weights = dict(zip(triangle_and_tail.get_edgelist(), similarity_weights(triangle_and_tail)))
    assert np.isclose(weights[0, 1], 1.0) and np.isclose(weights[2, 3], 2 / np.sqrt(8))
    print("similarity weights: OK")

    for method in ("spectral", "netmf"):
        x = embed(planted, method, 4)
        assert x.shape == (160, 4) and np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        for algorithm in ("kmeans", "ward", "knn_leiden"):
            found = cluster_vectors(x, algorithm, [4], 0)[4]
            assert adjusted_rand_score(block, found) > 0.95, (method, algorithm)
    assert adjusted_rand_score(block, hdbscan_all(embed(planted, "spectral", 3).astype(np.float64))) > 0.9
    print("embeddings and vector clustering: OK")

    for algorithm in ("leiden", "leiden_cpm"):
        found = leiden_to_k(planted, [4], 0, algorithm=algorithm)[4]
        assert major(found) == 4 and adjusted_rand_score(block, found) > 0.95, algorithm
    # pendant pairs must not use up the cluster count
    extra = planted.copy()
    extra.add_vertices(12)
    extra.add_edges([(160 + i, 161 + i) for i in range(0, 12, 2)] + [(160 + i, i) for i in range(0, 12, 2)])
    assert major(leiden_to_k(extra, [4], 0)[4]) == 4
    assert major([0] * 12 + [1] * 3) == 1
    print("resolution search: OK")

    base = {"k_found": "15", "largest_share": "0.2", "minor_share": "0.0"}
    assert usable(base, 15) and not usable({**base, "k_found": "20"}, 15)
    assert not usable({**base, "largest_share": "0.6"}, 15) and not usable({**base, "minor_share": "0.3"}, 15)

    def p(*args, seed=0):
        return {**describe(row(*args)), "seed": seed}

    a = p("text", "lead", "lsa", "native", "kmeans")
    assert one_choice_apart(a, p("text", "full", "lsa", "native", "kmeans"), "input")
    assert one_choice_apart(a, p("text", "lead", "lsa_stop", "native", "kmeans"), "tokens")
    assert one_choice_apart(a, p("text", "lead", "minilm", "native", "kmeans"), "representation")
    assert not one_choice_apart(p("text", "lead", "lsa_stop", "native", "kmeans"),
                                p("text", "lead", "minilm", "native", "kmeans"), "representation")
    assert one_choice_apart(a, p("text", "lead", "lsa", "native", "kmeans", seed=1), "seed")
    assert not one_choice_apart(a, p("text", "full", "lsa", "pca10", "kmeans"), "input")
    g = p("link", "body", "graph.plain", "graph", "leiden")
    assert one_choice_apart(g, p("link", "both", "graph.plain", "graph", "leiden"), "links")
    assert one_choice_apart(g, p("link", "body", "graph.similarity", "graph", "leiden"), "weighting")
    other = p("link", "body", "graph.plain", "graph", "leiden_cpm")
    assert one_choice_apart(g, other, "objective") and not one_choice_apart(g, other, "algorithm")
    v = p("link", "body", "netmf", "native", "kmeans")
    assert one_choice_apart(v, p("link", "body", "spectral", "native", "kmeans"), "embedding")
    assert not one_choice_apart(v, a, "input")

    pipelines = [a, p("text", "full", "lsa", "native", "kmeans"), v]
    matrix = np.array([[1, .8, .3], [.8, 1, .2], [.3, .2, 1]])
    values = factor_values(matrix, pipelines, [0, 1, 2])
    assert values["text", "input"] == [.8]
    assert values["data", "any pipeline"] == values["data", "same reduction and algorithm"] == [.3, .2]
    print("pipeline pairing: OK")

    assert separation(np.array([.9, .8]), np.array([.1, .2])) == 1.0
    assert separation(np.array([.5]), np.array([.5])) == 0.5
    groups = ["a", "a", "b", "b"]
    distance = np.array([[0 if x == y else 1.0 for y in groups] for x in groups])
    assert np.isclose(explained(distance, groups), 1.0)
    assert explained(distance, ["a", "b", "a", "b"]) < 0.01
    print("separation and variance share: OK")

    rng = np.random.default_rng(3)
    cases = [(rng.integers(0, a, 300), rng.integers(0, b, 300)) for a, b in ((15, 15), (8, 90), (1, 1), (1, 4))]
    cases.append((block, block))
    for a, b in cases:
        a, b = (np.unique(x, return_inverse=True)[1] for x in (a, b))
        assert np.isclose(ami(a, b), adjusted_mutual_info_score(a, b), atol=1e-9)
    print("agreement score matches sklearn: OK")

    # text pipelines all find the blocks; link pipelines all find a crossing split
    crossing = np.tile(np.arange(4), 40)
    text = np.stack([together(block)] * 6)
    link = np.stack([together(crossing)] * 6)
    summary, profile = cogrouping(text, link, np.random.default_rng(0))
    assert summary["kept_text_text"] == summary["kept_link_link"] == 1.0
    assert summary["kept_text_link"] < 0.3 and summary["share_below_both"] == 1.0
    assert np.allclose(profile["text_text"], 1) and profile["text_link"].max() < 0.3
    same, _ = cogrouping(text, text, np.random.default_rng(0))
    assert same["kept_text_link"] == 1.0 and np.isclose(same["profile_text_link"], 1)
    print("co-grouping: OK")

    print("ALL OK")


if __name__ == "__main__":
    main()
