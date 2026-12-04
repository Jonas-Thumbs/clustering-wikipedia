"""Checks for method_extensions.py on inputs whose answer is known."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "methods"))
from method_extension_comparison import pipeline, plan, shared_ami
from method_extensions import (
    BM25_B, BM25_K1, bm25_weights, cache_path, directed_spectral, expand, jobs_for, largest_component,
    reduce_to, shared_neighbours, split_link, text_features, weighted_graph,
)
from method_partitions import cluster_vectors, leiden_to_k


def main() -> None:
    counts = csr_matrix(np.array([[2, 1, 0], [0, 1, 0], [0, 1, 5]]))
    length = np.array([3, 1, 6])
    idf = np.log1p((3 - np.array([1, 3, 1]) + .5) / (np.array([1, 3, 1]) + .5))
    dense = counts.toarray()
    expected = idf * dense * (BM25_K1 + 1) / (dense + BM25_K1 * (1 - BM25_B + BM25_B * length / length.mean())[:, None])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert np.allclose(bm25_weights(counts).toarray(), expected)
    print("BM25 weights: OK")

    letters = "abcdefghij"
    words = [[side + x + y for x in letters for y in letters[:8]] for side in ("qq", "zz")]
    rng = np.random.default_rng(0)
    documents = [" ".join(rng.choice(words[i % 2], 200)) for i in range(150)]
    topic = np.arange(150) % 2
    for representation in ("bm25", "lda", "lsa_phrase"):
        x = text_features(documents, representation)
        assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        assert adjusted_rand_score(topic, cluster_vectors(x, "kmeans", [2], 0)[2]) > 0.95, representation
    print("new text vectors: OK")

    # 80 "citing" articles in two groups, each linking into its own 20 "cited" ones;
    # no links within a group, so only direction or shared neighbours show them
    a = np.zeros((120, 120))
    group = np.array([i // 40 for i in range(80)])
    for i in range(80):
        a[i, 80 + 20 * group[i] + rng.choice(20, 8, replace=False)] = 1
    similarity = shared_neighbours(a, "coupling")
    placed = largest_component(similarity)
    assert len(placed) == 40 and set(placed) <= set(range(80))  # one group: the two share no target
    a[0, 100:104] = 1                                           # one bridging article joins them
    similarity = shared_neighbours(a, "coupling")
    placed = largest_component(similarity)
    assert list(placed) == list(range(80))
    g = weighted_graph(similarity[np.ix_(placed, placed)])
    assert adjusted_rand_score(group, leiden_to_k(g, [2], 0, g.es["weight"])[2]) > 0.95
    cited = largest_component(shared_neighbours(a, "cocitation"))
    assert set(cited) == set(range(80, 120))
    print("coupling and cocitation: OK")

    x = directed_spectral(a, 4)
    assert x.shape == (120, 8) and np.allclose(x[:80, 4:], 0) and np.allclose(x[80:, :4], 0)
    found = cluster_vectors(x[:80], "kmeans", [2], 0)[2]
    assert adjusted_rand_score(group, found) > 0.9
    directed = weighted_graph(a, directed=True)
    assert directed.is_directed() and directed.ecount() == int(a.sum())
    assert len(leiden_to_k(directed, [2], 0, directed.es["weight"])[2]) == 120
    print("directed links: OK")

    assert list(expand(np.array([3, 4]), np.array([0, 2]), 4)) == [3, -1, 4, -1]
    v = np.random.default_rng(1).normal(size=(60, 100)).astype(np.float32)
    assert reduce_to(v, "native", 0) is v and reduce_to(v, "linear100", 0) is v
    assert reduce_to(v, "pca5", 0).shape == (60, 5) and reduce_to(v, "umap2", 0).shape == (60, 2)
    print("labels and reductions: OK")

    assert split_link("coupling.netmf") == ("netmf", "coupling", "plain")
    assert split_link("hub_penalty.spectral") == ("spectral", "sym", "hub_penalty")
    assert split_link("netmf") == ("netmf", "sym", "plain")
    jobs = jobs_for("arizona")
    assert len(jobs) == len(set(jobs)) == len({cache_path(j) for j in jobs})
    sweep = {(j[2], j[4], j[5]) for j in jobs if j[0] == "vector"}
    assert ("text", "nmf", "pca50") not in sweep and ("text", "lsa", "pca50") in sweep
    assert ("text", "minilm", "linear100") in sweep and ("text", "lsa", "linear100") not in sweep
    assert ("link", "netmf", "umap50") in sweep and ("link", "netmf", "linear100") in sweep
    assert ("link", "n2v_local", "native") in sweep and ("text", "mpnet", "ae10") in sweep
    print("job list: OK", len(jobs))

    labels = np.array([[0, 0, 1, 1, -1, 1], [0, 0, 1, 1, 1, -1], [0, 1, 0, 1, 1, 1]])
    assert np.isclose(shared_ami(labels, 0, 1), 1.0) and shared_ami(labels, 0, 2) < 0.5

    def entry(core, side, source, representation, reduction, algorithm, seed=0, **more):
        return pipeline({"side": side, "input": source, "representation": representation, "reduction": reduction,
                         "algorithm": algorithm, "k_target": "15", "seed": str(seed), **more}, core)

    link = {"direction": "sym", "weighting": "plain"}
    found = [
        entry(True, "text", "lead", "lsa", "native", "kmeans"),                        # 0
        entry(True, "link", "body", "graph.plain", "graph", "leiden"),                 # 1
        entry(True, "link", "both", "graph.plain", "graph", "leiden"),                 # 2
        entry(True, "link", "body", "spectral", "native", "kmeans"),                   # 3
        entry(False, "text", "lead", "bm25", "native", "kmeans", direction="-", weighting="-"),            # 4
        entry(False, "text", "lead", "bm25", "native", "kmeans", seed=1, direction="-", weighting="-"),    # 5
        entry(False, "link", "body", "graph.plain", "graph", "leiden", direction="coupling", weighting="plain"),  # 6
        entry(False, "text", "lead", "lsa", "native", "gmm", direction="-", weighting="-"),                # 7
        entry(False, "link", "body", "spectral", "native", "gmm", **link),                                  # 8
    ]
    choices, baselines, _ = plan(found, "15", set(range(9)))
    got = {(i["choice"], i["option"], i["side"]): c for i, c, _ in choices}
    bm25 = got["term weighting", "bm25", "text"]
    assert bm25["vs_baseline"] == [(4, 0, -1)] and bm25["vs_seed"] == [(4, 5, -1)]
    assert bm25["to_other_side"] == [(4, 1, -1), (4, 2, -1), (4, 3, -1)]
    assert bm25["baseline_to_other_side"] == [(0, 1, 4), (0, 2, 4), (0, 3, 4)]
    coupled = got["link direction", "coupling", "link"]
    assert coupled["vs_baseline"] == [(6, 1, -1)] and coupled["baseline_to_other_side"] == [(1, 0, 6)]
    assert got["algorithm", "gmm", "text"]["text_link"] == [(7, 8, -1)]
    assert got["algorithm", "gmm", "link"]["vs_baseline"] == [(8, 3, -1)]
    assert {i["baseline"] for i, _, _ in baselines if i["option"] == "gmm"} == {"kmeans"}
    print("comparison pairs: OK")

    print("ALL OK")


if __name__ == "__main__":
    main()
