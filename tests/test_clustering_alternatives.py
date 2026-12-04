"""Checks for lib/clustering_alternatives.py on inputs whose answer is known."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import igraph as ig
import numpy as np
from scipy.special import ive
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "lib"))
from clustering_alternatives import (
    NEW_ALGORITHMS, LinkCommunities, autoencoder, cluster_alternative, diffusion_map, hub_weights,
    log_bessel, node2vec, omega_index, phrase_tokens, random_projection, random_walks, shared_counts,
)
from sklearn.cluster import KMeans


def main() -> None:
    random.seed(2)
    block = np.array([i // 40 for i in range(160)])
    planted = ig.Graph.SBM([[0.4 if a == b else 0.01 for b in range(4)] for a in range(4)], [40] * 4)
    adjacency = np.array(planted.get_adjacency().data, dtype=float)

    # triangle 0-1-2 with a tail 2-3
    small = ig.Graph(n=4, edges=[(0, 1), (0, 2), (1, 2), (2, 3)])
    weights = dict(zip(small.get_edgelist(), hub_weights(small, "adamic_adar")))
    assert np.isclose(weights[0, 1], 2 / np.log(3) + 1 / np.log(4))
    assert np.isclose(weights[2, 3], 1 / np.log(4) + 1 / np.log(2))
    assert np.isclose(dict(zip(small.get_edgelist(), hub_weights(small, "hub_penalty")))[2, 3], 1 / np.sqrt(3))
    print("hub weights: OK")

    walks = random_walks(adjacency, 1.0, 1.0, 3, 20, np.random.default_rng(0))
    assert walks.shape == (480, 20) and all(adjacency[a, b] for w in walks for a, b in zip(w, w[1:]))
    returns = [np.mean(random_walks(adjacency, p, 1.0, 5, 20, np.random.default_rng(0))[:, 2:]
                       == random_walks(adjacency, p, 1.0, 5, 20, np.random.default_rng(0))[:, :-2]) for p in (0.1, 10.0)]
    assert returns[0] > 3 * returns[1], returns
    x = node2vec(adjacency, 1.0, 1.0, 0, dim=16)
    assert adjusted_rand_score(block, KMeans(4, n_init=10, random_state=0).fit_predict(x)) > 0.9
    print("node2vec: OK")

    # two 5-cliques sharing one article: it must belong to both
    cliques = ig.Graph(n=9, edges=[(a, b) for group in (range(5), range(4, 9)) for a in group for b in group if a < b])
    found = LinkCommunities(cliques)
    counts = found.membership(found.best)
    assert counts.shape[1] == 2 and list((counts > 0).sum(axis=1)) == [1, 1, 1, 1, 2, 1, 1, 1, 1]
    assert np.isclose(found.density, 1.0)
    assert len(set(found.primary(found.best)[[0, 1, 2, 3]])) == 1 and found.primary(found.best)[0] != found.primary(found.best)[8]
    assert found.membership(0).shape[1] == cliques.ecount() and found.membership(len(found.merges)).shape[1] == 1
    print("link communities: OK")

    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 4, 100), rng.integers(0, 3, 100)
    pairs = [shared_counts(np.eye(4)[v]) for v in (a, b)]
    for p in pairs:
        np.fill_diagonal(p, 0)
    assert np.isclose(omega_index(*pairs), adjusted_rand_score(a, b))
    assert omega_index(shared_counts(counts), shared_counts(counts)) == 1.0
    print("omega index: OK")

    texts = ["the new york city of lights"] * 30 + [f"city lights of the word{i} new idea york" for i in "abcdefghij"] * 3
    texts += [" ".join(rng.choice(["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta"], 30)) for _ in range(200)]
    # a realistic vocabulary: the score scales with its size
    texts += [" ".join(f"zz{a}{b}{c}" for a in "abcdefghijklmno" for b in "abcdefghijklmno" for c in "abcdefghijklmno")]
    tokens = phrase_tokens(texts)
    assert any(w.startswith("new_york") for w in tokens[0]), tokens[0]
    assert "the" not in tokens[0] and "of" not in tokens[0]
    assert not any("alpha_beta" in w for w in tokens[100])
    print("phrases: OK")

    centres = np.linalg.qr(rng.normal(size=(30, 4)))[0].T
    points = centres[block] + rng.normal(scale=0.08, size=(160, 30))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    for algorithm in NEW_ALGORITHMS:
        labels = cluster_alternative(points, algorithm, [4], 0)[4]
        assert adjusted_rand_score(block, labels) > 0.95, algorithm
    for order, k in ((4.0, 3.0), (31.0, 50.0), (191.0, 400.0)):
        assert np.isclose(log_bessel(order, np.array(k)), np.log(ive(order, k)) + k, rtol=1e-3)
    assert np.isfinite(log_bessel(383.0, np.array([0.5, 5.0]))).all()
    print("clustering algorithms: OK")

    for name, reduced in (("random projection", random_projection(points, 10, 0)),
                          ("diffusion map", diffusion_map(points, 3)),
                          ("autoencoder", autoencoder(points, 3, 0))):
        labels = KMeans(4, n_init=10, random_state=0).fit_predict(reduced)
        assert adjusted_rand_score(block, labels) > 0.9, (name, adjusted_rand_score(block, labels))
    print("reductions: OK")

    print("ALL OK")


if __name__ == "__main__":
    main()
