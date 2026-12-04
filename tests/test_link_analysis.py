"""Checks for lib/graph_metrics.py, divergence_index.py and
audit_link_split.py on small hand-built inputs."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import igraph as ig
import numpy as np
from scipy.stats import false_discovery_control

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts" / d) for d in ("lib", "links", "divergence")]
from graph_metrics import count_communities, graph_statistics, participation_coefficient
from audit_link_split import classify, loose_title
from divergence_index import neighbor_divergence, partition_divergence
from divergence_sensitivity import compare, split_half_reliability, top_weights
from divergence_statistics import (
    degree_strata, exact_sum_p, explained_share, matched_permutation, participation,
    partition_factors, rank_regression, role, within_community_z,
)


def main() -> None:
    # 0 links to 1,2 (own community) and 3,4 (another); 5 is isolated
    g = ig.Graph(n=6, edges=[(0, 1), (0, 2), (0, 3), (0, 4)])
    p = participation_coefficient(g, [0, 0, 0, 1, 1, 2])
    assert p[0] == 0.5 and p[1] == 0.0 and p[3] == 1 - 1.0 and p[5] is None, p
    stats = graph_statistics(g)
    assert stats["n_isolated"] == 1 and stats["n_components_ge2"] == 1
    assert abs(stats["giant_component_frac"] - 5 / 6) < 1e-12
    assert count_communities([0, 0, 0, 1, 1, 2], 2) == 2
    print("participation and graph statistics: OK")

    # two tight text groups {0,1,2} and {3,4,5}
    x = np.array([[1, 0], [1, .1], [1, .2], [0, 1], [.1, 1], [.2, 1]], dtype=float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    within = [[1, 2], [0, 2], [0, 1], [4, 5], [3, 5], [3, 4]]
    nearest, percentile = neighbor_divergence(within, x @ x.T)
    assert np.allclose(nearest, 0), nearest
    across = [[4, 5], [3, 5], [3, 4], [1, 2], [0, 2], [0, 1]]
    nearest_x, percentile_x = neighbor_divergence(across, x @ x.T)
    assert np.allclose(nearest_x, 1), nearest_x
    assert (percentile_x > percentile).all() and percentile.max() <= 0.25
    print("neighbor divergence: OK")

    text = [0, 0, 0, 1, 1, 1]
    assert np.allclose(partition_divergence(text, [[5, 5, 5, 9, 9, 9]]), 0)
    crossed = partition_divergence(text, [[0, 1, 2, 0, 1, 2]])
    assert np.allclose(crossed, 1), crossed
    half = partition_divergence(text, [[5, 5, 5, 9, 9, 9], [0, 1, 2, 0, 1, 2]])
    assert np.allclose(half, 0.5), half
    print("partition divergence: OK")

    # ties at the top-n boundary share the remaining places
    assert np.allclose(top_weights(np.array([3.0, 1.0, 1.0, 1.0]), 2), [1, 1 / 3, 1 / 3, 1 / 3])
    same = compare({p: p / 100 for p in range(100)}, {p: p / 100 for p in range(100)})
    assert same["spearman"] == "1.000" and same["top_shared"] == "50.0"
    assert same["top_shared_by_chance"] == "25.0"
    rng = np.random.default_rng(0)
    steady = [np.full(6, i / 20) for i in range(20)]
    assert split_half_reliability(steady, rng)[1] > 0.999
    noise = [rng.random(6) for _ in range(300)]
    assert abs(split_half_reliability(noise, rng)[0]) < 0.1
    print("sensitivity helpers: OK")

    # exact p-values agree with brute-force enumeration
    pool = np.array([0, 0, 1, 3, 7])
    sums = np.array([sum(c) for c in itertools.product(pool, repeat=3)])
    totals = np.array([0, 4, 10, 21, 22])
    exact = exact_sum_p(pool, totals, np.full(5, 3))
    assert np.allclose(exact, [max((sums >= x).mean(), 1e-15) for x in totals]), exact
    # calibrated when nothing diverges, finds a planted case
    rng = np.random.default_rng(1)
    values = rng.integers(0, 1000, (400, 8))
    k = np.full(400, 8)
    null_p = exact_sum_p(values.ravel(), values.sum(axis=1), k)
    assert 0.02 < (null_p <= 0.05).mean() < 0.09, (null_p <= 0.05).mean()
    assert false_discovery_control(null_p).min() > 0.05
    values[0] = 990
    planted = exact_sum_p(values.ravel(), values.sum(axis=1), k)
    assert false_discovery_control(planted)[0] <= 0.05
    # two links as extreme are weaker evidence than eight
    few, many = exact_sum_p(values.ravel(), np.array([1800, 7200]), np.array([2, 8]))
    assert few > many
    print("significance test: OK")

    # node 0 has all three links in its community; 4 splits them
    nb = [[1, 2, 3], [0], [0], [0, 4], [3, 5], [4]]
    z = within_community_z(nb, [0, 0, 0, 0, 1, 1])
    assert z[0] == max(z) and z[4] == 0
    assert participation(nb, [0, 0, 0, 0, 1, 1])[4] == 0.5
    assert role(0.0, 0.0) == "R1" and role(0.0, 0.7) == "R3" and role(3.0, 0.5) == "R6"
    # averaged over two partitions; node 4 splits its links in only one
    part, _, held = partition_factors(nb, [[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1]])
    assert part[4] == 0.25 and held[1] == "R1", (part, held)
    assert explained_share(np.array([1.0, 1.0, 3.0, 3.0]), ["a", "a", "b", "b"]) == 1.0
    assert abs(explained_share(np.array([1.0, 3.0, 1.0, 3.0]), ["a", "a", "b", "b"])) < 1e-12
    x = rng.random((200, 2))
    coef, low, high, r2 = rank_regression(x[:, 0] + 0.05 * rng.random(200), x, rng)
    assert coef[0] > 0.9 and low[0] > 0 and low[1] < 0 < high[1] and r2 > 0.9, (coef, low, high)
    print("roles, partition factors and regression: OK")

    # a property that only tracks degree disappears once degree is matched
    degree = np.repeat(np.arange(1, 21), 50)
    strata = degree_strata(degree, 20)  # one bin per degree
    flagged = (degree >= 15) & (rng.random(1000) < 0.3)
    _, p_degree = matched_permutation(degree.astype(float), flagged, strata, rng, 2_000)
    assert p_degree > 0.05, p_degree
    planted = flagged.astype(float) + rng.random(1000)
    expected, p_real = matched_permutation(planted, flagged, strata, rng, 2_000)
    assert p_real < 0.01 and planted[flagged].mean() > expected + 0.5
    print("degree-matched permutation: OK")

    resolvable = {"Tempe,_Arizona": 1, "Mesa,_Arizona": 2, "Yuma": 3, "Page": 4, "Sedona": 5}
    wikitext = (
        "[[Tempe,&#32;Arizona|a]] {{Main|Mesa, Arizona}} {{ill|Yuma|fr}} "
        "{{Some navbox}} <!-- [[Sedona]] -->"
    )
    got = classify(wikitext, {1, 2, 3, 4, 5}, resolvable)
    assert got == {1: "missed_literal", 2: "hatnote", 3: "template_arg",
                   4: "no_trace", 5: "no_trace"}, got
    assert loose_title(" tempe%2C__arizona#History ") == "Tempe,_arizona"
    print("nav edge classification: OK")

    print("ALL OK")


if __name__ == "__main__":
    main()
