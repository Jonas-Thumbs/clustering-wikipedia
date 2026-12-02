"""Checks for lib/graph_metrics.py, divergence_index.py and
audit_link_split.py on small hand-built inputs."""
from __future__ import annotations

import sys
from pathlib import Path

import igraph as ig
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "lib"))
from graph_metrics import count_communities, graph_statistics, participation_coefficient
from audit_link_split import classify, loose_title
from divergence_index import neighbor_divergence, partition_divergence
from divergence_sensitivity import compare, split_half_reliability, top_weights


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
