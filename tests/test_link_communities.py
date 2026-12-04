"""Checks for link_community_analysis.py, link_robustness.py and
navbox_effect.py on graphs whose answer is known."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

import igraph as ig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "links"))
from link_community_analysis import (
    canonical, co_assignment, consensus, leiden, node_stability, null_test, rewired,
    select_resolution,
)
from link_robustness import best_jaccard, consensus_partition, infomap, nesting, remove_links
from navbox_effect import added_links, cartography, compare_roles, placement, union


def main() -> None:
    random.seed(1)
    # four blocks of 30, dense inside, sparse between
    block = [i // 30 for i in range(120)]
    planted = ig.Graph.SBM([[0.4 if a == b else 0.01 for b in range(4)] for a in range(4)], [30] * 4)

    h = rewired(planted, 3)
    assert h.degree() == planted.degree() and h.is_simple()
    assert sorted(h.get_edgelist()) != sorted(planted.get_edgelist())
    assert sorted(rewired(planted, 3).get_edgelist()) == sorted(h.get_edgelist())
    print("degree-preserving rewiring: OK")

    found = null_test(planted, 1.0, 10, 20, 40)
    assert found["excess"] > 0.2 and found["p"] < 0.03 and found["z"] > 10, found
    # a graph that is itself random must not look special
    plain = rewired(ig.Graph.Erdos_Renyi(n=120, m=planted.ecount()), 5)
    nothing = null_test(plain, 1.0, 10, 20, 40)
    assert abs(nothing["excess"]) < 0.03 and nothing["p"] > 0.02, nothing
    print("null model test: OK")

    assert canonical([7, 7, 2, 7, 2]) == (0, 0, 1, 0, 1)
    matrix = co_assignment([[0, 0, 1, 1], [0, 0, 0, 1]])
    assert np.allclose(matrix[0], [1, 1, 0.5, 0]) and np.allclose(matrix, matrix.T)
    stability = node_stability(matrix, [0, 0, 1, 2])
    assert np.allclose(stability[:2], 1) and np.isnan(stability[2:]).all()
    print("co-assignment and stability: OK")

    runs = [leiden(planted, 1.0, s) for s in range(20)]
    membership, rounds, converged = consensus(co_assignment(runs), 1.0, 100, 20)
    assert converged and canonical(membership) == canonical(block), (rounds, membership)
    assert np.nanmin(node_stability(co_assignment(runs), membership)) > 0.9
    # a node tied only weakly is attached to its strongest tie, not stranded
    weak = np.array([[1, .9, .2], [.9, 1, .1], [.2, .1, 1]], dtype=np.float32)
    assert len(set(consensus(weak, 1.0, 1, 5)[0][i] for i in (0, 2))) == 1
    print("consensus: OK")

    rows = [
        {"resolution": 0.25, "p": 1.0, "excess": 0.0, "seed_ami": 1.0},
        {"resolution": 0.5, "p": 0.01, "excess": 0.10, "seed_ami": 0.99},
        {"resolution": 1.0, "p": 0.01, "excess": 0.30, "seed_ami": 0.70},
        {"resolution": 1.5, "p": 0.01, "excess": 0.28, "seed_ami": 0.80},
    ]
    assert select_resolution(rows, 0.9) == 1.5 and select_resolution(rows, 0.95) == 1.0
    assert select_resolution(rows, 0.3) == 0.5 and select_resolution(rows[:1], 0.9) is None
    print("resolution rule: OK")

    h, kept = remove_links(planted, 0.2, np.random.default_rng(0))
    assert h.ecount() == planted.ecount() - round(0.2 * planted.ecount()) and min(h.degree()) > 0
    after, _ = consensus_partition(h, 1.0, 7, 10)
    assert min(best_jaccard([block[i] for i in kept], after).values()) > 0.9
    overlap = best_jaccard([0, 0, 0, 0, 1, 1], [0, 0, 1, 1, 2, 2])
    assert overlap[0] == 0.5 and overlap[1] == 1.0
    print("link removal: OK")

    found, converged = consensus_partition(planted, 1.0, 11, 10, cluster=infomap)
    assert converged and canonical(found) == canonical(block), found
    assert nesting([0, 0, 1, 1], [5, 5, 6, 6]) == 1.0 and nesting([0, 0, 0, 0], [1, 1, 2, 2]) == 0.5
    print("infomap consensus and nesting: OK")

    body = ig.Graph(n=4, edges=[(0, 1), (2, 3)])
    both = ig.Graph(n=4, edges=[(1, 0), (2, 3), (1, 2)])
    assert added_links(body, both).get_edgelist() == [(1, 2)]
    assert union(body, ig.Graph(n=4, edges=[(0, 1), (1, 3)])).ecount() == 3
    # extra links drawn inside the blocks must be recognised as such
    inside = ig.Graph(n=120, edges=[(i, i + 1) for i in range(119) if block[i] == block[i + 1]])
    share, chance, p = placement(inside, block, 1, 99)
    assert share == 1.0 and chance < 0.5 and p <= 0.01, (share, chance, p)
    linked = list(range(120))
    same = cartography(planted, block, linked)
    unchanged = compare_roles(same, same)
    assert unchanged["same_role"] == 1.0 and unchanged["hubs_body"] == unchanged["hubs_retained"]
    print("navbox helpers: OK")

    print("ALL OK")


if __name__ == "__main__":
    main()
