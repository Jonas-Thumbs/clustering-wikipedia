"""Node and graph measures shared by the link-side scripts. Pure functions
on an igraph.Graph (as built by lib/link_graph.py), no file access."""
from __future__ import annotations

from collections import Counter
from statistics import median

import igraph as ig


def participation_coefficient(g: ig.Graph, membership: list[int]) -> list[float | None]:
    """Participation coefficient (Guimera & Amaral 2005):
    P_i = 1 - sum over communities c of (k_ic / k_i)^2
    where k_i is the degree of node i and k_ic the number of its links into
    community c. 0 means every link stays in one community; values near 1
    mean the links are spread evenly over many. None for isolated nodes,
    where it is undefined."""
    out: list[float | None] = []
    for neighbors in g.get_adjlist():
        k = len(neighbors)
        if k == 0:
            out.append(None)
            continue
        per_community = Counter(membership[j] for j in neighbors)
        out.append(1.0 - sum((n / k) ** 2 for n in per_community.values()))
    return out


def graph_statistics(g: ig.Graph) -> dict[str, float | int]:
    """Size and connectivity of one corpus graph. components_ge2 counts
    connected components of at least two articles; isolated articles are
    reported separately."""
    n = g.vcount()
    degrees = g.degree()
    sizes = g.connected_components().sizes()
    isolated = sum(1 for d in degrees if d == 0)
    return {
        "n_nodes": n,
        "n_edges": g.ecount(),
        "density": g.density(),
        "n_isolated": isolated,
        "isolated_frac": isolated / n,
        "n_components_ge2": sum(1 for s in sizes if s >= 2),
        "giant_component_frac": max(sizes) / n,
        "mean_degree": sum(degrees) / n,
        "median_degree": median(degrees),
    }


def count_communities(membership: list[int], min_size: int) -> int:
    return sum(1 for size in Counter(membership).values() if size >= min_size)
