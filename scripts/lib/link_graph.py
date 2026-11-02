"""Shared graph-construction helpers for link-community detection and any
later centrality/divergence analysis, so every consumer builds the SAME
graph from a corpus's raw directed edge list instead of each re-deriving
its own and silently disagreeing on self-loop/isolated-node handling.

Pure functions only (no hardcoded data/ paths) -- the calling script owns
path configuration and passes in page_ids / edge pairs, matching how
sql_dump.py's iter_*() functions take an explicit path rather than
assuming a project layout.
"""
from __future__ import annotations

from pathlib import Path

import igraph as ig


def read_edges_tsv(path: Path) -> list[tuple[int, int]]:
    """Reads a build_link_graph.py output file: tab-separated
    "from_page_id\\tto_page_id" with a header row, directed."""
    lines = path.read_text().splitlines()
    assert lines and lines[0] == "from_page_id\tto_page_id", (
        f"{path}: missing/unexpected header: "
        f"{lines[0] if lines else '(empty file)'!r}"
    )
    pairs = []
    for line in lines[1:]:
        if not line:
            continue
        a, b = line.split("\t")
        pairs.append((int(a), int(b)))
    return pairs


def build_symmetrized_graph(
    page_ids: list[int], edge_pairs: list[tuple[int, int]]
) -> ig.Graph:
    """Builds an undirected, self-loop-free igraph.Graph with one vertex
    per page_id (including page_ids with zero in-corpus edges -- so a
    corpus's graph always has the same vertex count as its text corpus in
    data/derived/text/*.jsonl, letting isolated articles get their own
    singleton community downstream rather than silently vanishing from
    the link side of the comparison). Vertex attributes: "page_id" (int)
    and "name" (str(page_id)).

    Symmetrization: pagelinks are directed, but Leiden/modularity-based
    community detection (Traag et al. 2019, via leidenalg) is defined on
    undirected graphs, and the project's plan calls for symmetrizing the
    body-text link graph before running it. A->B and B->A collapse into a
    single undirected edge (igraph's as_undirected(mode="collapse"))
    rather than being weighted by reciprocity -- an unweighted first pass
    avoids baking in an unvalidated assumption that mutual links are
    "stronger," and weights can be layered on later without touching this
    function's vertex set or node identities.

    Self-loops (e.g. an article whose own redirect links back to itself)
    are dropped after symmetrizing. A self-loop only inflates a node's own
    degree in modularity's expected-edge term; it carries no information
    about which OTHER node that article is topically/structurally close
    to, so leaving it in would bias community detection and centrality
    scores for exactly the nodes that have one, for no analytical benefit.
    This was flagged as an open decision when build_link_graph.py was
    written (self-loops are real, kept in the raw edge list); this
    function is where that decision is finally made, and only for the
    purposes of community detection / centrality, not by mutating the raw
    edges.tsv files themselves.
    """
    id_to_index = {pid: i for i, pid in enumerate(page_ids)}
    edge_index_pairs = [(id_to_index[a], id_to_index[b]) for a, b in edge_pairs]

    g = ig.Graph(n=len(page_ids), edges=edge_index_pairs, directed=True)
    g.vs["page_id"] = page_ids
    g.vs["name"] = [str(p) for p in page_ids]

    g = g.as_undirected(mode="collapse")
    loop_edges = [e.index for e in g.es if e.source == e.target]
    if loop_edges:
        g.delete_edges(loop_edges)
    return g
