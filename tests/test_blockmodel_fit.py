"""Checks for blockmodel_fit.py on inputs whose answer is known. Run with the
interpreter that has graph-tool."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "methods"))
from blockmodel_fit import bipartite_graph, fit_flat, fit_nested, fit_text_to_target, link_graph, major, seeded


def same_split(truth: np.ndarray, found: np.ndarray) -> float:
    """Share of article pairs on which two labelings agree about "together"."""
    a, b = truth[:, None] == truth[None, :], found[:, None] == found[None, :]
    return float((a == b).mean())


def main() -> None:
    gt = seeded(0)
    rng = np.random.default_rng(0)
    block = np.arange(200) // 50
    p = np.where(block[:, None] == block[None, :], 0.35, 0.01)
    edges = np.column_stack(np.nonzero(np.triu(rng.random((200, 200)) < p, 1)))
    g = link_graph(gt, 200, edges, False)
    levels, length = fit_nested(gt, g, {"deg_corr": True}, 200)
    assert same_split(block, levels[0]) > 0.97 and length > 0, same_split(block, levels[0])
    labels, _ = fit_flat(gt, g, {"deg_corr": True}, 4)
    assert len(np.unique(labels)) == 4 and same_split(block, labels) > 0.97
    labels, _ = fit_flat(gt, g, {"deg_corr": True}, 2)
    assert len(np.unique(labels)) == 2
    print("link block models: OK")

    # two classes with the same links to each other: only direction separates them
    sends = np.column_stack(np.nonzero((rng.random((100, 100)) < 0.2)))
    arcs = np.column_stack([sends[:, 0], sends[:, 1] + 100])
    directed = link_graph(gt, 200, arcs, True)
    assert directed.is_directed()
    labels, _ = fit_flat(gt, directed, {"deg_corr": True}, 2)
    assert same_split(np.arange(200) // 100, labels) > 0.97
    print("directed block model: OK")

    # 120 documents of two topics, 40 words each, plus 10 words used by both
    topic = np.arange(120) % 2
    rows = []
    for d in range(120):
        words = np.r_[rng.integers(0, 40, 60) + 40 * topic[d], rng.integers(80, 90, 20)]
        unique, count = np.unique(words, return_counts=True)
        rows += [(d, w, c) for w, c in zip(unique, count)]
    doc, word, count = np.array(rows).T
    g, arguments = bipartite_graph(gt, 120, doc, word, count)
    assert g.num_vertices() == 210 and arguments["eweight"].a.sum() == 120 * 80
    levels, _ = fit_nested(gt, g, arguments, 210)
    finest = levels[0]
    assert not set(finest[:120]) & set(finest[120:]), "a group mixes articles and words"
    assert same_split(topic, finest[:120]) > 0.9, same_split(topic, finest[:120])
    labels, _, total = fit_text_to_target(gt, g, arguments, 120, 2)
    assert major(labels) == 2 and same_split(topic, labels) > 0.97, (major(labels), total)
    print("text block model: OK")

    print("ALL OK")


if __name__ == "__main__":
    main()
