"""Do the consensus link communities survive losing links, and does a
different method find them? Link graphs only; article titles are used as
labels when the title file exists. Run link_community_analysis.py first.

Link removal. A random share of links is deleted, the consensus partition is
rebuilt at the corpus's selected resolution, and compared with the original on
the articles that still have a link: AMI for the whole partition, and for each
original community of 5+ articles the best Jaccard overlap with any new
community (Hennig 2007: 0.75 or more is stable, 0.5 or less dissolved).
Share 0 rebuilds the consensus from new seeds and is the baseline.

Second method. Infomap (Rosvall & Bergstrom 2008), which follows random-walk
flow instead of modularity, combined into a consensus the same way. Infomap
has no resolution setting, so it is compared with the Leiden consensus at the
selected resolution and at whichever resolution matches it best. "nesting" is
the share of articles whose Leiden community is the most common one in their
Infomap community, next to the value for shuffled Leiden labels.

Writes to data/derived/links/:
  - removal.{source}.tsv             per corpus x share x replicate
  - community_survival.{source}.tsv  per original community: mean Jaccard
    at each share, and its best-linked articles
  - method_comparison.{source}.tsv   per corpus
  - {corpus}.infomap.{source}.tsv    page_id, Infomap consensus community
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import igraph as ig
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from corpora import CORPUS_FILES
from detect_link_communities import EDGE_FILE_SUFFIX, LINKS_DIR, RESOLUTIONS, log
from leiden_stability import read_tsv, write_tsv
from link_community_analysis import N_RUNS, co_assignment, consensus, leiden, load_graph

SEED = 5727
SHARES = [0.0, 0.05, 0.1, 0.2, 0.4]
N_REPLICATES = 5
N_SHUFFLES = 200
MIN_COMMUNITY = 5
STABLE, DISSOLVED = 0.75, 0.5


def infomap(g: ig.Graph, resolution: float, seed: int, weights: list[float] | None = None) -> list[int]:
    """Called like leiden(); Infomap has no resolution."""
    random.seed(seed)  # python-igraph draws from the random module
    return g.community_infomap(edge_weights=weights, trials=1).membership


def consensus_partition(
    g: ig.Graph, resolution: float, seed: int, n_runs: int = N_RUNS, cluster=leiden
) -> tuple[list[int], bool]:
    runs = [cluster(g, resolution, seed + i) for i in range(n_runs)]
    membership, _, converged = consensus(co_assignment(runs), resolution, seed, n_runs, cluster=cluster)
    return membership, converged


def remove_links(g: ig.Graph, share: float, rng: np.random.Generator) -> tuple[ig.Graph, list[int]]:
    """(graph without a random share of the links, restricted to the vertices
    that keep at least one; their indices in g)."""
    drop = rng.choice(g.ecount(), size=round(share * g.ecount()), replace=False)
    h = g.copy()
    h.delete_edges(drop.tolist())
    kept = [i for i, d in enumerate(h.degree()) if d > 0]
    return h.induced_subgraph(kept), kept


def best_jaccard(original: list[int], new: list[int]) -> dict[int, float]:
    """For each original community, its best Jaccard overlap with any new one.
    Both lists label the same articles."""
    sizes_a, sizes_b = Counter(original), Counter(new)
    best = dict.fromkeys(sizes_a, 0.0)
    for (a, b), shared in Counter(zip(original, new)).items():
        best[a] = max(best[a], shared / (sizes_a[a] + sizes_b[b] - shared))
    return best


def nesting(fine: list[int], coarse: list[int]) -> float:
    """Share of articles whose coarse label is the commonest in their fine community."""
    top: dict[int, int] = {}
    for (f, _), n in Counter(zip(fine, coarse)).items():
        top[f] = max(top.get(f, 0), n)
    return sum(top.values()) / len(fine)


def read_selected(source: str) -> dict[str, dict]:
    rows = read_tsv(LINKS_DIR / f"resolution_selection.{source}.tsv")
    return {r["corpus"]: r for r in rows if r["selected"] == "1"}


def read_consensus(corpus: str, source: str, resolution: float, page_ids: list[int], linked: list[int]) -> list[int]:
    """The stored consensus labels of the linked articles at a resolution."""
    rows = read_tsv(LINKS_DIR / f"{corpus}.consensus.{source}.tsv")
    if [int(r["page_id"]) for r in rows] != page_ids:
        raise ValueError(f"{corpus}: consensus table does not match page_ids; "
                         f"rerun link_community_analysis.py --source {source}")
    return [int(rows[i][f"community_res{resolution}"]) for i in linked]


def removal_job(corpus: str, source: str, resolution: float, share: float, replicate: int) -> dict:
    page_ids, g, linked = load_graph(corpus, source)
    original = read_consensus(corpus, source, resolution, page_ids, linked)
    where = (list(CORPUS_FILES).index(corpus), SHARES.index(share), replicate)
    rng = np.random.default_rng([SEED, *where])
    h, kept = remove_links(g.induced_subgraph(linked), share, rng)
    seed = SEED + 10_000_000 * where[1] + 1_000_000 * replicate
    membership, converged = consensus_partition(h, resolution, seed)
    before = [original[i] for i in kept]
    sizes = Counter(original)
    overlap = best_jaccard(before, membership)
    ami = adjusted_mutual_info_score(before, membership)
    log(f"{corpus} removed={share} #{replicate}: AMI={ami:.3f}")
    return {
        "row": {
            "corpus": corpus, "source": source, "resolution": resolution, "share_removed": share,
            "replicate": replicate, "share_still_linked": f"{len(kept) / len(linked):.4f}",
            "ami_with_original": f"{ami:.4f}",
            "communities_ge5": sum(n >= MIN_COMMUNITY for n in Counter(membership).values()),
            "converged": int(converged),
        },
        # a community that lost every article scores 0
        "overlap": {c: overlap.get(c, 0.0) for c, n in sizes.items() if n >= MIN_COMMUNITY},
    }


def method_job(corpus: str, source: str, resolution: float) -> dict:
    page_ids, g, linked = load_graph(corpus, source)
    sub = g.induced_subgraph(linked)
    at = {r: read_consensus(corpus, source, r, page_ids, linked) for r in RESOLUTIONS}
    first, converged = consensus_partition(sub, resolution, SEED, cluster=infomap)
    second, converged_2 = consensus_partition(sub, resolution, SEED + 1_000_000, cluster=infomap)
    ami = {r: adjusted_mutual_info_score(at[r], first) for r in RESOLUTIONS}
    best = max(ami, key=ami.get)
    rng = np.random.default_rng(SEED)
    chance = np.mean([nesting(first, rng.permutation(at[resolution]).tolist()) for _ in range(N_SHUFFLES)])
    sizes = Counter(first)
    labels = dict(zip(linked, first))
    write_tsv(LINKS_DIR / f"{corpus}.infomap.{source}.tsv", ["page_id", "community"],
              [{"page_id": p, "community": labels.get(i, "")} for i, p in enumerate(page_ids)])
    log(f"{corpus} infomap: {len(sizes)} communities, AMI with Leiden={ami[resolution]:.3f}")
    return {
        "corpus": corpus, "source": source, "leiden_resolution": resolution,
        "leiden_communities_ge5": sum(n >= MIN_COMMUNITY for n in Counter(at[resolution]).values()),
        "infomap_communities": len(sizes),
        "infomap_communities_ge5": sum(n >= MIN_COMMUNITY for n in sizes.values()),
        "infomap_largest_share": f"{max(sizes.values()) / len(linked):.4f}",
        "infomap_repro_ami": f"{adjusted_mutual_info_score(first, second):.4f}",
        "infomap_converged": int(converged and converged_2),
        "ami_at_selected": f"{ami[resolution]:.4f}",
        "best_leiden_resolution": best, "ami_at_best": f"{ami[best]:.4f}",
        "nesting": f"{nesting(first, at[resolution]):.4f}", "nesting_shuffled": f"{chance:.4f}",
    }


def community_labels(corpus: str, source: str, resolution: float, n: int = 3) -> dict[int, tuple[int, str]]:
    """{community: (size, its articles with most links inside it)}."""
    page_ids, g, linked = load_graph(corpus, source)
    sub = g.induced_subgraph(linked)
    membership = read_consensus(corpus, source, resolution, page_ids, linked)
    features = LINKS_DIR.parent / "features"
    titles: dict[int, str] = {}
    if (features / f"{corpus}_titles.json").exists():
        names = json.loads((features / f"{corpus}_titles.json").read_text(encoding="utf-8"))
        titles = {int(p): t for p, t in zip(np.load(features / f"{corpus}_page_ids.npy"), names)}
    inside = [sum(membership[j] == membership[i] for j in linked_to)
              for i, linked_to in enumerate(sub.get_adjlist())]
    out = {}
    for community, size in Counter(membership).items():
        members = sorted((i for i, c in enumerate(membership) if c == community),
                         key=lambda i: (-inside[i], i))[:n]
        pids = [page_ids[linked[i]] for i in members]
        out[community] = (size, "; ".join(titles.get(p, str(p)) for p in pids))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=list(EDGE_FILE_SUFFIX), default="body")
    source = ap.parse_args().source
    selected = {c: float(r["resolution"]) for c, r in read_selected(source).items()}

    corpora = [c for c in reversed(list(CORPUS_FILES)) if c in selected]
    if not corpora:
        raise SystemExit(f"no corpus has a selected resolution for {source} links")
    removal = [(c, source, selected[c], s, k) for c in corpora for s in SHARES for k in range(N_REPLICATES)]
    with ProcessPoolExecutor() as pool:
        removed = list(pool.map(removal_job, *zip(*removal)))
        methods = {m["corpus"]: m for m in pool.map(
            method_job, corpora, [source] * len(corpora), [selected[c] for c in corpora])}

    order = list(CORPUS_FILES)
    rows = sorted((r["row"] for r in removed),
                  key=lambda r: (order.index(r["corpus"]), r["share_removed"], r["replicate"]))
    write_tsv(LINKS_DIR / f"removal.{source}.tsv", list(rows[0]), rows)

    survival = []
    for corpus in [c for c in order if c in selected]:
        labels = community_labels(corpus, source, selected[corpus])
        runs = [r for r in removed if r["row"]["corpus"] == corpus]
        for community, (size, names) in sorted(labels.items(), key=lambda kv: -kv[1][0]):
            if size < MIN_COMMUNITY:
                continue
            record = {"corpus": corpus, "community": community, "size": size, "top_articles": names}
            for share in SHARES:
                record[f"jaccard_removed_{share}"] = "{:.3f}".format(np.mean(
                    [r["overlap"][community] for r in runs if r["row"]["share_removed"] == share]))
            survival.append(record)
    write_tsv(LINKS_DIR / f"community_survival.{source}.tsv", list(survival[0]), survival)
    write_tsv(LINKS_DIR / f"method_comparison.{source}.tsv", list(methods[corpora[0]]),
              [methods[c] for c in order if c in methods])
    log(f"wrote removal, community survival and method comparison -> {LINKS_DIR}")


if __name__ == "__main__":
    main()
