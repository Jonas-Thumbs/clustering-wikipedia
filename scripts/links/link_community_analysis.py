"""Are the link communities real, which single partition should stand for
them, and at what resolution? Uses the link graphs only: nothing from the
text side is read.

For every corpus and Leiden resolution:

1. Null model. Modularity of the giant component against degree-preserving
   random rewirings of it (every article keeps its link count). Both sides
   use the same procedure, one Leiden run per value. "excess" is the observed
   mean minus the null mean; p is the share of random graphs scoring at least
   as high as the observed mean. The giant component is used so that small
   disconnected fragments cannot count as community structure.

2. Consensus partition (Lancichinetti & Fortunato 2012) of all linked
   articles: run Leiden many times, build the matrix of how often each pair
   of articles lands in the same community, drop pairs below a threshold,
   and cluster that matrix repeatedly until every run agrees. Done twice from
   independent seeds; consensus_repro_ami is the agreement of the two. An
   article's stability is the share of the ORIGINAL runs in which it sat with
   each other member of its consensus community, averaged over them.

3. Resolution. Among resolutions that beat the null (p <= 0.05) and reach at
   least EXCESS_SHARE of the corpus's largest excess modularity, take the one
   where single Leiden runs agree most with each other (seed_ami). The
   share is a judgement call, so the choice under 0.8 and 0.95 is reported
   too. Excess values at different resolutions come from different objective
   functions, so this is a selection rule, not a test between resolutions.

At the selected resolution the consensus is also rebuilt with other
thresholds, to show how much that setting matters.

Writes to data/derived/links/:
  - resolution_selection.{source}.tsv  per corpus x resolution
  - {corpus}.consensus.{source}.tsv    per article: degree, the consensus
    community and stability at the selected resolution (blank for isolated
    articles), then both for every resolution
  - consensus_threshold.{source}.tsv   other thresholds against the default
"""
from __future__ import annotations

import argparse
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import igraph as ig
import leidenalg as la
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from corpora import CORPUS_FILES
from link_graph import build_symmetrized_graph, read_edges_tsv
from detect_link_communities import EDGE_FILE_SUFFIX, LINKS_DIR, PROCESSED, RESOLUTIONS, log
from leiden_stability import write_tsv

SEED = 5726
N_RUNS = 50            # Leiden runs behind each consensus and observed value
N_NULL = 50            # rewired graphs; smallest possible p is 1/51
SWAPS_PER_EDGE = 20    # rewiring trials per edge
N_AMI_PAIRS = 500      # random pairs of runs used for seed_ami
THRESHOLD = 0.5        # co-assignment share needed to stay in the consensus graph
OTHER_THRESHOLDS = [0.3, 0.7]
MAX_ROUNDS = 20
ALPHA = 0.05
EXCESS_SHARE = 0.9
OTHER_EXCESS_SHARES = [0.8, 0.95]


def leiden(g: ig.Graph, resolution: float, seed: int, weights: list[float] | None = None) -> list[int]:
    return la.find_partition(
        g, la.RBConfigurationVertexPartition, weights=weights,
        resolution_parameter=resolution, seed=seed, n_iterations=-1,
    ).membership


def rewired(g: ig.Graph, seed: int) -> ig.Graph:
    """A random simple graph with the same degree for every vertex."""
    random.seed(seed)  # python-igraph draws from the random module
    copy = g.copy()
    copy.rewire(n=SWAPS_PER_EDGE * copy.ecount(), allowed_edge_types="simple")
    return copy


def null_test(g: ig.Graph, resolution: float, seed: int, n_runs: int, n_null: int) -> dict:
    observed = np.array([
        g.modularity(leiden(g, resolution, seed + i), resolution=resolution) for i in range(n_runs)
    ])
    null = np.empty(n_null)
    for i in range(n_null):
        h = rewired(g, seed + i)
        null[i] = h.modularity(leiden(h, resolution, seed + i), resolution=resolution)
    mean, sd = observed.mean(), null.std(ddof=1)
    excess = mean - null.mean()
    return {
        "q_observed_mean": mean, "q_observed_min": observed.min(),
        "q_null_mean": null.mean(), "q_null_sd": sd, "q_null_max": null.max(),
        "excess": excess,
        # when every random graph ends up as one community there is no spread
        "z": excess / sd if sd > 1e-12 else float("nan"),
        "p": (1 + int((null >= mean - 1e-12).sum())) / (1 + n_null),
    }


def co_assignment(memberships: list[list[int]]) -> np.ndarray:
    """Share of the partitions in which each pair of nodes is together."""
    n = len(memberships[0])
    total = np.zeros((n, n), dtype=np.float32)
    for membership in memberships:
        m = np.asarray(membership)
        total += m[:, None] == m[None, :]
    return total / len(memberships)


def canonical(membership: list[int]) -> tuple[int, ...]:
    """Relabel communities by first appearance, so equal partitions compare equal."""
    labels: dict[int, int] = {}
    return tuple(labels.setdefault(c, len(labels)) for c in membership)


def consensus(
    matrix: np.ndarray, resolution: float, seed: int, n_runs: int, threshold: float = THRESHOLD,
    cluster=leiden,
) -> tuple[list[int], int, bool]:
    """(membership, rounds, converged) from a co-assignment matrix. cluster
    is called like leiden(graph, resolution, seed, weights)."""
    n = len(matrix)
    for round_ in range(1, MAX_ROUNDS + 1):
        kept = np.where(matrix >= threshold, matrix, 0.0)
        np.fill_diagonal(kept, 0.0)
        others = matrix.copy()
        np.fill_diagonal(others, 0.0)
        # a node the threshold cuts off keeps its strongest tie
        for i in np.flatnonzero(~kept.any(axis=1) & others.any(axis=1)):
            j = int(others[i].argmax())
            kept[i, j] = kept[j, i] = others[i, j]
        rows, cols = np.nonzero(np.triu(kept, 1))
        g = ig.Graph(n=n, edges=np.column_stack([rows, cols]).tolist())
        weights = kept[rows, cols].tolist()
        runs = [cluster(g, resolution, seed + round_ * n_runs + i, weights) for i in range(n_runs)]
        if len({canonical(m) for m in runs}) == 1:
            return list(canonical(runs[0])), round_, True
        matrix = co_assignment(runs)
    return list(canonical(runs[0])), MAX_ROUNDS, False


def node_stability(matrix: np.ndarray, membership: list[int]) -> np.ndarray:
    """Mean co-assignment of each node with the other members of its
    community; NaN where it is alone."""
    m = np.asarray(membership)
    same = (m[:, None] == m[None, :]).astype(np.float32)
    np.fill_diagonal(same, 0.0)
    size = same.sum(axis=1)
    return np.where(size > 0, (matrix * same).sum(axis=1) / np.maximum(size, 1), np.nan)


def mean_pairwise_ami(memberships: list[list[int]], seed: int) -> float:
    rng = np.random.default_rng(seed)
    n = len(memberships)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    chosen = rng.choice(len(pairs), size=min(N_AMI_PAIRS, len(pairs)), replace=False)
    return float(np.mean([
        adjusted_mutual_info_score(memberships[pairs[c][0]], memberships[pairs[c][1]]) for c in chosen
    ]))


def load_graph(corpus: str, source: str) -> tuple[list[int], ig.Graph, list[int]]:
    """(all page_ids, graph over all of them, indices of linked vertices)."""
    page_ids = sorted(int(x) for x in (PROCESSED / CORPUS_FILES[corpus]).read_text().split())
    edges = read_edges_tsv(LINKS_DIR / f"{corpus}.edges{EDGE_FILE_SUFFIX[source]}.tsv")
    g = build_symmetrized_graph(page_ids, edges)
    return page_ids, g, [i for i, d in enumerate(g.degree()) if d > 0]


def analyse(corpus: str, source: str, resolution: float) -> dict:
    _, g, linked = load_graph(corpus, source)
    sub = g.induced_subgraph(linked)
    giant = g.connected_components().giant()
    test = null_test(giant, resolution, SEED, N_RUNS, N_NULL)

    results = []
    for offset in (0, 1_000_000):  # two independent sets of seeds
        runs = [leiden(sub, resolution, SEED + offset + i) for i in range(N_RUNS)]
        matrix = co_assignment(runs)
        membership, rounds, converged = consensus(matrix, resolution, SEED + offset, N_RUNS)
        results.append((runs, matrix, membership, rounds, converged))
    runs, matrix, membership, rounds, converged = results[0]

    stability = node_stability(matrix, membership)
    run_q = [sub.modularity(m, resolution=resolution) for m in runs]
    sizes = np.bincount(membership)
    row = {
        "corpus": corpus, "source": source, "resolution": resolution,
        "n_linked": len(linked), "n_giant": giant.vcount(), **test,
        "seed_ami": mean_pairwise_ami(runs, SEED),
        "consensus_repro_ami": adjusted_mutual_info_score(membership, results[1][2]),
        "consensus_ami_to_runs": float(np.mean(
            [adjusted_mutual_info_score(membership, m) for m in runs])),
        "consensus_rounds": max(rounds, results[1][3]),
        "consensus_converged": int(converged and results[1][4]),
        "consensus_q": sub.modularity(membership, resolution=resolution),
        "run_q_mean": float(np.mean(run_q)), "run_q_max": float(max(run_q)),
        "communities": len(sizes), "communities_ge5": int((sizes >= 5).sum()),
        "largest_share": sizes.max() / len(linked),
        "stability_median": float(np.nanmedian(stability)),
        "share_unstable": float(np.mean(stability[~np.isnan(stability)] < 0.5)),
    }
    log(f"{corpus} [{source}] res={resolution}: excess={test['excess']:.3f} p={test['p']:.3f} "
        f"seed AMI={row['seed_ami']:.2f} consensus repro={row['consensus_repro_ami']:.2f}")
    return {"row": row, "membership": membership, "stability": stability, "matrix": matrix}


def select_resolution(rows: list[dict], share: float) -> float | None:
    """The rule in the module docstring, over one corpus's rows."""
    significant = [r for r in rows if r["p"] <= ALPHA and r["excess"] > 0]
    if not significant:
        return None
    best = max(r["excess"] for r in significant)
    eligible = [r for r in significant if r["excess"] >= share * best]
    return max(eligible, key=lambda r: (r["seed_ami"], r["excess"]))["resolution"]


def formatted(row: dict) -> dict:
    return {k: f"{v:.4f}" if isinstance(v, float) and k != "resolution" else v for k, v in row.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=list(EDGE_FILE_SUFFIX), default="body")
    source = ap.parse_args().source

    # the large dense corpora go first so the workers finish together
    jobs = [(corpus, source, r) for corpus in reversed(list(CORPUS_FILES)) for r in RESOLUTIONS]
    with ProcessPoolExecutor() as pool:
        results = dict(zip(jobs, pool.map(analyse, *zip(*jobs))))

    selection_rows, threshold_rows = [], []
    for corpus in CORPUS_FILES:
        mine = {r: results[corpus, source, r] for r in RESOLUTIONS}
        rows = [mine[r]["row"] for r in RESOLUTIONS]
        chosen = {share: select_resolution(rows, share) for share in [EXCESS_SHARE, *OTHER_EXCESS_SHARES]}
        for row in rows:
            selection_rows.append(formatted({
                **row, "selected": int(row["resolution"] == chosen[EXCESS_SHARE]),
                **{f"selected_at_share_{s}": int(row["resolution"] == chosen[s])
                   for s in OTHER_EXCESS_SHARES},
            }))

        page_ids, g, linked = load_graph(corpus, source)
        degrees = g.degree()
        position = {v: p for p, v in enumerate(linked)}

        def cells(r: float, i: int) -> tuple[object, str]:
            if i not in position:
                return "", ""
            value = mine[r]["stability"][position[i]]
            return mine[r]["membership"][position[i]], "" if np.isnan(value) else f"{value:.4f}"

        best = chosen[EXCESS_SHARE]
        table = []
        for i, pid in enumerate(page_ids):
            community, stability = cells(best, i) if best is not None else ("", "")
            record = {"page_id": pid, "degree": degrees[i], "community": community, "stability": stability}
            for r in RESOLUTIONS:
                record[f"community_res{r}"], record[f"stability_res{r}"] = cells(r, i)
            table.append(record)
        write_tsv(LINKS_DIR / f"{corpus}.consensus.{source}.tsv", list(table[0]), table)

        if best is not None:
            for threshold in OTHER_THRESHOLDS:
                other, _, converged = consensus(mine[best]["matrix"], best, SEED, N_RUNS, threshold)
                threshold_rows.append(formatted({
                    "corpus": corpus, "source": source, "resolution": best, "threshold": threshold,
                    "ami_with_default": adjusted_mutual_info_score(mine[best]["membership"], other),
                    "communities_ge5": int((np.bincount(other) >= 5).sum()),
                    "converged": int(converged),
                }))

    write_tsv(LINKS_DIR / f"resolution_selection.{source}.tsv", list(selection_rows[0]), selection_rows)
    if threshold_rows:
        write_tsv(LINKS_DIR / f"consensus_threshold.{source}.tsv", list(threshold_rows[0]), threshold_rows)
    log(f"wrote consensus tables and resolution selection -> {LINKS_DIR}")


if __name__ == "__main__":
    main()
