"""Repeat the Leiden resolution sweep over many seeds, measure how stable
the partitions are, and compute per-article participation coefficients.

detect_link_communities.py gives ONE partition per setting (seed SEED).
Leiden's result depends on the seed, so anything compared against a link
partition should be reported over all of SEEDS. The first seed here is
SEED itself, so detect_link_communities.py's output is one of these runs
(checked on every run).

Reads data/processed/*.page_ids.txt, data/derived/links/{corpus}.edges*.tsv
and {corpus}.communities.{source}.tsv (for betweenness).

Writes to data/derived/links/:
  - {corpus}.seeds.{source}.tsv        page_id, degree, then one community
    column per resolution x seed: res{r}_seed{s}
  - {corpus}.node_metrics.{source}.tsv page_id, degree, betweenness, and the
    participation coefficient per resolution, averaged over seeds (blank
    for isolated articles)
  - leiden_stability.tsv               per corpus x source x resolution
  - graph_statistics.tsv               per corpus x source

seed_ami_* is the AMI between pairs of seeds' partitions, on non-isolated
articles only (isolated ones are always singletons and would inflate it).
"""
from __future__ import annotations

import csv
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import leidenalg as la
from sklearn.metrics import adjusted_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from corpora import CORPUS_FILES
from graph_metrics import count_communities, graph_statistics, participation_coefficient
from link_graph import build_symmetrized_graph, read_edges_tsv
from detect_link_communities import (
    EDGE_FILE_SUFFIX, LINKS_DIR, PROCESSED, RESOLUTIONS, SEED, log,
)

N_SEEDS = 20
SEEDS = [SEED + i for i in range(N_SEEDS)]
SOURCES = ["body", "both", "nav"]


def write_tsv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_tsv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def process(corpus: str, filename: str, source: str) -> tuple[dict, list[dict]]:
    page_ids = sorted(int(x) for x in (PROCESSED / filename).read_text().split())
    edges = read_edges_tsv(LINKS_DIR / f"{corpus}.edges{EDGE_FILE_SUFFIX[source]}.tsv")
    g = build_symmetrized_graph(page_ids, edges)
    degrees = g.degree()
    linked = [i for i, d in enumerate(degrees) if d > 0]

    stored = read_tsv(LINKS_DIR / f"{corpus}.communities.{source}.tsv")
    if [int(r["page_id"]) for r in stored] != page_ids:
        raise ValueError(f"{corpus} [{source}]: communities file does not match page_ids; "
                         f"rerun detect_link_communities.py --source {source}")

    seed_columns: dict[str, list[int]] = {}
    participation: dict[float, list[float | None]] = {}
    stability_rows = []
    for r in RESOLUTIONS:
        partitions = [
            la.find_partition(g, la.RBConfigurationVertexPartition,
                              resolution_parameter=r, seed=s, n_iterations=-1)
            for s in SEEDS
        ]
        memberships = [p.membership for p in partitions]
        if memberships[0] != [int(row[f"community_res{r}"]) for row in stored]:
            raise ValueError(f"{corpus} [{source}] res={r}: seed {SEED} does not reproduce the "
                             f"stored partition; rerun detect_link_communities.py --source {source}")
        for s, m in zip(SEEDS, memberships):
            seed_columns[f"res{r}_seed{s}"] = m

        per_seed = [participation_coefficient(g, m) for m in memberships]
        participation[r] = [
            None if degrees[i] == 0 else mean(p[i] for p in per_seed)
            for i in range(len(page_ids))
        ]

        restricted = [[m[i] for i in linked] for m in memberships]
        pairwise = [adjusted_mutual_info_score(a, b) for a, b in itertools.combinations(restricted, 2)]
        modularity = [p.modularity for p in partitions]
        ge2 = [count_communities(m, 2) for m in memberships]
        ge5 = [count_communities(m, 5) for m in memberships]
        stability_rows.append({
            "corpus": corpus, "source": source, "resolution": r, "n_seeds": len(SEEDS),
            "modularity_mean": f"{mean(modularity):.4f}",
            "modularity_min": f"{min(modularity):.4f}",
            "modularity_max": f"{max(modularity):.4f}",
            "communities_ge2_min": min(ge2), "communities_ge2_max": max(ge2),
            "communities_ge5_min": min(ge5), "communities_ge5_max": max(ge5),
            "seed_ami_mean": f"{mean(pairwise):.4f}",
            "seed_ami_min": f"{min(pairwise):.4f}",
        })
        log(f"{corpus} [{source}] res={r}: seed AMI mean={mean(pairwise):.3f} min={min(pairwise):.3f}")

    write_tsv(
        LINKS_DIR / f"{corpus}.seeds.{source}.tsv",
        ["page_id", "degree", *seed_columns],
        [{"page_id": pid, "degree": degrees[i], **{c: m[i] for c, m in seed_columns.items()}}
         for i, pid in enumerate(page_ids)],
    )
    write_tsv(
        LINKS_DIR / f"{corpus}.node_metrics.{source}.tsv",
        ["page_id", "degree", "betweenness", *[f"participation_res{r}" for r in RESOLUTIONS]],
        [{"page_id": pid, "degree": degrees[i], "betweenness": stored[i]["betweenness"],
          **{f"participation_res{r}": "" if participation[r][i] is None else f"{participation[r][i]:.6f}"
             for r in RESOLUTIONS}}
         for i, pid in enumerate(page_ids)],
    )

    stats = {"corpus": corpus, "source": source, **graph_statistics(g)}
    for key in ("density", "isolated_frac", "giant_component_frac", "mean_degree"):
        stats[key] = f"{stats[key]:.5f}"
    return stats, stability_rows


def main() -> None:
    all_stats, all_stability = [], []
    # the corpus x source jobs are independent and each is seeded
    jobs = [(corpus, filename, source)
            for source in SOURCES for corpus, filename in CORPUS_FILES.items()]
    with ProcessPoolExecutor() as pool:
        for stats, stability in pool.map(process, *zip(*jobs)):
            all_stats.append(stats)
            all_stability.extend(stability)
    write_tsv(LINKS_DIR / "graph_statistics.tsv", list(all_stats[0]), all_stats)
    write_tsv(LINKS_DIR / "leiden_stability.tsv", list(all_stability[0]), all_stability)
    log(f"wrote graph_statistics.tsv and leiden_stability.tsv -> {LINKS_DIR}")


if __name__ == "__main__":
    main()
