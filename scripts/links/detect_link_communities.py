"""Leiden communities for all five corpora, swept over resolutions.

Each corpus's directed edges become an undirected graph (lib/link_graph.py:
symmetrized, self-loops dropped, isolated articles kept as zero-degree
vertices), partitioned with leidenalg's RBConfigurationVertexPartition, the
resolution-parameterized form of modularity (Reichardt & Bornholdt 2006;
resolution 1.0 is standard modularity, lower values give fewer, larger
communities). n_iterations=-1 runs Leiden to convergence, which gives its
well-connected-communities guarantee (Traag et al. 2019). Runs are seeded, so
partitions are reproducible. The resolution used downstream is chosen in
link_community_analysis.py.

--source selects the edge file in data/derived/links/:
  - both: {corpus}.edges.tsv, every rendered link (build_link_graph.py)
  - body: {corpus}.edges.body.tsv, links written in the article's wikitext
  - nav:  {corpus}.edges.nav.tsv, the rest (templates, navboxes)
body and nav come from split_link_sources.py. Outputs are named after the
source, so the three runs never overwrite each other.

Writes, per source, to data/derived/links/:
  - {corpus}.communities.{source}.tsv: one row per page_id, with degree,
    betweenness and one community_res<R> column per resolution.
  - community_sweep_summary.{source}.tsv: per corpus and resolution,
    modularity, community count, singletons, largest-community share, graph
    density and isolated articles.

Participation coefficients depend on a single partition and are computed in
leiden_stability.py.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import leidenalg as la

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from corpora import CORPUS_FILES  # noqa: E402
from link_graph import build_symmetrized_graph, read_edges_tsv  # noqa: E402

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
LINKS_DIR = Path(__file__).resolve().parents[2] / "data" / "derived" / "links"

SEED = 5722  # CS472/572, link-community stage -- arbitrary but fixed

RESOLUTIONS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

# source name -> the edges*.tsv suffix split_link_sources.py / build_link_graph.py
# write it under (build_link_graph.py writes "both" as plain {corpus}.edges.tsv,
# with no ".both" in the name, since it predates the split).
EDGE_FILE_SUFFIX = {"both": "", "body": ".body", "nav": ".nav"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def res_label(r: float) -> str:
    return f"community_res{r}"


def process_corpus(name: str, filename: str, source: str) -> list[dict]:
    page_ids = sorted(int(x) for x in (PROCESSED / filename).read_text().split())
    edges_path = LINKS_DIR / f"{name}.edges{EDGE_FILE_SUFFIX[source]}.tsv"
    edge_pairs = read_edges_tsv(edges_path)
    g = build_symmetrized_graph(page_ids, edge_pairs)

    n_nodes = g.vcount()
    n_edges = g.ecount()
    density = g.density()
    degrees = g.degree()
    n_isolated = sum(1 for d in degrees if d == 0)
    log(
        f"{name} [{source}]: {n_nodes:,} nodes, {n_edges:,} edges (symmetrized, "
        f"loop-free), density={density:.5f}, {n_isolated:,} isolated nodes"
    )

    log(f"{name} [{source}]: computing betweenness ({n_nodes:,} nodes)")
    betweenness = g.betweenness()

    partitions: dict[float, list[int]] = {}
    summary_rows: list[dict] = []
    for r in RESOLUTIONS:
        partition = la.find_partition(
            g,
            la.RBConfigurationVertexPartition,
            resolution_parameter=r,
            seed=SEED,
            n_iterations=-1,
        )
        membership = partition.membership
        partitions[r] = membership
        sizes = partition.sizes()
        n_singletons = sum(1 for s in sizes if s == 1)
        largest_frac = max(sizes) / n_nodes if sizes else 0.0
        modularity = partition.modularity
        summary_rows.append(
            {
                "corpus": name,
                "source": source,
                "resolution": r,
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "density": density,
                "n_isolated": n_isolated,
                "n_communities": len(sizes),
                "n_singleton_communities": n_singletons,
                "largest_community_frac": largest_frac,
                "modularity": modularity,
            }
        )
        log(
            f"{name} [{source}]: resolution={r} -> {len(sizes):,} communities "
            f"({n_singletons:,} singletons), largest={largest_frac:.3f} of graph, "
            f"modularity={modularity:.4f}"
        )

    out_path = LINKS_DIR / f"{name}.communities.{source}.tsv"
    columns = ["page_id", "degree", "betweenness"] + [res_label(r) for r in RESOLUTIONS]
    with out_path.open("w", encoding="utf-8") as f:
        f.write("\t".join(columns) + "\n")
        for i, pid in enumerate(page_ids):
            row = [str(pid), str(degrees[i]), repr(betweenness[i])]
            row += [str(partitions[r][i]) for r in RESOLUTIONS]
            f.write("\t".join(row) + "\n")
    log(f"{name} [{source}]: wrote {n_nodes:,} rows -> {out_path}")

    return summary_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--source", choices=["both", "body", "nav"], default="both",
        help="which edge variant to run Leiden on (default: both)",
    )
    args = ap.parse_args()
    source = args.source

    LINKS_DIR.mkdir(parents=True, exist_ok=True)
    all_summary_rows: list[dict] = []
    for name, filename in CORPUS_FILES.items():
        all_summary_rows.extend(process_corpus(name, filename, source))

    summary_path = LINKS_DIR / f"community_sweep_summary.{source}.tsv"
    columns = [
        "corpus", "source", "resolution", "n_nodes", "n_edges", "density",
        "n_isolated", "n_communities", "n_singleton_communities",
        "largest_community_frac", "modularity",
    ]
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("\t".join(columns) + "\n")
        for row in all_summary_rows:
            f.write("\t".join(str(row[c]) for c in columns) + "\n")
    log(f"wrote sweep summary ({len(all_summary_rows):,} rows) -> {summary_path}")


if __name__ == "__main__":
    main()
