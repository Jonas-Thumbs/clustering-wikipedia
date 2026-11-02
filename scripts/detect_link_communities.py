"""Link-side preprocessing + community detection for all 5 corpora: turn
each corpus's directed induced-subgraph edges (data/derived/links/
{corpus}.edges.tsv, from build_link_graph.py) into an undirected graph
(lib/link_graph.py: symmetrized, self-loops dropped, isolated articles
kept as zero-degree vertices) and partition it with Leiden.

This is the link track half of the pipeline (Content Draft, section 4.1):
    E2[Link pipeline] --> H[Body-text link graph, symmetrize]
    H --> I[Leiden communities, resolution sweep]
Agreement scoring against the text-side clusters (NMI/ARI/silhouette) is a
later step once both tracks exist; this script only produces the link
partitions and the graph statistics needed to sanity-check them.

Leiden via leidenalg, RBConfigurationVertexPartition: this is the
resolution-parameterized generalization of Newman-Girvan modularity
(Reichardt & Bornholdt 2006), which is what "resolution sweep" in the
project plan refers to -- at resolution_parameter=1.0 it IS standard
modularity; values below 1 favor fewer/larger communities, values above 1
favor more/smaller ones. n_iterations=-1 runs Leiden to convergence (no
further improving move), which is what gives Leiden its "guaranteed
well-connected communities" property (Traag et al. 2019) -- a fixed small
iteration count would not.

RESOLUTIONS is swept rather than fixed to 1.0 because the right
granularity for comparing against text clusters isn't known yet (that
comparison, and picking a single working resolution, happens in the
agreement-analysis step downstream); this script's job is to generate the
sweep, not to choose a winner from it.

Seeded (SEED below) so Leiden's local-move order, and therefore the exact
partition returned, is reproducible across runs/devices -- Leiden is
deterministic given a seed, but not across different seeds/runs.

Writes, per corpus, to data/derived/links/:
  - {corpus}.communities.tsv: one row per page_id (including isolated
    ones), with degree, betweenness (both resolution-independent, so
    computed once per corpus), and one community_res<R> column per swept
    resolution.
  - community_sweep_summary.tsv (one file, all corpora/resolutions): for
    each (corpus, resolution), modularity, community-count, singleton
    count, largest-community share, and the corpus's graph density /
    isolated-node count -- the latter two are resolution-independent but
    repeated per row so the summary is self-contained without a join.
    Density and isolated-node counts are exactly what the project's own
    risk table calls for reporting under "sparse link graphs."

Participation coefficient (the third baseline measure named in the plan,
alongside degree and betweenness) is deliberately NOT computed here: it's
defined relative to a SPECIFIC community partition (how a node's edges
split across communities), so computing it for 7 swept resolutions times
5 corpora would be 35 largely-unused values. It belongs with the
divergence-index step once a single working resolution has actually been
chosen, not in this preprocessing/sweep stage.

No wikitext/API access -- reads only data/processed/*.page_ids.txt and
data/derived/links/{corpus}.edges.tsv, both already local.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import igraph as ig
import leidenalg as la

sys.path.insert(0, str(Path(__file__).parent / "lib"))
from corpora import CORPUS_FILES  # noqa: E402
from link_graph import build_symmetrized_graph, read_edges_tsv  # noqa: E402

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
LINKS_DIR = Path(__file__).parent.parent / "data" / "derived" / "links"

SEED = 5722  # CS472/572, link-community stage -- arbitrary but fixed

RESOLUTIONS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def res_label(r: float) -> str:
    return f"community_res{r}"


def process_corpus(name: str, filename: str) -> None:
    page_ids = sorted(int(x) for x in (PROCESSED / filename).read_text().split())
    edge_pairs = read_edges_tsv(LINKS_DIR / f"{name}.edges.tsv")
    g = build_symmetrized_graph(page_ids, edge_pairs)

    n_nodes = g.vcount()
    n_edges = g.ecount()
    density = g.density()
    degrees = g.degree()
    n_isolated = sum(1 for d in degrees if d == 0)
    log(
        f"{name}: {n_nodes:,} nodes, {n_edges:,} edges (symmetrized, loop-free), "
        f"density={density:.5f}, {n_isolated:,} isolated nodes"
    )

    log(f"{name}: computing betweenness ({n_nodes:,} nodes)")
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
            f"{name}: resolution={r} -> {len(sizes):,} communities "
            f"({n_singletons:,} singletons), largest={largest_frac:.3f} of graph, "
            f"modularity={modularity:.4f}"
        )

    out_path = LINKS_DIR / f"{name}.communities.tsv"
    columns = ["page_id", "degree", "betweenness"] + [res_label(r) for r in RESOLUTIONS]
    with out_path.open("w", encoding="utf-8") as f:
        f.write("\t".join(columns) + "\n")
        for i, pid in enumerate(page_ids):
            row = [str(pid), str(degrees[i]), repr(betweenness[i])]
            row += [str(partitions[r][i]) for r in RESOLUTIONS]
            f.write("\t".join(row) + "\n")
    log(f"{name}: wrote {n_nodes:,} rows -> {out_path}")

    return summary_rows


def main() -> None:
    LINKS_DIR.mkdir(parents=True, exist_ok=True)
    all_summary_rows: list[dict] = []
    for name, filename in CORPUS_FILES.items():
        all_summary_rows.extend(process_corpus(name, filename))

    summary_path = LINKS_DIR / "community_sweep_summary.tsv"
    columns = [
        "corpus", "resolution", "n_nodes", "n_edges", "density", "n_isolated",
        "n_communities", "n_singleton_communities", "largest_community_frac",
        "modularity",
    ]
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("\t".join(columns) + "\n")
        for row in all_summary_rows:
            f.write("\t".join(str(row[c]) for c in columns) + "\n")
    log(f"wrote sweep summary ({len(all_summary_rows):,} rows) -> {summary_path}")


if __name__ == "__main__":
    main()
