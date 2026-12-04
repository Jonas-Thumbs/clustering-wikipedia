"""Link-side preprocessing + community detection for all 5 corpora: turn
each corpus's directed induced-subgraph edges into an undirected graph
(lib/link_graph.py: symmetrized, self-loops dropped, isolated articles
kept as zero-degree vertices) and partition it with Leiden.

--source {both,body,nav} (default: both) selects which edge file to run
on, per split_link_sources.py's three variants of data/derived/links/
{corpus}.edges*.tsv:
  - both: {corpus}.edges.tsv (build_link_graph.py's raw pagelinks-derived
    output -- every rendered link, including template/navbox-contributed
    ones)
  - body: {corpus}.edges.body.tsv (literal wikilinks only, parsed from
    each article's own wikitext)
  - nav:  {corpus}.edges.nav.tsv (both minus body -- template/navbox-
    contributed links, by elimination)
Each source is its own complete, independent run over all 5 corpora;
outputs are named after the source (see below) so running all three never
overwrites another's results, and nothing here merges across sources --
comparing them is a downstream analysis question, not this script's job.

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
  - {corpus}.communities.{source}.tsv: one row per page_id (including
    isolated ones), with degree, betweenness (both resolution-
    independent, so computed once per corpus), and one community_res<R>
    column per swept resolution.
  - community_sweep_summary.{source}.tsv (one file per source, all
    corpora/resolutions): for each (corpus, resolution), modularity,
    community-count, singleton count, largest-community share, and the
    corpus's graph density/isolated-node count -- the latter two are
    resolution-independent but repeated per row so the summary is self-
    contained without a join. Density and isolated-node counts are
    exactly what the project's own risk table calls for reporting under
    "sparse link graphs."

Participation coefficient (the third baseline measure named in the plan,
alongside degree and betweenness) is deliberately NOT computed here: it's
defined relative to a SPECIFIC community partition (how a node's edges
split across communities), so computing it for 7 swept resolutions times
5 corpora would be 35 largely-unused values. It belongs with the
divergence-index step once a single working resolution has actually been
chosen, not in this preprocessing/sweep stage.

No wikitext/API access -- reads only data/processed/*.page_ids.txt and
the already-local data/derived/links/{corpus}.edges*.tsv files (the
"body"/"nav" variants additionally require split_link_sources.py to have
already been run).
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
