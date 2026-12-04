"""Independent consensus partitions at each corpus's selected resolution, for
the analyses that compare link communities with something else
(consensus_agreement.py and the divergence scripts). Link graphs only. Run
link_community_analysis.py first.

For every corpus and link source (body, both, nav), N_BUILDS consensus
partitions from independent seeds, all at the resolution selected for the BODY
graph, so that changing the source changes nothing else. Build 0 uses the
seeds of link_community_analysis.py, and for body it must equal the partition
stored there.

Writes data/derived/links/{corpus}.consensus_builds.{source}.tsv: page_id and
one community column per build (blank for isolated articles).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from corpora import CORPUS_FILES
from detect_link_communities import EDGE_FILE_SUFFIX, LINKS_DIR, log
from leiden_stability import read_tsv, write_tsv
from link_community_analysis import N_RUNS, SEED, canonical, co_assignment, consensus, leiden, load_graph
from link_robustness import read_consensus, read_selected

N_BUILDS = 5
BUILD_OFFSET = 1_000_000


def build_partition(corpus: str, source: str, resolution: float, build: int) -> list[int]:
    """Consensus labels of the linked articles, in page_id order."""
    _, g, linked = load_graph(corpus, source)
    sub = g.induced_subgraph(linked)
    seed = SEED + build * BUILD_OFFSET
    matrix = co_assignment([leiden(sub, resolution, seed + i) for i in range(N_RUNS)])
    membership, _, converged = consensus(matrix, resolution, seed, N_RUNS)
    log(f"{corpus} [{source}] res={resolution} build {build}: converged={converged}")
    return membership


def builds_path(corpus: str, source: str) -> Path:
    return LINKS_DIR / f"{corpus}.consensus_builds.{source}.tsv"


def selected_resolutions() -> dict[str, float]:
    return {c: float(r["resolution"]) for c, r in read_selected("body").items()}


def read_builds(corpus: str, source: str, page_ids: list[int], linked: list[int]) -> list[list[int]]:
    """The stored builds, as labels of the linked articles."""
    rows = read_tsv(builds_path(corpus, source))
    if [int(r["page_id"]) for r in rows] != page_ids:
        raise ValueError(f"{corpus}: builds table does not match page_ids; rerun consensus_builds.py")
    if [i for i, r in enumerate(rows) if r["build0"] != ""] != linked:
        raise ValueError(f"{corpus} [{source}]: builds table covers other articles; rerun consensus_builds.py")
    return [[int(rows[i][f"build{k}"]) for i in linked] for k in range(N_BUILDS)]


def link_partitions(
    corpus: str, source: str, page_ids: list[int], linked: list[int], resolution: float | None = None
) -> list[list[int]]:
    """The consensus partitions standing for a setting: all builds at the
    selected resolution (resolution None or equal to it), otherwise the one
    stored consensus partition, which exists for body links only."""
    if resolution is None or resolution == selected_resolutions()[corpus]:
        return read_builds(corpus, source, page_ids, linked)
    if source != "body":
        raise ValueError("away from the selected resolution only body links have a consensus partition")
    return [read_consensus(corpus, source, resolution, page_ids, linked)]


def main() -> None:
    chosen = selected_resolutions()
    # large corpora first so the workers finish together
    corpora = [c for c in reversed(list(CORPUS_FILES)) if c in chosen]
    jobs = [(c, s, chosen[c], k) for c in corpora for s in EDGE_FILE_SUFFIX for k in range(N_BUILDS)]
    with ProcessPoolExecutor() as pool:
        built = dict(zip(jobs, pool.map(build_partition, *zip(*jobs))))

    for corpus in CORPUS_FILES:
        for source in EDGE_FILE_SUFFIX:
            page_ids, _, linked = load_graph(corpus, source)
            mine = [built[corpus, source, chosen[corpus], k] for k in range(N_BUILDS)]
            if source == "body":
                stored = read_consensus(corpus, source, chosen[corpus], page_ids, linked)
                if canonical(mine[0]) != canonical(stored):
                    raise ValueError(f"{corpus}: rebuilt consensus differs from the stored one; "
                                     "rerun link_community_analysis.py")
            position = {v: p for p, v in enumerate(linked)}
            write_tsv(builds_path(corpus, source), ["page_id", *(f"build{k}" for k in range(N_BUILDS))], [
                {"page_id": pid,
                 **{f"build{k}": mine[k][position[i]] if i in position else "" for k in range(N_BUILDS)}}
                for i, pid in enumerate(page_ids)
            ])
    log(f"wrote consensus builds -> {LINKS_DIR}")


if __name__ == "__main__":
    main()
