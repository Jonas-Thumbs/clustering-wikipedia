"""Agreement between the text clusters and the consensus link partitions.

The same measures and evaluation sets as compare_partitions.py, but the link
side is one consensus partition per setting instead of 20 single Leiden runs.
The text clusters are read as they are. Run link_community_analysis.py first.

Link partitions scored:
  - body, every resolution: the stored consensus partitions
  - body, both, nav at the body graph's selected resolution: N_BUILDS
    consensus partitions from independent seeds. Build 0 uses the seeds of
    link_community_analysis.py, and for body it must equal the stored one.
    Holding the resolution fixed means only the link source changes.

Columns per measure: the plain name is the score of build 0, which is the
stored partition; _mean, _build_sd, _min and _max summarize all builds (where
there is only one, _mean equals the score and the rest are blank). Quote
_mean: any build is as good as another, and build 0 can sit at one end.

Two kinds of uncertainty, which answer different questions:
  - _build_sd, _min, _max: spread between consensus builds (link-side seed)
  - _se: standard error from which articles happen to be scored, by the
    delete-half jackknife: the standard deviation of the score over
    N_SUBSAMPLES random halves of the corpus, both partitions held fixed.
    It does not cover refitting either partition, and it treats articles as
    independent although they are linked, so read it as a lower bound.

Writes to data/derived/agreement/:
  - consensus_agreement.tsv          corpus x source x resolution x text
                                     method x evaluation set
  - consensus_agreement_summary.tsv  averaged over the four text methods, with
                                     the earlier mean over single Leiden runs
                                     (agreement_summary.tsv) alongside
  - consensus_agreement_pairs.tsv    differences between corpora in AMI
                                     (_mean; body, selected resolution): normal
                                     approximation, each corpus's variance being
                                     _se^2 + _build_sd^2; Benjamini-Hochberg q
                                     over the pairs of an evaluation set
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, norm

sys.path.insert(0, str(Path(__file__).parent / "lib"))
from corpora import CORPUS_FILES
from compare_partitions import (
    CLUSTERS_DIR, EVAL_SETS, HDBSCAN_METHODS, KEY_COLUMNS, MEASURES, NOISE, OUT_DIR,
    SOURCES, TEXT_METHODS, read_text_clusters, write_tsv,
)
from detect_link_communities import RESOLUTIONS, log
from leiden_stability import read_tsv
from link_community_analysis import (
    N_RUNS, SEED as BUILD_SEED, canonical, co_assignment, consensus, leiden, load_graph,
)
from link_robustness import read_consensus, read_selected

SEED = 5729
N_BUILDS = 5
BUILD_OFFSET = 1_000_000
N_SUBSAMPLES = 200
# Vital Level 4 is sampled from a list that contains Level 3 (154 shared)
OVERLAPPING = {("vital_level_3", "vital_level_4")}

STATS = ["", "_mean", "_se", "_build_sd", "_min", "_max"]
SCORE_COLUMNS = [f"{m}{s}" for m in MEASURES for s in STATS]
COLUMNS = [
    *KEY_COLUMNS, "selected", "n_total", "n_scored", "coverage", "n_text_clusters",
    "n_link_communities", "n_builds", *SCORE_COLUMNS,
]
SUMMARY_COLUMNS = [
    "corpus", "source", "resolution", "eval_set", "selected", "n_builds",
    *SCORE_COLUMNS, *[f"{m}_single_runs" for m in MEASURES],
]


def build_partition(corpus: str, source: str, resolution: float, build: int) -> list[int]:
    """Consensus labels of the linked articles, in page_id order."""
    _, g, linked = load_graph(corpus, source)
    sub = g.induced_subgraph(linked)
    seed = BUILD_SEED + build * BUILD_OFFSET
    matrix = co_assignment([leiden(sub, resolution, seed + i) for i in range(N_RUNS)])
    membership, _, converged = consensus(matrix, resolution, seed, N_RUNS)
    log(f"{corpus} [{source}] res={resolution} build {build}: converged={converged}")
    return membership


def _measure(a: np.ndarray, b: np.ndarray) -> list[float]:
    """The measures in MEASURES order; NaN if either side has one group."""
    if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return [np.nan] * len(MEASURES)
    return [float(f(a, b)) for f in MEASURES.values()]


def _cells(full: np.ndarray, half: np.ndarray) -> dict[str, str]:
    """full: builds x measures; half: subsamples x measures."""
    out = {}
    for k, m in enumerate(MEASURES):
        builds = full[:, k]
        draws = half[~np.isnan(half[:, k]), k]
        several = len(builds) > 1 and not np.isnan(builds).any()
        values = {
            "": builds[0],
            "_mean": builds.mean(),
            "_build_sd": builds.std(ddof=1) if several else np.nan,
            "_se": draws.std(ddof=1) if len(draws) > 1 and not np.isnan(builds[0]) else np.nan,
            "_min": builds.min() if several else np.nan,
            "_max": builds.max() if several else np.nan,
        }
        out.update({f"{m}{s}": "" if np.isnan(v) else f"{v:.4f}" for s, v in values.items()})
    return out


def score_partitions(
    text: np.ndarray, linked: np.ndarray, partitions: list[np.ndarray], halves: np.ndarray
) -> tuple[list[dict], list[dict]]:
    """text: methods x articles, in TEXT_METHODS order. linked: bool per
    article. partitions: one link labelling of all articles per build (values
    on unlinked articles are ignored). halves: subsamples x articles, bool.
    Returns (rows per method and evaluation set, rows averaged over methods).
    Scores and standard errors are those of the first build."""
    rows, summary = [], []
    clustered = np.all([text[TEXT_METHODS.index(m)] != NOISE for m in HDBSCAN_METHODS], axis=0)
    for eval_set in EVAL_SETS:
        full = np.empty((len(partitions), len(TEXT_METHODS), len(MEASURES)))
        half = np.empty((len(halves), len(TEXT_METHODS), len(MEASURES)))
        for j, method in enumerate(TEXT_METHODS):
            mask = linked & (clustered if eval_set == "common" else text[j] != NOISE)
            for b, partition in enumerate(partitions):
                full[b, j] = _measure(text[j][mask], partition[mask])
            for d, chosen in enumerate(halves):
                both = mask & chosen
                half[d, j] = _measure(text[j][both], partitions[0][both])
            rows.append({
                "text_method": method, "eval_set": eval_set, "n_total": len(linked),
                "n_scored": int(mask.sum()), "coverage": f"{mask.mean():.4f}",
                "n_text_clusters": len(np.unique(text[j][mask])),
                "n_link_communities": len(np.unique(partitions[0][mask])),
                "n_builds": len(partitions), **_cells(full[:, j], half[:, j]),
            })
        # average the methods within each build and half first, so that the
        # spread accounts for the methods being scored on shared articles
        summary.append({
            "eval_set": eval_set, "n_builds": len(partitions),
            **_cells(full.mean(axis=1), half.mean(axis=1)),
        })
    return rows, summary


def score_job(
    corpus: str, source: str, resolution: float, selected: bool, memberships: list[list[int]]
) -> tuple[list[dict], list[dict]]:
    page_ids, _, linked_index = load_graph(corpus, source)
    clusters = read_text_clusters(CLUSTERS_DIR / f"{corpus}_clusters.csv")
    if set(clusters) != set(page_ids):
        raise ValueError(f"{corpus}: text and link sides cover different articles")
    text = np.array([[clusters[p][m] for p in page_ids] for m in TEXT_METHODS])
    linked = np.zeros(len(page_ids), dtype=bool)
    linked[linked_index] = True
    partitions = []
    for membership in memberships:
        labels = np.full(len(page_ids), NOISE)
        labels[linked_index] = membership
        partitions.append(labels)

    # the same halves for every source and resolution of a corpus
    rng = np.random.default_rng([SEED, list(CORPUS_FILES).index(corpus)])
    halves = np.zeros((N_SUBSAMPLES, len(page_ids)), dtype=bool)
    for row in halves:
        row[rng.permutation(len(page_ids))[: len(page_ids) // 2]] = True

    rows, summary = score_partitions(text, linked, partitions, halves)
    key = {"corpus": corpus, "source": source, "resolution": resolution, "selected": int(selected)}
    return [{**key, **r} for r in rows], [{**key, **r} for r in summary]


def compare_corpora(summary: list[dict], selected: dict[str, float]) -> list[dict]:
    out = []
    for eval_set in EVAL_SETS:
        mine = {
            r["corpus"]: (
                float(r["ami_mean"]), float(np.hypot(float(r["ami_se"]), float(r["ami_build_sd"] or 0)))
            )
            for r in summary
            if r["source"] == "body" and r["eval_set"] == eval_set
            and r["resolution"] == selected[r["corpus"]]
        }
        pairs = list(combinations(sorted(mine, key=lambda c: -mine[c][0]), 2))
        differences = np.array([mine[a][0] - mine[b][0] for a, b in pairs])
        errors = np.array([np.hypot(mine[a][1], mine[b][1]) for a, b in pairs])
        p = 2 * norm.sf(np.abs(differences) / errors)
        q = false_discovery_control(p)
        for (a, b), d, se, pv, qv in zip(pairs, differences, errors, p, q):
            out.append({
                "eval_set": eval_set, "higher": a, "lower": b,
                "difference": f"{d:.4f}", "se": f"{se:.4f}", "p": f"{pv:.2g}", "q": f"{qv:.2g}",
                "share_articles": int(tuple(sorted((a, b))) in OVERLAPPING),
            })
    return out


def main() -> None:
    chosen = {c: float(r["resolution"]) for c, r in read_selected("body").items()}
    # large corpora first so the workers finish together
    corpora = [c for c in reversed(list(CORPUS_FILES)) if c in chosen]

    with ProcessPoolExecutor() as pool:
        builds = [(c, s, chosen[c], k) for c in corpora for s in SOURCES for k in range(N_BUILDS)]
        built = dict(zip(builds, pool.map(build_partition, *zip(*builds))))

        jobs = []
        for corpus in CORPUS_FILES:
            page_ids, _, linked = load_graph(corpus, "body")
            for r in RESOLUTIONS:
                stored = read_consensus(corpus, "body", r, page_ids, linked)
                if r != chosen[corpus]:
                    jobs.append((corpus, "body", r, False, [stored]))
                    continue
                mine = [built[corpus, "body", r, k] for k in range(N_BUILDS)]
                if canonical(mine[0]) != canonical(stored):
                    raise ValueError(f"{corpus}: rebuilt consensus differs from the stored one; "
                                     "rerun link_community_analysis.py")
                jobs.append((corpus, "body", r, True, mine))
            for source in SOURCES:
                if source != "body":
                    r = chosen[corpus]
                    jobs.append((corpus, source, r, True,
                                 [built[corpus, source, r, k] for k in range(N_BUILDS)]))
        log(f"scoring {len(jobs)} settings")
        results = list(pool.map(score_job, *zip(*jobs)))

    rows = [r for result in results for r in result[0]]
    summary = [r for result in results for r in result[1]]

    earlier = {
        (r["corpus"], r["source"], float(r["resolution"]), r["eval_set"]): r
        for r in read_tsv(OUT_DIR / "agreement_summary.tsv")
    }
    for r in summary:
        before = earlier[r["corpus"], r["source"], r["resolution"], r["eval_set"]]
        r.update({f"{m}_single_runs": before[m] for m in MEASURES})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_tsv(OUT_DIR / "consensus_agreement.tsv", COLUMNS, rows)
    write_tsv(OUT_DIR / "consensus_agreement_summary.tsv", SUMMARY_COLUMNS, summary)
    pairs = compare_corpora(summary, chosen)
    write_tsv(OUT_DIR / "consensus_agreement_pairs.tsv", list(pairs[0]), pairs)


if __name__ == "__main__":
    main()
