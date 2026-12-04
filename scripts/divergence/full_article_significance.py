"""The per-article significance test of divergence_statistics.py with
Sentence-BERT vectors of the whole article, to separate the effect of the text
model from the effect of how much of the article it reads.

Four representations are then compared: SBERT on title and lead (the primary
one), SBERT on the full article, TF-IDF/SVD on the full text and TF-IDF/SVD on
title and lead. Test, link graph (body) and correction are those of
divergence_statistics.py, and the factors are the ones it stored.

The full-article vectors are the full.minilm set of methods/method_features.py:
the article in pieces of 180 words, at most 40, averaged by length, so longer
articles are cut off (mostly in the Vital corpora), and the model drops the end
of a piece that exceeds its token limit. Run that script and
divergence_statistics.py first.

Writes to data/derived/divergence/:
  {corpus}.full_article.tsv    per linked article: statistic, p, q
  full_article_summary.tsv     per corpus: significant articles per
                               representation, their overlap, and the rank
                               correlations of the statistic
  full_article_regression.tsv  the factor regression for SBERT on full text
  full_article_groups.tsv      participation of the significant articles
                               against degree-matched others, per
                               representation
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links", "methods")]
from corpora import CORPUS_FILES
from divergence_index import OUT_DIR, read_tsv, write_tsv
from divergence_sensitivity import Corpus, neighbor_percentiles
from divergence_statistics import (
    ALPHA, FACTORS, LIST_PREFIXES, SEED, degree_strata, matched_permutation, percentile_p,
    rank_regression,
)
from method_features import FEATURES_DIR, page_ids

# column suffixes of {corpus}.article_stats.tsv
STORED = {"sbert": "", "svd": "_svd", "svd_lead": "_svd_lead"}
REPRESENTATIONS = ["sbert", "sbert_full", "svd", "svd_lead"]


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of two sets of articles given as boolean masks; NaN if both are empty."""
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else np.nan


def analyse(name: str, rng: np.random.Generator) -> tuple[dict, list[dict], list[dict]]:
    corpus = Corpus(name)
    body = corpus.setting()
    ids, neighbors = body["ids"], body["neighbors"]
    stored = read_tsv(OUT_DIR / f"{name}.article_stats.tsv")
    if set(stored) != set(ids):
        raise ValueError(f"{name}: article_stats covers other articles; rerun divergence_statistics.py")

    statistic, significant = {}, {}
    # one row per article of the corpus, in sorted page_id order
    row_of = {p: n for n, p in enumerate(page_ids(name))}
    vectors = np.load(FEATURES_DIR / f"{name}.full.minilm.npy")[[row_of[i] for i in ids]]
    observed, p = percentile_p(neighbor_percentiles(neighbors, vectors @ vectors.T))
    q = false_discovery_control(p, method="bh")
    statistic["sbert_full"], significant["sbert_full"] = observed, q <= ALPHA
    for label, suffix in STORED.items():
        statistic[label] = np.array([float(stored[i][f"ndi_percentile{suffix}"]) for i in ids])
        significant[label] = np.array([stored[i][f"significant{suffix}"] == "1" for i in ids])

    titles = [stored[i]["title"] for i in ids]
    lists = np.array([t.startswith(LIST_PREFIXES) for t in titles])
    k = np.array([len(x) for x in neighbors])
    row = {"corpus": name, "n_tested": len(ids), "list_pages": int(lists.sum())}
    for label in REPRESENTATIONS:
        row[f"significant_{label}"] = int(significant[label].sum())
        row[f"list_pages_significant_{label}"] = int((lists & significant[label]).sum())
    for other in ("sbert", "svd", "svd_lead"):
        row[f"jaccard_full_{other}"] = f"{jaccard(significant['sbert_full'], significant[other]):.3f}"
        row[f"spearman_full_{other}"] = f"{spearmanr(observed, statistic[other]).statistic:.3f}"
    row["spearman_sbert_svd_lead"] = f"{spearmanr(statistic['sbert'], statistic['svd_lead']).statistic:.3f}"
    row["significant_all_four"] = int(np.all([significant[r] for r in REPRESENTATIONS], axis=0).sum())
    row["significant_lead_sbert_kept_by_full"] = int((significant["sbert"] & significant["sbert_full"]).sum())

    X = np.array([[float(stored[i][f]) for f in FACTORS] for i in ids])
    write_tsv(OUT_DIR / f"{name}.full_article.tsv", [
        {"page_id": i, "title": titles[n], "degree": int(k[n]),
         "ndi_percentile_sbert_full": f"{observed[n]:.4f}", "p": f"{p[n]:.6g}", "q": f"{q[n]:.6g}",
         "significant_sbert_full": int(significant["sbert_full"][n]),
         **{f"significant_{label}": int(significant[label][n]) for label in STORED}}
        for n, i in sorted(enumerate(ids), key=lambda pair: (q[pair[0]], -observed[pair[0]]))
    ])
    coef, low, high, r2 = rank_regression(observed, X, rng)
    regression = [
        {"corpus": name, "text_vectors": "sbert_full", "factor": f, "coefficient": f"{coef[j]:.3f}",
         "ci_low": f"{low[j]:.3f}", "ci_high": f"{high[j]:.3f}",
         "excludes_zero": int(low[j] > 0 or high[j] < 0), "r2": f"{r2:.3f}", "n": len(ids)}
        for j, f in enumerate(FACTORS)
    ]

    participation = X[:, FACTORS.index("participation")]
    strata = degree_strata(k)
    groups = []
    for label in REPRESENTATIONS:
        flagged = significant[label]
        if not 0 < flagged.sum() < len(ids):
            continue
        expected, p_matched = matched_permutation(participation, flagged, strata, rng)
        groups.append({
            "corpus": name, "text_vectors": label, "n_significant": int(flagged.sum()),
            "participation_significant": f"{participation[flagged].mean():.4f}",
            "participation_degree_matched": f"{expected:.4f}", "p_matched": p_matched,
        })
    return row, regression, groups


def main() -> None:
    rng = np.random.default_rng(SEED)
    summary, regression, groups = [], [], []
    for name in CORPUS_FILES:
        row, mine, tests = analyse(name, rng)
        summary.append(row)
        regression += mine
        groups += tests
    # corrected over all rows of the table: corpora and representations
    for row, q in zip(groups, false_discovery_control([r["p_matched"] for r in groups])):
        row["p_matched"], row["q_matched"] = f"{row['p_matched']:.3g}", f"{q:.3g}"
    write_tsv(OUT_DIR / "full_article_summary.tsv", summary)
    write_tsv(OUT_DIR / "full_article_regression.tsv", regression)
    write_tsv(OUT_DIR / "full_article_groups.tsv", groups)


if __name__ == "__main__":
    main()
