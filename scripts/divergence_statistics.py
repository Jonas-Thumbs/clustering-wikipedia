"""Statistical analysis of text-link divergence: which articles diverge more
than chance allows, and which measured properties go with it. The project's
typology of divergence is built from these tests, not from hand
classification. Runs on all five corpora, body links.

1. Significance per article. The statistic is ndi_percentile: the mean, over
   an article's links, of the share of other articles that are textually
   closer than the linked one. Null hypothesis: the article's k links are a
   random draw from all links of its corpus, i.e. they are as textually close
   as a typical link there. Exact one-sided p-value, then Benjamini-
   Hochberg false discovery rate control across all linked articles of the
   corpus. No degree cutoff is needed: few links simply give little evidence.
   Run with three text representations, to separate the method from the
   text it reads:
     sbert     SBERT on title + lead section (the primary one)
     svd       TF-IDF/SVD on the full text
     svd_lead  TF-IDF/SVD on title + lead section

   Limits: links are not independent of each other, and the pool of "typical
   links" is weighted towards high-degree articles.

2. Factors, each a measurable stand-in for a kind of divergence:
     bridge      participation, within-community degree z (Guimera & Amaral)
     hub         degree, betweenness, list page
     template    nav_share: share of the article's links that are navbox-only
     ambiguity   leiden_ambiguity (community changes across seeds),
                 text_silhouette (SBERT, k-means cluster; low = ambiguous)
     size        text length
   They are related to divergence by (a) a multiple regression on ranks with
   bootstrap confidence intervals and (b) comparisons of the significantly
   divergent articles with the rest. Articles with more links are easier to
   find significant, so the comparison that counts is the degree-matched one
   (p_matched, q_matched): a permutation test that shuffles the "significant"
   label only among articles of similar degree. The unmatched Mann-Whitney
   p-value is kept for reference.

3. Roles. Each article gets the Guimera & Amaral (2005) cartographic role
   (from within-community z and participation) that it holds in most Leiden
   seeds; Fisher exact tests, and the same degree-matched permutation test,
   ask which roles are over-represented among the significantly divergent
   articles.

Writes to data/derived/divergence/:
  {corpus}.article_stats.tsv     per linked article: statistic, p, q, factors
  significance_summary.tsv       counts of significant articles per corpus
  factor_regression.tsv          standardized rank coefficients with 95% CI
  factor_groups.tsv              divergent against the rest, per factor
  role_enrichment.tsv            per role: odds ratio and q-value
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import false_discovery_control, fisher_exact, mannwhitneyu, rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_samples

sys.path.insert(0, str(Path(__file__).parent / "lib"))
from corpora import CORPUS_FILES
from link_graph import build_symmetrized_graph, read_edges_tsv
from divergence_index import DERIVED, EDGE_FILE_SUFFIX, OUT_DIR, read_tsv, write_tsv
from divergence_sensitivity import Corpus, neighbor_percentiles

ALPHA = 0.05
RESOLUTION = "1.0"
N_BOOTSTRAP = 2_000
N_PERMUTATIONS = 20_000
N_STRATA = 50  # degree bins for the matched permutation tests
SEED = 5725
LIST_PREFIXES = ("List of", "Lists of", "Index of", "Timeline of", "Outline of")

FACTORS = [
    "log_degree", "log_betweenness", "participation", "within_z", "list_page",
    "nav_share", "leiden_ambiguity", "text_silhouette", "log_length",
]
HUB_Z = 2.5
ROLES = {
    "R1": "ultra-peripheral", "R2": "peripheral", "R3": "connector", "R4": "kinless",
    "R5": "provincial hub", "R6": "connector hub", "R7": "kinless hub",
}


def exact_sum_p(pool: np.ndarray, totals: np.ndarray, k: np.ndarray) -> np.ndarray:
    """P(sum of k[i] values drawn with replacement from pool >= totals[i]),
    for non-negative integers, by repeated convolution of the pool's
    distribution. Exact up to floating point, so no simulation noise."""
    step = np.bincount(pool) / len(pool)
    wanted: dict[int, list[int]] = {}
    for i, size in enumerate(k):
        wanted.setdefault(int(size), []).append(i)
    p = np.ones(len(totals))
    dist, offset = np.ones(1), 0  # distribution of the sum of 0 values
    for size in range(1, max(wanted) + 1):
        dist = np.clip(fftconvolve(dist, step), 0.0, None)
        # drop negligible tails so the array stays near the spread of the sum
        keep = np.flatnonzero(dist > 1e-18)
        offset += int(keep[0])
        dist = dist[keep[0]:keep[-1] + 1]
        if size in wanted:
            tail = np.cumsum(dist[::-1])[::-1]
            for i in wanted[size]:
                at = int(totals[i]) - offset
                p[i] = 1.0 if at <= 0 else tail[at] if at < len(tail) else 0.0
    return np.clip(p, 1e-15, 1.0)


def percentile_p(per_link: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(observed ndi_percentile, one-sided p) from neighbor_percentiles()
    output. Each value is a rank divided by (number of articles - 2)."""
    scale = len(per_link) - 2
    ranks = [np.rint(v * scale).astype(np.int64) for v in per_link]
    k = np.array([len(r) for r in ranks])
    totals = np.array([r.sum() for r in ranks])
    return totals / (k * scale), exact_sum_p(np.concatenate(ranks), totals, k)


def within_community_z(neighbors: list[list[int]], membership: list[int]) -> np.ndarray:
    """z-score of each node's links inside its own community, relative to the
    other members (0 when the community has no spread)."""
    m = np.asarray(membership)
    inside = np.array([sum(m[j] == m[i] for j in linked) for i, linked in enumerate(neighbors)], dtype=float)
    z = np.zeros(len(m))
    for community in np.unique(m):
        members = m == community
        spread = inside[members].std()
        if spread > 0:
            z[members] = (inside[members] - inside[members].mean()) / spread
    return z


def participation(neighbors: list[list[int]], membership: list[int]) -> np.ndarray:
    out = np.zeros(len(neighbors))
    for i, linked in enumerate(neighbors):
        counts = Counter(membership[j] for j in linked)
        out[i] = 1.0 - sum((c / len(linked)) ** 2 for c in counts.values())
    return out


def role(z: float, p: float) -> str:
    """Guimera & Amaral (2005) thresholds."""
    if z < HUB_Z:
        return "R1" if p <= 0.05 else "R2" if p <= 0.625 else "R3" if p <= 0.80 else "R4"
    return "R5" if p <= 0.30 else "R6" if p <= 0.75 else "R7"


def community_ambiguity(partitions: list[list[int]]) -> np.ndarray:
    """0 if an article has exactly the same co-members in every partition,
    rising towards 1 as its company changes between seeds. With C the share
    of partitions putting two articles together: 1 - sum(C^2) / sum(C)."""
    n = len(partitions[0])
    together = np.zeros((n, n))
    for membership in partitions:
        m = np.asarray(membership)
        together += m[:, None] == m[None, :]
    together /= len(partitions)
    np.fill_diagonal(together, 0.0)
    total = together.sum(axis=1)
    squares = (together ** 2).sum(axis=1)
    return np.where(total > 0, 1.0 - squares / np.where(total > 0, total, 1.0), 0.0)


def degree_strata(k: np.ndarray, n_strata: int = N_STRATA) -> np.ndarray:
    """Equal-sized bins of articles in order of degree."""
    return (rankdata(k, method="ordinal").astype(int) - 1) * n_strata // len(k)


def matched_permutation(
    values: np.ndarray, flagged: np.ndarray, strata: np.ndarray, rng: np.random.Generator,
    n_permutations: int = N_PERMUTATIONS,
) -> tuple[float, float]:
    """(expected, two-sided p) for the mean of values over flagged articles,
    against flags shuffled only within each stratum."""
    observed = values[flagged].sum()
    null = np.zeros(n_permutations)
    expected = 0.0
    for stratum in np.unique(strata):
        members = np.flatnonzero(strata == stratum)
        m = int(flagged[members].sum())
        if m == 0:
            continue
        expected += m * values[members].mean()
        picks = np.argpartition(rng.random((n_permutations, len(members))), m - 1, axis=1)[:, :m]
        null += values[members][picks].sum(axis=1)
    extreme = np.abs(null - expected) >= abs(observed - expected) - 1e-9
    return expected / flagged.sum(), (1 + int(extreme.sum())) / (1 + n_permutations)


def lead_svd_vectors(records: list[dict]) -> np.ndarray:
    """TF-IDF/SVD with extract_svd.py's settings, on the title + lead text
    that SBERT reads, instead of the full text."""
    texts = [f"{r['title']}. {r['lead_text']}" for r in records]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.6, sublinear_tf=True)
    vectors = TruncatedSVD(100, random_state=42).fit_transform(tfidf.fit_transform(texts))
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def standardized_ranks(x: np.ndarray) -> np.ndarray:
    r = rankdata(x)
    spread = r.std()
    return (r - r.mean()) / spread if spread > 0 else np.zeros(len(r))


def rank_regression(y: np.ndarray, X: np.ndarray, rng: np.random.Generator):
    """(coefficients, low, high, R^2) of standardized rank y on standardized
    rank columns of X, with percentile bootstrap 95% intervals."""
    def fit(rows):
        design = np.column_stack(
            [np.ones(len(rows))] + [standardized_ranks(X[rows, j]) for j in range(X.shape[1])]
        )
        target = standardized_ranks(y[rows])
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ coef
        return coef[1:], 1.0 - (residual ** 2).sum() / (target ** 2).sum()

    everything = np.arange(len(y))
    coef, r2 = fit(everything)
    samples = np.array([fit(rng.integers(0, len(y), len(y)))[0] for _ in range(N_BOOTSTRAP)])
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return coef, low, high, r2


def adjust(rows: list[dict]) -> None:
    """Benjamini-Hochberg q-values for p and p_matched across these rows."""
    for p, q in (("p", "q"), ("p_matched", "q_matched")):
        for row, adjusted in zip(rows, false_discovery_control([r[p] for r in rows])):
            row[p], row[q] = f"{row[p]:.3g}", f"{adjusted:.3g}"


def analyse(name: str, rng: np.random.Generator) -> dict[str, list[dict]]:
    corpus = Corpus(name)
    base = corpus.setting()
    svd = corpus.setting(representation="svd100")
    ids, neighbors = base["ids"], base["neighbors"]
    k = np.array([len(x) for x in neighbors])

    with (DERIVED / "cleaned" / f"{name}.cleaned.jsonl").open("r", encoding="utf-8") as f:
        records = {r["page_id"]: r for r in map(json.loads, f)}
    lead = lead_svd_vectors(list(records.values()))
    lead_row = {i: n for n, i in enumerate(records)}
    lead = lead[[lead_row[i] for i in ids]]

    tests = {}
    similarities = {"sbert": base["similarity"], "svd": svd["similarity"], "svd_lead": lead @ lead.T}
    for label, similarity in similarities.items():
        per_link = neighbor_percentiles(neighbors, similarity)
        observed, p = percentile_p(per_link)
        tests[label] = (observed, p, false_discovery_control(p, method="bh"))
    observed, p, q = tests["sbert"]
    significant = q <= ALPHA
    significant_svd = tests["svd"][2] <= ALPHA
    significant_lead = tests["svd_lead"][2] <= ALPHA

    columns = [c for c in next(iter(base["seeds"].values())) if c.startswith(f"res{RESOLUTION}_seed")]
    partitions = [[int(base["seeds"][i][c]) for i in ids] for c in columns]
    zs = np.array([within_community_z(neighbors, m) for m in partitions])
    ps = np.array([participation(neighbors, m) for m in partitions])
    roles = [
        Counter(role(zs[s, i], ps[s, i]) for s in range(len(partitions))).most_common(1)[0][0]
        for i in range(len(ids))
    ]

    both = build_symmetrized_graph(
        corpus.page_ids, read_edges_tsv(DERIVED / "links" / f"{name}.edges{EDGE_FILE_SUFFIX['both']}.tsv")
    )
    both_degree = dict(zip(corpus.page_ids, both.degree()))
    metrics = read_tsv(DERIVED / "links" / f"{name}.node_metrics.body.tsv")
    vectors = np.load(DERIVED / "features" / f"{name}_sbert.npy")[[corpus.row[i] for i in ids]]
    titles = [corpus.titles[corpus.row[i]] for i in ids]

    factors = {
        "log_degree": np.log(k),
        "log_betweenness": np.log1p([float(metrics[i]["betweenness"]) for i in ids]),
        "participation": ps.mean(axis=0),
        "within_z": zs.mean(axis=0),
        "list_page": np.array([t.startswith(LIST_PREFIXES) for t in titles], dtype=float),
        # body links are a subset of all rendered links, so this is in [0, 1]
        "nav_share": np.array([1.0 - len(x) / both_degree[i] for i, x in zip(ids, neighbors)]),
        "leiden_ambiguity": community_ambiguity(partitions),
        "text_silhouette": silhouette_samples(vectors, base["text"], metric="cosine"),
        "log_length": np.log1p([records[i]["full_chars"] for i in ids]),
    }

    write_tsv(OUT_DIR / f"{name}.article_stats.tsv", [
        {"page_id": i, "title": titles[n], "degree": int(k[n]),
         "ndi_percentile": f"{observed[n]:.4f}", "p": f"{p[n]:.6g}", "q": f"{q[n]:.6g}",
         "significant": int(significant[n]),
         "ndi_percentile_svd": f"{tests['svd'][0][n]:.4f}", "q_svd": f"{tests['svd'][2][n]:.6g}",
         "significant_svd": int(significant_svd[n]),
         "ndi_percentile_svd_lead": f"{tests['svd_lead'][0][n]:.4f}",
         "q_svd_lead": f"{tests['svd_lead'][2][n]:.6g}",
         "significant_svd_lead": int(significant_lead[n]), "role": roles[n],
         **{f: f"{factors[f][n]:.6g}" for f in FACTORS}}
        for n, i in sorted(enumerate(ids), key=lambda pair: (q[pair[0]], -observed[pair[0]]))
    ])

    n_sig, n_svd = int(significant.sum()), int(significant_svd.sum())
    n_both = int((significant & significant_svd).sum())
    out: dict[str, list[dict]] = {"summary": [{
        "corpus": name, "n_tested": len(ids), "significant_sbert": n_sig,
        "significant_svd": n_svd, "significant_svd_lead": int(significant_lead.sum()),
        "significant_both": n_both,
        "both_expected_if_unrelated": f"{n_sig * n_svd / len(ids):.1f}",
        "min_degree_among_significant": int(k[significant].min()) if n_sig else "",
        "list_pages": int(factors["list_page"].sum()),
        **{f"list_pages_significant_{label}": int((factors["list_page"].astype(bool) & flags).sum())
           for label, flags in (("sbert", significant), ("svd", significant_svd),
                                ("svd_lead", significant_lead))},
    }], "regression": [], "groups": [], "roles": []}

    X = np.column_stack([factors[f] for f in FACTORS])
    strata = degree_strata(k)
    for label in similarities:
        coef, low, high, r2 = rank_regression(tests[label][0], X, rng)
        out["regression"] += [
            {"corpus": name, "text_vectors": label, "factor": f, "coefficient": f"{coef[j]:.3f}",
             "ci_low": f"{low[j]:.3f}", "ci_high": f"{high[j]:.3f}",
             "excludes_zero": int(low[j] > 0 or high[j] < 0), "r2": f"{r2:.3f}", "n": len(ids)}
            for j, f in enumerate(FACTORS)
        ]

    if 0 < n_sig < len(ids):
        group_rows = []
        for f in FACTORS:
            a, b = factors[f][significant], factors[f][~significant]
            test = mannwhitneyu(a, b, alternative="two-sided")
            expected, p_matched = matched_permutation(factors[f], significant, strata, rng)
            group_rows.append({
                "corpus": name, "factor": f, "n_divergent": n_sig, "n_rest": len(ids) - n_sig,
                "median_divergent": f"{np.median(a):.4g}", "median_rest": f"{np.median(b):.4g}",
                "mean_divergent": f"{a.mean():.4g}", "mean_rest": f"{b.mean():.4g}",
                # +1: every divergent article above every other one
                "rank_biserial": f"{2 * test.statistic / (len(a) * len(b)) - 1:.3f}",
                # a factor with one value everywhere (no list pages) has no test
                "p": test.pvalue if np.ptp(factors[f]) > 0 else 1.0,
                "mean_degree_matched": f"{expected:.4g}", "p_matched": p_matched,
            })
        adjust(group_rows)
        out["groups"] = group_rows

        role_rows = []
        for code, label in ROLES.items():
            in_role = np.array([r == code for r in roles])
            if not in_role.any():
                continue
            table = [[int((significant & in_role).sum()), int((significant & ~in_role).sum())],
                     [int((~significant & in_role).sum()), int((~significant & ~in_role).sum())]]
            test = fisher_exact(table)
            expected, p_matched = matched_permutation(in_role.astype(float), significant, strata, rng)
            role_rows.append({
                "corpus": name, "role": code, "label": label, "n_role": int(in_role.sum()),
                "divergent_in_role": table[0][0], "share_of_role": f"{table[0][0] / in_role.sum():.3f}",
                "share_overall": f"{n_sig / len(ids):.3f}",
                "odds_ratio": f"{test.statistic:.2f}", "p": test.pvalue,
                "share_degree_matched": f"{expected:.3f}", "p_matched": p_matched,
            })
        adjust(role_rows)
        out["roles"] = role_rows
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    collected: dict[str, list[dict]] = {"summary": [], "regression": [], "groups": [], "roles": []}
    for name in CORPUS_FILES:
        for key, rows in analyse(name, rng).items():
            collected[key].extend(rows)
    for key, filename in [
        ("summary", "significance_summary.tsv"), ("regression", "factor_regression.tsv"),
        ("groups", "factor_groups.tsv"), ("roles", "role_enrichment.tsv"),
    ]:
        if collected[key]:
            write_tsv(OUT_DIR / filename, collected[key])


if __name__ == "__main__":
    main()
