"""How much does text-link agreement owe to the text side's seed, number of
clusters and granularity?

consensus_agreement.py scores one run of the text pipeline. Here the UMAP
projections and the clusterings are refitted for each of N_SEEDS seeds (the
first is the pipeline's own seed, 42) with otherwise the settings of
project_umap.py and run_clustering.py, and scored (AMI) against the consensus
link partitions of the body graph.

1. Seed: the four text methods at the pipeline's K, against the builds at the
   corpus's selected resolution.
2. Number of clusters: K-means at each of K_SWEEP, same link side. Also the
   silhouette in the 10-d space and how well two seeds agree with each other.
3. Granularity: at every Leiden resolution, K-means with K equal to the number
   of link communities of 5 or more articles, beside K-means at the pipeline's
   K, so that the two groupings being compared have about as many groups.

Run after the text pipeline and consensus_agreement.py.

Writes to data/derived/agreement/:
  text_seed_runs.tsv      corpus x seed x evaluation set, per method
  text_seed_summary.tsv   over seeds, with the interval that adds the seed
                          spread to the two sources consensus_agreement.py has
  text_seed_pairs.tsv     differences between corpora with that wider error
                          (normal approximation, Benjamini-Hochberg q)
  k_sweep.tsv             corpus x representation x K
  granularity.tsv         corpus x resolution
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
from scipy.stats import false_discovery_control, norm
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_mutual_info_score as ami, silhouette_score
from sklearn.preprocessing import normalize

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links", "text")]
from corpora import CORPUS_FILES
from compare_partitions import (
    CLUSTERS_DIR, EVAL_SETS, NOISE, OUT_DIR, TEXT_METHODS, read_text_clusters, write_tsv,
)
from consensus_builds import link_partitions, selected_resolutions
from detect_link_communities import RESOLUTIONS, log
from leiden_stability import read_tsv
from link_community_analysis import load_graph
from project_umap import build_umap_reducer
from run_clustering import FEATURES_DIR, HDBSCAN_PARAMS, K_VALUES

PIPELINE_SEED = 42
N_SEEDS = 20
K_SWEEP = [8, 10, 12, 15, 20, 25, 30]
REPRESENTATIONS = {"svd": "svd100", "sbert": "sbert"}
MIN_COMMUNITY = 5


def seeds(n: int) -> list[int]:
    return [PIPELINE_SEED, *range(100, 100 + n - 1)]


def n_communities(labels: list[int]) -> int:
    """Link communities with at least MIN_COMMUNITY articles."""
    return int((np.unique(labels, return_counts=True)[1] >= MIN_COMMUNITY).sum())


def link_side(corpus: str, feature_ids: list[int]) -> dict:
    """Which articles are linked, and the body link partitions per resolution,
    as labels over all articles in the order of the text features."""
    page_ids, _, linked_index = load_graph(corpus, "body")
    position = {p: n for n, p in enumerate(page_ids)}
    if set(position) != set(feature_ids):
        raise ValueError(f"{corpus}: text and link sides cover different articles")
    order = np.array([position[p] for p in feature_ids])
    linked = np.zeros(len(page_ids), dtype=bool)
    linked[linked_index] = True
    partitions = {}
    for resolution in RESOLUTIONS:
        out = []
        for membership in link_partitions(corpus, "body", page_ids, linked_index, resolution):
            labels = np.full(len(page_ids), NOISE)
            labels[linked_index] = membership
            out.append(labels[order])
        partitions[resolution] = out
    return {"linked": linked[order], "partitions": partitions}


def score(text: np.ndarray, partitions: list[np.ndarray], mask: np.ndarray) -> float:
    return float(np.mean([ami(text[mask], p[mask]) for p in partitions]))


def fit_seed(corpus: str, seed: int) -> dict:
    """Everything that depends on one seed of the text side."""
    # the pipeline's order: UMAP depends on the order of its input
    page_ids = [int(p) for p in np.load(FEATURES_DIR / f"{corpus}_page_ids.npy")]
    side = link_side(corpus, page_ids)
    linked = side["linked"]
    chosen = selected_resolutions()[corpus]
    best = side["partitions"][chosen]
    default_k = K_VALUES[corpus]
    matched = {r: n_communities(p[0][linked]) for r, p in side["partitions"].items()}

    labels, sweep, matched_labels = {}, [], {}
    for name, stem in REPRESENTATIONS.items():
        vectors = np.load(FEATURES_DIR / f"{corpus}_{stem}.npy")
        if name == "svd":
            vectors = normalize(vectors)
        reducer = build_umap_reducer(n_components=10, metric="cosine", min_dist=0.0,
                                     random_state=seed)
        reducer.n_jobs = 1
        points = reducer.fit_transform(vectors).astype(np.float32)
        unit = normalize(points)
        fitted: dict[int, np.ndarray] = {}

        def kmeans(k: int) -> np.ndarray:
            if k not in fitted:
                fitted[k] = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(unit)
            return fitted[k]

        labels[f"kmeans_{name}"] = kmeans(default_k)
        labels[f"hdbscan_{name}"] = HDBSCAN(**HDBSCAN_PARAMS, copy=True).fit_predict(points)
        for k in K_SWEEP:
            sweep.append({"representation": name, "k": k, "labels": kmeans(k),
                          "silhouette": float(silhouette_score(unit, kmeans(k))),
                          "ami": score(kmeans(k), best, linked)})
        matched_labels[name] = {r: kmeans(k) for r, k in matched.items() if k >= 2}

    clustered = (labels["hdbscan_svd"] != NOISE) & (labels["hdbscan_sbert"] != NOISE)
    runs = []
    for eval_set in EVAL_SETS:
        scores, covered = {}, []
        for method in TEXT_METHODS:
            mask = linked & (clustered if eval_set == "common" else labels[method] != NOISE)
            scores[method] = score(labels[method], best, mask)
            covered.append(mask.mean())
        runs.append({"eval_set": eval_set, "coverage": float(np.mean(covered)),
                     "ami": float(np.mean(list(scores.values()))), **scores})

    granularity = []
    for resolution, partitions in side["partitions"].items():
        if matched[resolution] < 2:
            continue
        granularity.append({
            "resolution": resolution, "link_communities": matched[resolution], "default_k": default_k,
            "ami_default_k": float(np.mean(
                [score(labels[f"kmeans_{n}"], partitions, linked) for n in REPRESENTATIONS])),
            "ami_matched_k": float(np.mean(
                [score(matched_labels[n][resolution], partitions, linked) for n in REPRESENTATIONS])),
        })
    return {"corpus": corpus, "seed": seed, "runs": runs, "sweep": sweep,
            "granularity": granularity, "labels": labels, "page_ids": page_ids}


def check_pipeline_seed(result: dict) -> None:
    """The refit at the pipeline's seed against the stored text clusters."""
    stored = read_text_clusters(CLUSTERS_DIR / f"{result['corpus']}_clusters.csv")
    for method in TEXT_METHODS:
        same = ami(np.array([stored[p][method] for p in result["page_ids"]]), result["labels"][method])
        if same < 0.999:
            log(f"{result['corpus']} {method}: refit at seed {PIPELINE_SEED} agrees only "
                f"{same:.3f} with the stored clusters")


def seed_summary(corpus: str, results: list[dict], earlier: dict, chosen: float) -> list[dict]:
    out = []
    for eval_set in EVAL_SETS:
        values = np.array([r["ami"] for result in results for r in result["runs"]
                           if r["eval_set"] == eval_set])
        coverage = np.mean([r["coverage"] for result in results for r in result["runs"]
                            if r["eval_set"] == eval_set])
        row = earlier[corpus, "body", str(chosen), eval_set]
        article_se, build_sd = float(row["ami_se"]), float(row["ami_build_sd"])
        seed_sd = values.std(ddof=1)
        out.append({
            "corpus": corpus, "eval_set": eval_set, "resolution": chosen, "n_seeds": len(values),
            "ami_pipeline_seed": f"{values[0]:.4f}", "ami_seed_mean": f"{values.mean():.4f}",
            "seed_sd": f"{seed_sd:.4f}", "seed_min": f"{values.min():.4f}",
            "seed_max": f"{values.max():.4f}", "article_se": f"{article_se:.4f}",
            "build_sd": f"{build_sd:.4f}",
            "total_se": f"{np.sqrt(seed_sd ** 2 + article_se ** 2 + build_sd ** 2):.4f}",
            "coverage": f"{coverage:.4f}",
        })
    return out


def seed_pairs(summary: list[dict], per_seed: dict) -> list[dict]:
    out = []
    for eval_set in EVAL_SETS:
        mine = {r["corpus"]: (float(r["ami_seed_mean"]), float(r["total_se"]))
                for r in summary if r["eval_set"] == eval_set}
        pairs = list(combinations(sorted(mine, key=lambda c: -mine[c][0]), 2))
        differences = np.array([mine[a][0] - mine[b][0] for a, b in pairs])
        errors = np.array([np.hypot(mine[a][1], mine[b][1]) for a, b in pairs])
        p = 2 * norm.sf(differences / errors)
        q = false_discovery_control(p)
        for (a, b), d, se, pv, qv in zip(pairs, differences, errors, p, q):
            higher, lower = per_seed[a, eval_set], per_seed[b, eval_set]
            out.append({
                "eval_set": eval_set, "higher": a, "lower": b, "difference": f"{d:.4f}",
                "se": f"{se:.4f}", "p": f"{pv:.2g}", "q": f"{qv:.2g}",
                # over all combinations of one seed from each corpus
                "share_of_seed_pairs_same_order": f"{(higher[:, None] > lower[None, :]).mean():.4f}",
            })
    return out


def k_summary(corpus: str, results: list[dict]) -> list[dict]:
    out = []
    for name in REPRESENTATIONS:
        for k in K_SWEEP:
            mine = [s for result in results for s in result["sweep"]
                    if s["representation"] == name and s["k"] == k]
            between = [ami(a["labels"], b["labels"]) for a, b in combinations(mine, 2)]
            scores = np.array([s["ami"] for s in mine])
            out.append({
                "corpus": corpus, "representation": name, "k": k,
                "pipeline_k": int(k == K_VALUES[corpus]), "n_seeds": len(mine),
                "silhouette": f"{np.mean([s['silhouette'] for s in mine]):.4f}",
                "ami_between_seeds": f"{np.mean(between):.4f}",
                "ami_with_links": f"{scores.mean():.4f}",
                "ami_with_links_sd": f"{scores.std(ddof=1):.4f}",
            })
    return out


def granularity_summary(corpus: str, results: list[dict], chosen: float) -> list[dict]:
    out = []
    for resolution in RESOLUTIONS:
        mine = [g for result in results for g in result["granularity"] if g["resolution"] == resolution]
        if not mine:
            continue
        default = np.array([g["ami_default_k"] for g in mine])
        matched = np.array([g["ami_matched_k"] for g in mine])
        out.append({
            "corpus": corpus, "resolution": resolution, "selected": int(resolution == chosen),
            "link_communities": mine[0]["link_communities"], "default_k": mine[0]["default_k"],
            "ami_default_k": f"{default.mean():.4f}", "ami_default_k_sd": f"{default.std(ddof=1):.4f}",
            "ami_matched_k": f"{matched.mean():.4f}", "ami_matched_k_sd": f"{matched.std(ddof=1):.4f}",
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("a spread needs at least 2 seeds")

    chosen = selected_resolutions()
    earlier = {(r["corpus"], r["source"], r["resolution"], r["eval_set"]): r
               for r in read_tsv(OUT_DIR / "consensus_agreement_summary.tsv")}
    runs, summary, sweep, granularity, per_seed = [], [], [], [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for corpus in CORPUS_FILES:
            results = list(pool.map(fit_seed, [corpus] * args.seeds, seeds(args.seeds)))
            check_pipeline_seed(results[0])
            runs += [{"corpus": corpus, "seed": result["seed"], "eval_set": r["eval_set"],
                      **{c: f"{r[c]:.4f}" for c in ("coverage", "ami", *TEXT_METHODS)}}
                     for result in results for r in result["runs"]]
            summary += seed_summary(corpus, results, earlier, chosen[corpus])
            sweep += k_summary(corpus, results)
            granularity += granularity_summary(corpus, results, chosen[corpus])
            for eval_set in EVAL_SETS:
                per_seed[corpus, eval_set] = np.array(
                    [r["ami"] for result in results for r in result["runs"] if r["eval_set"] == eval_set])
            log(f"{corpus}: done")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, rows in [("text_seed_runs.tsv", runs), ("text_seed_summary.tsv", summary),
                           ("text_seed_pairs.tsv", seed_pairs(summary, per_seed)),
                           ("k_sweep.tsv", sweep), ("granularity.tsv", granularity)]:
        write_tsv(OUT_DIR / filename, list(rows[0]), rows)


if __name__ == "__main__":
    main()
