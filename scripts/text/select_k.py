"""Statistical criteria for the number of text clusters, from the text alone:
nothing here reads the link graph, so the choice cannot be steered by the
agreement it is later compared on.

For every corpus and representation (unit-length TF-IDF/SVD and SBERT vectors,
before UMAP) and every K of K_GRID (every integer from 8 to 30, where the
pipeline's K lie):

  bic, icl      of a mixture of von Mises-Fisher distributions, the model of
                which spherical k-means is the hard, equal-spread limit
                (Banerjee et al. 2005). BIC (Schwarz 1978): -2 log L +
                parameters * log n. ICL (Biernacki et al. 2000) adds twice the
                entropy of the assignments. Lower is better. The best of
                N_STARTS fits is used.
  cv_loglik     held-out log-likelihood per article of the same mixture, over
                N_FOLDS folds (Smyth 2000). Higher is better. cv_gap_se is the
                shortfall from the best K in standard errors of the
                article-by-article difference.
  prediction_strength
                Tibshirani & Walther (2005): both halves of a random split are
                clustered by spherical k-means; for each cluster of one half,
                the share of its pairs that the other half's centres also put
                together; the minimum over clusters, averaged over N_SPLITS.

The K each criterion picks: lowest BIC; lowest ICL; the smallest K within one
standard error of the best held-out likelihood; the largest K with prediction
strength of STRENGTH or more (1 if none).

Writes to data/derived/clusters/:
  k_criteria.tsv   corpus x representation x K
  k_choices.tsv    corpus x representation: each criterion's K, and whether it
                   is at the edge of the grid
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
from scipy.special import logsumexp
from sklearn.preprocessing import normalize

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from clustering_alternatives import spherical_kmeans, vmf_fit, vmf_log_joint
from corpora import CORPUS_FILES
from leiden_stability import write_tsv

DERIVED = Path(__file__).resolve().parents[2] / "data" / "derived"
FEATURES_DIR = DERIVED / "features"
OUT_DIR = DERIVED / "clusters"
REPRESENTATIONS = {"svd": "svd100", "sbert": "sbert"}
K_GRID = [2, 3, 4, 5, 6, *range(8, 31), 35, 40, 50, 60, 70, 80, 100, 120, 150]
N_STARTS = 10
N_FOLDS = 5
N_SPLITS = 10
STRENGTH = 0.8
SEED = 5730
CRITERIA = ["bic", "icl", "cv", "prediction_strength"]


def information_criteria(x: np.ndarray, k: int, seed: int) -> dict:
    n, d = x.shape
    fits = []
    for start in range(N_STARTS):
        parameters, _ = vmf_fit(x, k, seed + start)
        joint = vmf_log_joint(x, *parameters)
        fits.append((float(logsumexp(joint, axis=1).sum()), joint))
    loglik, joint = max(fits, key=lambda f: f[0])
    responsibility = np.exp(joint - logsumexp(joint, axis=1)[:, None])
    entropy = float(-(responsibility * np.log(np.maximum(responsibility, 1e-300))).sum())
    # per component: d - 1 for the direction and 1 for the concentration
    bic = -2 * loglik + (k * d + k - 1) * np.log(n)
    sizes = np.bincount(np.argmax(joint, axis=1), minlength=k)
    return {"loglik": loglik, "bic": bic, "icl": bic + 2 * entropy, "smallest_component": int(sizes.min())}


def held_out(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Log-likelihood of each row under the mixture fitted without its fold."""
    fold = np.random.default_rng(SEED).permutation(len(x)) % N_FOLDS
    out = np.zeros(len(x))
    for f in range(N_FOLDS):
        parameters, _ = vmf_fit(x[fold != f], k, seed + f)
        out[fold == f] = logsumexp(vmf_log_joint(x[fold == f], *parameters), axis=1)
    return out


def cluster_strength(own: np.ndarray, predicted: np.ndarray) -> float:
    """Smallest share, over the clusters of own, of pairs that predicted keeps
    together. Clusters of one article have no pair and are skipped."""
    shares = []
    for c in np.unique(own):
        counts = np.bincount(predicted[own == c])
        pairs = counts.sum() * (counts.sum() - 1)
        if pairs:
            shares.append((counts * (counts - 1)).sum() / pairs)
    return float(min(shares)) if shares else 0.0


def prediction_strength(x: np.ndarray, k: int, seed: int) -> float:
    rng = np.random.default_rng(SEED)
    values = []
    for split in range(N_SPLITS):
        order = rng.permutation(len(x))
        train, test = order[: len(x) // 2], order[len(x) // 2:]
        centres = spherical_kmeans(x[train], k, seed + split, starts=3)[1]
        own = spherical_kmeans(x[test], k, seed + split, starts=3)[0]
        values.append(cluster_strength(own, np.argmax(x[test] @ centres.T, axis=1)))
    return float(np.mean(values))


def evaluate(corpus: str, representation: str, k: int) -> dict:
    x = normalize(np.load(FEATURES_DIR / f"{corpus}_{REPRESENTATIONS[representation]}.npy").astype(float))
    return {"corpus": corpus, "representation": representation, "k": k, "n": len(x),
            **information_criteria(x, k, SEED), "held_out": held_out(x, k, SEED),
            "prediction_strength": prediction_strength(x, k, SEED)}


def choose(rows: list[dict]) -> tuple[dict, np.ndarray]:
    """({criterion: K}, each K's shortfall from the best held-out likelihood in
    standard errors) for the rows of one corpus and representation, by K."""
    best = max(rows, key=lambda r: r["held_out"].mean())["held_out"]
    gaps = []
    for r in rows:
        difference = best - r["held_out"]
        se = difference.std(ddof=1) / np.sqrt(len(difference))
        gaps.append(difference.mean() / se if se > 0 else 0.0)
    strong = [r["k"] for r in rows if r["prediction_strength"] >= STRENGTH]
    return {
        "bic": min(rows, key=lambda r: r["bic"])["k"],
        "icl": min(rows, key=lambda r: r["icl"])["k"],
        "cv": next(r["k"] for r, gap in zip(rows, gaps) if gap <= 1),
        "prediction_strength": max(strong, default=1),
    }, np.array(gaps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    table, choices = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for corpus in CORPUS_FILES:
            for representation in REPRESENTATIONS:
                rows = list(pool.map(evaluate, [corpus] * len(K_GRID), [representation] * len(K_GRID), K_GRID))
                picked, gaps = choose(rows)
                table += [{
                    "corpus": corpus, "representation": representation, "k": r["k"],
                    "loglik": f"{r['loglik']:.1f}", "bic": f"{r['bic']:.1f}", "icl": f"{r['icl']:.1f}",
                    "cv_loglik": f"{r['held_out'].mean():.4f}", "cv_gap_se": f"{gap:.2f}",
                    "prediction_strength": f"{r['prediction_strength']:.4f}",
                    "smallest_component": r["smallest_component"],
                } for r, gap in zip(rows, gaps)]
                choices.append({
                    "corpus": corpus, "representation": representation, "n": rows[0]["n"],
                    **{f"k_{c}": picked[c] for c in CRITERIA},
                    "at_grid_edge": ",".join(c for c in CRITERIA if picked[c] == K_GRID[-1]),
                })
                print(f"{corpus} {representation}: " +
                      " ".join(f"{c}={picked[c]}" for c in CRITERIA), flush=True)
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                write_tsv(OUT_DIR / "k_criteria.tsv", list(table[0]), table)
                write_tsv(OUT_DIR / "k_choices.tsv", list(choices[0]), choices)


if __name__ == "__main__":
    main()
