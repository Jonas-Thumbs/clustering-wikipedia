"""Agreement between the text partitions and the link partitions, per corpus.

Reads:
  data/derived/clusters/{corpus}_clusters.csv           (text side, 4 methods)
  data/derived/links/{corpus}.seeds.{source}.tsv        (link side, Leiden
    sweep repeated over many seeds, from leiden_stability.py)

Writes to data/derived/agreement/:
  agreement.tsv          one row per corpus x link source x resolution x text
                         method x evaluation set
  agreement_summary.tsv  the same, averaged over the four text methods

Every score is the mean over Leiden seeds, with the lowest and highest seed
in the _min/_max columns. That range covers Leiden's seed only: the text
clusters come from a single UMAP and k-means seed.

Three measures: NMI, AMI (NMI adjusted for chance, Vinh et al. 2010) and
ARI (Hubert & Arabie 1985). Prefer AMI and ARI when partitions differ a lot in
their number of clusters, since plain NMI rises with cluster count by chance.

Two kinds of article carry no grouping information and are never scored:
  - isolated articles (degree 0 in that link graph): each is a singleton
    Leiden community only because it has no links to partition on
  - HDBSCAN noise (label -1): "not in any cluster", not a cluster of its own

Evaluation sets:
  - linked: non-isolated articles, minus the scored method's own noise. Uses
    as many articles as each method allows, so the sets differ by method.
  - common: non-isolated articles that neither HDBSCAN run marks as noise.
    All four text methods are scored on identical articles, so they can be
    compared with each other. These are the easier, denser articles.

n_scored and coverage (n_scored / corpus size) are written on every row and
should be quoted with any score.
"""
from __future__ import annotations

import csv
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from corpora import CORPUS_FILES

DERIVED = Path(__file__).resolve().parents[2] / "data" / "derived"
CLUSTERS_DIR = DERIVED / "clusters"
LINKS_DIR = DERIVED / "links"
OUT_DIR = DERIVED / "agreement"

SOURCES = ["body", "both", "nav"]  # body is the main analysis, others sensitivity
TEXT_METHODS = ["kmeans_svd", "kmeans_sbert", "hdbscan_svd", "hdbscan_sbert"]
HDBSCAN_METHODS = ["hdbscan_svd", "hdbscan_sbert"]
NOISE = -1
MEASURES = {
    "nmi": normalized_mutual_info_score,
    "ami": adjusted_mutual_info_score,
    "ari": adjusted_rand_score,
}
EVAL_SETS = ["linked", "common"]

KEY_COLUMNS = ["corpus", "source", "resolution", "text_method", "eval_set"]
SCORE_COLUMNS = [f"{m}{suffix}" for m in MEASURES for suffix in ("", "_min", "_max")]
COLUMNS = [
    *KEY_COLUMNS, "n_total", "n_scored", "coverage", "n_text_clusters",
    "n_seeds_scored", "n_link_communities_min", "n_link_communities_max",
    *SCORE_COLUMNS,
]
SUMMARY_COLUMNS = ["corpus", "source", "resolution", "eval_set", "n_seeds_scored", *SCORE_COLUMNS]

_SEED_COLUMN = re.compile(r"^res(?P<res>[0-9.]+)_seed(?P<seed>[0-9]+)$")


def read_text_clusters(path: Path) -> dict[int, dict[str, int]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return {
            int(r["page_id"]): {m: int(r[m]) for m in TEXT_METHODS}
            for r in csv.DictReader(f)
        }


def read_seed_partitions(path: Path) -> tuple[dict[int, dict], list[str]]:
    """Returns {page_id: {"degree": d, resolution: [community per seed]}} and
    the list of resolutions found in the header."""
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        columns: dict[str, list[str]] = {}
        for name in reader.fieldnames or []:
            match = _SEED_COLUMN.match(name)
            if match:
                columns.setdefault(match["res"], []).append(name)
        rows = {}
        for r in reader:
            row = {"degree": int(r["degree"])}
            row.update({res: [int(r[c]) for c in cols] for res, cols in columns.items()})
            rows[int(r["page_id"])] = row
    return rows, list(columns)


def _aggregate(per_seed: list[dict[str, float]]) -> dict[str, str]:
    """Mean, min and max of each measure over the scorable seeds; blank if
    there are none."""
    out = {}
    for m in MEASURES:
        values = [s[m] for s in per_seed]
        out[m] = f"{mean(values):.4f}" if values else ""
        out[f"{m}_min"] = f"{min(values):.4f}" if values else ""
        out[f"{m}_max"] = f"{max(values):.4f}" if values else ""
    return out


def score_corpus(
    corpus: str,
    source: str,
    text: dict[int, dict[str, int]],
    links: dict[int, dict],
    resolutions: list[str],
) -> tuple[list[dict], list[dict]]:
    """Returns (rows per text method, summary rows averaged over methods)."""
    if set(text) != set(links):
        raise ValueError(
            f"{corpus} [{source}]: text and link sides cover different articles "
            f"({len(set(text) - set(links))} only in text, "
            f"{len(set(links) - set(text))} only in links)"
        )

    page_ids = sorted(text)
    linked = [p for p in page_ids if links[p]["degree"] > 0]
    common = [p for p in linked if all(text[p][m] != NOISE for m in HDBSCAN_METHODS)]

    rows, summary = [], []
    for res in resolutions:
        n_seeds = len(links[page_ids[0]][res])
        for eval_set in EVAL_SETS:
            by_method: list[list[dict | None]] = []
            for method in TEXT_METHODS:
                ids = common if eval_set == "common" else [
                    p for p in linked if text[p][method] != NOISE
                ]
                a = [text[p][method] for p in ids]
                n_a = len(set(a))
                seeds: list[dict | None] = []
                n_link = []
                for s in range(n_seeds):
                    b = [links[p][res][s] for p in ids]
                    n_b = len(set(b))
                    n_link.append(n_b)
                    # With fewer than two groups on either side there is
                    # nothing to agree about; skip the seed instead of
                    # reporting sklearn's degenerate 0 or 1.
                    seeds.append(
                        {m: f(a, b) for m, f in MEASURES.items()} if n_a > 1 and n_b > 1 else None
                    )
                by_method.append(seeds)
                scored = [x for x in seeds if x is not None]
                rows.append({
                    "corpus": corpus,
                    "source": source,
                    "resolution": res,
                    "text_method": method,
                    "eval_set": eval_set,
                    "n_total": len(page_ids),
                    "n_scored": len(ids),
                    "coverage": f"{len(ids) / len(page_ids):.4f}",
                    "n_text_clusters": n_a,
                    "n_seeds_scored": len(scored),
                    "n_link_communities_min": min(n_link),
                    "n_link_communities_max": max(n_link),
                    **_aggregate(scored),
                })

            # average the methods within each seed first, so the range is
            # still a range over seeds
            averaged = [
                {m: mean(x[m] for x in per_method) for m in MEASURES}
                for per_method in zip(*by_method)
                if all(x is not None for x in per_method)
            ]
            summary.append({
                "corpus": corpus, "source": source, "resolution": res,
                "eval_set": eval_set, "n_seeds_scored": len(averaged),
                **_aggregate(averaged),
            })
    return rows, summary


def write_tsv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows):,} rows -> {path}")


def score_job(job: tuple[str, str]) -> tuple[list[dict], list[dict]]:
    corpus, source = job
    text = read_text_clusters(CLUSTERS_DIR / f"{corpus}_clusters.csv")
    links, resolutions = read_seed_partitions(LINKS_DIR / f"{corpus}.seeds.{source}.tsv")
    return score_corpus(corpus, source, text, links, resolutions)


def main() -> None:
    all_rows: list[dict] = []
    all_summary: list[dict] = []
    # AMI over every seed is slow; the corpus x source jobs are independent
    jobs = [(corpus, source) for corpus in CORPUS_FILES for source in SOURCES]
    with ProcessPoolExecutor() as pool:
        for rows, summary in pool.map(score_job, jobs):
            all_rows.extend(rows)
            all_summary.extend(summary)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_tsv(OUT_DIR / "agreement.tsv", COLUMNS, all_rows)
    write_tsv(OUT_DIR / "agreement_summary.tsv", SUMMARY_COLUMNS, all_summary)


if __name__ == "__main__":
    main()
