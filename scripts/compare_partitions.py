"""Agreement between the text partitions and the link partitions, per corpus.

Reads:
  data/derived/clusters/{corpus}_clusters.csv           (text side, 4 methods)
  data/derived/links/{corpus}.communities.{source}.tsv  (link side, Leiden sweep)

Writes:
  data/derived/agreement/agreement.tsv

One row per corpus x link source x resolution x text method x evaluation set,
with three measures: NMI, AMI (NMI adjusted for chance, Vinh et al. 2010) and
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
import sys
from pathlib import Path

from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

sys.path.insert(0, str(Path(__file__).parent / "lib"))
from corpora import CORPUS_FILES

DERIVED = Path(__file__).parent.parent / "data" / "derived"
CLUSTERS_DIR = DERIVED / "clusters"
LINKS_DIR = DERIVED / "links"
OUT_DIR = DERIVED / "agreement"

SOURCES = ["body", "both", "nav"]  # body is the main analysis, others sensitivity
TEXT_METHODS = ["kmeans_svd", "kmeans_sbert", "hdbscan_svd", "hdbscan_sbert"]
HDBSCAN_METHODS = ["hdbscan_svd", "hdbscan_sbert"]
RES_PREFIX = "community_res"
NOISE = -1

COLUMNS = [
    "corpus", "source", "resolution", "text_method", "eval_set",
    "n_total", "n_scored", "coverage", "n_text_clusters",
    "n_link_communities", "nmi", "ami", "ari",
]


def read_text_clusters(path: Path) -> dict[int, dict[str, int]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return {
            int(r["page_id"]): {m: int(r[m]) for m in TEXT_METHODS}
            for r in csv.DictReader(f)
        }


def read_communities(path: Path) -> tuple[dict[int, dict[str, int]], list[str]]:
    """Returns {page_id: {"degree": d, resolution: community, ...}} and the
    list of resolutions found in the header."""
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        resolutions = [
            c[len(RES_PREFIX):] for c in reader.fieldnames or [] if c.startswith(RES_PREFIX)
        ]
        rows = {}
        for r in reader:
            row = {"degree": int(r["degree"])}
            row.update({res: int(r[RES_PREFIX + res]) for res in resolutions})
            rows[int(r["page_id"])] = row
    return rows, resolutions


def score_corpus(
    corpus: str,
    source: str,
    text: dict[int, dict[str, int]],
    links: dict[int, dict[str, int]],
    resolutions: list[str],
) -> list[dict]:
    if set(text) != set(links):
        raise ValueError(
            f"{corpus} [{source}]: text and link sides cover different articles "
            f"({len(set(text) - set(links))} only in text, "
            f"{len(set(links) - set(text))} only in links)"
        )

    page_ids = sorted(text)
    linked = [p for p in page_ids if links[p]["degree"] > 0]
    common = [p for p in linked if all(text[p][m] != NOISE for m in HDBSCAN_METHODS)]

    rows = []
    for res in resolutions:
        for method in TEXT_METHODS:
            eval_sets = {
                "linked": [p for p in linked if text[p][method] != NOISE],
                "common": common,
            }
            for eval_set, ids in eval_sets.items():
                a = [text[p][method] for p in ids]
                b = [links[p][res] for p in ids]
                n_a, n_b = len(set(a)), len(set(b))
                # With fewer than two groups on either side there is nothing
                # to agree about; leave the scores blank instead of reporting
                # sklearn's degenerate 0 or 1.
                scorable = n_a > 1 and n_b > 1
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
                    "n_link_communities": n_b,
                    "nmi": f"{normalized_mutual_info_score(a, b):.4f}" if scorable else "",
                    "ami": f"{adjusted_mutual_info_score(a, b):.4f}" if scorable else "",
                    "ari": f"{adjusted_rand_score(a, b):.4f}" if scorable else "",
                })
    return rows


def main() -> None:
    all_rows: list[dict] = []
    for corpus in CORPUS_FILES:
        text = read_text_clusters(CLUSTERS_DIR / f"{corpus}_clusters.csv")
        for source in SOURCES:
            links, resolutions = read_communities(LINKS_DIR / f"{corpus}.communities.{source}.tsv")
            all_rows.extend(score_corpus(corpus, source, text, links, resolutions))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "agreement.tsv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"wrote {len(all_rows):,} rows -> {out_path}")


if __name__ == "__main__":
    main()
