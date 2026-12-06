"""Build site/visuals/data.js, the data behind the interactive result views in
site/visuals/. It reads only data/results/, so the views can be rebuilt without
the dump or the derived data.

Per corpus the file holds columns aligned to the article order of
corpus/article_map.tsv (coordinates, text clusters, link communities at every
resolution, divergence scores for the four text representations, graph
measures, lengths) and the body-link edges as pairs of article indices. The
result tables themselves are embedded as they are, with numbers converted.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data" / "results"
OUT = ROOT / "site" / "visuals" / "data.js"

sys.path.insert(0, str(ROOT / "scripts" / "lib"))
from corpora import CORPUS_FILES

NAMES = {"arizona": "Arizona", "computer_science": "Computer science", "literature": "Literature",
         "vital_level_3": "Vital level 3", "vital_level_4": "Vital level 4"}
RESOLUTIONS = ["0.25", "0.5", "0.75", "1.0", "1.25", "1.5", "2.0"]
TABLES = [
    "agreement/consensus_agreement_summary", "agreement/consensus_agreement_pairs", "agreement/granularity",
    "agreement/k_sweep", "agreement/text_seed_runs", "agreement/text_seed_summary",
    "agreement/text_seed_pairs", "clusters/k_criteria", "clusters/k_choices",
    "divergence/factor_regression", "divergence/factor_groups", "divergence/factor_resolution",
    "divergence/role_enrichment", "divergence/significance_summary", "divergence/full_article_summary",
    "links/graph_statistics", "links/split_summary", "links/resolution_selection.body",
    "links/removal.body", "links/community_survival.body", "links/navbox_effect",
    "links/consensus_threshold.body", "methods/method_choices_k15", "corpus/corpus_summary",
]


def number(value: str):
    if value == "":
        return None
    for kind in (int, float):
        try:
            result = kind(value)
        except ValueError:
            continue
        return None if isinstance(result, float) and not math.isfinite(result) else result
    return value


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def table(name: str) -> dict:
    rows = read(RESULTS / f"{name}.tsv")
    columns = list(rows[0])
    return {"columns": columns, "rows": [[number(r[c]) for c in columns] for r in rows]}


def column(rows: list[dict], key: str, kind=float, digits=None, missing=None) -> list:
    out = []
    for r in rows:
        v = r.get(key) if r else None
        if v in (None, ""):
            out.append(missing)
        else:
            v = kind(v)
            if isinstance(v, float) and not math.isfinite(v):
                out.append(missing)
            else:
                out.append(round(v, digits) if digits is not None else v)
    return out


def corpus_block(corpus: str, articles: list[dict], edges: list[dict], lengths: dict) -> dict:
    stats = {r["page_id"]: r for r in read(RESULTS / "divergence" / f"{corpus}.article_stats.tsv")}
    full = {r["page_id"]: r for r in read(RESULTS / "divergence" / f"{corpus}.full_article.tsv")}
    index = {r["page_id"]: i for i, r in enumerate(articles)}
    s = [stats.get(r["page_id"]) for r in articles]
    f = [full.get(r["page_id"]) for r in articles]
    flat = lambda a, b: [v for r in articles for v in (round(float(r[a]), 3), round(float(r[b]), 3))]
    selected = next(r for r in read(RESULTS / "links" / "resolution_selection.body.tsv")
                    if r["corpus"] == corpus and r["selected"] == "1")["resolution"]
    return {
        "id": corpus, "name": NAMES[corpus], "n": len(articles), "selected": selected,
        "ids": [int(r["page_id"]) for r in articles], "titles": [r["title"] for r in articles],
        "svd": flat("svd_x", "svd_y"), "sbert": flat("sbert_x", "sbert_y"), "net": flat("net_x", "net_y"),
        "text": {k: column(articles, k, int) for k in ("kmeans_svd", "kmeans_sbert", "hdbscan_svd", "hdbscan_sbert")},
        "degree": column(articles, "body_degree", int),
        "comm": {r: column(articles, f"community_{r}", int) for r in RESOLUTIONS},
        "stab": {r: column(articles, f"stability_{r}", float, 3) for r in RESOLUTIONS},
        "div": {
            "sbert": {"ndi": column(s, "ndi_percentile", float, 4), "q": column(s, "q"), "sig": column(s, "significant", int)},
            "svd": {"ndi": column(s, "ndi_percentile_svd", float, 4), "q": column(s, "q_svd"), "sig": column(s, "significant_svd", int)},
            "svd_lead": {"ndi": column(s, "ndi_percentile_svd_lead", float, 4), "q": column(s, "q_svd_lead"),
                         "sig": column(s, "significant_svd_lead", int)},
            "sbert_full": {"ndi": column(f, "ndi_percentile_sbert_full", float, 4), "q": column(f, "q"),
                           "sig": column(f, "significant_sbert_full", int)},
        },
        "factors": {k: column(s, k, float, 3) for k in ("participation", "log_betweenness", "within_z", "nav_share",
                                                        "community_instability", "text_silhouette", "log_length")},
        "list_page": column(s, "list_page", int),
        "role": [r["role"] if r else None for r in s],
        "lengths": lengths[corpus],
        "edges": [v for e in edges for v in (index[e["from_page_id"]], index[e["to_page_id"]])],
    }


def main() -> None:
    article_map = read(RESULTS / "corpus" / "article_map.tsv")
    body_edges = read(RESULTS / "links" / "body_edges.tsv")
    lengths = {c: {k: [] for k in ("wikitext", "lead", "full")} for c in CORPUS_FILES}
    for r in read(RESULTS / "corpus" / "articles.tsv"):
        for k, c in (("wikitext", "wikitext_chars"), ("lead", "lead_chars"), ("full", "full_chars")):
            lengths[r["corpus"]][k].append(int(r[c]))
    data = {"resolutions": RESOLUTIONS, "corpora": [], "tables": {name: table(name) for name in TABLES}}
    for corpus in CORPUS_FILES:
        arts = [r for r in article_map if r["corpus"] == corpus]
        edges = [r for r in body_edges if r["corpus"] == corpus]
        if len(lengths[corpus]["full"]) != len(arts):
            raise ValueError(f"{corpus}: corpus/articles.tsv and corpus/article_map.tsv differ")
        data["corpora"].append(corpus_block(corpus, arts, edges, lengths))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.VISUAL_DATA = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n",
                   encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
