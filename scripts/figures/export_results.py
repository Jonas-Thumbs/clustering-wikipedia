"""Copy the result tables from data/derived/ (not committed) to data/results/
(committed), and add two tables describing the corpora after preprocessing, so
that result_figures.py and a reader need neither the dump nor the day-long
pipeline.

Writes to data/results/:
  agreement/, divergence/, links/,
  clusters/                                copies of the derived tables
  corpus/articles.tsv         per article: length of the raw wikitext and of
                              the cleaned lead and full text, and number of
                              body links within the corpus
  corpus/corpus_summary.tsv   per corpus: sizes, medians and link graph
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from corpora import CORPUS_FILES
from leiden_stability import read_tsv, write_tsv
from link_community_analysis import load_graph

ROOT = Path(__file__).resolve().parents[2]
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "data" / "results"

TABLES = {
    "agreement": ("agreement", [
        "consensus_agreement.tsv", "consensus_agreement_summary.tsv", "consensus_agreement_pairs.tsv",
        "text_seed_runs.tsv", "text_seed_summary.tsv", "text_seed_pairs.tsv", "k_sweep.tsv",
        "granularity.tsv",
    ]),
    "divergence": ("divergence", [
        "significance_summary.tsv", "factor_regression.tsv", "factor_groups.tsv",
        "factor_resolution.tsv", "role_enrichment.tsv", "full_article_summary.tsv",
        "full_article_groups.tsv", "full_article_regression.tsv",
        *(f"{c}.article_stats.tsv" for c in CORPUS_FILES),
        *(f"{c}.full_article.tsv" for c in CORPUS_FILES),
    ]),
    "links": ("links", [
        "graph_statistics.tsv", "split_summary.tsv", "nav_audit.tsv", "resolution_selection.body.tsv",
        "consensus_threshold.body.tsv", "removal.body.tsv", "community_survival.body.tsv",
        "method_comparison.body.tsv", "navbox_effect.tsv",
    ]),
    "clusters": ("clusters", ["k_criteria.tsv", "k_choices.tsv"]),
}


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def describe(corpus: str, graph: dict) -> tuple[list[dict], dict]:
    wikitext = {r["page_id"]: len(r["wikitext"])
                for r in read_jsonl(DERIVED / "text" / f"{corpus}.articles.jsonl")}
    cleaned = {r["page_id"]: r for r in read_jsonl(DERIVED / "cleaned" / f"{corpus}.cleaned.jsonl")}
    page_ids, g, _ = load_graph(corpus, "body")
    if set(page_ids) != set(cleaned) or set(page_ids) != set(wikitext):
        raise ValueError(f"{corpus}: text and link sides cover different articles")
    rows = [{"corpus": corpus, "page_id": p, "title": cleaned[p]["title"],
             "wikitext_chars": wikitext[p], "lead_chars": cleaned[p]["lead_chars"],
             "full_chars": cleaned[p]["full_chars"], "body_degree": d}
            for p, d in zip(page_ids, g.degree())]
    column = {k: np.array([r[k] for r in rows])
              for k in ("wikitext_chars", "lead_chars", "full_chars", "body_degree")}
    summary = {
        "corpus": corpus, "articles": len(rows),
        "median_wikitext_chars": int(np.median(column["wikitext_chars"])),
        "median_full_chars": int(np.median(column["full_chars"])),
        "median_lead_chars": int(np.median(column["lead_chars"])),
        "cleaned_share_of_wikitext": f"{column['full_chars'].sum() / column['wikitext_chars'].sum():.4f}",
        "body_edges": graph["n_edges"], "median_body_degree": f"{np.median(column['body_degree']):g}",
        "isolated_share": f"{(column['body_degree'] == 0).mean():.4f}",
        "largest_component_share": graph["giant_component_frac"],
    }
    return rows, summary


def main() -> None:
    missing = [DERIVED / source / name for source, names in TABLES.values() for name in names
               if not (DERIVED / source / name).exists()]
    if missing:
        raise SystemExit("not built yet:\n" + "\n".join(f"  {p}" for p in missing))
    for target, (source, names) in TABLES.items():
        (RESULTS / target).mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copyfile(DERIVED / source / name, RESULTS / target / name)

    graphs = {r["corpus"]: r for r in read_tsv(DERIVED / "links" / "graph_statistics.tsv")
              if r["source"] == "body"}
    articles, summaries = [], []
    for corpus in CORPUS_FILES:
        rows, summary = describe(corpus, graphs[corpus])
        articles += rows
        summaries.append(summary)
    (RESULTS / "corpus").mkdir(parents=True, exist_ok=True)
    write_tsv(RESULTS / "corpus" / "articles.tsv", list(articles[0]), articles)
    write_tsv(RESULTS / "corpus" / "corpus_summary.tsv", list(summaries[0]), summaries)
    print(f"wrote {sum(len(n) for _, n in TABLES.values()) + 2} tables -> {RESULTS}")


if __name__ == "__main__":
    main()
