"""The project-venv side of the block models (see blockmodel_fit.py).

  export    write each corpus's shared articles, body links and lead-section
            word counts (the tokens of nmf_stop and lda) for the fits
  collect   turn the fits into partitions, one manifest per corpus. A nested
            fit gives its finest level ("native") and, for each target, the
            level whose number of groups of 10+ articles is closest.
  compare   block_models.tsv: within a corpus and target, median AMI
              model_with_model    link block model against text block model:
                                  the same model family on both sides
              link_with_leiden    link block model against Leiden on the same
                                  graph (directed against directed Leiden)
              link_with_text      link block model against the core text
                                  partitions
              text_with_topics    text block model against lda, nmf_stop and
                                  lsa_stop partitions of the lead sections
              text_with_links     text block model against the core link
                                  partitions
              leiden_with_text    for scale: Leiden against the core text
                                  partitions
              seed                the block model against itself, other seeds
            and block_model_groups.tsv: how many groups each nested fit finds.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from blockmodel_fit import DIRECTORY, INPUTS_DIR, cache_path, jobs_for
from corpora import CORPUS_FILES
from detect_link_communities import log
from leiden_stability import read_tsv, write_tsv
from method_comparison import summarize, usable
from method_extension_comparison import load, shared_ami
from method_features import read_texts
from method_partitions import TARGETS, corpus_articles, link_graph, major, record

COLUMNS = ["index", "side", "variant", "kind", "k_target", "level", "k_found", "n_clusters", "seed",
           "largest_share", "minor_share", "description_length"]


def export(corpus: str) -> None:
    from method_extensions import arcs
    page_ids, members = corpus_articles(corpus)
    graph = link_graph(corpus, "body", "plain")
    documents = [f"{t}. {b}" for t, b in read_texts(corpus)["lead"]]
    counts = CountVectorizer(min_df=3, max_df=0.6, stop_words="english",
                             token_pattern=r"(?u)\b[^\W\d_]{2,}\b").fit_transform(documents)[members]
    counts = counts[:, np.flatnonzero(np.asarray(counts.sum(axis=0)).ravel())].tocoo()
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        INPUTS_DIR / f"{corpus}.npz", page_id=np.array(page_ids)[members],
        edges=np.array(graph.get_edgelist()), arcs=np.column_stack(np.nonzero(arcs(corpus))),
        doc=counts.row, word=counts.col, count=counts.data)
    log(f"{corpus}: {len(members)} articles, {counts.shape[1]} words, {counts.nnz} article-word pairs")


def partitions_of(fit: dict) -> list[tuple[str, int, np.ndarray]]:
    """(target, hierarchy level, labels) for every partition a fit provides."""
    if fit["kind"] == "flat":
        return [(str(fit["k_target"]), 0, np.array(fit["labels"]))]
    levels = [np.array(x) for x in fit["levels"]]
    out = [("native", 0, levels[0])]
    for k in TARGETS:
        best = min(range(len(levels)), key=lambda i: abs(major(np.unique(levels[i], return_inverse=True)[1]) - k))
        out.append((str(k), best, levels[best]))
    return out


def collect(corpus: str) -> None:
    rows, labels = [], []
    missing = 0
    for job in jobs_for(corpus):
        if not cache_path(job).exists():
            missing += 1
            continue
        fit = json.loads(cache_path(job).read_text())
        for target, level, found in partitions_of(fit):
            row, compact = record(fit["side"], fit["variant"], "blockmodel", "graph", "sbm", target,
                                  fit["seed"], found)
            rows.append({"index": len(rows), **{c: row[c] for c in COLUMNS if c in row},
                         "variant": fit["variant"], "kind": fit["kind"], "level": level,
                         "description_length": f"{fit['description_length']:.1f}"})
            labels.append(compact)
    if missing:
        log(f"{corpus}: {missing} fits missing")
    if rows:
        np.savez_compressed(DIRECTORY / f"{corpus}.npz",
                            page_id=np.load(INPUTS_DIR / f"{corpus}.npz")["page_id"], labels=np.array(labels))
        write_tsv(DIRECTORY / f"{corpus}.manifest.tsv", COLUMNS, rows)
        log(f"{corpus}: {len(rows)} partitions")


def compare(corpus: str, tables: dict[str, list]) -> None:
    pipelines, core_labels = load(corpus)
    stored = np.load(DIRECTORY / f"{corpus}.npz")
    if not np.array_equal(stored["page_id"], np.load(INPUTS_DIR / f"{corpus}.npz")["page_id"]):
        raise ValueError(f"{corpus}: block model articles differ")
    fits = read_tsv(DIRECTORY / f"{corpus}.manifest.tsv")
    offset = len(pipelines)
    labels = np.concatenate([core_labels, stored["labels"].astype(np.int16)])

    for k in ["native", *map(str, TARGETS)]:
        # flat fits answer the targets; nested ones their own number (and the
        # nearest level, kept as a second reading)
        for kind in (["nested"] if k == "native" else ["flat", "nested"]):
            mine = {(f["side"], f["variant"]): [] for f in fits}
            for i, f in enumerate(fits):
                if f["kind"] == kind and f["k_target"] == k:
                    mine[f["side"], f["variant"]].append(offset + i)
            reference = str(max(TARGETS)) if k == "native" else k

            def others(side, **match):
                return [i for i, p in enumerate(pipelines)
                        if p["side"] == side and p["seed"] == 0 and p["k"] == reference
                        and usable(p["row"], int(reference)) and all(p[f] == v for f, v in match.items())]

            core_text = [i for i in others("text") if pipelines[i]["core"]]
            core_link = [i for i in others("link") if pipelines[i]["core"]]
            topics = [i for r in ("lda", "nmf_stop", "lsa_stop") for i in others("text", representation=r, source="lead")]
            text_fits = mine.get(("text", "lead"), [])
            for (side, variant), found in mine.items():
                if not found:
                    continue
                row = {"corpus": corpus, "k": k, "kind": kind, "side": side, "variant": variant,
                       "groups_median": f"{np.median([int(fits[i - offset]['k_found']) for i in found]):.1f}",
                       "usable_share": "" if k == "native" else
                       f"{np.mean([usable(fits[i - offset], int(k)) for i in found]):.4f}"}
                columns = {"seed": list(combinations(found, 2))}
                if side == "link":
                    direction = "directed" if variant == "directed" else "sym"
                    leiden = [i for i, p in enumerate(pipelines)
                              if p["side"] == "link" and p["representation"] == "graph" and p["source"] == "body"
                              and p["weighting"] == "plain" and p["direction"] == direction
                              and p["algorithm"] == ("infomap" if k == "native" else "leiden") and p["k"] == k]
                    columns.update(
                        model_with_model=[(i, j) for i in found for j in text_fits],
                        link_with_leiden=[(i, j) for i in found for j in leiden],
                        link_with_text=[(i, j) for i in found for j in core_text],
                        leiden_with_text=[(i, j) for i in leiden for j in core_text])
                else:
                    columns.update(
                        text_with_topics=[(i, j) for i in found for j in topics],
                        text_with_links=[(i, j) for i in found for j in core_link])
                for name, pairs in columns.items():
                    values = [shared_ami(labels, i, j) for i, j in pairs]
                    s = summarize(values)
                    row[name], row[f"n_{name}"] = s["median"], s["n_pairs"]
                tables["block_models"].append(row)
    for i, f in enumerate(fits):
        if f["k_target"] == "native":
            tables["block_model_groups"].append(
                {"corpus": corpus, **{c: f[c] for c in ("side", "variant", "seed", "n_clusters", "k_found",
                                                        "largest_share", "minor_share", "description_length")}})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["export", "collect", "compare"])
    args = ap.parse_args()
    tables: dict[str, list] = {"block_models": [], "block_model_groups": []}
    for step in args.steps:
        for corpus in CORPUS_FILES:
            if step == "export":
                export(corpus)
            elif step == "collect":
                collect(corpus)
            else:
                compare(corpus, tables)
                log(f"{corpus}: compared")
    if "compare" in args.steps:
        for name, rows in tables.items():
            columns = list(dict.fromkeys(c for r in rows for c in r))
            write_tsv(DIRECTORY / f"{name}.tsv", columns, [{c: r.get(c, "") for c in columns} for r in rows])
        log(f"wrote the block model comparison -> {DIRECTORY}")


if __name__ == "__main__":
    main()
