"""How much do the further choices of method_extensions.py move the clusters,
and does any of them change the text-link picture? Run method_comparison.py's
inputs (method_partitions.py) and method_extensions.py first.

All comparisons are within a corpus, between partitions asked for the same
number of clusters, by AMI over the articles both partitions place. "usable"
is method_comparison's balance filter; every summary is also written without it.

choices.tsv     per new option of a choice (direction, weighting, node
                embedding, term weighting, topic model, phrases, reduction,
                algorithm, refits):
  vs_baseline     with the existing options, everything else equal
  vs_seed         with itself from another seed
  to_other_side   with the core pipelines of the other side (text or links)
  baseline_to_other_side
                  the same for the existing options it replaces, on the same
                  articles
  text_link       new reductions and algorithms only: text against links with
                  this option used on both
  baselines.tsv gives vs_baseline for each existing option separately.

dimensions.tsv  per reduction family and number of dimensions, on the vector
                sets that exist at 2, 5, 10 and 50: agreement with the
                10-dimensional version, text against links, between
                algorithms and between vector sets. "linear100" is the
                100-dimensional representation without further reduction.

link_communities.tsv
                the overlapping link communities against text and link
                partitions, by the omega index (the adjusted Rand index when
                neither side overlaps), with the same index between ordinary
                partitions for scale; and each article's main community as a
                partition, by AMI.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from clustering_alternatives import NEW_ALGORITHMS, NEW_REDUCTIONS, omega_index, shared_counts
from corpora import CORPUS_FILES
from detect_link_communities import log
from leiden_stability import read_tsv, write_tsv
from method_comparison import FILTERS, ami, summarize, usable
from method_extensions import EXTENSIONS_DIR
from method_partitions import PARTITIONS_DIR, REDUCTIONS, TARGETS, VECTOR_ALGORITHMS

FIELDS = ["side", "source", "representation", "direction", "weighting", "reduction", "algorithm"]
# choice: (field, new options, existing options)
CHOICES = {
    "link direction": ("direction", ["directed", "coupling", "cocitation"], ["sym"]),
    "hub down-weighting": ("weighting", ["adamic_adar", "hub_penalty"], ["plain", "reciprocal", "similarity"]),
    "node embedding": ("representation", ["deepwalk", "n2v_outward", "n2v_local"], ["spectral", "netmf"]),
    "node2vec refit": ("representation", ["deepwalk2"], ["deepwalk"]),
    "term weighting": ("representation", ["bm25"], ["lsa"]),
    "topic model": ("representation", ["lda"], ["nmf_stop"]),
    "LDA refit": ("representation", ["lda2"], ["lda"]),
    "phrases": ("representation", ["lsa_phrase"], ["lsa_stop"]),
    "reduction": ("reduction", NEW_REDUCTIONS, REDUCTIONS),
    "algorithm": ("algorithm", NEW_ALGORITHMS, VECTOR_ALGORITHMS),
}
DIMENSIONS = [2, 5, 10, 50]
OTHER = {"text": "link", "link": "text"}


def pipeline(row: dict, core: bool) -> dict:
    side, representation = row["side"], row["representation"]
    direction, weighting = ("-", "-") if side == "text" else (row.get("direction", "sym"), row.get("weighting", "plain"))
    if representation.startswith("graph."):
        representation, weighting = "graph", representation.split(".")[1]
    return {"side": side, "source": row["input"], "representation": representation, "direction": direction,
            "weighting": weighting, "reduction": row["reduction"], "algorithm": row["algorithm"],
            "k": row["k_target"], "seed": int(row["seed"]), "core": core, "row": row}


def key(p: dict, without: str | None = None) -> tuple:
    return tuple(p[f] for f in FIELDS if f != without)


def load(corpus: str) -> tuple[list[dict], np.ndarray]:
    pipelines, labels, pages = [], [], []
    for directory, core in ((PARTITIONS_DIR, True), (EXTENSIONS_DIR, False)):
        stored = np.load(directory / f"{corpus}.npz")
        pages.append(stored["page_id"])
        labels.append(stored["labels"])
        pipelines += [pipeline(r, core) for r in read_tsv(directory / f"{corpus}.manifest.tsv")]
    if not np.array_equal(*pages):
        raise ValueError(f"{corpus}: core and extension partitions are of different articles")
    return pipelines, np.concatenate(labels).astype(np.int16)


def shared_ami(labels: np.ndarray, i: int, j: int, restrict: int = -1) -> float:
    """AMI of two partitions over the articles both place (and, if given, a
    third one places)."""
    mask = (labels[i] >= 0) & (labels[j] >= 0)
    if restrict >= 0:
        mask &= labels[restrict] >= 0
    a, b = (np.unique(labels[x][mask], return_inverse=True)[1] for x in (i, j))
    return ami(a, b)


_LABELS: np.ndarray


def _hold(labels: np.ndarray) -> None:
    global _LABELS
    _LABELS = labels


def _scores(chunk: list[tuple]) -> list[float]:
    return [shared_ami(_LABELS, *pair) for pair in chunk]


def score(labels: np.ndarray, pairs: list[tuple], workers: int) -> dict[tuple, float]:
    chunks = [pairs[i:i + 500] for i in range(0, len(pairs), 500)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_hold, initargs=(labels,)) as pool:
        values = [v for found in pool.map(_scores, chunks) for v in found]
    return dict(zip(pairs, values))


def plan(pipelines: list[dict], k: str, good: set[int]) -> tuple[list, list, list]:
    """The pairs each summary needs: (table rows as {identity, {column: pairs}})
    for choices, baselines and dimensions. good: the pipelines to keep."""
    here = [i for i, p in enumerate(pipelines) if p["k"] == k and i in good]
    first = [i for i in here if pipelines[i]["seed"] == 0]
    by_key = defaultdict(list)
    for i in here:
        by_key[key(pipelines[i])].append(i)
    other = {s: [i for i in first if pipelines[i]["core"] and pipelines[i]["side"] == s] for s in OTHER}

    choices, baselines, dimensions = [], [], []
    for choice, (field, new, existing) in CHOICES.items():
        rest = defaultdict(list)
        for i in first:
            rest[key(pipelines[i], field)].append(i)
        for option in new:
            for side in ("text", "link"):
                mine = [i for i in first if pipelines[i][field] == option and pipelines[i]["side"] == side
                        and (field != "weighting" or pipelines[i]["direction"] == "sym")]
                if not mine:
                    continue
                columns = defaultdict(list)
                separate = defaultdict(list)
                counterparts = set()
                for i in mine:
                    for j in rest[key(pipelines[i], field)]:
                        if pipelines[j][field] in existing:
                            columns["vs_baseline"].append((i, j, -1))
                            separate[pipelines[j][field]].append((i, j, -1))
                            counterparts.add((j, i))
                    columns["vs_seed"] += [(i, j, -1) for j in by_key[key(pipelines[i])] if pipelines[j]["seed"] > 0]
                    columns["to_other_side"] += [(i, o, -1) for o in other[OTHER[side]]]
                # the same articles: restricted to those the new pipeline places
                columns["baseline_to_other_side"] += [
                    (j, o, i) for j, i in sorted(counterparts) for o in other[OTHER[side]]]
                if field in ("reduction", "algorithm"):
                    across = [j for j in first if pipelines[j][field] == option and pipelines[j]["side"] != side]
                    partner = "algorithm" if field == "reduction" else "reduction"
                    columns["text_link"] += [(i, j, -1) for i in mine for j in across
                                             if pipelines[i][partner] == pipelines[j][partner]]
                identity = {"choice": choice, "option": option, "side": side}
                choices.append((identity, columns, mine))
                baselines += [({**identity, "baseline": b}, {"vs_baseline": v}, mine) for b, v in separate.items()]

    for family in ("pca", "umap", "linear"):
        for dim in DIMENSIONS if family != "linear" else [100]:
            reduction = f"{family}{dim}"
            sets = dimension_sets(pipelines, first, reduction)
            if not sets:
                continue
            columns = defaultdict(list)
            for a, (i, set_i) in enumerate(sets):
                p = pipelines[i]
                if family != "linear" and dim != 10:
                    columns[f"vs_10_{p['side']}"] += [
                        (i, j, -1) for j, set_j in dimension_sets(pipelines, first, f"{family}10")
                        if set_j == set_i and pipelines[j]["algorithm"] == p["algorithm"]]
                for j, set_j in sets[a + 1:]:
                    q = pipelines[j]
                    if p["side"] != q["side"]:
                        if p["algorithm"] == q["algorithm"]:
                            columns["text_link"].append((i, j, -1))
                    elif set_i == set_j:
                        columns[f"between_algorithms_{p['side']}"].append((i, j, -1))
                    elif p["algorithm"] == q["algorithm"]:
                        columns[f"between_sets_{p['side']}"].append((i, j, -1))
            dimensions.append(({"reduction": family, "dimensions": dim}, columns, [i for i, _ in sets]))
    return choices, baselines, dimensions


def dimension_sets(pipelines: list[dict], first: list[int], reduction: str) -> list[tuple[int, tuple]]:
    """(pipeline, vector set) for the core-algorithm pipelines at one reduction,
    over the sets that exist at every swept dimension (not the 50-dimensional
    NMF and LDA ones). linear100 takes lsa's own 100 dimensions as they are."""
    out = []
    for i in first:
        p = pipelines[i]
        if p["algorithm"] not in VECTOR_ALGORITHMS or p["reduction"] == "graph":
            continue
        if p["representation"] in ("nmf", "nmf_stop", "lda", "lda2", "deepwalk", "deepwalk2",
                                   "n2v_outward", "n2v_local"):
            continue
        if p["side"] == "link" and (p["direction"], p["weighting"]) != ("sym", "plain"):
            continue
        native_100 = (reduction == "linear100" and p["reduction"] == "native"
                      and p["representation"] in ("lsa", "lsa_stop"))
        if p["reduction"] == reduction or native_100:
            out.append((i, (p["side"], p["source"], p["representation"])))
    return out


def link_community_rows(corpus: str, pipelines: list[dict], labels: np.ndarray) -> list[dict]:
    stored = np.load(EXTENSIONS_DIR / f"{corpus}.linkcomm.npz")
    counts = stored["counts"]
    overlap = shared_counts(counts)
    members = (counts > 0).sum(axis=0)
    shape = {"corpus": corpus, "density": f"{float(stored['density']):.4f}",
             "communities": counts.shape[1], "communities_10plus": int((members >= 10).sum()),
             "memberships_per_article": f"{(counts > 0).sum() / len(counts):.2f}",
             "articles_in_several": f"{((counts > 0).sum(axis=1) > 1).mean():.4f}"}
    k = str(max(TARGETS))
    core = {s: [i for i, p in enumerate(pipelines) if p["core"] and p["side"] == s and p["seed"] == 0
                and p["k"] == k and usable(p["row"], int(k))] for s in OTHER}
    rows = []
    for side, mine in core.items():
        values = [omega_index(overlap, shared_counts(np.eye(int(labels[i].max()) + 1)[labels[i]])) for i in mine]
        rows.append({**shape, "comparison": f"overlapping communities with {side} partitions",
                     "measure": "omega", "k": k, **summarize(values)})
    for name, left, right in (("text with link partitions", "text", "link"), ("link with link partitions", "link", "link")):
        values = [adjusted_rand_score(labels[i], labels[j]) for i in core[left] for j in core[right]
                  if left != right or i < j]
        rows.append({**shape, "comparison": name, "measure": "omega", "k": k, **summarize(values)})
    for target in TARGETS:
        main = next(i for i, p in enumerate(pipelines) if p["algorithm"] == "ahn" and p["k"] == str(target))
        for side in OTHER:
            values = [shared_ami(labels, main, i) for i, p in enumerate(pipelines)
                      if p["core"] and p["side"] == side and p["seed"] == 0 and p["k"] == str(target)
                      and usable(p["row"], target)]
            rows.append({**shape, "comparison": f"main community with {side} partitions", "measure": "ami",
                         "k": target, "usable": int(usable(pipelines[main]["row"], target)), **summarize(values)})
    return rows


def main() -> None:
    workers = int(os.environ.get("WORKERS", 4))
    tables: dict[str, list] = {n: [] for n in ("choices", "baselines", "dimensions", "link_communities")}
    for corpus in CORPUS_FILES:
        pipelines, labels = load(corpus)
        planned = []
        for k in map(str, TARGETS):
            everything = {i for i, p in enumerate(pipelines) if p["k"] == k}
            for name in FILTERS:
                keep = {i for i in everything if usable(pipelines[i]["row"], int(k))} if name == "usable" else everything
                for table, found in zip(("choices", "baselines", "dimensions"), plan(pipelines, k, keep)):
                    for identity, columns, mine in found:
                        total = sum(pipelines[i]["k"] == k and pipelines[i]["seed"] == 0 for i in everything)
                        row = {"corpus": corpus, "k": k, "filter": name, **identity, "n_pipelines": len(mine)}
                        if table == "choices":
                            field = CHOICES[identity["choice"]][0]
                            built = [i for i in everything if pipelines[i]["seed"] == 0
                                     and pipelines[i][field] == identity["option"]
                                     and pipelines[i]["side"] == identity["side"]
                                     and (field != "weighting" or pipelines[i]["direction"] == "sym")]
                            good = [i for i in built if usable(pipelines[i]["row"], int(k))]
                            row["usable_share"] = f"{len(good) / len(built):.4f}"
                            row["placed_share"] = f"{np.mean([float(pipelines[i]['row'].get('placed_share') or 1) for i in built]):.4f}"
                        planned.append((table, row, columns))
        pairs = sorted({p for _, _, columns in planned for found in columns.values() for p in found})
        log(f"{corpus}: {len(pipelines)} partitions, {len(pairs)} pairs")
        values = score(labels, pairs, workers)
        for table, row, columns in planned:
            for column, found in columns.items():
                v = [values[p] for p in found]
                row[column] = f"{np.median(v):.4f}" if v else ""
                row[f"n_{column}"] = len(v)
            tables[table].append(row)
        tables["link_communities"] += link_community_rows(corpus, pipelines, labels)
        log(f"{corpus}: done")
    for name, rows in tables.items():
        columns = list(dict.fromkeys(c for r in rows for c in r))
        write_tsv(EXTENSIONS_DIR / f"{name}.tsv", columns, [{c: r.get(c, "") for c in columns} for r in rows])
    log(f"wrote the extension comparison -> {EXTENSIONS_DIR}")


if __name__ == "__main__":
    main()
