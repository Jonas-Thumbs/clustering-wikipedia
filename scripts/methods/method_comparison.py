"""Is the difference between text and links larger than the difference between
reasonable ways of clustering either one? Run method_partitions.py first.

All comparisons are within one corpus, on the same articles, between
partitions asked for the same number of clusters (TARGETS), by AMI.

A partition is "usable" at target K if its number of clusters with 10+
articles is within OFF_TARGET of K, no cluster holds more than MAX_LARGEST of
the articles, and no more than MAX_MINOR of the articles sit outside the 10+
clusters. These limits were set before any agreement was computed; every
summary is also written without the filter ("all").

1. One choice at a time. Pairs of pipelines on the same side that differ in
   exactly one choice (seed, input, tokens, representation, reduction,
   algorithm, links, weighting, objective, embedding), against pairs that
   differ in the data: text with links, both over all pairs and with the same
   reduction and algorithm on both.
2. Share of variation. For the vector-based pipelines of both sides, the share
   of the squared distances (1 - AMI) between partitions that lies between the
   levels of a factor (the R^2 of PERMANOVA, Anderson 2001). Descriptive.
3. Which articles end up together. T and L give, for each pair of articles,
   the share of text and of link pipelines grouping them. Random halves of
   equal size are drawn from each side's pipelines, so that "do two sets of
   text methods agree" and "do text methods agree with link methods" are
   measured on equal footing:
     kept    of the pairs one half groups in most pipelines (>= MOST), the
             share the other half also does
     profile per article, the cosine between its two rows of co-grouping shares
4. Native cluster counts (HDBSCAN, Infomap) against the pipelines at the
   largest target.

Writes to data/derived/methods/:
  pipelines.tsv       per partition: usable, mean AMI with each side
  factor_effects.tsv  (1) per corpus, target, filter
  separation.tsv      probability that a same-side pair agrees more than a
                      text-link pair; the largest text-link agreement
  variance.tsv        (2)
  cogrouping.tsv      (3) per corpus and target
  native.tsv          (4)
  {corpus}.articles.tsv  per article: text-link profile cosine and the two
                      within-side values at each target
  {corpus}.ami.K{k}.npy  full AMI matrix, in the order of pipelines.tsv
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.metrics.cluster import expected_mutual_information

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from corpora import CORPUS_FILES
from detect_link_communities import LINKS_DIR, log
from leiden_stability import read_tsv, write_tsv
from link_community_analysis import load_graph
from method_features import METHODS_DIR
from method_partitions import PARTITIONS_DIR, TARGETS

SEED = 5732
OFF_TARGET = 0.25
MAX_LARGEST = 0.5
MAX_MINOR = 0.25
N_SPLITS = 20
MOST = 0.5
FILTERS = ["usable", "all"]
# the choices that describe a pipeline; "-" where a choice does not apply
CHOICES = ["input", "tokens", "representation", "reduction", "algorithm", "links",
           "weighting", "embedding"]
FACTORS = {
    "text": ["seed", "input", "tokens", "representation", "reduction", "algorithm"],
    "link": ["seed", "links", "weighting", "objective", "embedding", "reduction", "algorithm"],
}


def describe(row: dict) -> dict:
    """The manifest row as a pipeline's choices."""
    d = dict.fromkeys(CHOICES, "-")
    d.update(side=row["side"], reduction=row["reduction"], algorithm=row["algorithm"])
    if row["side"] == "text":
        family, _, variant = row["representation"].partition("_")
        d.update(input=row["input"], representation=family)
        if family in ("lsa", "nmf"):
            d["tokens"] = variant or "default"
    elif row["reduction"] == "graph":
        d.update(links=row["input"], weighting=row["representation"].split(".")[1])
    else:
        d.update(links=row["input"], embedding=row["representation"])
    return d


def usable(row: dict, k: int) -> bool:
    return (abs(int(row["k_found"]) - k) <= OFF_TARGET * k
            and float(row["largest_share"]) <= MAX_LARGEST
            and float(row["minor_share"]) <= MAX_MINOR)


def one_choice_apart(a: dict, b: dict, factor: str) -> bool:
    """Do two same-side pipelines (descriptions with a seed) differ in the
    named factor and nothing else?"""
    if a["side"] != b["side"]:
        return False
    different = {c for c in [*CHOICES, "seed"] if a[c] != b[c]}
    on_graph = a["reduction"] == "graph" and b["reduction"] == "graph"
    if factor == "seed":
        return different == {"seed"}
    if a["seed"] != 0 or b["seed"] != 0:
        return False
    if factor == "objective":
        return on_graph and different == {"algorithm"}
    if factor == "algorithm":
        return not on_graph and different == {"algorithm"}
    if factor == "reduction":
        return "graph" not in (a["reduction"], b["reduction"]) and different == {"reduction"}
    if factor == "representation":
        # lsa, nmf and the sentence models on default tokens
        return (different <= {"representation", "tokens"} and "representation" in different
                and "stop" not in (a["tokens"], b["tokens"]))
    if factor == "tokens":
        return different == {"tokens"}
    return different == {factor}


def pair_values(matrix: np.ndarray, rows: list[int], columns: list[int]) -> np.ndarray:
    return matrix[np.ix_(rows, columns)].ravel()


def summarize(values) -> dict:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n_pairs": 0, "median": "", "q25": "", "q75": "", "mean": ""}
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return {"n_pairs": len(values), "median": f"{median:.4f}", "q25": f"{q25:.4f}",
            "q75": f"{q75:.4f}", "mean": f"{values.mean():.4f}"}


def factor_values(matrix: np.ndarray, pipelines: list[dict], keep: list[int]) -> dict[tuple[str, str], list]:
    """{(side, factor): AMI of every kept pair}; side "data" holds text-link pairs."""
    out: dict[tuple[str, str], list] = {(s, f): [] for s, factors in FACTORS.items() for f in factors}
    out.update({("data", "any pipeline"): [], ("data", "same reduction and algorithm"): [],
                ("data", "main pipelines"): []})
    for i, j in combinations(keep, 2):
        a, b = pipelines[i], pipelines[j]
        if a["side"] == b["side"]:
            for factor in FACTORS[a["side"]]:
                if one_choice_apart(a, b, factor):
                    out[a["side"], factor].append(matrix[i, j])
        elif a["seed"] == 0 and b["seed"] == 0:
            out["data", "any pipeline"].append(matrix[i, j])
            if a["reduction"] == b["reduction"] and a["algorithm"] == b["algorithm"]:
                out["data", "same reduction and algorithm"].append(matrix[i, j])
            text, link = (a, b) if a["side"] == "text" else (b, a)
            # the closest thing to the project's headline comparison: Sentence-BERT
            # clusters against Leiden on the body links
            if (text["representation"] == "minilm" and text["input"] == "lead"
                    and text["reduction"] == "umap10" and text["algorithm"] == "kmeans"
                    and link["links"] == "body" and link["weighting"] == "plain"
                    and link["algorithm"] == "leiden"):
                out["data", "main pipelines"].append(matrix[i, j])
    return out


def separation(within: np.ndarray, between: np.ndarray) -> float:
    """P(a within value exceeds a between value), ties counted half."""
    ordered = np.sort(between)
    below = np.searchsorted(ordered, within, side="left")
    through = np.searchsorted(ordered, within, side="right")
    return float((below + through).mean() / (2 * len(between)))


def explained(distance: np.ndarray, labels: list) -> float:
    """PERMANOVA R^2 of a grouping of the items of a distance matrix."""
    squared = distance ** 2
    np.fill_diagonal(squared, 0.0)
    total = squared.sum() / (2 * len(labels))
    within = 0.0
    for level in set(labels):
        members = [i for i, x in enumerate(labels) if x == level]
        within += squared[np.ix_(members, members)].sum() / (2 * len(members))
    return float(1 - within / total)


def together(labels: np.ndarray) -> np.ndarray:
    """articles x articles: are the two in the same cluster?"""
    out = labels[:, None] == labels[None, :]
    np.fill_diagonal(out, False)
    return out


def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(axis=1), norms, out=np.zeros(len(a)), where=norms > 0)


def kept_share(first: np.ndarray, second: np.ndarray) -> float:
    chosen = first >= MOST
    return float((second[chosen] >= MOST).mean()) if chosen.any() else np.nan


def cogrouping(text: np.ndarray, link: np.ndarray, rng: np.random.Generator) -> tuple[dict, dict]:
    """text, link: pipelines x articles x articles, bool. Returns (corpus
    summary, per-article arrays), averaged over random halves of the pipelines."""
    n = text.shape[1]
    kept = {k: [] for k in ("kept_text_text", "kept_link_link", "kept_text_link", "kept_link_text")}
    base = {"text": [], "link": []}
    profile = {k: np.zeros(n) for k in ("text_text", "link_link", "text_link")}
    halves_scores = []
    # the same number of pipelines in every half, whichever side has fewer
    half = min(len(text), len(link)) // 2
    for _ in range(N_SPLITS):
        share = {}
        for name, stack in (("text", text), ("link", link)):
            order = rng.permutation(len(stack))
            share[name] = [stack[order[:half]].mean(axis=0, dtype=np.float32),
                           stack[order[half:2 * half]].mean(axis=0, dtype=np.float32)]
        (t1, t2), (l1, l2) = share["text"], share["link"]
        kept["kept_text_text"] += [kept_share(t1, t2), kept_share(t2, t1)]
        kept["kept_link_link"] += [kept_share(l1, l2), kept_share(l2, l1)]
        kept["kept_text_link"] += [kept_share(t1, l1), kept_share(t2, l2)]
        kept["kept_link_text"] += [kept_share(l1, t1), kept_share(l2, t2)]
        off = ~np.eye(n, dtype=bool)
        base["text"].append(float((t1[off] >= MOST).mean()))
        base["link"].append(float((l1[off] >= MOST).mean()))
        profile["text_text"] += row_cosine(t1, t2)
        profile["link_link"] += row_cosine(l1, l2)
        cross = [row_cosine(t1, l1), row_cosine(t2, l2)]
        profile["text_link"] += (cross[0] + cross[1] + row_cosine(t1, l2) + row_cosine(t2, l1)) / 4
        # how well one half of all methods reproduces the per-article ranking of the other
        halves_scores.append(spearmanr(cross[0], cross[1]).statistic)
    for key in profile:
        profile[key] /= N_SPLITS
    summary = {k: float(np.nanmean(v)) for k, v in kept.items()}
    summary.update(pairs_grouped_text=float(np.mean(base["text"])),
                   pairs_grouped_link=float(np.mean(base["link"])))
    summary.update({f"profile_{k}": float(np.median(v)) for k, v in profile.items()})
    summary["share_below_both"] = float(np.mean(
        profile["text_link"] < np.minimum(profile["text_text"], profile["link_link"])))
    r = float(np.mean(halves_scores))
    summary["article_ranking_reliability"] = 2 * r / (1 + r)
    return summary, profile


def ami(a: np.ndarray, b: np.ndarray) -> float:
    """sklearn's adjusted_mutual_info_score for labels 0..k-1, without its input
    checks, which take most of its time over tens of thousands of pairs."""
    ka, kb, n = int(a.max()) + 1, int(b.max()) + 1, len(a)
    if ka == kb == 1:
        return 1.0
    table = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb)
    rows, columns = table.sum(1), table.sum(0)
    i, j = np.nonzero(table)
    shared = table[i, j]
    mutual = max(float(np.sum(shared / n * np.log(shared * n / (rows[i] * columns[j])))), 0.0)
    entropy = [-float(np.sum(t[t > 0] / n * np.log(t[t > 0] / n))) for t in (rows, columns)]
    expected = expected_mutual_information(table, n)
    denominator = sum(entropy) / 2 - expected
    tiny = np.finfo(float).eps
    denominator = min(denominator, -tiny) if denominator < 0 else max(denominator, tiny)
    return float((mutual - expected) / denominator)


def ami_row(labels: np.ndarray, i: int) -> list[float]:
    labels = labels.astype(np.int64)
    return [ami(labels[i], labels[j]) for j in range(i + 1, len(labels))]


def ami_matrix(labels: np.ndarray, pool: ProcessPoolExecutor) -> np.ndarray:
    out = np.eye(len(labels))
    rows = pool.map(ami_row, [labels] * len(labels), range(len(labels)), chunksize=1)
    for i, values in enumerate(rows):
        out[i, i + 1:] = out[i + 1:, i] = values
    return out


def analyse(corpus: str, pool: ProcessPoolExecutor, tables: dict[str, list]) -> None:
    stored = np.load(PARTITIONS_DIR / f"{corpus}.npz")
    page_ids, labels = stored["page_id"], stored["labels"].astype(np.int64)
    manifest = read_tsv(PARTITIONS_DIR / f"{corpus}.manifest.tsv")
    all_ids, g, _ = load_graph(corpus, "body")
    degree = dict(zip(all_ids, g.degree()))
    titles_file = LINKS_DIR.parent / "features" / f"{corpus}_titles.json"
    titles = dict(zip(
        (int(p) for p in np.load(titles_file.with_name(f"{corpus}_page_ids.npy"))),
        json.loads(titles_file.read_text(encoding="utf-8"))))
    articles = [{"page_id": int(p), "title": titles.get(int(p), ""), "degree": degree[int(p)]} for p in page_ids]
    profiles_by_k = {}

    for k in TARGETS:
        index = [i for i, r in enumerate(manifest) if r["k_target"] == str(k)]
        pipelines = [{**describe(manifest[i]), "seed": int(manifest[i]["seed"])} for i in index]
        matrix = ami_matrix(labels[index].astype(np.int16), pool)
        np.save(METHODS_DIR / f"{corpus}.ami.K{k}.npy", matrix)
        good = [j for j, i in enumerate(index) if usable(manifest[i], k)]
        key = {"corpus": corpus, "k": k}
        for name in FILTERS:
            keep = good if name == "usable" else list(range(len(index)))
            for (side, factor), values in factor_values(matrix, pipelines, keep).items():
                tables["factor_effects"].append(
                    {**key, "filter": name, "side": side, "factor": factor, **summarize(values)})

            first = [j for j in keep if pipelines[j]["seed"] == 0]
            side = {s: [j for j in first if pipelines[j]["side"] == s] for s in ("text", "link")}
            between = pair_values(matrix, side["text"], side["link"])
            row = {**key, "filter": name, "n_text": len(side["text"]), "n_link": len(side["link"]),
                   "between_median": f"{np.median(between):.4f}", "between_max": f"{between.max():.4f}"}
            for s, members in side.items():
                within = matrix[np.ix_(members, members)][np.triu_indices(len(members), 1)]
                row[f"within_{s}_median"] = f"{np.median(within):.4f}"
                row[f"within_{s}_beats_between"] = f"{separation(within, between):.4f}"
            tables["separation"].append(row)

            vectors = [j for j in first if pipelines[j]["reduction"] != "graph"]
            distance = 1 - matrix[np.ix_(vectors, vectors)]
            mine = [pipelines[j] for j in vectors]
            for factor, groups in {
                "data (text or links)": [p["side"] for p in mine],
                "representation (includes data)": [(p["side"], p["representation"], p["embedding"]) for p in mine],
                "reduction": [p["reduction"] for p in mine],
                "algorithm": [p["algorithm"] for p in mine],
            }.items():
                tables["variance"].append({**key, "filter": name, "factor": factor, "n": len(mine),
                                           "r2": f"{explained(distance, groups):.4f}"})

        for j, i in enumerate(index):
            others = {s: [o for o in good if o != j and pipelines[o]["side"] == s and pipelines[o]["seed"] == 0]
                      for s in ("text", "link")}
            tables["pipelines"].append({
                **{c: manifest[i][c] for c in ("side", "input", "representation", "reduction", "algorithm",
                                               "seed", "k_found", "largest_share", "minor_share")},
                **key, "position": j, "usable": int(j in good),
                **{f"ami_with_{s}": f"{matrix[j, o].mean():.4f}" if o else "" for s, o in others.items()},
            })

        stacks = {s: np.stack([together(labels[index[j]]) for j in good
                               if pipelines[j]["side"] == s and pipelines[j]["seed"] == 0])
                  for s in ("text", "link")}
        rng = np.random.default_rng([SEED, list(CORPUS_FILES).index(corpus), k])
        summary, profile = cogrouping(stacks["text"], stacks["link"], rng)
        score = profile["text_link"]
        extra = {"spearman_with_log_degree": spearmanr(score, np.log([a["degree"] for a in articles])).statistic}
        earlier = LINKS_DIR.parent / "divergence" / f"{corpus}.article_stats.tsv"
        if earlier.exists():
            ndi = {int(r["page_id"]): float(r["ndi_percentile"]) for r in read_tsv(earlier) if r["ndi_percentile"]}
            both = [i for i, a in enumerate(articles) if a["page_id"] in ndi]
            extra["spearman_with_ndi_percentile"] = spearmanr(
                1 - score[both], [ndi[articles[i]["page_id"]] for i in both]).statistic
        tables["cogrouping"].append({**key, "n_articles": len(page_ids),
                                     "n_text": len(stacks["text"]), "n_link": len(stacks["link"]),
                                     **{c: f"{v:.4f}" for c, v in {**summary, **extra}.items()}})
        profiles_by_k[k] = profile
        log(f"{corpus} K={k}: {len(good)}/{len(index)} partitions usable")

    for i, a in enumerate(articles):
        for k, profile in profiles_by_k.items():
            a.update({f"{name}_K{k}": f"{values[i]:.4f}" for name, values in profile.items()})
    write_tsv(METHODS_DIR / f"{corpus}.articles.tsv", list(articles[0]), articles)

    native = [i for i, r in enumerate(manifest) if r["k_target"] == "native" and r["seed"] == "0"]
    k = max(TARGETS)
    reference = [i for i, r in enumerate(manifest) if r["k_target"] == str(k) and r["seed"] == "0" and usable(r, k)]
    for algorithm in ("hdbscan", "infomap"):
        mine = [i for i in native if manifest[i]["algorithm"] == algorithm]
        for side in sorted({manifest[i]["side"] for i in mine}):
            here = [i for i in mine if manifest[i]["side"] == side]
            counts = [int(manifest[i]["k_found"]) for i in here]
            for other in ("text", "link"):
                against = [j for j in reference if manifest[j]["side"] == other]
                values = [adjusted_mutual_info_score(labels[i], labels[j]) for i in here for j in against]
                tables["native"].append({
                    "corpus": corpus, "algorithm": algorithm, "side": side, "against": other,
                    "major_clusters_median": f"{np.median(counts):.1f}", **summarize(values)})


def main() -> None:
    tables: dict[str, list] = {n: [] for n in
                               ("pipelines", "factor_effects", "separation", "variance", "cogrouping", "native")}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4))) as pool:
        for corpus in CORPUS_FILES:
            analyse(corpus, pool, tables)
    for name, rows in tables.items():
        columns = list(dict.fromkeys(c for r in rows for c in r))
        write_tsv(METHODS_DIR / f"{name}.tsv", columns, [{c: r.get(c, "") for c in columns} for r in rows])
    log(f"wrote the method comparison -> {METHODS_DIR}")


if __name__ == "__main__":
    main()
