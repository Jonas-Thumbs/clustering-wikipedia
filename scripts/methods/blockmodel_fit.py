"""Degree-corrected block models on the links, and the same model family on the
text (hierarchical SBM topic model, Gerlach, Peixoto & Altmann 2018), for the
method comparison. Needs graph-tool, which pip cannot install, so this script
runs under a separate interpreter and reads and writes plain files only:

    method_blockmodels.py export                  (project venv)
    <graph-tool python> scripts/methods/blockmodel_fit.py
    method_blockmodels.py collect compare         (project venv)

Links (body links among the shared articles), undirected and directed:
  nested   description length chooses the number of groups; every level of the
           hierarchy is kept
  flat     the number of groups fixed to each target
Text (lead sections, the tokens of nmf_stop and lda): the bipartite network of
articles and words, words and articles never sharing a group.
  nested   as above
  flat     the total number of groups (articles' plus words') searched until
           the articles' groups of MAJOR+ members are closest to the target

Writes data/derived/methods/blockmodel/cache/*.json, one per fit; existing
files are kept.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

DIRECTORY = Path(__file__).resolve().parents[2] / "data" / "derived" / "methods" / "blockmodel"
INPUTS_DIR = DIRECTORY / "inputs"
CACHE_DIR = DIRECTORY / "cache"
SEEDS = [0, 1, 2]
BASE_SEED = 5731
TARGETS = [8, 15, 30]
MAJOR = 10
SEARCH = 5            # fits allowed when matching the text model to a target


def seeded(seed: int):
    import graph_tool.all as gt
    gt.seed_rng(BASE_SEED + seed)
    np.random.seed(BASE_SEED + seed)
    return gt


def major(labels: np.ndarray) -> int:
    return int((np.unique(labels, return_counts=True)[1] >= MAJOR).sum())


def link_graph(gt, n: int, edges: np.ndarray, directed: bool):
    g = gt.Graph(directed=directed)
    g.add_vertex(n)
    g.add_edge_list(edges)
    return g


def bipartite_graph(gt, n: int, doc: np.ndarray, word: np.ndarray, count: np.ndarray):
    """(graph, model arguments): articles are vertices 0..n-1, words follow."""
    vocabulary = int(word.max()) + 1
    g = gt.Graph(directed=False)
    g.add_vertex(n + vocabulary)
    weight = g.new_edge_property("int")
    g.add_edge_list(np.column_stack([doc, word + n, count]), eprops=[weight])
    kind = g.new_vertex_property("int")
    kind.a = np.r_[np.zeros(n, dtype=int), np.ones(vocabulary, dtype=int)]
    return g, {"eweight": weight, "clabel": kind, "pclabel": kind, "deg_corr": True}


def fit_nested(gt, g, arguments: dict, n: int) -> tuple[list[np.ndarray], float]:
    """(labels of the first n vertices at every level that splits them, finest
    first; description length)."""
    state = gt.minimize_nested_blockmodel_dl(g, base_state_args=arguments)
    levels = []
    for level in range(len(state.get_levels())):
        labels = np.array(state.project_level(level).get_blocks().a[:n])
        if len(np.unique(labels)) < 2:
            break
        levels.append(labels)
    return levels or [np.zeros(n, dtype=int)], float(state.entropy())


def fit_flat(gt, g, arguments: dict, groups: int) -> tuple[np.ndarray, float]:
    state = gt.minimize_blockmodel_dl(g, state_args=arguments,
                                      multilevel_mcmc_args={"B_min": groups, "B_max": groups})
    return np.array(state.get_blocks().a), float(state.entropy())


def fit_text_to_target(gt, g, arguments: dict, n: int, k: int) -> tuple[np.ndarray, float, int]:
    """The flat bipartite fit whose article groups of MAJOR+ members are
    closest to k: the total number of groups is scaled until they match."""
    total, tried, best = 2 * k, set(), None
    for _ in range(SEARCH):
        tried.add(total)
        labels, length = fit_flat(gt, g, arguments, total)
        found = major(labels[:n])
        if best is None or abs(found - k) < best[0]:
            best = (abs(found - k), labels[:n], length, total)
        if found == k:
            break
        scaled = int(round(total * k / max(found, 1)))
        scaled = min(max(scaled, 4), 6 * k)
        while scaled in tried:
            scaled += 1 if found < k else -1
        if scaled < 4:
            break
        total = scaled
    return best[1], best[2], best[3]


def run(job: tuple) -> str:
    corpus, side, variant, kind, k, seed = job
    started = time.time()
    stored = np.load(INPUTS_DIR / f"{corpus}.npz")
    gt = seeded(seed)
    n = len(stored["page_id"])
    if side == "link":
        directed = variant == "directed"
        g = link_graph(gt, n, stored["arcs" if directed else "edges"], directed)
        arguments = {"deg_corr": True}
    else:
        g, arguments = bipartite_graph(gt, n, stored["doc"], stored["word"], stored["count"])
    out = {"corpus": corpus, "side": side, "variant": variant, "kind": kind, "k_target": k, "seed": seed}
    if kind == "nested":
        levels, length = fit_nested(gt, g, arguments, n)
        out["levels"] = [x.tolist() for x in levels]
    elif side == "link":
        labels, length = fit_flat(gt, g, arguments, k)
        out["labels"] = labels[:n].tolist()
    else:
        labels, length, total = fit_text_to_target(gt, g, arguments, n, k)
        out.update(labels=labels.tolist(), total_groups=total)
    out.update(description_length=length, seconds=round(time.time() - started, 1))
    path = cache_path(job)
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(out))
    temporary.replace(path)
    return f"{path.name} {out['seconds']}s"


def cache_path(job: tuple) -> Path:
    return CACHE_DIR / (".".join(map(str, job)) + ".json")


def jobs_for(corpus: str) -> list[tuple]:
    jobs = []
    for side, variant in (("link", "undirected"), ("link", "directed"), ("text", "lead")):
        jobs += [(corpus, side, variant, "nested", "native", s) for s in SEEDS]
        jobs += [(corpus, side, variant, "flat", k, s) for k in TARGETS for s in SEEDS]
    return jobs


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    corpora = sorted(p.stem for p in INPUTS_DIR.glob("*.npz"))
    jobs = [j for c in corpora for j in jobs_for(c) if not cache_path(j).exists()]
    # links first: they are quick
    jobs.sort(key=lambda j: (j[1] == "text", j[3] == "flat" and j[1] == "text", j[5]))
    log(f"{len(jobs)} fits to run")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        waiting = {pool.submit(run, j): j for j in jobs}
        failed = 0
        for done, future in enumerate(as_completed(waiting), 1):
            if future.exception() is not None:
                failed += 1
                log(f"FAILED {waiting[future]}: {future.exception()!r}")
            else:
                log(f"{done}/{len(jobs)} {future.result()}")
    log(f"{failed} fits failed")


if __name__ == "__main__":
    main()
