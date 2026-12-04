"""Partitions of the same articles under many pipeline choices, for
method_comparison.py. Run method_features.py first.

Articles: the largest connected component of each corpus's body-link graph,
so every pipeline, text or link, groups exactly the same set. Text vectors are
fitted on the whole corpus and then cut to that set. Link pipelines never read
text; text pipelines never read links.

Text pipeline = vector set (method_features.py) x reduction x algorithm.
Link pipeline, either
  on the graph:   links (body, both) x edge weighting x objective
                    plain       every link 1
                    reciprocal  2 when the two articles link to each other
                    similarity  cosine overlap of the two closed neighbourhoods
  on a vector:    links x node embedding x reduction x algorithm
                    spectral    eigenvectors of the normalized adjacency
                    netmf       matrix factorization form of DeepWalk
                                (Qiu et al. 2018), window 10, 1 negative

reduction   native (unit vectors), pca10, umap10 (cosine, 25 neighbours)
algorithm   vectors: kmeans, ward, knn_leiden (Leiden on the 15-nearest-
            neighbour graph of the vectors: the link side's algorithm on text)
            graphs: leiden (modularity), leiden_cpm (constant Potts model)
Native cluster counts, as a separate set: infomap (graphs) and hdbscan
(vectors, on umap10, settings of the text pipeline; noise joins the nearest
cluster so that every article has a label).

Every algorithm except the native two is run at each cluster count in TARGETS.
For Leiden the resolution is searched until the number of communities with at
least MAJOR articles matches: sparse graphs shed many tiny communities, which
would otherwise use up the count while one community held most articles. (For
the same reason walktrap and fast-greedy, cut at a given count, are left out.)
Pipelines with a random part are repeated over SEEDS.

Writes data/derived/methods/partitions/{corpus}.npz (page_id, labels:
partitions x articles) and {corpus}.manifest.tsv, one row per partition.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import igraph as ig
import leidenalg as la
import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from corpora import CORPUS_FILES
from detect_link_communities import EDGE_FILE_SUFFIX, LINKS_DIR, log
from leiden_stability import write_tsv
from link_graph import read_edges_tsv
from link_community_analysis import load_graph
from method_features import FEATURES_DIR, METHODS_DIR, TEXT_SETS

PARTITIONS_DIR = METHODS_DIR / "partitions"
CACHE_DIR = METHODS_DIR / "cache"
SEEDS = [0, 1, 2]
BASE_SEED = 5731
TARGETS = [8, 15, 30]
LINK_SOURCES = ["body", "both"]
WEIGHTINGS = ["plain", "reciprocal", "similarity"]
EMBEDDINGS = ["spectral", "netmf"]
REDUCTIONS = ["native", "pca10", "umap10"]
VECTOR_ALGORITHMS = ["kmeans", "ward", "knn_leiden"]
GRAPH_ALGORITHMS = {"leiden": la.RBConfigurationVertexPartition, "leiden_cpm": la.CPMVertexPartition}
# resolution ranges searched; CPM's resolution is on the scale of a link density
RESOLUTION_RANGE = {"leiden": (0.2, 10.0), "leiden_cpm": (1e-3, 1.0)}
GRID = 18
REFINE = 5
MAJOR = 10             # smallest community counted when matching a target
EMBEDDING_DIM = 64
KNN = 15
MANIFEST = [
    "index", "side", "input", "representation", "reduction", "algorithm", "k_target",
    "k_found", "n_clusters", "seed", "largest_share", "minor_share",
]


def corpus_articles(corpus: str) -> tuple[list[int], np.ndarray]:
    """(all page_ids, indices of the body graph's largest component)."""
    page_ids, g, _ = load_graph(corpus, "body")
    return page_ids, np.array(sorted(max(g.connected_components(), key=len)))


def link_graph(corpus: str, source: str, weighting: str) -> ig.Graph:
    """The graph on the shared articles, with a "weight" per edge."""
    page_ids, g, _ = load_graph(corpus, source)
    _, members = corpus_articles(corpus)
    sub = g.induced_subgraph(members.tolist())
    if weighting == "plain":
        weights = [1.0] * sub.ecount()
    elif weighting == "reciprocal":
        directed = set(read_edges_tsv(LINKS_DIR / f"{corpus}.edges{EDGE_FILE_SUFFIX[source]}.tsv"))
        ids = sub.vs["page_id"]
        weights = [2.0 if (ids[a], ids[b]) in directed and (ids[b], ids[a]) in directed else 1.0
                   for a, b in sub.get_edgelist()]
    elif weighting == "similarity":
        weights = similarity_weights(sub)
    else:
        raise ValueError(weighting)
    sub.es["weight"] = weights
    return sub


def similarity_weights(g: ig.Graph) -> list[float]:
    closed = [set(n) | {i} for i, n in enumerate(g.get_adjlist())]
    return [len(closed[a] & closed[b]) / np.sqrt(len(closed[a]) * len(closed[b])) for a, b in g.get_edgelist()]


def embed(g: ig.Graph, method: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Unit-length node vectors from the adjacency matrix alone."""
    return embed_matrix(np.array(g.get_adjacency().data, dtype=np.float64), method, dim)


def embed_matrix(a: np.ndarray, method: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """embed() on a symmetric, possibly weighted adjacency matrix in which
    every node has a link."""
    n = len(a)
    degree = a.sum(axis=1)
    scale = 1.0 / np.sqrt(degree)
    s = a * scale[:, None] * scale[None, :]
    dim = min(dim, n - 2)
    if method == "spectral":
        # largest eigenvalues, leaving out the trivial first one
        _, vectors = eigh(s, subset_by_index=[n - dim - 1, n - 2])
        x = vectors[:, ::-1]
    elif method == "netmf":
        window, negative = 10, 1.0
        walk = a / degree[:, None]
        power, total = np.eye(n), np.zeros((n, n))
        for _ in range(window):
            power = power @ walk
            total += power
        m = degree.sum() / (negative * window) * total / degree[None, :]
        u, values, _ = np.linalg.svd(np.log(np.maximum(m, 1.0)))
        x = u[:, :dim] * np.sqrt(values[:dim])
    else:
        raise ValueError(method)
    return normalize(x).astype(np.float32)


def reduce(x: np.ndarray, reduction: str, seed: int) -> np.ndarray:
    if reduction == "native":
        return x
    if reduction == "pca10":
        return normalize(PCA(n_components=10, svd_solver="full").fit_transform(x))
    if reduction == "umap10":
        import umap
        return umap.UMAP(n_components=10, n_neighbors=25, min_dist=0.0, metric="cosine",
                         random_state=BASE_SEED + seed, n_jobs=1).fit_transform(x)
    raise ValueError(reduction)


def knn_graph(x: np.ndarray, k: int = KNN) -> ig.Graph:
    """Undirected, unweighted: joined if either is among the other's k nearest."""
    found = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)
    edges = {(min(i, j), max(i, j)) for i, row in enumerate(found) for j in row if i != j}
    return ig.Graph(n=len(x), edges=sorted((int(i), int(j)) for i, j in edges))


def major(membership) -> int:
    return int((np.bincount(membership) >= MAJOR).sum())


def leiden_to_k(
    g: ig.Graph, targets: list[int], seed: int, weights: list[float] | None = None,
    algorithm: str = "leiden",
) -> dict[int, list[int]]:
    """For each target, the Leiden partition whose number of major communities
    is closest to it: a log-spaced grid of resolutions, then bisection between
    neighbouring grid points that straddle a target."""
    found: dict[float, list[int]] = {}

    def at(log_resolution: float) -> int:
        if log_resolution not in found:
            found[log_resolution] = la.find_partition(
                g, GRAPH_ALGORITHMS[algorithm], weights=weights,
                resolution_parameter=float(np.exp(log_resolution)), seed=seed, n_iterations=2,
            ).membership
        return major(found[log_resolution])

    grid = np.linspace(*np.log(RESOLUTION_RANGE[algorithm]), GRID).tolist()
    counts = [at(r) for r in grid]
    out = {}
    for k in targets:
        if k not in counts:
            # the first rise past k: below it the count is smaller than k
            for i in range(GRID - 1):
                if counts[i] < k < counts[i + 1]:
                    low, high = grid[i], grid[i + 1]
                    for _ in range(REFINE):
                        middle = (low + high) / 2
                        n = at(middle)
                        if n == k:
                            break
                        low, high = (middle, high) if n < k else (low, middle)
                    break
        # closest count; among equals the lowest resolution
        best = min(sorted(found), key=lambda r: abs(major(found[r]) - k))
        out[k] = found[best]
    return out


def cluster_vectors(x: np.ndarray, algorithm: str, targets: list[int], seed: int) -> dict[int, np.ndarray]:
    if algorithm == "kmeans":
        return {k: KMeans(n_clusters=k, n_init=10, random_state=BASE_SEED + seed).fit_predict(x) for k in targets}
    if algorithm == "ward":
        return {k: AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x) for k in targets}
    if algorithm == "knn_leiden":
        return {k: np.array(m) for k, m in leiden_to_k(knn_graph(x), targets, BASE_SEED + seed).items()}
    raise ValueError(algorithm)


def hdbscan_all(x: np.ndarray) -> np.ndarray:
    """HDBSCAN with noise points moved to the nearest cluster centre."""
    labels = HDBSCAN(min_cluster_size=20, min_samples=5, cluster_selection_method="leaf",
                     copy=True).fit_predict(x)
    found = np.unique(labels[labels >= 0])
    if len(found) == 0:
        return np.zeros(len(x), dtype=int)
    centres = np.array([x[labels == c].mean(axis=0) for c in found])
    noise = labels < 0
    labels[noise] = found[np.argmin(((x[noise, None, :] - centres[None]) ** 2).sum(axis=2), axis=1)]
    return labels


def record(side, source, representation, reduction, algorithm, k, seed, labels) -> tuple[dict, np.ndarray]:
    _, labels = np.unique(labels, return_inverse=True)
    sizes = np.bincount(labels)
    return ({
        "side": side, "input": source, "representation": representation, "reduction": reduction,
        "algorithm": algorithm, "k_target": k, "k_found": major(labels), "n_clusters": len(sizes),
        "seed": seed, "largest_share": f"{sizes.max() / len(labels):.4f}",
        "minor_share": f"{sizes[sizes < MAJOR].sum() / len(labels):.4f}",
    }, labels.astype(np.int16))


def vector_job(corpus: str, side: str, source: str, representation: str, reduction: str, seed: int) -> list:
    """All algorithms and counts on one reduced vector set. Seeds above 0 only
    rerun what a seed can change."""
    page_ids, members = corpus_articles(corpus)
    if side == "text":
        x = np.load(FEATURES_DIR / f"{corpus}.{source}.{representation}.npy")
        if len(x) != len(page_ids):
            raise ValueError(f"{corpus} {source}.{representation}: rows do not match the corpus")
        x = x[members]
    else:
        x = embed(link_graph(corpus, source, "plain"), representation)
    reduced = reduce(x, reduction, seed)
    out = []
    for algorithm in VECTOR_ALGORITHMS:
        if seed > 0 and algorithm == "ward" and reduction != "umap10":
            continue
        for k, labels in cluster_vectors(reduced, algorithm, TARGETS, seed).items():
            out.append(record(side, source, representation, reduction, algorithm, k, seed, labels))
    if reduction == "umap10":
        out.append(record(side, source, representation, reduction, "hdbscan", "native", seed,
                          hdbscan_all(np.asarray(reduced, dtype=np.float64))))
    return out


def graph_job(corpus: str, source: str, weighting: str, seed: int) -> list:
    g = link_graph(corpus, source, weighting)
    weights = g.es["weight"]
    out = []
    for algorithm in GRAPH_ALGORITHMS:
        for k, labels in leiden_to_k(g, TARGETS, BASE_SEED + seed, weights, algorithm).items():
            out.append(record("link", source, f"graph.{weighting}", "graph", algorithm, k, seed, labels))
    random.seed(BASE_SEED + seed)  # python-igraph draws from the random module
    labels = g.community_infomap(edge_weights=weights, trials=1).membership
    out.append(record("link", source, f"graph.{weighting}", "graph", "infomap", "native", seed, labels))
    return out


def cache_path(job: tuple) -> Path:
    kind, corpus, *rest = job
    return CACHE_DIR / corpus / (".".join(map(str, [kind, *rest])) + ".json")


def ready(job: tuple) -> bool:
    """False while a text job's vector set has not been built."""
    return not (job[0] == "vector" and job[2] == "text"
                and not (FEATURES_DIR / f"{job[1]}.{job[3]}.{job[4]}.npy").exists())


def run(job: tuple) -> None:
    kind, *arguments = job
    results = (vector_job if kind == "vector" else graph_job)(*arguments)
    path = cache_path(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps([[row, labels.tolist()] for row, labels in results]))
    temporary.replace(path)


def jobs_for(corpus: str) -> list[tuple]:
    jobs = []
    vector_sets = [("text", *name.split(".")) for name in TEXT_SETS]
    vector_sets += [("link", s, e) for s in LINK_SOURCES for e in EMBEDDINGS]
    for side, source, representation in vector_sets:
        for reduction in REDUCTIONS:
            for seed in SEEDS:
                jobs.append(("vector", corpus, side, source, representation, reduction, seed))
    jobs += [("graph", corpus, s, w, seed) for s in LINK_SOURCES for w in WEIGHTINGS for seed in SEEDS]
    return jobs


def assemble(corpus: str) -> None:
    page_ids, members = corpus_articles(corpus)
    results = [r for job in jobs_for(corpus) if cache_path(job).exists()
               for r in json.loads(cache_path(job).read_text())]
    np.savez_compressed(PARTITIONS_DIR / f"{corpus}.npz",
                        page_id=np.array(page_ids)[members],
                        labels=np.array([labels for _, labels in results], dtype=np.int16))
    write_tsv(PARTITIONS_DIR / f"{corpus}.manifest.tsv", MANIFEST,
              [{"index": i, **row} for i, (row, _) in enumerate(results)])
    log(f"{corpus}: {len(results)} partitions of {len(members)} articles")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", choices=list(CORPUS_FILES), action="append")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--force", action="store_true", help="redo cached jobs (needed after changing the code)")
    ap.add_argument("--partial", action="store_true",
                    help="assemble a corpus even if some vector sets are missing (interim results)")
    args = ap.parse_args()
    PARTITIONS_DIR.mkdir(parents=True, exist_ok=True)
    corpora = args.corpus or list(CORPUS_FILES)
    jobs = [j for c in corpora for j in jobs_for(c)]
    pending = [j for j in jobs if ready(j) and (args.force or not cache_path(j).exists())]
    log(f"{len(pending)} jobs to run")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(run, pending), 1):
            if done % 50 == 0:
                log(f"{done}/{len(pending)} jobs")
    for corpus in corpora:
        missing = sum(not cache_path(j).exists() for j in jobs_for(corpus))
        if missing:
            log(f"{corpus}: {missing} jobs still waiting for vector sets; rerun when they exist")
        if args.partial or not missing:
            assemble(corpus)


if __name__ == "__main__":
    main()
