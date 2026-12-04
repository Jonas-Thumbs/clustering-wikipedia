"""Further choices for the method comparison, built beside the core partitions
of method_partitions.py so that those results stay as they are. Run that first.
Link pipelines read only links, text pipelines only text.

1. Link direction. The core link graphs drop it. Body links only:
     directed    directed Leiden and Infomap, and a spectral embedding from the
                 SVD of the degree-normalized directed adjacency (32 sending +
                 32 receiving dimensions)
     coupling    articles are similar if they link to the same articles
                 (cosine of outgoing links)
     cocitation  articles are similar if the same articles link to them
   An article with no shared target (or source) cannot be placed by coupling
   (or cocitation); its label is -1. Only the largest component of the
   similarity graph is clustered.

2. Text representations.
     bm25        BM25 weights (k1 = BM25_K1, b = BM25_B) in place of TF-IDF on
                 the same terms as lsa, then SVD 100
     lda         50-topic latent Dirichlet allocation on the same tokens as
                 nmf_stop; vectors are square roots of the topic shares
     lda2        the same fitted from another seed, to size LDA's own noise

3. Number of dimensions: PCA and UMAP to SWEEP dimensions, and a linear
   100-dimensional version, for every core text set, bm25, lda, lsa_phrase and
   the core link embeddings. A set is only reduced to fewer dimensions than it
   has. Dimension 10 is in the core partitions. Seed 0 only.

4. Methods from lib/clustering_alternatives.py:
     link weightings   adamic_adar, hub_penalty (graph clustering and embeddings)
     node embeddings   deepwalk (p = q = 1), n2v_outward (q = 0.5), n2v_local
                       (q = 2); deepwalk2 refits deepwalk from another seed
     link communities  overlapping communities of links (algorithm "ahn"): each
                       article's main community at the densest cut ("native")
                       and at the cuts nearest each target; the full overlap is
                       in {corpus}.linkcomm.npz
     text              lsa_phrase: frequent collocations joined into one token,
                       stop words removed, then TF-IDF and SVD 100
     reductions        random projection, diffusion map, autoencoder (10 dims)
     algorithms        Gaussian mixture, spherical k-means, von Mises-Fisher
                       mixture, spectral clustering, on the core vector sets
   New reductions and algorithms use seeds ALT_SEEDS.

The block models are in blockmodel_fit.py (they need graph-tool).
Lemmatization and further embedding models are not here: they need software or
downloads this environment does not have.

Writes data/derived/methods/extensions/{corpus}.npz and .manifest.tsv.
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import igraph as ig
import numpy as np
from sklearn.decomposition import PCA, LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from clustering_alternatives import (
    HUB_WEIGHTINGS, NEW_ALGORITHMS, NEW_REDUCTIONS, LinkCommunities, autoencoder, cluster_alternative,
    diffusion_map, hub_weights, node2vec, phrase_tokens, random_projection,
)
from corpora import CORPUS_FILES
from detect_link_communities import LINKS_DIR, log
from leiden_stability import write_tsv
from link_graph import read_edges_tsv
from method_features import FEATURES_DIR, INPUTS, METHODS_DIR, TEXT_SETS, read_texts
from method_partitions import (
    BASE_SEED, EMBEDDINGS, LINK_SOURCES, MAJOR, MANIFEST, REDUCTIONS, SEEDS, TARGETS, VECTOR_ALGORITHMS,
    cluster_vectors, corpus_articles, embed, embed_matrix, leiden_to_k, link_graph, record,
)

EXTENSIONS_DIR = METHODS_DIR / "extensions"
CACHE_DIR = EXTENSIONS_DIR / "cache"
COLUMNS = [*MANIFEST, "direction", "weighting", "placed_share"]
DIRECTIONS = ["directed", "coupling", "cocitation"]
NEW_TEXT = [f"{i}.{r}" for r in ("bm25", "lda", "lsa_phrase") for i in INPUTS]
REFITS = [f"{i}.lda2" for i in INPUTS]
# (p, q, seed) of node2vec
WALKS = {"deepwalk": (1.0, 1.0, 42), "n2v_outward": (1.0, 0.5, 42), "n2v_local": (1.0, 2.0, 42),
         "deepwalk2": (1.0, 1.0, 43)}
CORE_LINK = [("link", s, e) for s in LINK_SOURCES for e in EMBEDDINGS]
ALT_SEEDS = [0, 1]
LEVELS = 80            # link-community cuts searched for the targets
SWEEP = [2, 5, 50]
BM25_K1, BM25_B = 1.2, 0.75
TOPICS = 50
LDA_SEEDS = {"lda": 42, "lda2": 43}


def bm25_weights(counts):
    """Documents x terms sparse counts -> BM25 weights, rows of unit length."""
    counts = counts.tocsr().astype(np.float64)
    n = counts.shape[0]
    frequency = np.bincount(counts.indices, minlength=counts.shape[1])
    idf = np.log1p((n - frequency + 0.5) / (frequency + 0.5))
    length = np.asarray(counts.sum(axis=1)).ravel()
    penalty = BM25_K1 * (1 - BM25_B + BM25_B * length / length.mean())
    out = counts.copy()
    tf = counts.data
    out.data = idf[counts.indices] * tf * (BM25_K1 + 1) / (tf + np.repeat(penalty, np.diff(counts.indptr)))
    return normalize(out)


def text_features(documents: list[str], representation: str) -> np.ndarray:
    if representation == "lsa_phrase":
        matrix = TfidfVectorizer(analyzer=lambda d: d, min_df=3, max_df=0.6,
                                 sublinear_tf=True).fit_transform(phrase_tokens(documents))
        vectors = TruncatedSVD(n_components=100, random_state=42).fit_transform(matrix)
    elif representation == "bm25":
        counts = CountVectorizer(min_df=3, max_df=0.6, ngram_range=(1, 2)).fit_transform(documents)
        vectors = TruncatedSVD(n_components=100, random_state=42).fit_transform(bm25_weights(counts))
    else:
        counts = CountVectorizer(min_df=3, max_df=0.6, stop_words="english",
                                 token_pattern=r"(?u)\b[^\W\d_]{2,}\b").fit_transform(documents)
        shares = LatentDirichletAllocation(n_components=TOPICS, learning_method="batch", max_iter=50,
                                           random_state=LDA_SEEDS[representation]).fit_transform(counts)
        vectors = np.sqrt(shares)
    return normalize(vectors).astype(np.float32)


def feature_job(job: tuple[str, str]) -> str:
    corpus, name = job
    source, representation = name.split(".")
    if source == "link":
        # node2vec rows are the shared articles only
        graph = link_graph(corpus, "body", "plain")
        p, q, seed = WALKS[representation]
        vectors = node2vec(np.array(graph.get_adjacency().data, dtype=float), p, q, seed)
    else:
        documents = [f"{t}. {b}" if source == "lead" else (b or t) for t, b in read_texts(corpus)[source]]
        vectors = text_features(documents, representation)
    path = FEATURES_DIR / f"{corpus}.{name}.npy"
    temporary = path.with_name(path.name + ".part.npy")
    np.save(temporary, vectors)
    temporary.replace(path)
    return path.name


def arcs(corpus: str) -> np.ndarray:
    """Directed body links among the shared articles, 0/1, no self-links."""
    page_ids, members = corpus_articles(corpus)
    position = {page_ids[i]: n for n, i in enumerate(members)}
    a = np.zeros((len(members), len(members)))
    for source, target in read_edges_tsv(LINKS_DIR / f"{corpus}.edges.body.tsv"):
        if source != target and source in position and target in position:
            a[position[source], position[target]] = 1.0
    return a


def shared_neighbours(a: np.ndarray, direction: str) -> np.ndarray:
    rows = normalize(a if direction == "coupling" else a.T)
    out = rows @ rows.T
    np.fill_diagonal(out, 0.0)
    return out


def weighted_graph(matrix: np.ndarray, directed: bool = False) -> ig.Graph:
    rows, columns = np.nonzero(matrix if directed else np.triu(matrix, 1))
    g = ig.Graph(n=len(matrix), edges=np.column_stack([rows, columns]).tolist(), directed=directed)
    g.es["weight"] = matrix[rows, columns].tolist()
    return g


def largest_component(similarity: np.ndarray) -> np.ndarray:
    return np.array(sorted(max(weighted_graph(similarity).connected_components(), key=len)))


def directed_spectral(a: np.ndarray, dim: int = 32) -> np.ndarray:
    """Left and right singular vectors of D_out^-1/2 A D_in^-1/2, without the
    leading pair; 2 * dim columns."""
    out_degree, in_degree = a.sum(axis=1), a.sum(axis=0)
    left = np.divide(1.0, np.sqrt(out_degree), out=np.zeros(len(a)), where=out_degree > 0)
    right = np.divide(1.0, np.sqrt(in_degree), out=np.zeros(len(a)), where=in_degree > 0)
    u, _, vt = np.linalg.svd(a * left[:, None] * right[None, :])
    dim = min(dim, len(a) - 1)
    x = np.hstack([u[:, 1:dim + 1], vt[1:dim + 1].T])
    # rows of articles without outgoing (incoming) links are numerical noise there
    x[out_degree == 0, :dim] = 0.0
    x[in_degree == 0, dim:] = 0.0
    return normalize(x).astype(np.float32)


def expand(labels: np.ndarray, placed: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, -1, dtype=np.int16)
    out[placed] = labels
    return out


def finish(side, source, representation, reduction, algorithm, k, seed, labels, placed, n,
           direction="sym", weighting="plain"):
    row, compact = record(side, source, representation, reduction, algorithm, k, seed, labels)
    if side == "text":
        direction = weighting = "-"
    row.update(direction=direction, weighting=weighting, placed_share=f"{len(placed) / n:.4f}")
    return row, expand(compact, placed, n)


def split_link(representation: str) -> tuple[str, str, str]:
    """(method, direction, weighting) of a link vector set's name."""
    variant, _, method = representation.rpartition(".")
    if variant in HUB_WEIGHTINGS:
        return method, "sym", variant
    return method, variant or "sym", "plain"


def load_vectors(corpus: str, side: str, source: str, representation: str, dim: int | None):
    """(vectors of the placed articles, their positions, number of shared articles)."""
    page_ids, members = corpus_articles(corpus)
    n = len(members)
    if side == "text":
        return np.load(FEATURES_DIR / f"{corpus}.{source}.{representation}.npy")[members], np.arange(n), n
    if representation in WALKS:
        return np.load(FEATURES_DIR / f"{corpus}.link.{representation}.npy"), np.arange(n), n
    method, direction, weighting = split_link(representation)
    if direction == "sym":
        if weighting == "plain":
            g = link_graph(corpus, source, "plain")
            return (embed(g, method, dim) if dim else embed(g, method)), np.arange(n), n
        g = link_graph(corpus, source, "plain")
        g.es["weight"] = hub_weights(g, weighting)
        matrix = np.array(g.get_adjacency(attribute="weight").data, dtype=np.float64)
        return embed_matrix(matrix, method), np.arange(n), n
    a = arcs(corpus)
    if direction == "directed":
        return directed_spectral(a), np.arange(n), n
    similarity = shared_neighbours(a, direction)
    placed = largest_component(similarity)
    return embed_matrix(similarity[np.ix_(placed, placed)], method), placed, n


def reduce_to(x: np.ndarray, reduction: str, seed: int) -> np.ndarray:
    if reduction == "native" or (reduction == "linear100" and x.shape[1] == 100):
        return x
    if reduction == "linear100" or reduction.startswith("pca"):
        dim = 100 if reduction == "linear100" else int(reduction[3:])
        return normalize(PCA(n_components=dim, svd_solver="full").fit_transform(x))
    if reduction == "rp10":
        return random_projection(x, 10, BASE_SEED + seed)
    if reduction == "diffusion10":
        return diffusion_map(x, 10)
    if reduction == "ae10":
        return autoencoder(x, 10, BASE_SEED + seed)
    import umap
    return umap.UMAP(n_components=int(reduction[4:]), n_neighbors=25, min_dist=0.0, metric="cosine",
                     random_state=BASE_SEED + seed, n_jobs=1).fit_transform(x)


def vectors_for(corpus: str, side: str, source: str, representation: str, reduction: str, seed: int):
    link_embedding = side == "link" and representation in EMBEDDINGS
    # a link embedding of 100 dimensions is computed at that size, not reduced to it
    x, placed, n = load_vectors(corpus, side, source, representation,
                                100 if link_embedding and reduction == "linear100" else None)
    if side == "link":
        method, direction, weighting = split_link(representation)
    else:
        method, direction, weighting = representation, "-", "-"
    return reduce_to(x, reduction, seed), placed, n, method, direction, weighting


def vector_job(corpus: str, side: str, source: str, representation: str, reduction: str, seed: int) -> list:
    """The core clustering algorithms on one vector set and reduction."""
    x, placed, n, method, direction, weighting = vectors_for(corpus, side, source, representation, reduction, seed)
    random_reduction = reduction.startswith("umap") or reduction in ("rp10", "ae10")
    out = []
    for algorithm in VECTOR_ALGORITHMS:
        if seed > 0 and algorithm == "ward" and not random_reduction:
            continue
        for k, labels in cluster_vectors(x, algorithm, TARGETS, seed).items():
            out.append(finish(side, source, method, reduction, algorithm, k, seed, labels, placed, n,
                              direction, weighting))
    return out


def algorithms_job(corpus: str, side: str, source: str, representation: str, reduction: str, seed: int) -> list:
    """The further clustering algorithms on a core vector set and reduction."""
    x, placed, n, method, direction, weighting = vectors_for(corpus, side, source, representation, reduction, seed)
    out = []
    for algorithm in NEW_ALGORITHMS:
        for k, labels in cluster_alternative(x, algorithm, TARGETS, BASE_SEED + seed).items():
            out.append(finish(side, source, method, reduction, algorithm, k, seed, labels, placed, n,
                              direction, weighting))
    return out


def graph_job(corpus: str, variant: str, seed: int) -> list:
    """Graph clustering of a directed, shared-neighbour or hub-weighted body graph."""
    if variant in HUB_WEIGHTINGS:
        g = link_graph(corpus, "body", "plain")
        n, placed = g.vcount(), np.arange(g.vcount())
        weights = np.array(hub_weights(g, variant))
        g.es["weight"] = (weights / weights.mean()).tolist()  # mean 1, as CPM's range assumes
        direction, weighting, algorithms = "sym", variant, ["leiden", "leiden_cpm"]
    else:
        a = arcs(corpus)
        n = len(a)
        if variant == "directed":
            placed, g = np.arange(n), weighted_graph(a, directed=True)
        else:
            similarity = shared_neighbours(a, variant)
            placed = largest_component(similarity)
            # on the raw cosine weights some leidenalg calls on these dense graphs never
            # return; rounding to multiples of 2^-20, which add exactly, avoided it
            g = weighted_graph(np.round(similarity[np.ix_(placed, placed)] * 2**20) / 2**20)
        direction, weighting, algorithms = variant, "plain", ["leiden"]

    def row(algorithm, k, labels):
        return finish("link", "body", f"graph.{weighting}", "graph", algorithm, k, seed, labels, placed, n,
                      direction, weighting)

    out = []
    for algorithm in algorithms:
        found = leiden_to_k(g, TARGETS, BASE_SEED + seed, g.es["weight"], algorithm)
        out += [row(algorithm, k, labels) for k, labels in found.items()]
    random.seed(BASE_SEED + seed)
    out.append(row("infomap", "native", g.community_infomap(edge_weights=g.es["weight"], trials=1).membership))
    return out


def link_community_job(corpus: str) -> list:
    g = link_graph(corpus, "body", "plain")
    found = LinkCommunities(g)
    n = g.vcount()
    cuts = sorted({int(m) for m in np.linspace(0, len(found.merges), LEVELS)} | {found.best})
    primary = {m: found.primary(m) for m in cuts}
    counts = {m: int((np.bincount(p) >= MAJOR).sum()) for m, p in primary.items()}
    chosen = {"native": found.best, **{k: min(cuts, key=lambda m: abs(counts[m] - k)) for k in TARGETS}}
    page_ids, members = corpus_articles(corpus)
    np.savez_compressed(EXTENSIONS_DIR / f"{corpus}.linkcomm.npz", page_id=np.array(page_ids)[members],
                        counts=found.membership(found.best), density=found.density)
    return [finish("link", "body", "link_communities", "graph", "ahn", k, 0, primary[m], np.arange(n), n)
            for k, m in chosen.items()]


def dimensions(name: str, side: str) -> int:
    representation = name.split(".")[-1]
    if side == "link":
        return 64
    return {"minilm": 384, "mpnet": 768}.get(representation, 50 if representation.startswith(("nmf", "lda")) else 100)


def new_features() -> list[str]:
    return [*NEW_TEXT, *REFITS, *(f"link.{w}" for w in WALKS)]


def jobs_for(corpus: str) -> list[tuple]:
    jobs = []

    def vector(side, source, representation, reductions, seeds, kind="vector"):
        jobs.extend((kind, corpus, side, source, representation, r, s) for r in reductions for s in seeds)

    text = [("text", *name.split(".")) for name in TEXT_SETS]
    new_text = [("text", *name.split(".")) for name in NEW_TEXT]
    for side, source, representation in new_text:
        vector(side, source, representation, REDUCTIONS, SEEDS)
    for name in REFITS:
        vector("text", *name.split("."), REDUCTIONS, [0])
    for representation in [*(f"{d}.{m}" for d in ("coupling", "cocitation", *HUB_WEIGHTINGS) for m in EMBEDDINGS),
                           "directed.spectral", *(w for w in WALKS if w != "deepwalk2")]:
        vector("link", "body", representation, REDUCTIONS, SEEDS)
    vector("link", "body", "deepwalk2", REDUCTIONS, [0])
    for side, source, representation in [*text, *new_text, *CORE_LINK]:
        vector(side, source, representation, NEW_REDUCTIONS, ALT_SEEDS)
    for side, source, representation in [*text, *CORE_LINK]:
        vector(side, source, representation, REDUCTIONS, ALT_SEEDS, "algorithms")
    for side, source, representation in [*text, *new_text, *CORE_LINK]:
        size = dimensions(f"{source}.{representation}", side)
        for dim in SWEEP:
            if dim < size:
                vector(side, source, representation, [f"pca{dim}", f"umap{dim}"], [0])
        # sets of 100 dimensions are their own linear100: lsa's is in the core partitions
        if side == "link" or size > 100 or representation in ("bm25", "lsa_phrase"):
            vector(side, source, representation, ["linear100"], [0])
    jobs += [("graph", corpus, v, s) for v in [*DIRECTIONS, *HUB_WEIGHTINGS] for s in SEEDS]
    jobs.append(("linkcomm", corpus))
    return jobs


def cache_path(job: tuple) -> Path:
    kind, corpus, *rest = job
    return CACHE_DIR / corpus / (".".join(map(str, [kind, *rest])) + ".json")


def needed_file(job: tuple) -> Path | None:
    """The vector set a job reads from disk, if any."""
    if job[0] not in ("vector", "algorithms"):
        return None
    _, corpus, side, source, representation, *_ = job
    if side == "text":
        return FEATURES_DIR / f"{corpus}.{source}.{representation}.npy"
    return FEATURES_DIR / f"{corpus}.link.{representation}.npy" if representation in WALKS else None


def ready(job: tuple) -> bool:
    path = needed_file(job)
    return path is None or path.exists()


def run(job: tuple) -> None:
    kind, *arguments = job
    function = {"vector": vector_job, "algorithms": algorithms_job, "graph": graph_job,
                "linkcomm": link_community_job}[kind]
    results = function(*arguments)
    path = cache_path(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps([[row, labels.tolist()] for row, labels in results]))
    temporary.replace(path)


def assemble(corpus: str) -> None:
    page_ids, members = corpus_articles(corpus)
    results = [r for job in jobs_for(corpus) if cache_path(job).exists()
               for r in json.loads(cache_path(job).read_text())]
    np.savez_compressed(EXTENSIONS_DIR / f"{corpus}.npz",
                        page_id=np.array(page_ids)[members],
                        labels=np.array([labels for _, labels in results], dtype=np.int16))
    write_tsv(EXTENSIONS_DIR / f"{corpus}.manifest.tsv", COLUMNS,
              [{"index": i, **row} for i, (row, _) in enumerate(results)])
    log(f"{corpus}: {len(results)} partitions")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", choices=list(CORPUS_FILES), action="append")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--force", action="store_true", help="redo cached jobs (needed after changing the code)")
    ap.add_argument("--partial", action="store_true", help="assemble even if some vector sets are missing")
    args = ap.parse_args()
    EXTENSIONS_DIR.mkdir(parents=True, exist_ok=True)
    corpora = args.corpus or list(CORPUS_FILES)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        features = [(c, n) for c in corpora for n in new_features()
                    if args.force or not (FEATURES_DIR / f"{c}.{n}.npy").exists()]
        log(f"{len(features)} vector sets to build")
        for name in pool.map(feature_job, features):
            log(f"wrote {name}")
        jobs = [j for c in corpora for j in jobs_for(c) if ready(j) and (args.force or not cache_path(j).exists())]
        log(f"{len(jobs)} jobs to run")
        # one failing job must not lose the others
        waiting = {pool.submit(run, j): j for j in jobs}
        failed = 0
        for done, future in enumerate(as_completed(waiting), 1):
            if future.exception() is not None:
                failed += 1
                log(f"FAILED {waiting[future]}: {future.exception()!r}")
            if done % 50 == 0:
                log(f"{done}/{len(jobs)} jobs")
        log(f"{failed} jobs failed")
    for corpus in corpora:
        missing = sum(not cache_path(j).exists() for j in jobs_for(corpus))
        if missing:
            log(f"{corpus}: {missing} jobs still waiting for vector sets; rerun when they exist")
        if args.partial or not missing:
            assemble(corpus)


if __name__ == "__main__":
    main()
