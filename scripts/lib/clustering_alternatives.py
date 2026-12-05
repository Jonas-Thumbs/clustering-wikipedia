"""Further link weightings, node embeddings, overlapping link communities,
phrase detection, dimensionality reductions and clustering algorithms for the
method comparison. Pure functions; no paths.
"""
from __future__ import annotations

import re
from collections import Counter

import igraph as ig
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.special import ive, logsumexp
from sklearn.cluster import SpectralClustering, kmeans_plusplus
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize
from sklearn.random_projection import GaussianRandomProjection

# ---------------------------------------------------------------- link weights

HUB_WEIGHTINGS = ["adamic_adar", "hub_penalty"]


def hub_weights(g: ig.Graph, kind: str) -> list[float]:
    """A weight per edge that discounts well-linked articles.
    adamic_adar  sum of 1/log(1 + degree) over the articles in both closed
                 neighbourhoods (Adamic & Adar 2003; closed, so that every
                 link keeps some weight)
    hub_penalty  1 / sqrt(degree_a * degree_b)"""
    degree = np.array(g.degree(), dtype=float)
    if kind == "hub_penalty":
        return [float(1 / np.sqrt(degree[a] * degree[b])) for a, b in g.get_edgelist()]
    if kind != "adamic_adar":
        raise ValueError(kind)
    closed = [set(n) | {i} for i, n in enumerate(g.get_adjlist())]
    share = 1 / np.log1p(np.maximum(degree, 1))
    return [float(sum(share[z] for z in closed[a] & closed[b])) for a, b in g.get_edgelist()]


# -------------------------------------------------------------------- node2vec

def random_walks(adjacency: np.ndarray, p: float, q: float, walks: int, length: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Second-order walks of node2vec (Grover & Leskovec 2016) on an undirected
    graph without isolated nodes, by rejection sampling. walks per node."""
    linked = adjacency > 0
    degree = linked.sum(axis=1)
    start = np.concatenate([[0], np.cumsum(degree)])
    neighbours = np.nonzero(linked)[1]

    def draw(nodes: np.ndarray) -> np.ndarray:
        return neighbours[start[nodes] + rng.integers(0, degree[nodes])]

    out = np.empty((walks * len(adjacency), length), dtype=np.int64)
    out[:, 0] = np.tile(np.arange(len(adjacency)), walks)
    out[:, 1] = draw(out[:, 0])
    ceiling = max(1.0, 1 / p, 1 / q)
    for step in range(2, length):
        before, here = out[:, step - 2], out[:, step - 1]
        waiting = np.arange(len(out))
        while len(waiting):
            proposal = draw(here[waiting])
            weight = np.where(proposal == before[waiting], 1 / p,
                              np.where(linked[before[waiting], proposal], 1.0, 1 / q))
            accepted = rng.random(len(waiting)) < weight / ceiling
            out[waiting[accepted], step] = proposal[accepted]
            waiting = waiting[~accepted]
    return out


def node2vec(adjacency: np.ndarray, p: float, q: float, seed: int, dim: int = 64, walks: int = 10,
             length: int = 40, window: int = 5, negatives: int = 5, epochs: int = 3) -> np.ndarray:
    """Skip-gram with negative sampling on node2vec walks; unit-length rows."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    paths = random_walks(adjacency, p, q, walks, length, rng)
    pairs = np.concatenate([
        np.stack([paths[:, :-o].ravel(), paths[:, o:].ravel()], axis=1) for o in range(1, window + 1)])
    pairs = torch.from_numpy(np.concatenate([pairs, pairs[:, ::-1]]))
    frequency = np.bincount(paths.ravel(), minlength=len(adjacency)) ** 0.75
    noise = torch.from_numpy(frequency / frequency.sum())
    n = len(adjacency)
    centre = torch.nn.Embedding(n, dim, sparse=True)
    context = torch.nn.Embedding(n, dim, sparse=True)
    torch.nn.init.uniform_(centre.weight, -0.5 / dim, 0.5 / dim)
    torch.nn.init.zeros_(context.weight)
    optimiser = torch.optim.SparseAdam([*centre.parameters(), *context.parameters()], lr=0.01)
    size = 4096
    log_sigmoid = torch.nn.functional.logsigmoid
    for _ in range(epochs):
        order = torch.randperm(len(pairs))
        sampled = torch.multinomial(noise, len(pairs) // size * negatives + negatives * 64, replacement=True)
        for b in range(len(pairs) // size):
            batch = pairs[order[b * size:(b + 1) * size]]
            v, u = centre(batch[:, 0]), context(batch[:, 1])
            # the same negatives for a block of pairs: far fewer lookups
            block = sampled[b * negatives:b * negatives + negatives * 64]
            w = context(block).reshape(64, negatives, dim)
            loss = -log_sigmoid((v * u).sum(1)).sum()
            loss = loss - log_sigmoid(-torch.bmm(v.reshape(64, -1, dim), w.transpose(1, 2))).sum()
            optimiser.zero_grad()
            (loss / size).backward()
            optimiser.step()
    return normalize(centre.weight.detach().numpy()).astype(np.float32)


# ------------------------------------------------------------ link communities

class LinkCommunities:
    """Overlapping communities of Ahn, Bagrow & Lehmann (2010): links are
    clustered by single linkage on the Jaccard similarity of the far ends'
    inclusive neighbourhoods; an article belongs to every community that holds
    one of its links."""

    def __init__(self, g: ig.Graph):
        self.n = g.vcount()
        self.edges = np.array(g.get_edgelist(), dtype=np.int64)
        m = len(self.edges)
        a = np.array(g.get_adjacency().data, dtype=np.float32)
        np.fill_diagonal(a, 1.0)
        size = a.sum(axis=1)
        shared = a @ a
        jaccard = shared / (size[:, None] + size[None, :] - shared)
        incident: list[list[int]] = [[] for _ in range(self.n)]
        for e, (u, v) in enumerate(self.edges):
            incident[u].append(e)
            incident[v].append(e)
        first, second, similarity = [], [], []
        for node, mine in enumerate(incident):
            if len(mine) < 2:
                continue
            mine = np.array(mine)
            other = self.edges[mine].sum(axis=1) - node
            i, j = np.triu_indices(len(mine), 1)
            first.append(mine[i])
            second.append(mine[j])
            similarity.append(jaccard[other[i], other[j]])
        first, second, similarity = map(np.concatenate, (first, second, similarity))
        # single linkage = minimum spanning forest of the distances (kept above 0)
        low, high = np.minimum(first, second), np.maximum(first, second)
        tree = minimum_spanning_tree(coo_matrix((2.0 - similarity.astype(np.float64), (low, high)), shape=(m, m))).tocoo()
        order = np.argsort(tree.data, kind="stable")
        self.merges = np.stack([tree.row[order], tree.col[order]], axis=1)
        self.similarity = 2.0 - tree.data[order]
        self.best = self._densest()

    def _densest(self) -> int:
        """Number of merges giving the largest partition density; merges of
        equal similarity are taken together."""
        parent = list(range(len(self.edges)))
        links = [1] * len(self.edges)
        nodes = [set(map(int, e)) for e in self.edges]

        def term(c: int) -> float:
            k = len(nodes[c])
            return 0.0 if k <= 2 else links[c] * (links[c] - (k - 1)) / ((k - 2) * (k - 1))

        total, best, best_at = 0.0, 0.0, 0
        for t, (x, y) in enumerate(self.merges):
            x, y = self._root(parent, x), self._root(parent, y)
            if len(nodes[x]) < len(nodes[y]):
                x, y = y, x
            total -= term(x) + term(y)
            parent[y] = x
            links[x] += links[y]
            nodes[x] |= nodes[y]
            total += term(x)
            last = t + 1 == len(self.merges) or self.similarity[t + 1] < self.similarity[t] - 1e-12
            if last and total > best + 1e-12:
                best, best_at = total, t + 1
        self.density = 2 * best / len(self.edges)
        return best_at

    @staticmethod
    def _root(parent: list[int], x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    def membership(self, merges: int) -> np.ndarray:
        """articles x communities, number of the article's links in each, after
        the first `merges` merges."""
        parent = list(range(len(self.edges)))
        for x, y in self.merges[:merges]:
            parent[self._root(parent, y)] = self._root(parent, x)
        roots = np.array([self._root(parent, e) for e in range(len(self.edges))])
        _, community = np.unique(roots, return_inverse=True)
        counts = np.zeros((self.n, community.max() + 1), dtype=np.int32)
        for end in (0, 1):
            np.add.at(counts, (self.edges[:, end], community), 1)
        return counts

    def primary(self, merges: int) -> np.ndarray:
        """Each article's community holding most of its links; ties go to the
        community with more articles."""
        counts = self.membership(merges)
        size = (counts > 0).sum(axis=0)
        return np.argmax(counts + size / (self.n + 1), axis=1)


def shared_counts(incidence: np.ndarray) -> np.ndarray:
    """For every pair of articles, the number of communities holding both."""
    x = (incidence > 0).astype(np.float32)
    return np.rint(x @ x.T).astype(np.int32)


def omega_index(first: np.ndarray, second: np.ndarray) -> float:
    """Agreement of two coverings from their pair counts (Collins & Dent 1988):
    the share of pairs given the same number of shared communities, corrected
    for chance. Equals the adjusted Rand index for two partitions."""
    upper = np.triu_indices(len(first), 1)
    a, b = first[upper], second[upper]
    size = int(max(a.max(), b.max())) + 1
    observed = float(np.mean(a == b))
    expected = float(np.dot(np.bincount(a, minlength=size) / len(a), np.bincount(b, minlength=size) / len(b)))
    return 1.0 if expected >= 1 else (observed - expected) / (1 - expected)


# --------------------------------------------------------------------- phrases

WORD = re.compile(r"(?u)\b[^\W\d_]{2,}\b")


def join_phrases(documents: list[list[str]], min_count: int = 5, threshold: float = 10.0) -> list[list[str]]:
    """One pass of the word-pair scorer of Mikolov et al. (2013): pairs with
    (count(ab) - min_count) * vocabulary / (count(a) count(b)) above the
    threshold become one token a_b. Pairs never start or end on a stop word."""
    words: Counter = Counter()
    pairs: Counter = Counter()
    for d in documents:
        words.update(d)
        pairs.update(zip(d, d[1:]))
    keep = {
        (a, b) for (a, b), c in pairs.items()
        if a not in ENGLISH_STOP_WORDS and b not in ENGLISH_STOP_WORDS
        and (c - min_count) * len(words) / (words[a] * words[b]) > threshold
    }
    out = []
    for d in documents:
        joined, i = [], 0
        while i < len(d):
            if i + 1 < len(d) and (d[i], d[i + 1]) in keep:
                joined.append(f"{d[i]}_{d[i + 1]}")
                i += 2
            else:
                joined.append(d[i])
                i += 1
        out.append(joined)
    return out


def phrase_tokens(texts: list[str], passes: int = 2) -> list[list[str]]:
    """Letter-only words with frequent collocations joined (two passes allow up
    to four words), stop words removed afterwards."""
    documents = [WORD.findall(t.lower()) for t in texts]
    for _ in range(passes):
        documents = join_phrases(documents)
    return [[w for w in d if w not in ENGLISH_STOP_WORDS] for d in documents]


# ------------------------------------------------------------------ reductions

NEW_REDUCTIONS = ["rp10", "diffusion10", "ae10"]


def centred_unit(x: np.ndarray) -> np.ndarray:
    return normalize(x - x.mean(axis=0))


def random_projection(x: np.ndarray, dim: int, seed: int) -> np.ndarray:
    return normalize(GaussianRandomProjection(n_components=dim, random_state=seed).fit_transform(x))


def diffusion_map(x: np.ndarray, dim: int, neighbour: int = 7) -> np.ndarray:
    """Diffusion coordinates (Coifman & Lafon 2006, density-corrected, one step)
    with a Gaussian kernel scaled by each point's distance to its
    `neighbour`-th neighbour."""
    x = np.asarray(x, dtype=np.float64)
    square = (x * x).sum(axis=1)
    distance = np.maximum(square[:, None] + square[None, :] - 2 * x @ x.T, 0)
    scale = np.sqrt(np.maximum(np.partition(distance, neighbour, axis=1)[:, neighbour], 1e-12))
    kernel = np.exp(-distance / (scale[:, None] * scale[None, :]))
    density = kernel.sum(axis=1)
    kernel /= density[:, None] * density[None, :]
    degree = np.sqrt(kernel.sum(axis=1))
    n = len(x)
    values, vectors = eigh(kernel / (degree[:, None] * degree[None, :]), subset_by_index=[n - dim - 1, n - 1])
    values, vectors = values[::-1][1:], vectors[:, ::-1][:, 1:]
    return vectors / degree[:, None] * values


def autoencoder(x: np.ndarray, dim: int, seed: int, hidden: int = 128, epochs: int = 200) -> np.ndarray:
    """Bottleneck of a one-hidden-layer-each-way autoencoder, centred, unit rows."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = torch.tensor(np.asarray(x, dtype=np.float32))
    data = data - data.mean(0)
    data = data / data.std().clamp_min(1e-8)
    d = data.shape[1]
    encode = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, dim))
    decode = torch.nn.Sequential(torch.nn.Linear(dim, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, d))
    optimiser = torch.optim.Adam([*encode.parameters(), *decode.parameters()], lr=1e-3, weight_decay=1e-5)
    for _ in range(epochs):
        for batch in torch.randperm(len(data)).split(128):
            loss = torch.nn.functional.mse_loss(decode(encode(data[batch])), data[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    with torch.no_grad():
        return centred_unit(encode(data).numpy())


# ------------------------------------------------------------------ clustering

NEW_ALGORITHMS = ["gmm", "spherical_kmeans", "vmf", "spectral_clustering"]


def on_sphere(x: np.ndarray) -> np.ndarray:
    """Unit rows. Vectors that are not unit length already (UMAP, diffusion
    coordinates) have an arbitrary origin, so they are centred first."""
    x = np.asarray(x, dtype=np.float64)
    if np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-3):
        return x
    return centred_unit(x)


def spherical_kmeans(x: np.ndarray, k: int, seed: int, starts: int = 10, iterations: int = 100):
    """(labels, unit centres) maximising the summed cosine to the own centre."""
    state = np.random.RandomState(seed)
    best = None
    for _ in range(starts):
        centres = normalize(kmeans_plusplus(x, k, random_state=state)[0])
        labels = None
        for _ in range(iterations):
            new = np.argmax(x @ centres.T, axis=1)
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            for c in range(k):
                mine = x[labels == c]
                # an emptied cluster restarts at the worst-placed point
                centres[c] = mine.sum(axis=0) if len(mine) else x[np.argmin(np.max(x @ centres.T, axis=1))]
            centres = normalize(centres)
        score = float(np.max(x @ centres.T, axis=1).sum())
        if best is None or score > best[0]:
            best = (score, labels, centres)
    return best[1], best[2]


def log_bessel(order: float, k: np.ndarray) -> np.ndarray:
    """log I_order(k); the uniform asymptotic expansion where the scaled
    function underflows."""
    k = np.asarray(k, dtype=np.float64)
    scaled = ive(order, k)
    z = k / max(order, 1e-12)
    root = np.sqrt(1 + z * z)
    approx = (-0.5 * np.log(2 * np.pi * max(order, 1e-12)) - 0.5 * np.log(root)
              + order * (root + np.log(z / (1 + root))))
    with np.errstate(divide="ignore"):
        return np.where(scaled > 1e-290, np.log(scaled) + k, approx)


def vmf_log_joint(x: np.ndarray, weights: np.ndarray, centres: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """log(weight_c * density_c(x_i)) of every unit row of x under every component."""
    d = x.shape[1]
    constant = (d / 2 - 1) * np.log(kappa) - d / 2 * np.log(2 * np.pi) - log_bessel(d / 2 - 1, kappa)
    return np.log(weights) + constant + (x @ centres.T) * kappa


def vmf_fit(x: np.ndarray, k: int, seed: int, iterations: int = 100):
    """((weights, centres, concentrations), responsibilities) of a mixture of
    von Mises-Fisher distributions fitted by EM, concentration per component
    (Banerjee et al. 2005), started from spherical k-means."""
    labels, centres = spherical_kmeans(x, k, seed, starts=3)
    d = x.shape[1]
    responsibility = np.eye(k)[labels]
    previous = -np.inf
    for _ in range(iterations):
        weight = responsibility.sum(axis=0) + 1e-10
        total = responsibility.T @ x
        length = np.linalg.norm(total, axis=1)
        centres = total / np.maximum(length, 1e-12)[:, None]
        r = np.clip(length / weight, 1e-8, 1 - 1e-6)
        kappa = r * (d - r * r) / (1 - r * r)
        parameters = (weight / weight.sum(), centres.copy(), kappa)
        joint = vmf_log_joint(x, *parameters)
        norm = logsumexp(joint, axis=1)
        responsibility = np.exp(joint - norm[:, None])
        if norm.sum() - previous < 1e-6 * abs(norm.sum()):
            break
        previous = norm.sum()
    return parameters, responsibility


def vmf_mixture(x: np.ndarray, k: int, seed: int, iterations: int = 100) -> np.ndarray:
    """The most responsible component of each row under vmf_fit."""
    return np.argmax(vmf_fit(x, k, seed, iterations)[1], axis=1)


def cluster_alternative(x: np.ndarray, algorithm: str, targets: list[int], seed: int) -> dict[int, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    out = {}
    for k in targets:
        if algorithm == "gmm":
            out[k] = GaussianMixture(n_components=k, covariance_type="diag", n_init=3,
                                     random_state=seed).fit_predict(x)
        elif algorithm == "spherical_kmeans":
            out[k] = spherical_kmeans(on_sphere(x), k, seed)[0]
        elif algorithm == "vmf":
            out[k] = vmf_mixture(on_sphere(x), k, seed)
        elif algorithm == "spectral_clustering":
            out[k] = SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=15,
                                        assign_labels="kmeans", random_state=seed, n_jobs=1).fit_predict(x)
        else:
            raise ValueError(algorithm)
    return out
