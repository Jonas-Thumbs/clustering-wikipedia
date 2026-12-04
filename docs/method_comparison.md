# How much do method choices move the clusters?

The question: do text and link clusters differ more than clusters from two
different methods on the same side?

All numbers are median AMI (1 = identical groupings, 0 = chance) between
partitions of the same articles (each corpus's body-link giant component) asked
for the same number of clusters. Unless said otherwise: 15 clusters, balanced
("usable") partitions only. Ranges are across the five corpora. Figure:
below.

![One change of method against the text-link difference, 15 clusters](figures/method_choices_k15.png)

## Answer

- Text against links: 0.25 to 0.47.
- The same method with a new random seed: 0.80 to 0.89.
- In the original set of methods, no single change moved the clusters as far as
  switching between text and links (0 of 192 medians, over 8, 15 and 30
  clusters).
- With the added methods that is no longer true of every change. 12 of 39 added
  option-and-side combinations reach the text-link level in at least one corpus
  and cluster count. The claim to make is "text and links differ more than most
  method changes", not "than any".
- No added method brings text and links consistently closer. The largest median
  gain over the method it replaces is 0.02 (directed links, higher in only 8 of
  15 cells).

## Original methods

| One change | Text side | Link side |
| :--- | :--- | :--- |
| clustering algorithm | 0.69-0.76 | 0.61-0.81 |
| reduction | 0.56-0.66 | 0.50-0.63 |
| tokenisation | 0.49-0.64 | |
| representation | 0.44-0.56 | |
| lead section or full article | 0.44-0.58 | |
| link embedding (spectral or NetMF) | | 0.48-0.59 |
| edge weighting | | 0.60-0.77 |
| add navigation-box links | | 0.45-0.63 |
| modularity or CPM objective (few pairs) | | 0.47-0.73 |

Which pairs of articles end up together is compared between sets of pipelines,
not single groupings: random, non-overlapping sets from each side, all of the
same size (19 to 24, half the number of usable link pipelines). Of the pairs
that at least half the pipelines of one text set put together, a second text set
does the same for 72-81% and a link set for 30-59%. Starting from a link set:
74-83% for a second link set and 25-62% for a text set (means over 20 random
draws).

How clearly the gap shows differs by corpus. A text-text pair of groupings
agrees more than a text-link pair 99% of the time in Arizona and 69% in Vital
level 3; for link-link pairs, 99% in Arizona and 62% in Vital level 3.

## Added methods

Changes that stay well above the text-link level in every corpus (agreement with
the methods they replace):

| Added method | Agreement |
| :--- | :--- |
| four further algorithms (GMM, spherical k-means, vMF mixture, spectral) | 0.59-0.84 |
| BM25 term weights; phrase detection | 0.67-0.79 |
| hub down-weighting (Adamic-Adar, hub penalty) | 0.53-0.78 |
| node2vec variants | 0.51-0.65 |
| autoencoder reduction | 0.55-0.66 |
| UMAP at 2, 5 or 50 dimensions instead of 10 | 0.78-0.92 |

Changes that reach the text-link level somewhere:

| Change | Agreement | Does the method reproduce itself? |
| :--- | :--- | :--- |
| LDA instead of NMF | 0.18-0.33, below text-link in all five | poorly: a second fit agrees 0.30-0.52 |
| random projection | text 0.20-0.26, link 0.28-0.48 | no: new seed 0.11-0.41 |
| PCA to 2 dimensions instead of 10 | 0.28-0.47 | seeds not varied |
| diffusion maps | text 0.29-0.60, link 0.35-0.45 | yes (0.83-0.91); few link partitions are balanced |
| directed instead of symmetrised links | 0.29-0.58; below in literature | yes (0.88-0.97) |
| bibliographic coupling | 0.29-0.53; below in Vital level 4 | yes (0.86-0.91) |
| block model instead of Leiden, same links | 0.32-0.53; below in Vital level 4 | poorly (0.27-0.62) |
| PCA to 5 or 50 dimensions, link side | only in Vital level 3 at 30 clusters | seeds not varied |

Link direction depends on how it is used. Leiden on the directed graph agrees
0.50-0.80 with Leiden on the undirected graph (one pair per corpus). Most of the
movement is in the vector versions (directed spectral vectors 0.28-0.52).

## Block models on both sides

A degree-corrected block model on links and the Gerlach et al. topic block model
on lead sections put the same model family on both sides.

- The two agree 0.13-0.31, less than Leiden agrees with the original text
  clusters (0.27-0.50). This holds in all 30 fixed-count cells (8, 15 and 30
  clusters, directed and undirected, five corpora).
- So using one model family on both sides did not close the gap.
- Weak evidence on its own: both block models reproduce themselves poorly (link
  0.27-0.62, text 0.32-0.50 across seeds), and many fits are unbalanced. At 15
  clusters their agreement with each other is still below each one's agreement
  with itself.
- All block fits are counted here, balanced or not.

## Overlapping link communities (Ahn, Bagrow and Lehmann)

Compared by the omega index at 30 clusters. Against text partitions 0.06-0.17,
against link partitions 0.10-0.25; ordinary partitions score 0.12-0.21 text to
link and 0.28-0.40 link to link. In Vital level 3 the densest cut puts every
link in one community, so that corpus is left out of these ranges. Reduced to
each article's main community, the partitions are never balanced.

## Limits

- The text block model reads lead sections only.
- Not tried: lemmatisation and PaCMAP (new libraries), newer embedding models.
- The dimension comparison leaves out NMF, LDA and node2vec. UMAP is not run at
  100 dimensions.
- Added reductions and algorithms use two seeds.
- Coupling and co-citation cannot place some articles (up to 10% and 34%);
  comparisons use the articles both partitions place.
- Some `leidenalg` calls on the dense coupling and co-citation graphs never
  returned. Rounding their edge weights to multiples of 2^-20 avoided this (the
  cause is not proven); all 30 of those jobs were rerun with rounded weights.

## Running it

Code is in `scripts/methods/`. Run from the repository root, after the text and
link pipelines, with `OMP_NUM_THREADS=1`. `$GT` is a Python with graph-tool.

```
python scripts/methods/method_features.py
python scripts/methods/method_partitions.py --workers 4
python scripts/methods/method_comparison.py
python scripts/methods/method_extensions.py --workers 4
python scripts/methods/method_extension_comparison.py
python scripts/methods/method_blockmodels.py export
$GT    scripts/methods/blockmodel_fit.py --workers 2
python scripts/methods/method_blockmodels.py collect compare
python scripts/methods/method_figure.py
```

Tests: `tests/test_method_comparison.py`, `tests/test_clustering_alternatives.py`,
`tests/test_method_extensions.py`, and `tests/test_blockmodel_fit.py` (with
`$GT`). The full build takes most of a day on eight cores.
