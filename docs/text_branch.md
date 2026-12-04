# Text Branch: Cleaning, Features and Clusters

All scripts are in `scripts/text/` (the cleaning function is
`scripts/lib/text_cleaning.py`). Outputs go to `data/derived/`.

## 1. Cleaning

`batch_clean_text.py` turns the raw wikitext of each article
(`text/{corpus}.articles.jsonl`) into two plain-text fields, written to
`cleaned/{corpus}.cleaned.jsonl`:

| Field | Content |
| :--- | :--- |
| `page_id`, `title` | identifiers |
| `lead_text` | text before the first section heading |
| `full_text` | the whole article |
| `lead_chars`, `full_chars` | their lengths |

The wikitext is parsed with `mwparserfromhell`. Comments, references,
galleries, math, tables, timelines, templates (including infoboxes) and file,
category and user links are removed; what leftover markup the parser misses is
stripped with regular expressions. `check_text_cleaning.py` checks a sample of
each corpus.

## 2. Features

| Script | Representation | Input |
| :--- | :--- | :--- |
| `extract_svd.py` | TF-IDF (1-2 grams, sublinear, document frequency 3 to 60%) reduced to 100 dimensions by truncated SVD | full text |
| `extract_sbert.py` | Sentence-BERT `all-MiniLM-L6-v2`, 384 dimensions, unit length | title and lead |

The 100 SVD dimensions explain 16-21% of the TF-IDF variance. The terms loading
on the first components are saved to `features/{corpus}_svd_top_words.json`.

## 3. Projection and clustering

`project_umap.py` fits UMAP (cosine, 25 neighbours, seed 42) twice on each
representation: to 10 dimensions for clustering and to 2 for plotting.

`run_clustering.py` clusters the 10-dimensional projections:

- **K-means** on unit-length vectors, K = 15 (12 for `vital_level_3`)
- **HDBSCAN**, leaf selection, `min_cluster_size=20`, `min_samples=5`

giving four partitions per corpus (`clusters/{corpus}_clusters.csv`).
`plot_umap.py` draws them on the 2-d projections.

| Corpus | Articles | K | K-means silhouette, SVD / SBERT | HDBSCAN on SVD, clusters / noise | HDBSCAN on SBERT, clusters / noise |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `arizona` | 1,455 | 15 | 0.47 / 0.40 | 25 / 25% | 22 / 31% |
| `computer_science` | 1,597 | 15 | 0.54 / 0.46 | 24 / 36% | 23 / 38% |
| `literature` | 1,424 | 15 | 0.46 / 0.42 | 24 / 34% | 21 / 32% |
| `vital_level_3` | 999 | 12 | 0.50 / 0.41 | 21 / 18% | 16 / 28% |
| `vital_level_4` | 1,500 | 15 | 0.49 / 0.35 | 34 / 10% | 28 / 31% |

Silhouettes are measured in the 10-dimensional space the clusters were fitted
in, so they do not show how well separated the articles are in the original
vectors. These numbers are from one run; UMAP output can differ between
machines.

### Why cluster a reduced space

`run_highdim_clustering.py` runs HDBSCAN on the unreduced vectors. It leaves
42-72% of articles as noise on the SVD vectors and 67-82% on SBERT. Its
settings differ from those above (`min_cluster_size=15`, `min_samples=2`), so
read this as indicative.

How much the choice of reduction, representation and algorithm moves the
clusters is measured in [method_comparison.md](method_comparison.md).

### Criteria for the number of clusters

`select_k.py` evaluates BIC, ICL, cross-validated likelihood (all of a mixture
of von Mises-Fisher distributions) and prediction strength over K, on the
unit-length SVD and SBERT vectors. It reads no link data. Its docstring gives
the definitions; the tables are `data/results/clusters/` and the figure is
[k_criteria](figures/k_criteria.png).

## 4. Running it

```
python scripts/text/batch_clean_text.py
python scripts/text/extract_svd.py
python scripts/text/extract_sbert.py
python scripts/text/project_umap.py
python scripts/text/run_clustering.py
python scripts/text/plot_umap.py
python scripts/text/select_k.py                 # after the two extract scripts
python scripts/text/run_highdim_clustering.py   # optional, after project_umap.py
```

`scripts/interactive_explorer/` shows the clusters of four of the corpora (not
`vital_level_4` yet) in a browser; see its
[README](../scripts/interactive_explorer/README.md).

Output checks: `check_text_cleaning.py`, `check_features.py`,
`check_clustering.py`, `check_visualization.py`. Test of the criteria in `select_k.py`:
`tests/test_select_k.py`.
