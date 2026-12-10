# Where Text and Links Disagree

Topological-semantic divergence in cross-domain Wikipedia corpora.

Project page: <https://jonas-thumbs.github.io/clustering-wikipedia/>

Wikipedia articles can be grouped by what they say or by what they link to.
This project builds both groupings for five corpora, measures how far they
agree, and asks which articles and which properties account for the difference.
Text pipelines read only text and link pipelines read only links.

## Corpora

| Corpus | Articles | Source |
| :--- | ---: | :--- |
| `arizona` | 1,455 | category traversal |
| `computer_science` | 1,597 | category traversal |
| `literature` | 1,424 | category traversal |
| `vital_level_3` | 999 | Vital Articles, Level 3 |
| `vital_level_4` | 1,500 | uniform sample of Vital Articles, Level 4 (154 shared with Level 3) |

Built from the enwiki 2026-09-01 dump. The page-ID lists are in
`data/processed/`.

## Main results

- Text clusters and consensus link communities agree moderately: adjusted
  mutual information (AMI) from 0.38 (Arizona) to 0.57 (literature).
- Across many pipelines asked for 15 clusters, text against links (median AMI
  0.25-0.47) differs more than most single changes of method, though not more
  than every one ([method comparison](docs/method_comparison.md)).
- Divergence goes most consistently with bridging several communities. Few individual
  articles diverge beyond chance under every text representation
  ([link analysis](docs/link_branch.md), section 7.2).

## Layout

```
data/processed/                page-ID list of each corpus
data/results/                  result tables, enough to redraw the figures
docs/                          methods, results and limits
scripts/corpus/                dump download, corpus construction, article text
scripts/text/                  cleaning, features, projections, text clustering
scripts/links/                 link graphs, communities, robustness
scripts/divergence/            text-link agreement and per-article divergence
scripts/methods/               sensitivity of the groupings to method choices
scripts/figures/               export of the result tables and the figures
scripts/lib/                   shared code
scripts/interactive_explorer/  browser views: the text clusters (site/explorer/) and all results (site/visuals/)
tests/                         checks of the analysis code on inputs with known answers
```

`data/raw/` (the dump) and `data/derived/` (everything the scripts produce) are
not committed; `data/derived/` is on Google Drive (see Reproducing).

## Figures

The figures in `docs/figures/` can be redrawn from the committed tables alone:

```
python scripts/figures/result_figures.py
```

| Figure | Shows |
| :--- | :--- |
| [corpus_overview](docs/figures/corpus_overview.png) | text lengths and link degrees after preprocessing |
| [agreement_by_resolution](docs/figures/agreement_by_resolution.png) | text-link agreement across Leiden resolutions |
| [agreement_by_link_source](docs/figures/agreement_by_link_source.png) | body, all and navbox links |
| [text_seed_variation](docs/figures/text_seed_variation.png) | agreement over seeds of the text pipeline |
| [cluster_count](docs/figures/cluster_count.png) | K-means at other numbers of clusters |
| [k_criteria](docs/figures/k_criteria.png) | statistical criteria for the number of text clusters |
| [granularity](docs/figures/granularity.png) | text clusters matched in number to link communities |
| [significant_articles](docs/figures/significant_articles.png) | articles diverging beyond chance, per text representation |
| [divergent_participation](docs/figures/divergent_participation.png) | their participation against degree-matched articles |
| [factor_coefficients](docs/figures/factor_coefficients.png) | what goes with divergence |
| [method_choices_k15](docs/figures/method_choices_k15.png) | method choices against the text-link difference |

## Setup

Python 3.12.

```
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # without an NVIDIA GPU
.venv/bin/pip install -r requirements.txt
```

The block models in `scripts/methods/` also need
[graph-tool](https://graph-tool.skewed.de), which pip cannot install. It goes in a
separate conda environment, `environment.yml`:

```
conda env create -f environment.yml
```

## Reproducing

Run from the repository root with the environment active. The full sequence
takes more than a day on eight cores.

**1. Data**

The dump is needed only to rebuild the corpora, the article text or the link
graphs. Every output of the pipeline, including the article text, link graphs
and title map taken from the dump, is on
[Google Drive](https://drive.google.com/drive/folders/1tdgKxGpoI_XJfNCF8w8vJ-76OA7BGWOl)
(267 MB download, 750 MB unpacked). To download and unpack it into
`data/derived/`:

```
python scripts/corpus/download_derived.py
```

Every later step can then be rerun, alone or in sequence, except
`build_link_graph.py`, which reads the dump; run `split_link_sources.py
--cached-titles` in its place.

To start from the dump instead (tens of gigabytes):

```
bash   scripts/corpus/download_dump.sh
python scripts/corpus/extract_article_text.py
```

The committed page-ID lists make rebuilding the corpora unnecessary. To rebuild
them (needs the dump), run these from `scripts/corpus/`, in this order:
`build_category_index.py`, `grow_category_corpus.py` (once per category corpus),
`collect_vital_articles.py` (reads the live Wikipedia API),
`filter_corpora.py` and `sample_vital_level_4.py`.

**2. Text clusters** ([details](docs/text_branch.md))

```
python scripts/text/batch_clean_text.py
python scripts/text/extract_svd.py
python scripts/text/extract_sbert.py
python scripts/text/project_umap.py
python scripts/text/run_clustering.py
python scripts/text/plot_umap.py
python scripts/text/select_k.py
python scripts/text/run_highdim_clustering.py   # optional: HDBSCAN on the unreduced vectors
```

**3. Link communities and divergence** ([details](docs/link_branch.md), section 2)

The scripts from `compare_partitions.py` on need the features and clusters from step 2.
Run times are in the details.

```
python scripts/links/build_link_graph.py                         # from the dump only
python scripts/links/split_link_sources.py                       # --cached-titles without the dump
python scripts/links/audit_link_split.py
python scripts/links/detect_link_communities.py --source body    # also: both, nav
python scripts/links/leiden_stability.py
python scripts/links/link_community_analysis.py
python scripts/links/link_robustness.py
python scripts/links/navbox_effect.py
python scripts/links/consensus_builds.py
python scripts/divergence/compare_partitions.py
python scripts/divergence/consensus_agreement.py
python scripts/divergence/divergence_index.py
python scripts/divergence/divergence_sensitivity.py
python scripts/divergence/divergence_statistics.py
python scripts/methods/method_features.py --only minilm
python scripts/divergence/full_article_significance.py
python scripts/divergence/text_side_variation.py
```

**4. Method comparison** ([details](docs/method_comparison.md))

After steps 2 and 3, with `OMP_NUM_THREADS=1`. `blockmodel_fit.py` runs in the
graph-tool environment.

```
python scripts/methods/method_features.py
python scripts/methods/method_partitions.py --workers 4
python scripts/methods/method_comparison.py
python scripts/methods/method_extensions.py --workers 4
python scripts/methods/method_extension_comparison.py
python scripts/methods/method_blockmodels.py export
conda run -n graph-tool python scripts/methods/blockmodel_fit.py --workers 2
python scripts/methods/method_blockmodels.py collect compare
python scripts/methods/method_figure.py
```

**5. Result tables and figures**, after steps 2 to 4

```
python scripts/figures/export_results.py
python scripts/figures/result_figures.py
```

`method_choices_k15.png` is drawn by step 4.

## Tests

```
for t in tests/test_*.py; do python "$t" || break; done
```

`tests/test_blockmodel_fit.py` runs in the graph-tool environment
(`conda run -n graph-tool python tests/test_blockmodel_fit.py`). The
`scripts/text/check_*.py` scripts check the text pipeline's outputs on the real
data.

## License

Code: MIT, see [LICENSE](LICENSE). The article text in the Drive data is from
English Wikipedia (dump of 2026-09-01), by Wikipedia contributors, under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
