# Interactive explorers

Two browser pages, both on the project site. Each is a single file that opens
without a server.

## Text-cluster explorer (`site/explorer/`)

Each corpus's articles on the 2-d UMAP projection of TF-IDF/SVD or
Sentence-BERT vectors, coloured by K-means or HDBSCAN cluster. Hovering shows an
article's title, cluster and lead text; articles can be searched by title. The
sidebar lists cluster sizes, the HDBSCAN noise share and silhouette scores.

Open `site/explorer/index.html` in a browser, or serve it locally:

```
python scripts/interactive_explorer/run_explorer.py
```

To rebuild it after the text pipeline changes (reads `data/derived/`):

```
python scripts/interactive_explorer/build_explorer.py
```

## Results explorer (`site/visuals/`)

The rest of the analysis: text and link maps with live agreement, the link
network, agreement by resolution, link communities, per-article divergence, the
text-by-link cross-tabulation, regression factors, method choices, corpus
statistics and criteria for the number of clusters.

It reads only the committed tables in `data/results/`. To rebuild after the
analysis changes:

```
python scripts/figures/export_visual_tables.py
python scripts/interactive_explorer/build_visuals.py
```

The first writes the article map, body edges and method-choice tables to
`data/results/` (it needs `data/derived/`); the second packs the result tables
into `site/visuals/data.js`. Open `site/visuals/index.html` in a browser.
