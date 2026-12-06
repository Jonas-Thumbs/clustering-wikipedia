# Link Branch: Graphs, Communities, Agreement and Divergence

How the link side of the project is built, what it currently shows, and where
it differs from the initial project overview. All numbers come from the
enwiki 2026-09-01 dump (Vital Articles lists were read from the live API).

---

## 1. Corpora, and two differences from the project overview

| Corpus | Articles | Built from |
| :--- | ---: | :--- |
| `arizona` | 1,455 | category traversal only (see 1.2) |
| `computer_science` | 1,597 | category traversal |
| `literature` | 1,424 | category traversal |
| `vital_level_3` | 999 | Vital Articles Level 3 |
| `vital_level_4` | 1,500 | uniform random sample of Vital Articles Level 4 (see 1.1) |

### 1.1 Level 4 includes Level 3 articles

The overview says the Level 4 sample excludes Level 3 articles. It does not:
`sample_vital_level_4.py` samples the whole Level 4 list, and **154 of the
1,500** sampled articles are also in `vital_level_3`. The sample is being kept.
Consequences:

- The two Vital corpora are not independent. Do not count agreement between
  their results as two separate pieces of evidence.
- Wording such as "Level 4 with Level 3 excluded" must be corrected wherever
  it is reused.

### 1.2 Arizona is a category-traversal corpus

The overview describes Arizona as geotagged articles unioned with a category
traversal. The corpus used here is the category traversal only: **137** of its
1,455 articles are among the 1,472 articles geotagged in Arizona. Describe
`arizona` as a **category-traversal corpus**, not as geotagged.

---

## 2. Pipeline

```
python scripts/links/build_link_graph.py                      # pagelinks -> {corpus}.edges.tsv   (~2 h)
python scripts/links/split_link_sources.py                    # body / nav split                  (~35 min)
python scripts/links/split_link_sources.py --cached-titles    #   same, reusing the title map     (~5 min)
python scripts/links/audit_link_split.py                      # what is in "nav"
python scripts/links/detect_link_communities.py --source body # also: both, nav
python scripts/links/leiden_stability.py                      # 20 seeds, graph stats, participation
python scripts/links/link_community_analysis.py               # random graphs, consensus, resolution (~75 min)
python scripts/links/link_robustness.py                       # link removal, Infomap (~85 min)
python scripts/links/navbox_effect.py                         # what navbox links change (~30 min)
python scripts/links/consensus_builds.py                      # five consensus builds per corpus and source (~35 min)
python scripts/divergence/compare_partitions.py               # text vs link agreement, single Leiden runs
python scripts/divergence/consensus_agreement.py              # the same on consensus partitions (~5 min)
python scripts/divergence/divergence_index.py                 # Arizona; --source, --corpus
python scripts/divergence/divergence_sensitivity.py           # how the rankings move with settings
python scripts/divergence/divergence_statistics.py            # significance and factors, all corpora (~15 min)
python scripts/methods/method_features.py --only minilm       # SBERT vectors of whole articles
python scripts/divergence/full_article_significance.py        # significance with those vectors
python scripts/divergence/text_side_variation.py              # text-side seeds, cluster counts, granularity
```

The scripts in `scripts/divergence/` need the text pipeline's features and
clusters ([text_branch.md](text_branch.md)). Outputs live under
`data/derived/` (not committed).

Tests: `tests/test_sql_dump.py`, `tests/test_split_link_sources.py`,
`tests/test_link_analysis.py`, `tests/test_link_communities.py`,
`tests/test_compare_partitions.py`, `tests/test_results_analysis.py`.

### Graph construction

- Edges are the rendered page links (`pagelinks` + `linktarget`), restricted to
  pairs inside the same corpus, with one level of redirects resolved.
- **body**: the subset written as literal `[[...]]` links in the article's own
  wikitext. This is the main analysis.
- **nav**: everything else in the rendered set.
- **both**: all rendered links; with **nav**, the sensitivity check.
- Graphs are symmetrized, self-loops dropped, edges unweighted, and isolated
  articles kept as vertices.

---

## 3. Checking the body / nav split

Directed edge counts, including self-links:

| Corpus | both | body | nav | wikitext links not in `pagelinks` |
| :--- | ---: | ---: | ---: | ---: |
| arizona | 15,813 | 5,341 | 10,472 | 9 |
| computer_science | 6,814 | 4,214 | 2,600 | 12 |
| literature | 16,431 | 3,968 | 12,463 | 5 |
| vital_level_3 | 49,349 | 33,334 | 16,015 | 51 |
| vital_level_4 | 23,119 | 14,308 | 8,811 | 39 |

Of the 116 wikitext links missing from `pagelinks` (all excluded), 85 are
self-links. The cause of the other 31 has not been established.

`audit_link_split.py` looks for each nav edge's target in the source article's
wikitext (self-links excluded):

| Corpus | nav edges | literal link missed | in a hatnote template | other template argument | no trace |
| :--- | ---: | ---: | ---: | ---: | ---: |
| arizona | 10,428 | 0 | 37 | 94 | 10,297 |
| computer_science | 2,564 | 0 | 34 | 29 | 2,501 |
| literature | 12,424 | 0 | 129 | 51 | 12,244 |
| vital_level_3 | 15,887 | 4 | 256 | 618 | 15,009 |
| vital_level_4 | 8,637 | 0 | 50 | 251 | 8,336 |

- 96.9% of nav edges have no trace in the article's own text, consistent with
  navbox and other template transclusion.
- About 3% are targets the editors named in a template (`{{Main}}`,
  `{{See also}}`, infobox values and so on). They count as nav here. "Body"
  means "written as a link", which is slightly stricter than "chosen by the
  article's editors".
- The audit found links written with HTML entities (`[[World War&nbsp;II]]`)
  being counted as nav. Title normalization was fixed; this moved a few edges
  into body in the two Vital corpora. Four misses remain in `vital_level_3`
  (two are inside `<timeline>` blocks).
- `data/derived/links/nav_audit_sample.tsv` holds a random sample of each class
  for inspection.

---

## 4. Graph statistics

| Corpus | Source | Edges | Density | Isolated | Largest component | Mean / median degree |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| arizona | body | 4,565 | 0.0043 | 18.6% | 80.6% | 6.3 / 2 |
| computer_science | body | 3,444 | 0.0027 | 16.6% | 82.5% | 4.3 / 2 |
| literature | body | 3,411 | 0.0034 | 25.1% | 73.0% | 4.8 / 2 |
| vital_level_3 | body | 28,679 | 0.0575 | 0.0% | 100.0% | 57.4 / 50 |
| vital_level_4 | body | 12,425 | 0.0111 | 0.3% | 99.7% | 16.6 / 12 |
| arizona | both | 11,341 | 0.0107 | 14.0% | 83.8% | 15.6 / 4 |
| computer_science | both | 5,101 | 0.0040 | 13.4% | 85.8% | 6.4 / 3 |
| literature | both | 11,770 | 0.0116 | 19.1% | 77.9% | 16.5 / 3 |
| vital_level_3 | both | 38,392 | 0.0770 | 0.0% | 100.0% | 76.9 / 67 |
| vital_level_4 | both | 18,078 | 0.0161 | 0.1% | 99.9% | 24.1 / 18 |
| arizona | nav | 7,377 | 0.0070 | 56.8% | 33.9% | 10.1 / 0 |
| computer_science | nav | 1,845 | 0.0014 | 66.3% | 29.1% | 2.3 / 0 |
| literature | nav | 8,907 | 0.0088 | 53.7% | 38.7% | 12.5 / 0 |
| vital_level_3 | nav | 12,623 | 0.0253 | 1.8% | 98.2% | 25.3 / 18 |
| vital_level_4 | nav | 6,612 | 0.0059 | 9.9% | 88.5% | 8.8 / 6 |

The three category corpora are far sparser than the Vital corpora (median body
degree 2), so density is a covariate in every cross-corpus comparison.

---

## 5. Communities and their stability

Leiden (`leidenalg`, `RBConfigurationVertexPartition`), resolutions 0.25 to 2,
run to convergence. `detect_link_communities.py` stores the seed-5722
partition; `leiden_stability.py` repeats each setting over 20 seeds.

Body links, resolution 1.0:

| Corpus | Modularity (mean) | Communities with 5+ articles | AMI between seeds, mean (worst pair) |
| :--- | ---: | ---: | ---: |
| arizona | 0.48 | 11–12 | 0.84 (0.75) |
| computer_science | 0.67 | 10–16 | 0.86 (0.73) |
| literature | 0.56 | 14–17 | 0.78 (0.69) |
| vital_level_3 | 0.33 | 4–6 | 0.71 (0.58) |
| vital_level_4 | 0.41 | 6–10 | 0.56 (0.45) |

- Modularity barely moves between seeds while the partitions do: very
  different partitions score about equally well, most of all in the Vital
  corpora. **Never report a result from one seed.**
- Raw community counts include every isolated article as its own community;
  quote the 5+ count.
- At resolution 0.25 the Vital graphs collapse to essentially one community.

### 5.1 Random-graph test, consensus communities and resolution

`link_community_analysis.py`, body links. It reads only the link graphs.

- **Random-graph test:** modularity of the giant component against 50
  rewirings that keep every article's degree, one Leiden run per value on both
  sides.
- **Consensus partition** (Lancichinetti & Fortunato 2012): 50 Leiden runs,
  pairs together in under half of them dropped, the co-assignment matrix
  reclustered until all runs agree. Built twice from independent seeds. An
  article's *stability* is how often the original runs put it with the other
  members of its consensus community.
- **Resolution rule:** among resolutions that beat the random graphs (p ≤ 0.05)
  and reach 90% of the corpus's largest margin over them, take the one where
  single runs agree most. The 90% is a judgement call.

At the selected resolution:

| Corpus | Resolution | Communities with 5+ articles | Modularity: observed / random | AMI between single runs | AMI between two consensus builds | Median article stability | Articles below 0.5 |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| arizona | 1.0 | 11 | 0.48 / 0.30 | 0.85 | 0.99 | 0.91 | 1% |
| computer_science | 0.75 | 10 | 0.70 / 0.45 | 0.94 | 1.00 | 0.98 | 0% |
| literature | 1.25 | 18 | 0.53 / 0.35 | 0.79 | 0.97 | 0.88 | 11% |
| vital_level_3 | 1.0 | 4 | 0.33 / 0.11 | 0.68 | 0.96 | 0.84 | 7% |
| vital_level_4 | 1.25 | 10 | 0.38 / 0.19 | 0.58 | 0.89 | 0.62 | 26% |

- **The structure is real:** at every resolution that yields more than one
  community, the observed modularity beats all 50 random graphs (p = 1/51, the
  smallest possible).
- **Raw modularity overstates it.** Random graphs with the same degrees reach
  about half to two thirds of the observed value in four corpora, and a third
  in Level 3. Level 3 has the lowest raw modularity but the second-largest
  margin over random.
- **Consensus fixes most of the seed problem** at no cost in modularity: at
  these resolutions it scores slightly above the single-run mean (by under
  0.002).
- **Resolution:** the choice is the same with an 80% or 95% share in Arizona,
  computer science and Level 3. It is not in literature (2.0 / 1.0) or, at
  80%, in Level 4 (2.0), where single-run agreement is nearly flat or the
  margin curve is broad. Report those two across resolutions.
- **Consensus threshold:** with 0.3 or 0.7 in place of 0.5, AMI with the
  default partition is 0.97–1.00 (Arizona), 0.99 (computer science), 0.91–0.94
  (literature), 0.83–0.97 (Level 3) and 0.84–0.85 (Level 4).
- **Level 4 has no single clean partition,** even after consensus: a quarter of
  its articles are unstable and the threshold changes the result.

Limits: the random graphs control for degree only, so beating them does not
show what the communities are about. Margins at different resolutions come from
different objective functions, so the resolution rule is a selection heuristic.

Sections 6 and 7 use these consensus partitions. For comparisons they use five
independent builds per corpus and link source at the selected resolution
(`consensus_builds.py`, `{corpus}.consensus_builds.{source}.tsv`).

Outputs: `data/derived/links/{corpus}.consensus.body.tsv` (community and
stability per article; `community` and `stability` are the selected
resolution), `resolution_selection.body.tsv`, `consensus_threshold.body.tsv`.

### 5.2 Robustness: removing links, and a second method

`link_robustness.py`, body links, at each corpus's selected resolution.

**Removing links.** A random share of links is deleted and the consensus
rebuilt, five times per share. AMI with the original partition, on articles that
keep a link (mean of five):

| Corpus | 0% (new seeds) | 5% | 10% | 20% | 40% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| arizona | 0.99 | 0.90 | 0.82 | 0.73 | 0.57 |
| computer_science | 0.99 | 0.95 | 0.90 | 0.84 | 0.67 |
| literature | 0.96 | 0.86 | 0.83 | 0.75 | 0.63 |
| vital_level_3 | 0.95 | 0.86 | 0.87 | 0.78 | 0.71 |
| vital_level_4 | 0.86 | 0.79 | 0.70 | 0.65 | 0.51 |

Original communities (5+ articles) that stay stable, meaning a mean best
Jaccard overlap of 0.75 or more (Hennig 2007; 0.5 or less is dissolved):

| Corpus | Communities | Stable at 0% | at 10% | at 20% | Dissolved at 20% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| arizona | 11 | 11 | 9 | 6 | 0 |
| computer_science | 10 | 9 | 9 | 10 | 0 |
| literature | 18 | 17 | 11 | 9 | 4 |
| vital_level_3 | 4 | 4 | 4 | 4 | 0 |
| vital_level_4 | 10 | 5 | 4 | 1 | 3 |

- Agreement falls gradually; no corpus collapses at a small loss of links.
- Computer science and Level 3 hold up well (Level 3's four communities stay
  stable even at 40%), Arizona reasonably, literature unevenly. **Quote
  results community by community** (`community_survival.body.tsv`).
- In Level 4 half the communities are not stable even with no links removed.
- The three category corpora have a median body degree of 2, so removing links
  quickly leaves articles hanging by one.

**Infomap** (random-walk flow instead of modularity), combined into a consensus
the same way:

| Corpus | Communities 5+: Leiden / Infomap | Infomap rebuild AMI | AMI with Leiden: selected / best resolution | Nesting: observed / shuffled |
| :--- | :--- | ---: | :--- | :--- |
| arizona | 11 / 58 | 0.96 | 0.63 / 0.70 (2.0) | 0.91 / 0.25 |
| computer_science | 10 / 69 | 0.98 | 0.55 / 0.73 (2.0) | 0.94 / 0.36 |
| literature | 18 / 52 | 0.97 | 0.72 / 0.77 (2.0) | 0.95 / 0.24 |
| vital_level_3 | 4 / 3 | 0.99 | 0.31 / 0.41 (0.75) | 0.47 / 0.30 |
| vital_level_4 | 10 / 26 | 0.84 | 0.50 / 0.55 (2.0) | 0.59 / 0.19 |

*Nesting* is the share of articles whose Leiden community is the most common
one in their Infomap community.

- In the category corpora Infomap finds a **finer version of the same
  structure**: over 90% nesting.
- It **does not confirm the Vital partitions** as well. In Level 3 it puts 81%
  of articles in one community; in Level 4, 45%.
- Where the best match is at 2.0, the edge of the grid, a finer Leiden
  resolution might match better.

Outputs: `removal.body.tsv`, `community_survival.body.tsv` (with each
community's best-linked articles as a label), `method_comparison.body.tsv`,
`{corpus}.infomap.body.tsv`.

### 5.3 What navbox links change

`navbox_effect.py`, at the body graph's selected resolution. Navbox links are
all links minus body links. The control rewires them at random, each article
keeping its number of them, and is averaged over five rewirings.

| Corpus | Body / navbox links | Navbox links inside a body community: real / rewired | AMI of body partition with body + navbox / body + control | Same role: navbox / control | Body hubs retained: navbox / control |
| :--- | :--- | :--- | :--- | :--- | :--- |
| arizona | 4,565 / 6,776 | 26% / 17% | 0.40 / 0.51 | 71% / 66% | 17 / 25 of 37 |
| computer_science | 3,444 / 1,657 | 65% / 21% | 0.63 / 0.63 | 78% / 70% | 24 / 21 of 26 |
| literature | 3,411 / 8,359 | 33% / 14% | 0.51 / 0.58 | 65% / 47% | 14 / 25 of 32 |
| vital_level_3 | 28,679 / 9,713 | 55% / 27% | 0.61 / 0.80 | 79% / 72% | 11 / 19 of 22 |
| vital_level_4 | 12,425 / 5,653 | 44% / 11% | 0.51 / 0.65 | 64% / 48% | 21 / 32 of 42 |

- Navbox links are **not random**: they fall inside body communities far more
  often than rewired ones (p ≤ 0.001 everywhere), though less often than body
  links themselves (52–84%, measured on the links the communities were fitted
  to).
- Yet adding them **moves the partition more than random links would** in four
  corpora (outside the range of all five controls). They impose a grouping of
  their own. Computer science, with the fewest, is the exception.
- Between 21% and 36% of articles change network role, fewer than under random
  links, but **hubs** are lost more often than under random links in the same
  four corpora.
- With navbox links the modularity margin over random rises in every corpus
  (Arizona 0.17 to 0.28, literature 0.18 to 0.34), so on all links the
  communities look stronger.
- Conclusion: all-link and body-link graphs give materially different
  communities and hubs. This supports keeping body links as the primary graph
  and reporting the source with every result.

Outputs: `navbox_effect.tsv`, `{corpus}.roles.body_vs_both.tsv`.

---

## 6. Agreement with the text clusters

`consensus_agreement.py`: AMI between the text clusters and the **consensus**
link partitions of 5.1, averaged over the four text methods. The text clusters
are used as they are (a local run of the text pipeline). Body links, each corpus
at its selected resolution:

| Corpus | Resolution | Same articles for all methods | coverage | Each method's maximum set | Earlier mean of single runs (same articles) |
| :--- | ---: | :--- | ---: | :--- | ---: |
| literature | 1.25 | 0.572 ± 0.04 | 33% | 0.471 ± 0.03 | 0.567 |
| computer_science | 0.75 | 0.489 ± 0.04 | 37% | 0.444 ± 0.02 | 0.492 |
| vital_level_3 | 1.0 | 0.465 ± 0.03 | 62% | 0.413 ± 0.02 | 0.477 |
| vital_level_4 | 1.25 | 0.422 ± 0.04 | 63% | 0.383 ± 0.03 | 0.420 |
| arizona | 1.0 | 0.383 ± 0.03 | 43% | 0.314 ± 0.02 | 0.380 |

Each score is the mean over five consensus builds. ± is an approximate 95%
interval combining the spread between builds with sampling of articles
(delete-half jackknife, 200 random halves). It treats linked articles as
independent and does not refit the text side, so read it as a lower bound.

**Differences between corpora** at those resolutions (normal approximation,
Benjamini-Hochberg q < 0.05 over the ten pairs):

- On both evaluation sets: literature above Level 3, Level 4 and Arizona;
  computer science above Level 4 and Arizona; Level 3 above Arizona.
- On one set only: literature above computer science (same articles), Level 4
  above Arizona (maximum sets).
- On neither: computer science against Level 3, Level 3 against Level 4. (The
  two Vital corpora also share articles, 1.1.)

**The ordering depends on resolution.** Same articles for all methods:

| Corpus | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 2.0 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| literature | 0.54 | 0.56 | 0.57 | 0.57 | 0.57 | 0.56 |
| computer_science | 0.47 | 0.49 | 0.53 | 0.54 | 0.54 | 0.53 |
| vital_level_3 | 0.25 | 0.40 | 0.47 | 0.59 | 0.64 | 0.66 |
| vital_level_4 | 0.20 | 0.36 | 0.40 | 0.42 | 0.45 | 0.49 |
| arizona | 0.28 | 0.37 | 0.38 | 0.40 | 0.39 | 0.40 |

- Literature and computer science are above Arizona at **every** resolution, on
  both evaluation sets. This is the most robust comparison.
- Level 3 passes literature from 1.25 up. Both Vital corpora rise steeply with
  resolution while the others are nearly flat from 1.0. At its selected
  resolution Level 3 has 4 link communities against 12 to 21 text clusters; AMI
  corrects for chance, not for a mismatch in granularity. Whether that explains
  the rise has not been tested.

**It also depends on the link source.** Same articles for all methods,
resolution held at the body graph's selected value; coverage in parentheses:

| Corpus | body | all links | navbox links only |
| :--- | :--- | :--- | :--- |
| literature | 0.57 (33%) | 0.49 (37%) | 0.42 (18%) |
| computer_science | 0.49 (37%) | 0.54 (39%) | 0.46 (15%) |
| vital_level_3 | 0.47 (62%) | 0.51 (62%) | 0.46 (61%) |
| vital_level_4 | 0.42 (63%) | 0.52 (63%) | 0.45 (57%) |
| arizona | 0.38 (43%) | 0.33 (46%) | 0.45 (25%) |

- With all links, literature drops from first to fourth. Computer science and
  literature stay above Arizona.
- With navbox links only, that gap disappears. Each source scores a different
  set of articles, much smaller for navbox links in the category corpora.

Also:

- **Consensus barely moves the scores.** At the selected resolutions it is
  within 0.013 of the earlier mean over single runs (within 0.04 at other
  resolutions). Resolution and link source matter far more.
- **Quote the mean over builds.** In Level 4 builds range from 0.40 to 0.44 on
  the same articles, and the stored partition is the highest.
- **ARI singles literature out** more sharply: 0.55, against 0.22 to 0.29 for
  the other four.
- Scored articles exclude isolated ones and HDBSCAN noise, so they are the
  easier part of each corpus. Always quote coverage.
- The text side uses one UMAP and k-means seed, so true uncertainty is wider.

Full results for every method, resolution, source, NMI and ARI:
`data/derived/agreement/consensus_agreement.tsv`,
`consensus_agreement_summary.tsv` and `consensus_agreement_pairs.tsv`
(`compare_partitions.py` still writes the single-run versions, `agreement.tsv`
and `agreement_summary.tsv`).

---

## 7. Arizona divergence index

`divergence_index.py` computes three definitions (see its docstring). Body
links, consensus builds at resolution 1.0, 1,185 linked articles, ranking the
460 with degree 5 or more.

| Index | Spearman with degree | with betweenness | with participation | rank R² on all three |
| :--- | ---: | ---: | ---: | ---: |
| `ndi_neighbors` | −0.25 | −0.18 | 0.12 | 0.09 |
| `ndi_partition` | 0.04 | 0.09 | 0.27 | 0.07 |
| `ndi_percentile` | 0.22 | 0.38 | 0.32 | 0.21 |

- None of the three is mostly a re-ranking of degree, betweenness and
  participation. That is necessary, but does not show they measure something
  meaningful; section 7.2 tests that statistically.
- **They disagree with each other** (Spearman 0.21–0.35), and only two
  articles are in all three top 50s. The choice of definition largely decides
  which articles look divergent.
- `ndi_neighbors` saturates: 79 of the 460 score exactly 1.0, so its top 50 is
  an arbitrary subset of those ties. It is not usable for ranking as it stands.
- `ndi_percentile` has no such ties and a chance level that does not depend on
  degree, but see the sensitivity results below. List pages are
  over-represented near its top (12 of the top 50, against 55 of 460 overall),
  and the very high-degree `Arizona` article ranks 15th.
- **Primary index for per-article claims: `ndi_percentile`** (section 7.2).
  `ndi_partition` cannot separate individual articles: for one partition it is
  a function of the (text cluster, link community) cell alone, and averaged
  over the consensus builds the cells still account for 97% or more of its
  variance among ranked articles in all five corpora. Use it, if at all, as a
  group-level measure.
- No hand classification is used. The typology in 7.2 is algorithmic.

These results describe the category-traversal Arizona corpus (1.2).

### 7.1 Sensitivity

`divergence_sensitivity.py` changes one setting at a time from the baseline
(body links, consensus builds at resolution 1.0, SBERT vectors, degree 5 or
more). Each cell is
how many of the baseline's top 50 stay in the top 50; Spearman correlation of
all scores in parentheses. Chance is about 5 of 50 unless noted.

| Change | `ndi_neighbors` | `ndi_partition` | `ndi_percentile` |
| :--- | ---: | ---: | ---: |
| all links instead of body | 31 (0.74) | 16 (0.52) | 37 (0.72) |
| nav links only (chance 10) | 16 (0.18) | 16 (0.28) | 6 (0.05) |
| TF-IDF/SVD vectors instead of SBERT | 19 (0.53) | 26 (0.57) | 8 (0.48) |
| minimum degree 3 (chance 3) | 11 | 17 | 26 |
| minimum degree 10 | 4 | 17 | 23 |
| minimum degree 20 | 0 | 7 | 12 |
| resolution 0.5 | n/a | 24 (0.61) | n/a |
| resolution 0.75 to 1.5 | n/a | 30–40 (0.85–0.92) | n/a |
| resolution 2.0 | n/a | 22 (0.65) | n/a |
| one consensus build against another | n/a | 44–48 (0.97–0.99) | n/a |

Top-50 counts allow for ties, so they can be fractional in the output file and
are rounded here. For minimum degree, scores do not change, only which
articles compete.

Split-half reliability of `ndi_percentile` (links of each article split at
random into halves, Spearman-Brown corrected):

| Minimum degree | Articles ranked | Reliability |
| ---: | ---: | ---: |
| 3 | 726 | 0.44 |
| 5 | 460 | 0.53 |
| 10 | 216 | 0.69 |
| 20 | 91 | 0.74 |

What this means:

- **No index gives a top 50 that survives every reasonable choice.**
- `ndi_percentile` holds up when navbox links are added (37 of 50) but barely
  beats chance when the text vectors change (8 of 50).
- `ndi_partition` is steady across consensus builds and fairly steady at
  resolutions 0.75 to 1.5, and less sensitive to the text vectors, but only 16
  of 50 survive adding navbox links.
- With 5 links an article's percentile score is noisy (reliability 0.53).
  Raising the cutoff to 10 helps (0.69) but drops more than half the ranked
  articles.
- Individual ranks should be presented as candidates to read, not findings.

`arizona.robust_top.tsv` lists the articles in the `ndi_percentile` top 50
under the baseline, all links, or SVD vectors. Six are in all three: Dick Wick
Hall, Arizona, Wulfenite, Douglas (Arizona), Theodore Roosevelt Lake Bridge and
Nogales (Arizona). 35 more are in two. A fixed top 50 and a degree cutoff are
both arbitrary; 7.2 replaces them with a significance test.

### 7.2 Statistical analysis (`divergence_statistics.py`)

Body links, all five corpora.

**Significance.** Null hypothesis: an article's k links are as textually close
as k links drawn at random from its corpus. Exact one-sided p-values,
Benjamini-Hochberg false discovery rate 0.05, no degree cutoff.

| Corpus | Linked articles | Significant: SBERT (lead) | TF-IDF/SVD (full text) | TF-IDF/SVD (lead) | All three |
| :--- | ---: | ---: | ---: | ---: | ---: |
| arizona | 1,185 | 18 | 9 | 12 | 1 |
| computer_science | 1,332 | 11 | 14 | 4 | 2 |
| literature | 1,067 | 11 | 9 | 13 | 4 |
| vital_level_3 | 999 | 118 | 71 | 81 | 36 |
| vital_level_4 | 1,495 | 44 | 37 | 30 | 12 |

- Few articles can be shown to diverge, partly for lack of power: 61% of
  linked Arizona articles have fewer than 5 body links.
- **What text is read matters.** SBERT reads title and lead; TF-IDF/SVD reads
  the full text. 10 of Arizona's 18 SBERT-significant articles are list pages.
  TF-IDF/SVD finds only 2 with the full text but 9 when restricted to the
  lead, so their divergence comes mostly from list pages having uninformative
  leads. It is not evidence that their links are off-topic.
- Only `Arizona` itself is significant under all three representations. The
  Arizona case study cannot currently offer a representation-independent list
  of divergent articles.

**Factors.** Multiple regression of rank(`ndi_percentile`) on nine
standardized rank factors, each corpus and representation (15 fits; list pages
exist in 3 corpora). Participation, within-community degree and instability
come from the consensus builds at each corpus's selected resolution.
"Positive" and "negative" count fits whose bootstrap 95% interval excludes
zero. The significance test above uses no communities.

| Factor | Stands for | Positive | Negative | Coefficient range |
| :--- | :--- | ---: | ---: | :--- |
| participation | bridge | 15 | 0 | 0.18 to 0.61 |
| log betweenness | bridge / hub | 14 | 0 | 0.08 to 0.69 |
| log text length | size | 10 | 3 | −0.23 to 0.19 |
| within-community degree z | hub | 6 | 6 | −0.61 to 0.50 |
| log degree | hub | 3 | 9 | −0.54 to 0.29 |
| list page (9 fits) | hub / navigation | 3 | 3 | −0.07 to 0.15 |
| community instability | ambiguity | 3 | 8 | −0.17 to 0.21 |
| text silhouette | ambiguity (negative) | 1 | 4 | −0.12 to 0.06 |
| navbox-only share | template | 0 | 3 | −0.19 to 0.03 |

R² is 0.16–0.18 for Arizona and 0.20–0.53 elsewhere: most variation in
divergence is not explained by these factors. Betweenness, degree,
participation and z are correlated, so read single coefficients with care.

**Significant articles against the rest.** Articles with more links are easier
to find significant, so the test shuffles the significant label only within 50
degree bins (FDR across factors). With SBERT on title and lead:

- Participation is higher among significant articles in computer science, Level
  3 and Level 4 (q ≤ 0.0014), not clearly in Arizona (q = 0.11) or literature
  (q = 0.17). This split between corpora does not carry over to every text
  representation (`full_article_groups.tsv`).
- Navbox-only share is not significantly higher among significant articles in
  any corpus.
- Arizona's significant articles are more often list pages (56% against 17%
  expected at their degrees); see the lead-text caveat above.
- Degree matching is imperfect: log degree itself still differs in Arizona and
  Level 4, so treat the smaller matched differences there with caution.

**Roles: an earlier result that does not hold.** With single Leiden runs at
resolution 1.0, Guimera-Amaral *connector* roles were over-represented among
significant articles in computer science, Level 3 and Level 4. With the
consensus partitions at the selected resolutions they are not over-represented
in any corpus (closest: Level 3, q = 0.11), though at some other resolutions
they are (`factor_resolution.tsv`). In Level 4 it is now *kinless* articles
(participation above 0.8) that are over-represented: 18 of the 44 significant,
against 15% expected at their degrees (q < 0.001), while peripheral articles
and connector hubs are under-represented. Roles are fixed cut-offs on
participation, so which role carries the effect moves with the partition.
**Report participation, not roles.**

**Across resolutions** (SBERT, the stored consensus partition at each).
Participation coefficient in the regression; \* where significant articles also
have higher participation than degree-matched others (q < 0.05, corrected over
the table); † where the coefficient's interval includes zero.

| Corpus | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 2.0 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| arizona | 0.15\* | 0.26 | 0.27 | 0.30 | 0.38 | 0.36 |
| computer_science | 0.26\* | 0.30\* | 0.33\* | 0.35\* | 0.39\* | 0.44\* |
| literature | 0.05† | 0.18 | 0.22 | 0.23 | 0.25 | 0.32 |
| vital_level_3 | −0.06† | −0.28 | 0.20\* | 0.42\* | 0.46\* | 0.62\* |
| vital_level_4 | 0.23 | 0.31\* | 0.52\* | 0.62\* | 0.57\* | 0.52\* |

- From resolution 1.0 up the coefficient is positive in every corpus.
- Below that, the Vital graphs have only 2 to 5 communities, where
  participation means little; in Level 3 the sign reverses at 0.75.
- Within-community degree and instability have no consistent sign across
  corpora and resolutions (`factor_resolution.tsv`).

**What the evidence supports.** Bridging position (links spread over several
communities) is the community-based property most consistently tied to
text-link divergence: positive in all 15 regressions at the selected
resolutions and in every corpus from resolution 1.0 up. With SBERT on title and
lead it is also clearly higher among significant articles in computer science,
Level 3 and Level 4, though not in Arizona or literature; other text
representations do not divide the corpora in the same way
(`full_article_groups.tsv`). Betweenness, a related measure, is positive in 14
of 15 regressions. Some association is expected, since an article linking into
several communities tends to link to more varied text. There is no sign that
navbox-heavy neighbourhoods drive divergence of body links, and no consistent
sign for hubs or ambiguous articles. These are associations, not causes.

Limits of the significance test: links are not independent, and the pool of
typical links is weighted towards high-degree articles.

Outputs: `data/derived/divergence/{corpus}.article_stats.tsv`,
`significance_summary.tsv`, `factor_regression.tsv`, `factor_groups.tsv`,
`role_enrichment.tsv`, `factor_resolution.tsv`.

---

## 8. Open items

- The intervals of section 6 do not include text-side seed variation. Intervals
  and corpus differences that do are in
  `data/results/agreement/text_seed_summary.tsv` and `text_seed_pairs.tsv`
  (`text_side_variation.py`).
- The overview's optional taxonomy audit and Wiki-CS check have not been done.
