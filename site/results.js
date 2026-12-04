// Modular results data store for the clustering-wikipedia project page.
// Update numbers here to refresh tables and metrics without editing HTML structure.

window.PROJECT_RESULTS = {
  corpora: [
    {
      id: "arizona",
      name: "Arizona",
      articles: "1,455",
      construction: "Category traversal (geotagged & regional)",
      edgesBoth: "11,341",
      densityBoth: "0.01072",
      isolatedBoth: "203",
      notes: "High template/navbox share; sparse regional subgraphs."
    },
    {
      id: "computer_science",
      name: "Computer Science",
      articles: "1,597",
      construction: "Category / topic hierarchy",
      edgesBoth: "5,101",
      densityBoth: "0.00400",
      isolatedBoth: "214",
      notes: "Lowest graph density; specialized technical subfields."
    },
    {
      id: "literature",
      name: "Literature",
      articles: "1,424",
      construction: "Category / topic hierarchy",
      edgesBoth: "11,770",
      densityBoth: "0.01162",
      isolatedBoth: "272",
      notes: "Authors, genres, and literary periods."
    },
    {
      id: "vital_level_3",
      name: "Vital Level 3",
      articles: "999",
      construction: "Wikipedia Vital Articles (Level 3)",
      edgesBoth: "38,392",
      densityBoth: "0.07701",
      isolatedBoth: "0",
      notes: "Densest core graph; broad foundational world knowledge."
    },
    {
      id: "vital_level_4",
      name: "Vital Level 4",
      articles: "1,500",
      construction: "Wikipedia Vital Articles (Level 4 sample)",
      edgesBoth: "12,350",
      densityBoth: "0.01098",
      isolatedBoth: "1",
      notes: "Shares 154 articles with Vital Level 3."
    }
  ],

  baselineAgreement: [
    {
      corpus: "Literature",
      consensusAmi: "0.572",
      linkSourceEffect: "Body links align more cleanly with literary genres than navboxes",
      resolutionNote: "Stable across γ ∈ [0.75, 1.25]"
    },
    {
      corpus: "Computer Science",
      consensusAmi: "0.514",
      linkSourceEffect: "Strong technical subfields; sparse body links",
      resolutionNote: "Peak modularity 0.666 at γ = 0.75"
    },
    {
      corpus: "Vital Level 4",
      consensusAmi: "0.468",
      linkSourceEffect: "Broad topical spread; moderate navbox inflation",
      resolutionNote: "Peak modularity 0.437 at γ = 1.0"
    },
    {
      corpus: "Vital Level 3",
      consensusAmi: "0.441",
      linkSourceEffect: "Dense cross-domain links reduce partition sharpness",
      resolutionNote: "Peak modularity 0.337 at γ = 1.0"
    },
    {
      corpus: "Arizona",
      consensusAmi: "0.383",
      linkSourceEffect: "Lowest agreement; geographic hubs & navboxes bridge disparate topics",
      resolutionNote: "Peak modularity 0.436 at γ = 1.0"
    }
  ],

  methodSensitivity: [
    {
      comparison: "Text vs. Links (cross-branch)",
      amiRange: "0.25 – 0.47",
      interpretation: "Substantial structural-semantic gap across all 5 corpora"
    },
    {
      comparison: "Same method, new random seed",
      amiRange: "0.80 – 0.89",
      interpretation: "High run-to-run stability"
    },
    {
      comparison: "Clustering algorithm (text / link)",
      amiRange: "0.69 – 0.76 / 0.61 – 0.81",
      interpretation: "Much smaller shift than switching between text and links"
    },
    {
      comparison: "Dimensionality reduction (text / link)",
      amiRange: "0.56 – 0.66 / 0.50 – 0.63",
      interpretation: "Moderate sensitivity, still above cross-branch AMI"
    },
    {
      comparison: "Text representation (SVD vs. SBERT)",
      amiRange: "0.44 – 0.56",
      interpretation: "Lexical vs. contextual embeddings differ less than text vs. links"
    },
    {
      comparison: "Block models on both sides (DC-SBM vs. Topic SBM)",
      amiRange: "0.13 – 0.31",
      interpretation: "Matching model families does not close the text–link gap"
    }
  ],

  regressionPredictors: [
    {
      predictor: "Participation coefficient (bridging across link communities)",
      consistency: "Positive in 15 / 15 fits",
      role: "Primary driver of high ndi_percentile"
    },
    {
      predictor: "Betweenness centrality",
      consistency: "Positive in 14 / 15 fits",
      role: "Strong secondary bridging predictor"
    },
    {
      predictor: "Navbox link share",
      consistency: "Inconsistent / non-significant",
      role: "Does not consistently explain per-article divergence"
    },
    {
      predictor: "Hub degree (total degree)",
      consistency: "Inconsistent / non-significant",
      role: "Raw popularity alone does not drive divergence without bridging"
    }
  ],

  arizonaExamples: [
    {
      title: "Arizona",
      pattern: "Central state-level hub",
      note: "Bridges geographic, historical, and political link communities while text summarizes broad state overview."
    },
    {
      title: "Wulfenite",
      pattern: "Cross-domain mineral / state symbol",
      note: "Text clusters with geology/minerals; links pull toward Arizona state symbols and regional mining."
    },
    {
      title: "Nogales, Arizona",
      pattern: "Border town / cross-regional bridge",
      note: "Links connect Mexican–American border infrastructure and Santa Cruz County communities."
    },
    {
      title: "Theodore Roosevelt Lake Bridge",
      pattern: "Infrastructure / geography bridge",
      note: "Text aligns with engineering/bridges; links tie into Gila County, Salt River, and dam networks."
    }
  ]
};
