// Results shown on the project page. Values come from the tables in data/results/.

window.PROJECT_RESULTS = {
  corpora: [
    {
      id: "arizona",
      name: "Arizona",
      articles: "1,455",
      construction: "Category traversal",
      edgesBoth: "11,341",
      densityBoth: "0.01072",
      isolatedBoth: "203"
    },
    {
      id: "computer_science",
      name: "Computer Science",
      articles: "1,597",
      construction: "Category traversal",
      edgesBoth: "5,101",
      densityBoth: "0.00400",
      isolatedBoth: "214"
    },
    {
      id: "literature",
      name: "Literature",
      articles: "1,424",
      construction: "Category traversal",
      edgesBoth: "11,770",
      densityBoth: "0.01162",
      isolatedBoth: "272"
    },
    {
      id: "vital_level_3",
      name: "Vital Level 3",
      articles: "999",
      construction: "Wikipedia Vital Articles, Level 3",
      edgesBoth: "38,392",
      densityBoth: "0.07701",
      isolatedBoth: "0"
    },
    {
      id: "vital_level_4",
      name: "Vital Level 4",
      articles: "1,500",
      construction: "Wikipedia Vital Articles, Level 4 (random sample; shares 154 articles with Level 3)",
      edgesBoth: "18,078",
      densityBoth: "0.01608",
      isolatedBoth: "1"
    }
  ],

  baselineAgreement: [
    {
      corpus: "Literature",
      consensusAmi: "0.572 &plusmn; 0.04",
      linkSourceEffect: "Body 0.57 &middot; all links 0.49 &middot; navbox only 0.42",
      resolutionNote: "&gamma; = 1.25 (modularity 0.53, random graphs 0.35). AMI 0.54 at &gamma; 0.5, 0.56 at 2.0"
    },
    {
      corpus: "Computer Science",
      consensusAmi: "0.489 &plusmn; 0.04",
      linkSourceEffect: "Body 0.49 &middot; all links 0.54 &middot; navbox only 0.46",
      resolutionNote: "&gamma; = 0.75 (modularity 0.70, random graphs 0.45). AMI 0.47 at &gamma; 0.5, 0.53 at 2.0"
    },
    {
      corpus: "Vital Level 3",
      consensusAmi: "0.465 &plusmn; 0.03",
      linkSourceEffect: "Body 0.47 &middot; all links 0.51 &middot; navbox only 0.46",
      resolutionNote: "&gamma; = 1.0 (modularity 0.33, random graphs 0.11). AMI 0.25 at &gamma; 0.5, 0.66 at 2.0"
    },
    {
      corpus: "Vital Level 4",
      consensusAmi: "0.422 &plusmn; 0.04",
      linkSourceEffect: "Body 0.42 &middot; all links 0.52 &middot; navbox only 0.45",
      resolutionNote: "&gamma; = 1.25 (modularity 0.38, random graphs 0.19). AMI 0.20 at &gamma; 0.5, 0.49 at 2.0"
    },
    {
      corpus: "Arizona",
      consensusAmi: "0.383 &plusmn; 0.03",
      linkSourceEffect: "Body 0.38 &middot; all links 0.33 &middot; navbox only 0.45",
      resolutionNote: "&gamma; = 1.0 (modularity 0.48, random graphs 0.30). AMI 0.28 at &gamma; 0.5, 0.40 at 2.0"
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
      role: "Articles whose links spread across several communities diverge more"
    },
    {
      predictor: "Betweenness centrality",
      consistency: "Positive in 14 / 15 fits (not significant in 1)",
      role: "A related bridging measure, with the same direction"
    },
    {
      predictor: "Navbox link share",
      consistency: "Not significant in 12 / 15 fits; negative in 3",
      role: "No consistent push toward divergence"
    },
    {
      predictor: "Number of links (log degree)",
      consistency: "Negative in 9, positive in 3, not significant in 3",
      role: "More links does not mean more divergence once the other factors are held fixed"
    }
  ],

  arizonaExamples: [
    {
      title: "Arizona",
      pattern: "668 links; participation 0.84",
      note: "Divergence 0.42 (median article 0.14), q &lt; 10<sup>-12</sup>. The only article significant under all three text representations."
    },
    {
      title: "Heard Museum",
      pattern: "42 links; participation 0.41",
      note: "Divergence 0.57, q &lt; 10<sup>-12</sup>. Significant with Sentence-BERT only."
    },
    {
      title: "Arizona Highways",
      pattern: "14 links; participation 0.69",
      note: "Divergence 0.47, q = 0.012. Significant with Sentence-BERT only."
    },
    {
      title: "List of people from Arizona",
      pattern: "List page; 42 links",
      note: "Divergence 0.59, q &lt; 10<sup>-12</sup>. Significant with Sentence-BERT and TF-IDF on the lead. Ten of the 18 significant Arizona articles are list pages."
    }
  ]
};
