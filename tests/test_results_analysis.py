"""Checks for the helpers of text_side_variation and full_article_significance,
on hand-built inputs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(scripts / d) for d in ("divergence", "links", "lib")]
from full_article_significance import jaccard
from text_side_variation import PIPELINE_SEED, n_communities, seed_pairs, seeds


def main() -> None:
    assert n_communities([0] * 5 + [1] * 4 + [2] * 6) == 2
    assert seeds(3) == [PIPELINE_SEED, 100, 101]
    a = np.array([True, True, False, False])
    assert jaccard(a, np.array([True, False, True, False])) == 1 / 3
    assert np.isnan(jaccard(~(a | ~a), ~(a | ~a)))
    print("counts and overlaps: OK")

    # three corpora, one far above the other two, which coincide
    summary = [{"corpus": c, "eval_set": e, "ami_seed_mean": m, "total_se": "0.01"}
               for e in ("linked", "common")
               for c, m in (("x", "0.6000"), ("y", "0.4000"), ("z", "0.4000"))]
    per_seed = {(c, e): np.array([v, v + 0.001]) for e in ("linked", "common")
                for c, v in (("x", 0.6), ("y", 0.4), ("z", 0.4))}
    rows = {(r["eval_set"], r["higher"], r["lower"]): r for r in seed_pairs(summary, per_seed)}
    assert float(rows["common", "x", "y"]["q"]) < 1e-6
    assert rows["common", "x", "y"]["share_of_seed_pairs_same_order"] == "1.0000"
    assert float(rows["common", "y", "z"]["p"]) == 1.0
    print("corpus differences: OK")
    print("ALL OK")


if __name__ == "__main__":
    main()
