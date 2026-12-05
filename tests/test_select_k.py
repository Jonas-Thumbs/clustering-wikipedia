"""Checks for the von Mises-Fisher density behind select_k, its prediction
strength and the K it picks, on hand-built inputs and a planted mixture."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(scripts / d) for d in ("text", "lib", "links")]
from clustering_alternatives import vmf_log_joint
from select_k import choose, cluster_strength, held_out, information_criteria, prediction_strength


def main() -> None:
    # on the sphere in three dimensions the density has a closed form
    x = normalize(np.random.default_rng(0).normal(size=(5, 3)))
    mu, kappa = np.array([[0.0, 0.0, 1.0]]), np.array([4.0])
    expected = np.log(4.0 / (4 * np.pi * np.sinh(4.0))) + 4.0 * x[:, 2]
    assert np.allclose(vmf_log_joint(x, np.ones(1), mu, kappa)[:, 0], expected)
    print("density: OK")

    own = np.array([0, 0, 0, 0, 1, 1, 2])
    # cluster 0 is split in halves (2 of its 6 pairs stay together), cluster 1
    # is kept whole, and cluster 2 has no pair
    assert np.isclose(cluster_strength(own, np.array([0, 0, 1, 1, 2, 2, 0])), 1 / 3)
    assert cluster_strength(own, own) == 1.0
    print("cluster strength: OK")

    rng = np.random.default_rng(1)
    centres = np.eye(8)[:4]
    x = normalize(centres[np.repeat(np.arange(4), 150)] + rng.normal(scale=0.15, size=(600, 8)))
    rows = [{"k": k, **information_criteria(x, k, 1), "held_out": held_out(x, k, 1),
             "prediction_strength": prediction_strength(x, k, 1)} for k in (2, 3, 4, 5, 6)]
    picked, gaps = choose(rows)
    assert picked == {"bic": 4, "icl": 4, "cv": 4, "prediction_strength": 4}, picked
    assert gaps[2] <= 1 < gaps[1]
    print("planted K: OK")
    print("ALL OK")


if __name__ == "__main__":
    main()
