"""Checks for compare_partitions.score_corpus and
consensus_agreement.score_partitions on small hand-built inputs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "divergence"))
from compare_partitions import TEXT_METHODS, score_corpus
from consensus_agreement import compare_corpora, score_partitions


def main() -> None:
    # 1-4: two groups that agree exactly (under different label numbers).
    # 5: isolated in the link graph. 6: noise in hdbscan_svd only.
    labels = {1: 0, 2: 0, 3: 1, 4: 1, 5: 0, 6: 1}
    text = {p: {m: lab for m in TEXT_METHODS} for p, lab in labels.items()}
    text[6]["hdbscan_svd"] = -1
    links = {p: {"degree": 2, "1.0": [7 if lab == 0 else 3] * 2} for p, lab in labels.items()}
    links[5] = {"degree": 0, "1.0": [9, 9]}

    out, summary = score_corpus("toy", "body", text, links, ["1.0"])
    rows = {(r["text_method"], r["eval_set"]): r for r in out}

    # isolated article is dropped everywhere
    assert rows[("kmeans_svd", "linked")]["n_scored"] == 5
    # noise is dropped only for the method that marked it...
    assert rows[("hdbscan_svd", "linked")]["n_scored"] == 4
    assert rows[("hdbscan_sbert", "linked")]["n_scored"] == 5
    # ...except on the common set, which is identical for every method
    assert {rows[(m, "common")]["n_scored"] for m in TEXT_METHODS} == {4}
    for r in rows.values():
        assert r["nmi"] == r["ami"] == r["ari"] == "1.0000", r
    print("isolated and noise handling: OK")

    # a single link community leaves nothing to score
    one = {p: {"degree": 1, "1.0": [0]} for p in labels}
    blank, _ = score_corpus("toy", "body", text, one, ["1.0"])
    assert all(r["ari"] == "" and r["n_seeds_scored"] == 0 for r in blank)
    print("degenerate partition left blank: OK")

    # seeds that disagree give a range, and the mean sits inside it
    mixed = {p: dict(v) for p, v in links.items()}
    for p, v in mixed.items():
        v["1.0"] = [v["1.0"][0], p % 2]
    spread, spread_summary = score_corpus("toy", "body", text, mixed, ["1.0"])
    for r in spread + spread_summary:
        assert float(r["ari_min"]) < float(r["ari"]) < float(r["ari_max"]) == 1.0, r
    assert all(r["ari_min"] == "1.0000" for r in summary)
    print("range over seeds: OK")

    # mismatched article sets must fail loudly
    try:
        score_corpus("toy", "body", text, {1: links[1]}, ["1.0"])
    except ValueError:
        print("mismatched article sets rejected: OK")
    else:
        raise AssertionError("expected ValueError")

    check_consensus_scores()

    print("ALL OK")


def check_consensus_scores() -> None:
    rng = np.random.default_rng(0)
    truth = np.repeat([0, 1, 2], 40)
    text = np.tile(truth, (len(TEXT_METHODS), 1))
    text[TEXT_METHODS.index("hdbscan_svd"), 0] = -1
    linked = np.ones(120, dtype=bool)
    linked[1] = False
    exact = truth + 5
    exact[1] = 99  # unlinked, so ignored
    halves = np.array([rng.permutation(120) < 60 for _ in range(30)])

    rows, summary = score_partitions(text, linked, [exact], halves)
    by = {(r["text_method"], r["eval_set"]): r for r in rows}
    assert by[("kmeans_svd", "linked")]["n_scored"] == 119
    assert by[("hdbscan_svd", "linked")]["n_scored"] == 118
    assert {by[(m, "common")]["n_scored"] for m in TEXT_METHODS} == {118}
    for r in rows + summary:
        assert r["ami"] == r["ari"] == "1.0000" and r["ami_se"] == "0.0000", r
        assert r["ami_min"] == r["ami_max"] == r["ami_build_sd"] == "", r  # one build has no range
        assert r["ami_mean"] == r["ami"], r
    print("consensus scores, exact match: OK")

    # the score and standard error belong to the first build; the range to all
    noisy = np.where(rng.random(120) < 0.3, rng.integers(0, 3, 120), truth)
    _, first = score_partitions(text, linked, [noisy, exact], halves)
    for r in first:
        assert float(r["ami"]) == float(r["ami_min"]) < float(r["ami_max"]) == 1.0, r
        assert float(r["ami_se"]) > 0 and float(r["ami_build_sd"]) > 0, r
        assert abs(float(r["ami_mean"]) - (float(r["ami"]) + 1) / 2) < 1e-3, r
    print("consensus scores, range and standard error: OK")

    # a clear gap between corpora is found, a gap within the errors is not
    def table(build_sd_of_a: str) -> list[dict]:
        return [
            {"corpus": c, "source": "body", "eval_set": e, "resolution": 1.0,
             "ami_mean": str(v), "ami_se": "0.01", "ami_build_sd": build_sd_of_a if c == "a" else ""}
            for c, v in [("a", 0.6), ("b", 0.4), ("c", 0.39)] for e in ["linked", "common"]
        ]

    def q_values(rows: list[dict]) -> dict:
        return {(r["higher"], r["lower"], r["eval_set"]): float(r["q"])
                for r in compare_corpora(rows, dict.fromkeys("abc", 1.0))}

    pairs = q_values(table(""))
    assert pairs["a", "b", "common"] < 0.001 and pairs["b", "c", "common"] > 0.05
    # a corpus whose builds disagree widely cannot be told apart
    assert q_values(table("0.3"))["a", "b", "common"] > 0.05
    print("corpus differences: OK")


if __name__ == "__main__":
    main()
