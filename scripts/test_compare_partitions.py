"""Checks for compare_partitions.score_corpus on small hand-built inputs."""
from __future__ import annotations

from compare_partitions import TEXT_METHODS, score_corpus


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

    print("ALL OK")


if __name__ == "__main__":
    main()
