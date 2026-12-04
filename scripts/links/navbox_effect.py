"""What do navbox links (all links minus body links) change about the link
communities and the articles' network roles? Link graphs only. Run
link_community_analysis.py first.

Everything is at the resolution selected for the body graph. "Control" means
the navbox links rewired at random with every article keeping its number of
them, so that it separates what these particular links do from what any extra
links of that amount would do.

  placement   share of navbox links joining two articles of the same body
              consensus community, against rewired navbox links (only links
              between articles that have body links can be placed)
  partition   AMI between the body consensus and the consensus of body +
              navbox links, against body + control links
  roles       Guimera & Amaral roles under body + navbox links against body
              alone: share of articles keeping their role, rank correlation
              of participation, hubs retained; and the same for the control
  structure   modularity margin over random graphs, with navbox links added

Writes to data/derived/links/:
  - navbox_effect.tsv                  per corpus
  - {corpus}.roles.body_vs_both.tsv    per article with body links
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import igraph as ig
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from corpora import CORPUS_FILES
from detect_link_communities import LINKS_DIR, log
from leiden_stability import write_tsv
from link_community_analysis import N_NULL, N_RUNS, load_graph, null_test, rewired
from link_robustness import consensus_partition, read_consensus, read_selected
from roles import role, participation, within_community_z

SEED = 5728
N_CONTROLS = 5
N_PLACEMENT_NULL = 1_000


def added_links(body: ig.Graph, both: ig.Graph) -> ig.Graph:
    """The links of both that are not in body, on the same vertices."""
    have = {tuple(sorted(e)) for e in body.get_edgelist()}
    return ig.Graph(n=body.vcount(), edges=[e for e in both.get_edgelist() if tuple(sorted(e)) not in have])


def union(a: ig.Graph, b: ig.Graph) -> ig.Graph:
    g = ig.Graph(n=a.vcount(), edges=a.get_edgelist() + b.get_edgelist())
    return g.simplify()


def share_within(g: ig.Graph, membership: list[int]) -> float:
    return float(np.mean([membership[a] == membership[b] for a, b in g.get_edgelist()]))


def placement(nav: ig.Graph, membership: list[int], seed: int, n_null: int) -> tuple[float, float, float]:
    """(share of nav links inside a community, the same for rewired links,
    one-sided p). Both arguments cover the same vertices."""
    observed = share_within(nav, membership)
    null = np.array([share_within(rewired(nav, seed + i), membership) for i in range(n_null)])
    return observed, float(null.mean()), (1 + int((null >= observed).sum())) / (1 + n_null)


def cartography(g: ig.Graph, membership: list[int], vertices: list[int]) -> dict[str, np.ndarray]:
    """Degree, participation, z and role for the given vertices of g, where
    membership labels every vertex that has a link (isolated ones get -1)."""
    linked = [i for i, d in enumerate(g.degree()) if d > 0]
    sub = g.induced_subgraph(linked)
    neighbors = sub.get_adjlist()
    labels = [membership[i] for i in linked]
    z, p = within_community_z(neighbors, labels), participation(neighbors, labels)
    position = {v: n for n, v in enumerate(linked)}
    pick = [position[v] for v in vertices]
    return {
        "degree": np.array([len(neighbors[i]) for i in pick]),
        "participation": p[pick], "z": z[pick],
        "role": np.array([role(z[i], p[i]) for i in pick]),
    }


def compare_roles(a: dict, b: dict) -> dict[str, float]:
    hubs_a, hubs_b = a["role"] >= "R5", b["role"] >= "R5"
    return {
        "same_role": float(np.mean(a["role"] == b["role"])),
        "participation_spearman": float(spearmanr(a["participation"], b["participation"]).statistic),
        "degree_spearman": float(spearmanr(a["degree"], b["degree"]).statistic),
        "hubs_body": int(hubs_a.sum()), "hubs_with_added": int(hubs_b.sum()),
        "hubs_retained": int((hubs_a & hubs_b).sum()),
    }


def spread(membership: list[int], vertices: list[int], n: int) -> list[int]:
    """Labels for all n vertices, -1 where there is none."""
    out = [-1] * n
    for v, c in zip(vertices, membership):
        out[v] = c
    return out


def analyse(corpus: str, resolution: float) -> dict:
    page_ids, body, body_linked = load_graph(corpus, "body")
    _, both, both_linked = load_graph(corpus, "both")
    n = len(page_ids)
    nav = added_links(body, both)
    base = read_consensus(corpus, "body", resolution, page_ids, body_linked)
    base_all = spread(base, body_linked, n)
    base_roles = cartography(body, base_all, body_linked)

    placeable = nav.induced_subgraph(body_linked)
    inside, inside_null, p_inside = placement(placeable, base, SEED, N_PLACEMENT_NULL)

    def with_links(g: ig.Graph, seed: int) -> tuple[float, int, dict, dict]:
        linked = [i for i, d in enumerate(g.degree()) if d > 0]
        membership, _ = consensus_partition(g.induced_subgraph(linked), resolution, seed, N_RUNS)
        labels = spread(membership, linked, n)
        ami = adjusted_mutual_info_score(base, [labels[i] for i in body_linked])
        sizes = np.bincount(membership)
        roles = cartography(g, labels, body_linked)
        return ami, int((sizes >= 5).sum()), compare_roles(base_roles, roles), roles

    ami, communities, roles_change, roles_both = with_links(both, SEED)
    controls, added = [], []
    for k in range(N_CONTROLS):
        g = union(body, rewired(nav, SEED + 100 + k))
        added.append(g.ecount() - body.ecount())
        controls.append(with_links(g, SEED + 1_000_000 * (k + 1)))

    structure = null_test(both.connected_components().giant(), resolution, SEED, N_RUNS, N_NULL)
    body_sizes = np.bincount(base)

    write_tsv(
        LINKS_DIR / f"{corpus}.roles.body_vs_both.tsv",
        ["page_id", "degree_body", "degree_both", "participation_body", "participation_both",
         "z_body", "z_both", "role_body", "role_both"],
        [{"page_id": page_ids[v],
          "degree_body": base_roles["degree"][i], "degree_both": roles_both["degree"][i],
          "participation_body": f"{base_roles['participation'][i]:.4f}",
          "participation_both": f"{roles_both['participation'][i]:.4f}",
          "z_body": f"{base_roles['z'][i]:.3f}", "z_both": f"{roles_both['z'][i]:.3f}",
          "role_body": base_roles["role"][i], "role_both": roles_both["role"][i]}
         for i, v in enumerate(body_linked)],
    )
    row = {
        "corpus": corpus, "resolution": resolution,
        "body_links": body.ecount(), "nav_links": nav.ecount(),
        "nav_links_placeable": placeable.ecount(),
        "body_linked_articles": len(body_linked), "both_linked_articles": len(both_linked),
        "body_share_within": share_within(body.induced_subgraph(body_linked), base),
        "nav_share_within": inside, "rewired_share_within": inside_null, "p_within": p_inside,
        "ami_body_vs_both": ami,
        "ami_body_vs_control": float(np.mean([c[0] for c in controls])),
        "ami_body_vs_control_min": min(c[0] for c in controls),
        "ami_body_vs_control_max": max(c[0] for c in controls),
        "control_links_added": float(np.mean(added)),
        "communities_ge5_body": int((body_sizes >= 5).sum()), "communities_ge5_both": communities,
        "communities_ge5_control": float(np.mean([c[1] for c in controls])),
        **{k: roles_change[k] for k in roles_change},
        **{f"control_{k}": float(np.mean([c[2][k] for c in controls])) for k in roles_change},
        "q_both": structure["q_observed_mean"], "q_both_null": structure["q_null_mean"],
        "excess_both": structure["excess"], "p_both": structure["p"],
    }
    log(f"{corpus}: nav within={inside:.2f} (rewired {inside_null:.2f}), "
        f"AMI body/both={ami:.2f} body/control={row['ami_body_vs_control']:.2f}")
    return row


def main() -> None:
    selected = {c: float(r["resolution"]) for c, r in read_selected("body").items()}
    corpora = [c for c in CORPUS_FILES if c in selected]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(analyse, corpora, [selected[c] for c in corpora]))
    rows = [{k: f"{v:.4f}" if isinstance(v, float) and k != "resolution" else v for k, v in r.items()}
            for r in rows]
    write_tsv(LINKS_DIR / "navbox_effect.tsv", list(rows[0]), rows)
    log(f"wrote navbox_effect.tsv and role tables -> {LINKS_DIR}")


if __name__ == "__main__":
    main()
