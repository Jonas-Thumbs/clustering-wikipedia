"""Guimera & Amaral (2005) network cartography: where an article sits
relative to a community partition. Pure functions on adjacency lists
(neighbors[i] lists the positions linked to node i)."""
from __future__ import annotations

from collections import Counter

import numpy as np

HUB_Z = 2.5
ROLES = {
    "R1": "ultra-peripheral", "R2": "peripheral", "R3": "connector", "R4": "kinless",
    "R5": "provincial hub", "R6": "connector hub", "R7": "kinless hub",
}


def within_community_z(neighbors: list[list[int]], membership: list[int]) -> np.ndarray:
    """z-score of each node's links inside its own community, relative to the
    other members (0 when the community has no spread)."""
    m = np.asarray(membership)
    inside = np.array([sum(m[j] == m[i] for j in linked) for i, linked in enumerate(neighbors)], dtype=float)
    z = np.zeros(len(m))
    for community in np.unique(m):
        members = m == community
        spread = inside[members].std()
        if spread > 0:
            z[members] = (inside[members] - inside[members].mean()) / spread
    return z


def participation(neighbors: list[list[int]], membership: list[int]) -> np.ndarray:
    """Participation coefficient; every node needs at least one neighbor."""
    out = np.zeros(len(neighbors))
    for i, linked in enumerate(neighbors):
        counts = Counter(membership[j] for j in linked)
        out[i] = 1.0 - sum((c / len(linked)) ** 2 for c in counts.values())
    return out


def role(z: float, p: float) -> str:
    """Guimera & Amaral (2005) thresholds."""
    if z < HUB_Z:
        return "R1" if p <= 0.05 else "R2" if p <= 0.625 else "R3" if p <= 0.80 else "R4"
    return "R5" if p <= 0.30 else "R6" if p <= 0.75 else "R7"
