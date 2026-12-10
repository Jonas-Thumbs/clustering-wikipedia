"""Sample about 1,500 articles from Wikipedia's Vital Articles Level 4 list
(10,012 articles, from collect_vital_articles.py), to match the size of the
other corpora.

Level 4 is a flat, curated list, so a single seeded uniform draw keeps each
topic section's share in expectation; no stratification is needed.

Level 3 articles are not excluded: Level 4 contains Level 3, so 154 of the
1,500 sampled articles are also in the Level 3 corpus. The two Vital corpora
overlap and are not independent (docs/link_branch.md, section 1.1).

Reads vital_level_4_full.page_ids.txt (run filter_corpora.py on it first) and
writes vital_level_4.page_ids.txt. The input is never overwritten, so reruns
always sample from the full list.
"""
from __future__ import annotations

import random
from pathlib import Path

SEED = 1504  # arbitrary but fixed, this stage's own seed

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
TARGET = 1500


def main() -> None:
    full_path = OUT_DIR / "vital_level_4_full.page_ids.txt"
    out_path = OUT_DIR / "vital_level_4.page_ids.txt"

    full = [int(x) for x in full_path.read_text().split()]
    print(f"full Level 4 list: {len(full):,} articles")

    rng = random.Random(SEED)
    sampled = rng.sample(full, TARGET)

    out_path.write_text("\n".join(str(p) for p in sorted(sampled)) + "\n")
    print(f"wrote {len(sampled):,} page_ids (seeded uniform sample) -> {out_path}")


if __name__ == "__main__":
    main()
