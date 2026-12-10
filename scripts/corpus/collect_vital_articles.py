"""Collect Wikipedia's Vital Articles Level 3 and Level 4 lists from the live
MediaWiki API.

The articles dump does not include the Wikipedia namespace, so the list pages
are read through the API: generator=links resolves each list page's
namespace-0 links directly to (page_id, title) pairs. The lists therefore
reflect Wikipedia at collection time, not the dump date. They change slowly, and
page_ids are stable, so they match the dump for nearly every article
(filter_corpora.py drops the rest).

Source pages:
  - Level 3: Wikipedia:Vital_articles/Level_3
  - Level 4: its 11 per-topic subpages. Excluded: Removed (articles removed
    from vital status), Article_alerts, Article_alerts/Archive_1 and the root
    navigation page.
`redirects=1` follows a source page that has been renamed.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "CS472-WikiClusteringCorpusBuilder/1.0 (educational coursework project)"

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

LEVEL_3_PAGES = ["Wikipedia:Vital articles/Level_3"]
LEVEL_4_PAGES = [
    f"Wikipedia:Vital articles/Level_4/{topic}"
    for topic in [
        "Arts",
        "Biology_and_health_sciences",
        "Everyday_life",
        "Geography",
        "History",
        "Mathematics",
        "People",
        "Philosophy_and_religion",
        "Physical_sciences",
        "Society_and_social_sciences",
        "Technology",
    ]
]


def _api_get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    delay = 5.0
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 5:
                retry_after = e.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else delay
                print(f"  rate limited (429), waiting {wait:.0f}s before retry...")
                time.sleep(wait)
                delay *= 2
                continue
            raise
    raise AssertionError("unreachable")  # loop always returns or raises above


def fetch_linked_page_ids(title: str) -> set[int]:
    """All namespace-0 pages linked FROM `title`, via generator=links."""
    page_ids: set[int] = set()
    params = {
        "action": "query",
        "titles": title,
        "generator": "links",
        "gplnamespace": "0",
        "gpllimit": "500",
        "redirects": "1",
        "prop": "info",
        "format": "json",
    }
    gplcontinue = None
    while True:
        q = dict(params)
        if gplcontinue:
            q["gplcontinue"] = gplcontinue
        url = API + "?" + urllib.parse.urlencode(q)
        data = _api_get(url)
        if "query" not in data:
            raise RuntimeError(f"unexpected API response for {title!r}: {data}")
        for page_id in data["query"].get("pages", {}):
            pid = int(page_id)
            if pid > 0:  # negative/missing ids mark nonexistent (red-link) pages
                page_ids.add(pid)
        cont = data.get("continue", {})
        if "gplcontinue" in cont:
            gplcontinue = cont["gplcontinue"]
            time.sleep(1.5)
        else:
            break
    return page_ids


def collect(titles: list[str], label: str) -> set[int]:
    all_ids: set[int] = set()
    for title in titles:
        ids = fetch_linked_page_ids(title)
        print(f"  {title}: {len(ids):,} linked articles")
        all_ids |= ids
        time.sleep(1.5)
    print(f"{label}: {len(all_ids):,} distinct articles across {len(titles)} source page(s)")
    return all_ids


def write(page_ids: set[int], name: str) -> None:
    out_path = OUT_DIR / name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(str(p) for p in sorted(page_ids)) + "\n")
    print(f"wrote {len(page_ids):,} page_ids -> {out_path}")


def main() -> None:
    print("=== Level 3 ===")
    level3 = collect(LEVEL_3_PAGES, "Level 3")
    write(level3, "vital_level_3.page_ids.txt")

    print("=== Level 4 ===")
    level4 = collect(LEVEL_4_PAGES, "Level 4")
    # the full list; sample_vital_level_4.py writes the corpus from it
    write(level4, "vital_level_4_full.page_ids.txt")


if __name__ == "__main__":
    main()
