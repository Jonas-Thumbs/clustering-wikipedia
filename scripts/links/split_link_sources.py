"""Splits each corpus's induced link edges (data/derived/links/
{corpus}.edges.tsv, from build_link_graph.py) by SOURCE: literal
wikilinks the editor wrote in the article's own wikitext ("body") vs.
edges that are in that pagelinks-derived set but have no literal
[[...]] for that target anywhere in the source article ("nav" --
contributed by a transcluded template/navbox, infobox, or any other
rendering-time link source this project doesn't parse).

Why this needs its own pass rather than just filtering build_link_graph's
pagelinks data: the `pagelinks` table reflects the FULLY RENDERED page,
which includes links injected by every template the article transcludes.
Those links exist nowhere in the article's own raw wikitext (data/
derived/text/{corpus}.articles.jsonl) -- only inside the Template: page
being transcluded, which this project has never downloaded or parsed. So
"body" is found here by parsing the article's OWN wikitext for literal
[[Target]] / [[Target|Display]] markup (wikitextparser) and resolving
each Target through the same title + one-hop-redirect resolution
build_link_graph.py uses (lib/title_resolution.py); "nav" is then simply
whatever's left in the already-built "both" edge set once every body edge
that's actually present there is removed.

This means "body" as computed here can include a link the editor wrote as
a template PARAMETER value (e.g. |birth_place=[[Phoenix, Arizona]] inside
an {{Infobox ...}} call) -- that literal [[...]] is present in the
article's raw wikitext even though it sits inside a template call, and
wikitextparser finds it the same as any other wikilink. That's a
deliberate reading of "body": "written by this article's own editors,"
not "textually outside of any template call" -- a bare {{Navbox}}
invocation with no literal link inside it contributes nothing to body
either way, which is the case we actually care about separating out.

No new dump tables needed beyond page.sql.gz + redirect.sql.gz (for title
resolution): the article text is already local, and unlike
build_link_graph.py this script never touches pagelinks.sql.gz or
linktarget.sql.gz (7+ GB combined) again.

Validation: every body edge is expected to already be a member of the
"both" set -- a literal wikilink should always show up in the rendered
page's links. Edges found via wikitext parsing but NOT in "both" are
counted and reported as mismatches, not silently kept or dropped; a
nonzero count is a real signal (e.g. title drift between the wikitext
snapshot and the SQL tables, or a wikitextparser edge case) worth reading
before trusting the split, not an expected steady state.

Writes, per corpus, to data/derived/links/:
  - {corpus}.edges.body.tsv   -- literal wikilinks only
  - {corpus}.edges.nav.tsv    -- "both" minus "body" (template/navbox-
    contributed links, by elimination)
  {corpus}.edges.tsv (build_link_graph.py's output, "both"/unsplit) is
  read but never modified.
  - split_summary.tsv         -- per-corpus edge and mismatch counts
  - split_mismatches.tsv      -- every wikitext edge missing from "both"
  - resolvable_titles.tsv     -- the title -> page_id map used here, so
    audit_link_split.py can reuse it without rescanning the dumps

No randomness, no seed needed.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import unquote

import wikitextparser as wtp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from corpora import CORPUS_FILES  # noqa: E402
from title_resolution import build_resolvable_title_map  # noqa: E402

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
TEXT_DIR = Path(__file__).resolve().parents[2] / "data" / "derived" / "text"
LINKS_DIR = Path(__file__).resolve().parents[2] / "data" / "derived" / "links"
DUMP_DATE = "20260901"


_SPACES = re.compile(r"[\s_\u00a0\u200e\u200f]+")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def normalize_title(raw_title: str) -> str:
    """Mirrors MediaWiki's own link-target normalization closely enough
    for our purposes: decodes HTML entities and percent encoding
    ([[World War&nbsp;II]]), drops any #section, collapses runs of spaces
    and underscores, trims whitespace, drops a leading escape colon
    ([[:Category:Foo]], used to turn a categorization/interwiki marker
    into a real visible link), replaces spaces with underscores (the
    dump's own title format), and capitalizes only the FIRST character --
    enwiki auto-capitalizes just that one letter ($wgCapitalLinks), never
    every word, so a mid-title lowercase letter is left exactly as typed
    and simply won't resolve unless that's genuinely how the real title
    is cased (same as it wouldn't resolve on-wiki either)."""
    t = unquote(html.unescape(raw_title)).split("#")[0]
    t = _SPACES.sub("_", t).strip("_").lstrip(":").strip("_")
    if not t:
        return t
    return t[0].upper() + t[1:]


def read_resolvable_titles(path: Path) -> dict[str, int]:
    lines = path.read_text(encoding="utf-8").split("\n")
    assert lines[0] == "title\tpage_id", f"{path}: unexpected header {lines[0]!r}"
    return {t: int(p) for t, p in (line.split("\t") for line in lines[1:] if line)}


def extract_body_links(wikitext: str, resolvable: dict[str, int]) -> set[int]:
    targets: set[int] = set()
    for wl in wtp.parse(wikitext).wikilinks:
        # .target, not .title: .title cuts at the first "#", which would
        # also cut an entity such as &#32;
        page_id = resolvable.get(normalize_title(wl.target))
        if page_id is not None:
            targets.add(page_id)
    return targets


def load_both_edges(corpus: str) -> set[tuple[int, int]]:
    path = LINKS_DIR / f"{corpus}.edges.tsv"
    lines = path.read_text().splitlines()
    assert lines and lines[0] == "from_page_id\tto_page_id", (
        f"{path}: missing/unexpected header: {lines[0] if lines else '(empty file)'!r}"
    )
    edges = set()
    for line in lines[1:]:
        if not line:
            continue
        a, b = line.split("\t")
        edges.add((int(a), int(b)))
    return edges


def write_edges(path: Path, edges: set[tuple[int, int]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("from_page_id\tto_page_id\n")
        for a, b in sorted(edges):
            f.write(f"{a}\t{b}\n")


def split(cached_titles: bool = False) -> None:
    corpora: dict[str, set[int]] = {}
    all_ids: set[int] = set()
    for name, filename in CORPUS_FILES.items():
        ids = {int(x) for x in (PROCESSED / filename).read_text().split()}
        corpora[name] = ids
        all_ids |= ids
    log(f"union across all corpora: {len(all_ids):,} distinct page_ids")

    titles_path = LINKS_DIR / "resolvable_titles.tsv"
    if cached_titles:
        # only valid while the corpora and DUMP_DATE are unchanged
        resolvable = read_resolvable_titles(titles_path)
        if not all_ids <= set(resolvable.values()):
            raise SystemExit(f"{titles_path} does not cover the current corpora; "
                             "run without --cached-titles")
    else:
        log("resolving titles (page.sql.gz x2 + redirect.sql.gz, shared across all corpora)")
        resolvable = build_resolvable_title_map(
            all_ids,
            RAW / f"enwiki-{DUMP_DATE}-page.sql.gz",
            RAW / f"enwiki-{DUMP_DATE}-redirect.sql.gz",
            log,
        )
    log(f"combined resolvable titles (direct + one-hop redirect): {len(resolvable):,}")

    LINKS_DIR.mkdir(parents=True, exist_ok=True)
    with titles_path.open("w", encoding="utf-8") as f:
        f.write("title\tpage_id\n")
        for title, page_id in sorted(resolvable.items()):
            f.write(f"{title}\t{page_id}\n")

    summary = ["corpus\tboth\tbody\tnav\tmismatches"]
    mismatch_rows = ["corpus\tfrom_page_id\tto_page_id"]

    for name, page_ids in corpora.items():
        articles_path = TEXT_DIR / f"{name}.articles.jsonl"
        both_edges = load_both_edges(name)

        raw_body_edges: set[tuple[int, int]] = set()
        n_articles = 0
        with articles_path.open("r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                source_id = record["page_id"]
                n_articles += 1
                for target_id in extract_body_links(record["wikitext"], resolvable):
                    if target_id in page_ids:  # both endpoints in this corpus
                        raw_body_edges.add((source_id, target_id))

        body_edges = raw_body_edges & both_edges
        mismatches = raw_body_edges - both_edges
        nav_edges = both_edges - body_edges

        log(
            f"{name}: {n_articles:,} articles parsed; both={len(both_edges):,}, "
            f"body={len(body_edges):,} ({len(mismatches):,} wikitext-parsed edges "
            f"not found in 'both', excluded), nav={len(nav_edges):,}"
        )
        if mismatches:
            log(f"  mismatch sample (up to 5): {sorted(mismatches)[:5]}")

        write_edges(LINKS_DIR / f"{name}.edges.body.tsv", body_edges)
        write_edges(LINKS_DIR / f"{name}.edges.nav.tsv", nav_edges)
        log(f"{name}: wrote {name}.edges.body.tsv and {name}.edges.nav.tsv")
        summary.append(
            f"{name}\t{len(both_edges)}\t{len(body_edges)}\t{len(nav_edges)}\t{len(mismatches)}"
        )
        mismatch_rows.extend(f"{name}\t{a}\t{b}" for a, b in sorted(mismatches))

    (LINKS_DIR / "split_summary.tsv").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (LINKS_DIR / "split_mismatches.tsv").write_text(
        "\n".join(mismatch_rows) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--cached-titles", action="store_true",
        help="reuse resolvable_titles.tsv instead of rescanning the dumps (~30 min)",
    )
    split(ap.parse_args().cached_titles)
