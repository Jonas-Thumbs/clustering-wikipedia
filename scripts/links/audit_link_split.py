"""Check what split_link_sources.py classified as "nav": for every nav edge
(self-links aside), look for any trace of the target in the source article's own wikitext.

split_link_sources.py defines nav by elimination (every edge not found as a
parsed body wikilink), so a body link the parser or title normalization
missed would silently land there. Each nav edge is put in the first of
these classes that applies:

  missed_literal  a literal [[Target...]] IS in the wikitext, found by a
                  plain text search independent of the wikitext parser -- a
                  link the split failed to count as body
  hatnote         the target is named in a hatnote template such as
                  {{Main}} or {{See also}}: chosen by the article's editors,
                  but written as a template argument, not as a link
  template_arg    the target is named as an argument of some other template
                  in the article
  no_trace        nothing in the article names the target: the link comes
                  from inside a transcluded template (navbox and the like)

Reads data/derived/links/resolvable_titles.tsv (written by
split_link_sources.py), {corpus}.edges.nav.tsv and the article wikitext.

Writes to data/derived/links/:
  - nav_audit.tsv          counts per corpus and class
  - nav_audit_sample.tsv   a seeded random sample of edges per corpus and
                           class, with titles, for inspection
"""
from __future__ import annotations

import html
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import unquote

import wikitextparser as wtp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from corpora import CORPUS_FILES
from link_graph import read_edges_tsv
from split_link_sources import read_resolvable_titles

DERIVED = Path(__file__).resolve().parents[2] / "data" / "derived"
TEXT_DIR = DERIVED / "text"
LINKS_DIR = DERIVED / "links"

SEED = 5723
SAMPLE_PER_CLASS = 15
CLASSES = ["missed_literal", "hatnote", "template_arg", "no_trace"]

HATNOTE_TEMPLATES = {
    "main", "main article", "main articles", "main list", "see also", "see",
    "further", "further information", "details", "broader", "about",
    "for", "redirect", "distinguish", "other uses", "see also section",
}

_COMMENT_OR_NOWIKI = re.compile(r"<!--.*?-->|<nowiki>.*?</nowiki>", re.DOTALL | re.IGNORECASE)
_LINK_OPENING = re.compile(r"\[\[([^\[\]|{}\n]+)")
_SPACES = re.compile(r"[\s_ ‎‏]+")


def loose_title(raw: str) -> str:
    """Aggressive title normalization, used only to catch what the stricter
    split_link_sources.normalize_title() might miss."""
    t = unquote(html.unescape(raw)).split("#")[0]
    t = _SPACES.sub("_", t).strip("_").lstrip(":").strip("_")
    return t[:1].upper() + t[1:]


def classify(wikitext: str, targets: set[int], resolvable: dict[str, int]) -> dict[int, str]:
    """{target page_id: class} for the nav targets of one article."""
    text = _COMMENT_OR_NOWIKI.sub("", wikitext)

    literal = {resolvable.get(loose_title(m)) for m in _LINK_OPENING.findall(text)}

    hatnote: set[int | None] = set()
    template_arg: set[int | None] = set()
    for template in wtp.parse(text).templates:
        name = template.normal_name().strip().lower().replace("_", " ")
        found = hatnote if name in HATNOTE_TEMPLATES else template_arg
        for argument in template.arguments:
            found.add(resolvable.get(loose_title(argument.value.strip())))

    out = {}
    for target in targets:
        if target in literal:
            out[target] = "missed_literal"
        elif target in hatnote:
            out[target] = "hatnote"
        elif target in template_arg:
            out[target] = "template_arg"
        else:
            out[target] = "no_trace"
    return out


_resolvable: dict[str, int] = {}


def _init_worker(path: Path) -> None:
    _resolvable.update(read_resolvable_titles(path))


def _classify_job(job: tuple[int, str, set[int]]) -> tuple[int, dict[int, str]]:
    source, wikitext, targets = job
    return source, classify(wikitext, targets, _resolvable)


def main() -> None:
    summary = ["corpus\tnav_edges\t" + "\t".join(CLASSES)]
    sample = ["corpus\tclass\tfrom_page_id\tfrom_title\tto_page_id\tto_title"]
    rng = random.Random(SEED)

    with ProcessPoolExecutor(
        max_workers=6, initializer=_init_worker, initargs=(LINKS_DIR / "resolvable_titles.tsv",)
    ) as pool:
        for corpus in CORPUS_FILES:
            nav: dict[int, set[int]] = defaultdict(set)
            # self-links are dropped from every graph, so they are not audited
            edges = [(a, b) for a, b in read_edges_tsv(LINKS_DIR / f"{corpus}.edges.nav.tsv") if a != b]
            for a, b in edges:
                nav[a].add(b)

            titles: dict[int, str] = {}
            jobs = []
            with (TEXT_DIR / f"{corpus}.articles.jsonl").open("r", encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    titles[record["page_id"]] = record["title"]
                    if record["page_id"] in nav:
                        jobs.append((record["page_id"], record["wikitext"], nav[record["page_id"]]))

            by_class: dict[str, list[tuple[int, int]]] = defaultdict(list)
            for source, classes in pool.map(_classify_job, jobs, chunksize=10):
                for target, label in classes.items():
                    by_class[label].append((source, target))

            counts = Counter({c: len(by_class[c]) for c in CLASSES})
            if sum(counts.values()) != len(edges):
                raise ValueError(f"{corpus}: classified {sum(counts.values())} of {len(edges)} nav edges")
            summary.append(f"{corpus}\t{len(edges)}\t" + "\t".join(str(counts[c]) for c in CLASSES))
            print(f"{corpus}: nav={len(edges):,} " + " ".join(f"{c}={counts[c]:,}" for c in CLASSES), flush=True)

            for c in CLASSES:
                pool_edges = sorted(by_class[c])
                for a, b in rng.sample(pool_edges, min(SAMPLE_PER_CLASS, len(pool_edges))):
                    sample.append(f"{corpus}\t{c}\t{a}\t{titles[a]}\t{b}\t{titles[b]}")

    (LINKS_DIR / "nav_audit.tsv").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (LINKS_DIR / "nav_audit_sample.tsv").write_text("\n".join(sample) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
