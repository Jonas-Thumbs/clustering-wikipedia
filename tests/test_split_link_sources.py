"""Sanity check of normalize_title()/extract_body_links() in
split_link_sources.py against synthetic wikitext covering the cases that
matter for the body/nav split. Run directly: python3 test_split_link_sources.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "links"))
from split_link_sources import extract_body_links, normalize_title  # noqa: E402

# --- normalize_title ---------------------------------------------------
cases = [
    (" Tempe,_Arizona ", "Tempe,_Arizona"),      # whitespace trimmed
    ("arizona state university", "Arizona_state_university"),  # only first letter capitalized
    (":Category:Foo", "Category:Foo"),           # escape colon dropped
    ("Already_Fine", "Already_Fine"),
    ("World War&nbsp;II", "World_War_II"),         # HTML entity
    ("Tempe,&#32;Arizona#History", "Tempe,_Arizona"),  # numeric entity + section
    ("Glen%20Canyon  Dam", "Glen_Canyon_Dam"),     # percent encoding, double space
    ("", ""),
]
for raw, expected in cases:
    got = normalize_title(raw)
    assert got == expected, f"normalize_title({raw!r}) = {got!r}, expected {expected!r}"
    print(f"normalize_title({raw!r}) -> {got!r}")

# --- extract_body_links -------------------------------------------------
resolvable = {
    "Arizona": 100,
    "Phoenix,_Arizona": 101,
    "Tempe,_Arizona": 102,
    "Glen_Canyon_Dam": 103,
}

# plain link, piped link, template-parameter link, section-anchor self-link,
# bare navbox transclusion (no literal link -> contributes nothing), a
# category/file link (non-article namespace, must not resolve)
wikitext = """
[[Arizona]] is a state. [[Phoenix, Arizona|Phoenix]] is its capital.
{{Infobox|birth_place=[[Tempe, Arizona]]}}
{{Arizona cities navbox}}
See [[Glen Canyon Dam#History|above]] for more on the dam itself.
[[Category:US states]] [[File:Flag.png|thumb]]
"""
got = extract_body_links(wikitext, resolvable)
expected = {100, 101, 102, 103}
assert got == expected, f"extract_body_links: got {got}, expected {expected}"
print("extract_body_links:", got)

assert extract_body_links("[[Tempe,&#32;Arizona|x]] [[Glen&nbsp;Canyon Dam]]", resolvable) == {102, 103}

# a bare template transclusion contributes no body link even if its name
# happens to collide with a resolvable title
assert extract_body_links("{{Arizona}}", resolvable) == set()
print("bare template transclusion correctly contributes nothing")

print("ALL OK")
