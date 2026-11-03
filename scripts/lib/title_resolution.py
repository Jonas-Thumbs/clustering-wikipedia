"""Shared "resolvable title -> page_id" map builder: the same one-hop
redirect resolution build_link_graph.py's passes 1-3 already perform,
factored out for reuse by split_link_sources.py, which also needs to
resolve literal wikitext titles to the page_ids in a target set.

Intentionally NOT wired into build_link_graph.py itself: that script
already ran successfully against the full dump (~2 hours, dominated by
its pagelinks.sql.gz pass, which this function has no effect on) and its
output (data/derived/links/*.edges.tsv) is already validated. Switching
it to call this instead would be a pure refactor with no behavior change,
but would cost a full rerun just to re-verify byte-identical output, for
no analytical benefit. New consumers should use this module;
build_link_graph.py's own copy of the same logic is left exactly as-is.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from sql_dump import iter_page, iter_redirect


def build_resolvable_title_map(
    target_ids: set[int],
    page_path: Path,
    redirect_path: Path,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Returns {title: page_id}, covering both `target_ids`' own titles
    and any title that one-hop-redirects to one of them -- the same
    "resolvable titles" set build_link_graph.py computes in its passes
    1-3. Reads page.sql.gz twice (once for target titles, once for
    redirect-source titles) and redirect.sql.gz once."""
    target_pageid_to_title: dict[int, str] = {}
    target_title_to_pageid: dict[str, int] = {}
    for page_id, ns, title, _is_redirect in iter_page(str(page_path)):
        if ns == 0 and page_id in target_ids:
            target_pageid_to_title[page_id] = title
            target_title_to_pageid[title] = page_id
    log(
        f"  title resolution: {len(target_pageid_to_title):,}/{len(target_ids):,} "
        f"target page_ids resolved to a title"
    )

    redirect_source_to_dest_title: dict[int, str] = {}
    for rd_from, rd_namespace, rd_title in iter_redirect(str(redirect_path)):
        if rd_namespace == 0 and rd_title in target_title_to_pageid:
            redirect_source_to_dest_title[rd_from] = rd_title
    log(
        f"  title resolution: {len(redirect_source_to_dest_title):,} redirects "
        f"point at a target article"
    )

    redirect_source_ids = set(redirect_source_to_dest_title)
    redirect_title_to_target_pageid: dict[str, int] = {}
    for page_id, ns, title, _is_redirect in iter_page(str(page_path)):
        if ns == 0 and page_id in redirect_source_ids:
            dest_title = redirect_source_to_dest_title[page_id]
            redirect_title_to_target_pageid[title] = target_title_to_pageid[dest_title]
    log(
        f"  title resolution: {len(redirect_title_to_target_pageid):,}/"
        f"{len(redirect_source_ids):,} redirect-source titles resolved"
    )

    resolvable: dict[str, int] = dict(target_title_to_pageid)
    resolvable.update(redirect_title_to_target_pageid)
    return resolvable
