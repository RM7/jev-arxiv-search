from __future__ import annotations

import os
from datetime import datetime

import pytest

from arxiv_walker.config import Settings
from arxiv_walker.index.fts import build_fts_index
from arxiv_walker.index.taxonomy import build_tree
from arxiv_walker.ingest.kaggle_snapshot import add_arxiv_identifiers
from arxiv_walker.store.schema import connect, create_indexes, create_schema


@pytest.fixture(autouse=True)
def _no_local_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests use the defaults, not the ARXIV_WALKER_* values of a local .env."""
    for key in list(os.environ):
        if key.startswith("ARXIV_WALKER_"):
            monkeypatch.delenv(key)


# (arxiv_id, title, abstract, primary_category, submitted_at)
PaperRow = tuple[str, str, str, str, datetime | None]


def make_arxiv_db(
    path: str,
    papers: list[PaperRow],
    categories: list[tuple[str, str]],
    settings: Settings | None = None,
) -> str:
    """Create a walker database with one 'arxiv' collection, indexed and with tree."""
    con = connect(path)
    try:
        create_schema(con)
        for aid, title, abstract, cat, submitted in papers:
            con.execute(
                "INSERT INTO papers (paper_id, source, arxiv_id, title, abstract, has_abstract, "
                "is_preprint, primary_category, submitted_at, authors_json, versions_json) "
                "VALUES (?, 'arxiv', ?, ?, ?, true, true, ?, ?, '[]', '[]')",
                [f"arxiv:{aid}", aid, title, abstract, cat, submitted],
            )
            con.execute(
                "INSERT INTO collection_members VALUES ('arxiv', ?)", [f"arxiv:{aid}"]
            )
        for aid, cat in categories:
            con.execute("INSERT INTO paper_categories VALUES (?, ?)", [f"arxiv:{aid}", cat])
        con.execute(
            "INSERT INTO collections VALUES ('arxiv', 'arxiv', 'test', 'base', ?, NULL)",
            [len(papers)],
        )
        add_arxiv_identifiers(con)
        create_indexes(con)
        build_fts_index(con)
        build_tree(con, settings or Settings())
    finally:
        con.close()
    return path
