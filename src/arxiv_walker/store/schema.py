from __future__ import annotations

from pathlib import Path

import duckdb

DB_FILENAME = "walker.duckdb"

# One row per unique paper, whatever source it came from. Papers found by
# several sources are merged into one row (see ingest/dedup.py).
PAPERS_DDL = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id VARCHAR,
    source VARCHAR,
    arxiv_id VARCHAR,
    pmid VARCHAR,
    pmcid VARCHAR,
    doi VARCHAR,
    title VARCHAR,
    abstract VARCHAR,
    has_abstract BOOLEAN,
    is_preprint BOOLEAN,
    primary_category VARCHAR,
    submitted_at TIMESTAMP,
    updated_at VARCHAR,
    journal_ref VARCHAR,
    comments VARCHAR,
    license VARCHAR,
    authors_json VARCHAR,
    versions_json VARCHAR
)
"""

SCHEMA_DDL = [
    PAPERS_DDL,
    # Normalized identifiers (doi, pmid, pmcid, arxiv, title_key) used to
    # detect duplicates across sources.
    """
    CREATE TABLE IF NOT EXISTS paper_identifiers (
        paper_id VARCHAR,
        id_type VARCHAR,
        value VARCHAR
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS paper_categories (
        paper_id VARCHAR,
        category VARCHAR
    )
    """,
    # A collection is a switchable set of papers: the arXiv base snapshot or
    # the result of one search string against one source.
    """
    CREATE TABLE IF NOT EXISTS collections (
        collection_id VARCHAR,
        source VARCHAR,
        query VARCHAR,
        kind VARCHAR,
        paper_count BIGINT,
        fetched_at TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS collection_members (
        collection_id VARCHAR,
        paper_id VARCHAR
    )
    """,
    # Every fetch is logged so a literature search stays reproducible.
    """
    CREATE TABLE IF NOT EXISTS fetch_log (
        collection_id VARCHAR,
        source VARCHAR,
        query VARCHAR,
        fetched_at TIMESTAMP,
        hits BIGINT,
        new_papers BIGINT,
        duplicates BIGINT,
        no_abstract BIGINT
    )
    """,
    # Precomputed search tree, one subtree per collection.
    """
    CREATE TABLE IF NOT EXISTS tree_nodes (
        node_id VARCHAR,
        parent_id VARCHAR,
        collection_id VARCHAR,
        depth INTEGER,
        filters_json VARCHAR,
        paper_count BIGINT,
        top_terms_json VARCHAR,
        term_counts_json VARCHAR,
        titles_json VARCHAR
    )
    """,
]

INDEX_DDL = [
    "CREATE INDEX IF NOT EXISTS idx_papers_id ON papers(paper_id)",
    "CREATE INDEX IF NOT EXISTS idx_pi_value ON paper_identifiers(id_type, value)",
    "CREATE INDEX IF NOT EXISTS idx_pi_paper ON paper_identifiers(paper_id)",
    "CREATE INDEX IF NOT EXISTS idx_pc_paper ON paper_categories(paper_id)",
    "CREATE INDEX IF NOT EXISTS idx_pc_cat ON paper_categories(category)",
    "CREATE INDEX IF NOT EXISTS idx_cm_col ON collection_members(collection_id)",
    "CREATE INDEX IF NOT EXISTS idx_cm_paper ON collection_members(paper_id)",
]


def db_path_for(data_dir: str) -> str:
    return str(Path(data_dir) / DB_FILENAME)


def create_schema(con: duckdb.DuckDBPyConnection) -> None:
    for ddl in SCHEMA_DDL:
        con.execute(ddl)


def create_indexes(con: duckdb.DuckDBPyConnection) -> None:
    # Created after bulk loads; maintaining them during a bulk insert is slower.
    for ddl in INDEX_DDL:
        con.execute(ddl)


def connect(db_path: str, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(db_path, read_only=read_only)
    try:
        con.execute("LOAD fts")
    except duckdb.Error:
        con.execute("INSTALL fts")
        con.execute("LOAD fts")
    return con


def quote(value: str) -> str:
    """Quote a string literal for inlining into SQL."""
    return "'" + str(value).replace("'", "''") + "'"
