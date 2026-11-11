from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import tqdm

from arxiv_walker.ingest.normalize import normalize_record
from arxiv_walker.store.schema import connect, create_indexes, create_schema, db_path_for

ARXIV_COLLECTION = "arxiv"


@dataclass
class IngestReport:
    papers_written: int = 0
    categories_written: int = 0
    skipped: int = 0
    duplicates_dropped: int = 0
    parquet_path: str = ""
    db_path: str = ""


PAPERS_SCHEMA = pa.schema([
    pa.field("paper_id", pa.string()),
    pa.field("source", pa.string()),
    pa.field("arxiv_id", pa.string()),
    pa.field("pmid", pa.string()),
    pa.field("pmcid", pa.string()),
    pa.field("doi", pa.string()),
    pa.field("title", pa.string()),
    pa.field("abstract", pa.string()),
    pa.field("has_abstract", pa.bool_()),
    pa.field("is_preprint", pa.bool_()),
    pa.field("primary_category", pa.string()),
    pa.field("submitted_at", pa.timestamp("us")),
    pa.field("updated_at", pa.string()),
    pa.field("journal_ref", pa.string()),
    pa.field("comments", pa.string()),
    pa.field("license", pa.string()),
    pa.field("authors_json", pa.string()),
    pa.field("versions_json", pa.string()),
])

PAPER_CATEGORIES_SCHEMA = pa.schema([
    pa.field("paper_id", pa.string()),
    pa.field("category", pa.string()),
])


def count_lines(path: str) -> int:
    result = subprocess.run(
        ["wc", "-l", path],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(result.stdout.strip().split()[0])


def _write_batch(
    papers_writer: pq.ParquetWriter,
    categories_writer: pq.ParquetWriter,
    papers_batch: list[dict[str, Any]],
    categories_batch: list[dict[str, str]],
) -> None:
    papers_table = pa.Table.from_pylist(papers_batch, schema=PAPERS_SCHEMA)
    papers_writer.write_table(papers_table)
    if categories_batch:
        cat_table = pa.Table.from_pylist(categories_batch, schema=PAPER_CATEGORIES_SCHEMA)
        categories_writer.write_table(cat_table)


def ingest_snapshot(
    jsonl_path: str,
    data_dir: str,
    batch_size: int = 50000,
    progress: bool = True,
) -> IngestReport:
    data_root = Path(data_dir)
    parquet_dir = data_root / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    papers_path = str(parquet_dir / "papers.parquet")
    categories_path = str(parquet_dir / "paper_categories.parquet")
    db_path = db_path_for(data_dir)

    # Open the input before creating the writers, so an unreadable input
    # never truncates the Parquet files of a previous ingest.
    f = open(jsonl_path)
    total = count_lines(jsonl_path) if progress else 0

    report = IngestReport(parquet_path=papers_path, db_path=db_path)

    papers_batch: list[dict[str, Any]] = []
    categories_batch: list[dict[str, str]] = []

    papers_writer = pq.ParquetWriter(papers_path, PAPERS_SCHEMA)
    categories_writer = pq.ParquetWriter(categories_path, PAPER_CATEGORIES_SCHEMA)

    try:
        with f:
            iterator = f
            if progress:
                iterator = tqdm.tqdm(f, total=total, unit="lines", desc="Ingesting")

            for line in iterator:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    report.skipped += 1
                    continue

                record = normalize_record(raw)
                if record is None:
                    report.skipped += 1
                    continue

                papers_batch.append(record)
                for cat in record["categories"]:
                    categories_batch.append({"paper_id": record["paper_id"], "category": cat})

                if len(papers_batch) >= batch_size:
                    _write_batch(papers_writer, categories_writer, papers_batch, categories_batch)
                    report.papers_written += len(papers_batch)
                    report.categories_written += len(categories_batch)
                    papers_batch.clear()
                    categories_batch.clear()

        if papers_batch:
            _write_batch(papers_writer, categories_writer, papers_batch, categories_batch)
            report.papers_written += len(papers_batch)
            report.categories_written += len(categories_batch)
    finally:
        papers_writer.close()
        categories_writer.close()

    report.duplicates_dropped = _load_into_duckdb(db_path, papers_path, categories_path)
    return report


def add_arxiv_identifiers(con: duckdb.DuckDBPyConnection) -> None:
    """Identifiers of all arXiv papers, for duplicate detection (see ingest/dedup.py)."""
    con.execute("""
        INSERT INTO paper_identifiers
        SELECT paper_id, 'arxiv', lower(arxiv_id) FROM papers WHERE source = 'arxiv'
        UNION ALL
        SELECT paper_id, 'doi', doi FROM papers WHERE source = 'arxiv' AND coalesce(doi, '') <> ''
        UNION ALL
        SELECT paper_id, 'title_key', regexp_replace(lower(title), '[^a-z0-9]', '', 'g')
        FROM papers WHERE source = 'arxiv'
    """)


def _load_into_duckdb(db_path: str, papers_parquet: str, categories_parquet: str) -> int:
    """Replace the arXiv collection in the database; other collections are kept.

    Returns the number of duplicate arXiv ids dropped (the Kaggle snapshot
    contains a few ids more than once; the most recently updated row wins).
    """
    con = connect(db_path)
    try:
        create_schema(con)
        con.execute("BEGIN")
        con.execute("DELETE FROM collection_members WHERE collection_id = ?", [ARXIV_COLLECTION])
        con.execute("DELETE FROM tree_nodes WHERE collection_id = ?", [ARXIV_COLLECTION])
        con.execute("DELETE FROM collections WHERE collection_id = ?", [ARXIV_COLLECTION])
        for table in ("paper_categories", "paper_identifiers", "papers"):
            con.execute(
                f"DELETE FROM {table} WHERE paper_id IN "
                "(SELECT paper_id FROM papers WHERE source = 'arxiv')"
            )

        con.execute(f"""
            INSERT INTO papers BY NAME
            SELECT * FROM read_parquet('{papers_parquet}')
            QUALIFY row_number() OVER (PARTITION BY paper_id ORDER BY updated_at DESC) = 1
        """)
        con.execute(f"""
            INSERT INTO paper_categories
            SELECT DISTINCT paper_id, category FROM read_parquet('{categories_parquet}')
        """)
        add_arxiv_identifiers(con)
        con.execute(
            "INSERT INTO collection_members SELECT ?, paper_id FROM papers WHERE source = 'arxiv'",
            [ARXIV_COLLECTION],
        )
        row = con.execute(
            "SELECT COUNT(*) FROM collection_members WHERE collection_id = ?", [ARXIV_COLLECTION]
        ).fetchone()
        count = row[0] if row else 0
        con.execute(
            "INSERT INTO collections VALUES (?, 'arxiv', 'Kaggle arXiv snapshot', 'base', ?, "
            "current_localtimestamp())",
            [ARXIV_COLLECTION, count],
        )
        con.execute(
            "INSERT INTO fetch_log VALUES (?, 'arxiv', 'Kaggle arXiv snapshot', "
            "current_localtimestamp(), ?, ?, 0, 0)",
            [ARXIV_COLLECTION, count, count],
        )
        con.execute("COMMIT")
        create_indexes(con)

        row = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{papers_parquet}')"
        ).fetchone()
        return (row[0] if row else 0) - count
    finally:
        con.close()
