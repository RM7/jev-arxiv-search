from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from typing import Any

import duckdb
import pyarrow as pa

from arxiv_walker.ingest.dedup import (
    find_existing,
    matchable_identifiers,
    merge_records,
    merge_updates,
)
from arxiv_walker.sources.base import SourceRecord
from arxiv_walker.store.schema import create_indexes, create_schema

PAPER_COLUMNS = [
    "paper_id", "source", "arxiv_id", "pmid", "pmcid", "doi", "title", "abstract",
    "has_abstract", "is_preprint", "primary_category", "submitted_at", "updated_at",
    "journal_ref", "comments", "license", "authors_json", "versions_json",
]


@dataclass
class ImportStats:
    collection_id: str
    source: str
    query: str
    hits: int = 0
    papers: int = 0
    new_papers: int = 0
    duplicates: int = 0
    skipped: int = 0
    no_abstract: int = 0


def _batched(items: Iterable[SourceRecord], size: int) -> Iterator[list[SourceRecord]]:
    it = iter(items)
    while batch := list(islice(it, size)):
        yield batch


def _paper_row(paper_id: str, rec: SourceRecord) -> dict[str, Any]:
    return {
        "paper_id": paper_id,
        "source": rec.source,
        "arxiv_id": rec.arxiv_id,
        "pmid": rec.pmid,
        "pmcid": rec.pmcid,
        "doi": rec.doi,
        "title": rec.title,
        "abstract": rec.abstract,
        "has_abstract": bool(rec.abstract),
        "is_preprint": rec.is_preprint,
        "primary_category": "",
        "submitted_at": rec.published,
        "updated_at": "",
        "journal_ref": rec.journal,
        "comments": "",
        "license": "",
        "authors_json": json.dumps(rec.authors, ensure_ascii=False),
        "versions_json": "[]",
    }


def _apply_merge(con: duckdb.DuckDBPyConnection, paper_id: str, rec: SourceRecord) -> None:
    cursor = con.execute(
        "SELECT pmid, pmcid, doi, has_abstract, is_preprint, journal_ref "
        "FROM papers WHERE paper_id = ?",
        [paper_id],
    )
    row = cursor.fetchone()
    if row is None:
        return
    existing = dict(zip([d[0] for d in cursor.description], row))
    updates = merge_updates(existing, rec)
    if updates:
        assignments = ", ".join(f"{col} = ?" for col in updates)
        con.execute(
            f"UPDATE papers SET {assignments} WHERE paper_id = ?",
            [*updates.values(), paper_id],
        )


def import_collection(
    con: duckdb.DuckDBPyConnection,
    collection_id: str,
    source: str,
    query: str,
    records: Iterable[SourceRecord],
    chunk_size: int = 1000,
) -> ImportStats:
    """Store the results of one search string as a collection (a snapshot).

    Duplicates of papers already in the database (from any collection) or
    within this import are merged instead of stored twice. The previous
    members of the collection are replaced.
    """
    create_schema(con)
    stats = ImportStats(collection_id=collection_id, source=source, query=query)
    members: set[str] = set()
    # Identifiers of papers created during this import, not yet in the DB.
    pending_ids: dict[tuple[str, str], str] = {}
    pending: dict[str, SourceRecord] = {}
    new_identifiers: set[tuple[str, str, str]] = set()

    con.execute("BEGIN")
    try:
        for chunk in _batched(records, chunk_size):
            titled = [r for r in chunk if r.title]
            stats.skipped += len(chunk) - len(titled)
            chunk = titled
            existing_matches = find_existing(con, chunk)
            candidate_ids = [r.paper_id for r, m in zip(chunk, existing_matches) if m is None]
            taken = {
                r[0] for r in con.execute(
                    f"SELECT paper_id FROM papers WHERE paper_id IN "
                    f"({', '.join('?' for _ in candidate_ids) or 'NULL'})",
                    candidate_ids,
                ).fetchall()
            } if candidate_ids else set()

            for rec, match in zip(chunk, existing_matches):
                stats.hits += 1
                ids = matchable_identifiers(rec)
                if match is None and rec.paper_id in taken:
                    match = rec.paper_id
                if match is not None:
                    _apply_merge(con, match, rec)
                    paper_id = match
                    stats.duplicates += 1
                else:
                    paper_id = next((pending_ids[k] for k in ids if k in pending_ids), None)
                    if paper_id is not None:
                        if paper_id in pending:
                            merge_records(pending[paper_id], rec)
                        else:
                            _apply_merge(con, paper_id, rec)
                        stats.duplicates += 1
                    else:
                        paper_id = rec.paper_id
                        pending[paper_id] = rec
                members.add(paper_id)
                for key in ids:
                    pending_ids.setdefault(key, paper_id)
                    new_identifiers.add((paper_id, *key))

        if pending:
            rows = [_paper_row(pid, rec) for pid, rec in pending.items()]
            table = pa.Table.from_pylist(rows).select(PAPER_COLUMNS)
            con.register("new_papers", table)
            con.execute("INSERT INTO papers BY NAME SELECT * FROM new_papers")
            con.unregister("new_papers")
            stats.new_papers = len(pending)

        if new_identifiers:
            con.register("new_identifiers", pa.Table.from_pylist([
                {"paper_id": p, "id_type": t, "value": v} for p, t, v in new_identifiers
            ]))
            con.execute("""
                INSERT INTO paper_identifiers
                SELECT n.paper_id, n.id_type, n.value FROM new_identifiers n
                WHERE NOT EXISTS (
                    SELECT 1 FROM paper_identifiers pi
                    WHERE pi.paper_id = n.paper_id AND pi.id_type = n.id_type
                      AND pi.value = n.value
                )
            """)
            con.unregister("new_identifiers")

        con.execute("DELETE FROM collection_members WHERE collection_id = ?", [collection_id])
        if members:
            con.register("new_members", pa.Table.from_pylist(
                [{"collection_id": collection_id, "paper_id": p} for p in sorted(members)]
            ))
            con.execute("INSERT INTO collection_members SELECT * FROM new_members")
            con.unregister("new_members")

        stats.papers = len(members)
        row = con.execute(
            "SELECT COUNT(*) FROM papers WHERE NOT has_abstract AND paper_id IN "
            "(SELECT paper_id FROM collection_members WHERE collection_id = ?)",
            [collection_id],
        ).fetchone()
        stats.no_abstract = row[0] if row else 0

        now = datetime.now().replace(microsecond=0)
        con.execute("DELETE FROM collections WHERE collection_id = ?", [collection_id])
        con.execute(
            "INSERT INTO collections VALUES (?, ?, ?, 'search', ?, ?)",
            [collection_id, source, query, stats.papers, now],
        )
        con.execute(
            "INSERT INTO fetch_log VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [collection_id, source, query, now, stats.hits, stats.new_papers,
             stats.duplicates, stats.no_abstract],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    create_indexes(con)
    return stats


def collection_stats(con: duckdb.DuckDBPyConnection) -> dict[str, dict[str, Any]]:
    """Per collection: papers, unique (in no other collection), no_abstract, fetched_at."""
    rows = con.execute("""
        SELECT c.collection_id, c.source, c.fetched_at,
               COUNT(m.paper_id) AS papers,
               COUNT(m.paper_id) FILTER (WHERE NOT EXISTS (
                   SELECT 1 FROM collection_members o
                   WHERE o.paper_id = m.paper_id AND o.collection_id <> m.collection_id
                     -- Jev screenings are subsets of other collections, not new sources.
                     AND o.collection_id NOT IN (
                         SELECT collection_id FROM collections WHERE source = 'jev')
               )) AS uniq,
               COUNT(m.paper_id) FILTER (WHERE NOT coalesce(p.has_abstract, false))
                   AS no_abstract
        FROM collections c
        LEFT JOIN collection_members m ON m.collection_id = c.collection_id
        LEFT JOIN papers p ON p.paper_id = m.paper_id
        GROUP BY ALL
        ORDER BY c.collection_id
    """).fetchall()
    return {
        cid: {
            "source": source,
            "fetched_at": fetched_at,
            "papers": papers,
            "unique": uniq,
            "duplicates": papers - uniq,
            "no_abstract": no_abstract,
        }
        for cid, source, fetched_at, papers, uniq, no_abstract in rows
    }


def drop_collection(con: duckdb.DuckDBPyConnection, collection_id: str) -> None:
    for table in ("collection_members", "tree_nodes", "collections"):
        con.execute(f"DELETE FROM {table} WHERE collection_id = ?", [collection_id])


def prune_orphans(con: duckdb.DuckDBPyConnection) -> int:
    """Delete papers that belong to no collection. Returns the number removed."""
    orphans = (
        "SELECT paper_id FROM papers WHERE paper_id NOT IN "
        "(SELECT paper_id FROM collection_members)"
    )
    row = con.execute(f"SELECT COUNT(*) FROM ({orphans})").fetchone()
    count = row[0] if row else 0
    if count:
        con.execute(f"CREATE OR REPLACE TEMP TABLE orphan_ids AS {orphans}")
        for table in ("paper_identifiers", "paper_categories", "papers"):
            con.execute(f"DELETE FROM {table} WHERE paper_id IN (SELECT paper_id FROM orphan_ids)")
        con.execute("DROP TABLE orphan_ids")
    return count
