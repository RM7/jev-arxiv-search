from __future__ import annotations

from typing import Any

import duckdb
import pyarrow as pa

from arxiv_walker.sources.base import SourceRecord

# Exact identifiers are tried in this order; the title is only a fallback.
ID_PRIORITY = ("pmid", "doi", "pmcid", "arxiv", "title_key")

# Short titles ("Editorial", "Erratum", ...) are too generic to match on.
TITLE_MATCH_MIN_LEN = 20
TITLE_MATCH_MAX_YEAR_GAP = 1


def matchable_identifiers(rec: SourceRecord) -> list[tuple[str, str]]:
    return [
        (t, v) for t, v in rec.identifiers()
        if t != "title_key" or len(v) >= TITLE_MATCH_MIN_LEN
    ]


def _year_ok(rec: SourceRecord, year: int | None) -> bool:
    if rec.published is None or year is None:
        return True
    return abs(rec.published.year - year) <= TITLE_MATCH_MAX_YEAR_GAP


def find_existing(
    con: duckdb.DuckDBPyConnection, records: list[SourceRecord]
) -> list[str | None]:
    """For each record, the paper_id of an already stored duplicate (or None)."""
    rows = [
        {"idx": i, "id_type": t, "value": v}
        for i, rec in enumerate(records)
        for t, v in matchable_identifiers(rec)
    ]
    if not rows:
        return [None] * len(records)

    con.register("incoming_ids", pa.Table.from_pylist(rows))
    try:
        found = con.execute("""
            SELECT i.idx, i.id_type, pi.paper_id, year(p.submitted_at)
            FROM incoming_ids i
            JOIN paper_identifiers pi ON pi.id_type = i.id_type AND pi.value = i.value
            JOIN papers p ON p.paper_id = pi.paper_id
            ORDER BY i.idx, pi.paper_id
        """).fetchall()
    finally:
        con.unregister("incoming_ids")

    by_record: dict[int, dict[str, list[tuple[str, int | None]]]] = {}
    for idx, id_type, paper_id, year in found:
        by_record.setdefault(idx, {}).setdefault(id_type, []).append((paper_id, year))

    result: list[str | None] = []
    for i, rec in enumerate(records):
        matches = by_record.get(i, {})
        chosen = None
        for id_type in ID_PRIORITY:
            for paper_id, year in matches.get(id_type, []):
                if id_type != "title_key" or _year_ok(rec, year):
                    chosen = paper_id
                    break
            if chosen:
                break
        result.append(chosen)
    return result


def merge_updates(existing: dict[str, Any], rec: SourceRecord) -> dict[str, Any]:
    """Column updates when ``rec`` is a duplicate of the stored paper ``existing``.

    Missing identifiers and abstracts are filled in. If the stored paper is a
    preprint and ``rec`` is the published version, the published title,
    abstract and journal are shown; the preprint ids stay as identifiers.
    """
    updates: dict[str, Any] = {}
    for col in ("pmid", "pmcid", "doi"):
        value = getattr(rec, col)
        if value and not existing.get(col):
            updates[col] = value
    if rec.abstract and not existing.get("has_abstract"):
        updates["abstract"] = rec.abstract
        updates["has_abstract"] = True

    if existing.get("is_preprint") and not rec.is_preprint:
        updates["title"] = rec.title
        updates["is_preprint"] = False
        if rec.journal:
            updates["journal_ref"] = rec.journal
        if rec.abstract:
            updates["abstract"] = rec.abstract
            updates["has_abstract"] = True
        if rec.doi:
            updates["doi"] = rec.doi
    elif rec.journal and not existing.get("journal_ref"):
        updates["journal_ref"] = rec.journal
    return updates


def merge_records(kept: SourceRecord, rec: SourceRecord) -> None:
    """Merge a duplicate found within the same import into the pending record."""
    existing = {
        "pmid": kept.pmid, "pmcid": kept.pmcid, "doi": kept.doi,
        "has_abstract": bool(kept.abstract), "is_preprint": kept.is_preprint,
        "journal_ref": kept.journal,
    }
    for col, value in merge_updates(existing, rec).items():
        if col == "journal_ref":
            kept.journal = value
        elif col != "has_abstract":
            setattr(kept, col, value)
    if not kept.published or (rec.published and rec.published < kept.published):
        kept.published = rec.published or kept.published
