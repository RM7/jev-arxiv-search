from __future__ import annotations

from typing import Any

import duckdb

from arxiv_walker.index.taxonomy import node_filters_to_sql


class MetadataStore:
    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self.con = con

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        papers = self.get_papers([paper_id])
        return papers[0] if papers else None

    def get_papers(self, paper_ids: list[str]) -> list[dict[str, Any]]:
        if not paper_ids:
            return []
        placeholders = ", ".join("?" for _ in paper_ids)
        cursor = self.con.execute(
            f"SELECT * FROM papers WHERE paper_id IN ({placeholders})",
            paper_ids,
        )
        desc = [d[0] for d in cursor.description]
        lookup = {r[0]: dict(zip(desc, r)) for r in cursor.fetchall()}
        return [lookup[a] for a in paper_ids if a in lookup]

    def count_for_filters(self, filters: dict[str, Any]) -> int:
        where = node_filters_to_sql(filters)
        sql = "SELECT COUNT(*) FROM papers p"
        if where:
            sql += f" WHERE {where}"
        row = self.con.execute(sql).fetchone()
        return row[0] if row else 0

    def titles_for_filters(self, filters: dict[str, Any], limit: int = 5) -> list[str]:
        where = node_filters_to_sql(filters)
        sql = "SELECT p.title FROM papers p"
        if where:
            sql += f" WHERE {where}"
        sql += " ORDER BY p.submitted_at DESC NULLS LAST LIMIT ?"
        rows = self.con.execute(sql, [limit]).fetchall()
        return [r[0] for r in rows if r[0]]
