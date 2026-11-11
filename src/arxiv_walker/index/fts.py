from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import duckdb

from arxiv_walker.index.taxonomy import GROUP_MAP, SearchNode
from arxiv_walker.store.schema import quote

HITS_VIEW = "query_hits"


@dataclass
class PaperHit:
    paper_id: str
    title: str
    score: float


def build_fts_index(con: duckdb.DuckDBPyConnection) -> None:
    """(Re)build the BM25 full-text index over all papers.

    DuckDB's FTS index is static, so it is rebuilt after every ingest/import.
    Switching collections on or off never requires a rebuild.
    """
    con.execute(
        "PRAGMA create_fts_index('papers', 'paper_id', 'title', 'abstract', "
        "stemmer = 'english', stopwords = 'english', overwrite = 1)"
    )


class QueryHits:
    """BM25 scores of one query over all active papers.

    Scored once per search with a single FTS query; node lookups are then
    cheap filters on this result. Scores share one global IDF, so they are
    comparable across nodes.
    """

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        query: str,
        collections: list[str] | None = None,
    ) -> None:
        self.con = con
        sql = (
            "SELECT paper_id, score FROM ("
            "SELECT paper_id, fts_main_papers.match_bm25(paper_id, ?) AS score FROM papers"
            ") WHERE score IS NOT NULL"
        )
        if collections is not None:
            ids = ", ".join(quote(c) for c in collections) or "NULL"
            sql += (
                " AND paper_id IN (SELECT paper_id FROM collection_members "
                f"WHERE collection_id IN ({ids}))"
            )
        hits = con.execute(sql, [query]).arrow().read_all()
        self._register("raw_hits", hits)
        # Attach everything node filters need (collections, categories, date)
        # once per search, so each node lookup scans only the hits.
        table = con.execute("""
            SELECT h.paper_id, h.score, p.title, p.submitted_at,
                   coalesce(m.collections, []) AS collections,
                   coalesce(c.categories, []) AS categories
            FROM raw_hits h
            JOIN papers p ON p.paper_id = h.paper_id
            LEFT JOIN (
                SELECT paper_id, list(collection_id) AS collections FROM collection_members
                WHERE paper_id IN (SELECT paper_id FROM raw_hits) GROUP BY 1
            ) m ON m.paper_id = h.paper_id
            LEFT JOIN (
                SELECT paper_id, list(category) AS categories FROM paper_categories
                WHERE paper_id IN (SELECT paper_id FROM raw_hits) GROUP BY 1
            ) c ON c.paper_id = h.paper_id
        """).arrow().read_all()
        con.unregister("raw_hits")
        self._register(HITS_VIEW, table)
        self.count = table.num_rows

    def _register(self, name: str, table: object) -> None:
        try:
            self.con.unregister(name)
        except duckdb.Error:
            pass
        self.con.register(name, table)

    def _where(self, node: SearchNode) -> str:
        where = hit_filters_to_sql(node.filters)
        return f" WHERE {where}" if where else ""

    def top(self, node: SearchNode, top_k: int = 100) -> list[PaperHit]:
        rows = self.con.execute(
            f"SELECT h.paper_id, h.title, h.score FROM {HITS_VIEW} h{self._where(node)} "
            "ORDER BY h.score DESC, h.paper_id LIMIT ?",
            [top_k],
        ).fetchall()
        return [PaperHit(paper_id=r[0], title=r[1], score=float(r[2])) for r in rows]

    def best_score(self, node: SearchNode) -> float:
        row = self.con.execute(
            f"SELECT MAX(h.score) FROM {HITS_VIEW} h{self._where(node)}"
        ).fetchone()
        return float(row[0]) if row and row[0] is not None else 0.0


def hit_filters_to_sql(filters: dict[str, Any]) -> str:
    """Node filters as a WHERE clause over the per-search hits table ``h``.

    Same semantics as ``node_filters_to_sql``, but on list columns instead of
    subqueries over the large membership tables.
    """
    clauses: list[str] = []
    if "collections" in filters:
        ids = ", ".join(quote(c) for c in filters["collections"])
        clauses.append(f"list_has_any(h.collections, [{ids}]::VARCHAR[])")
    if "collection" in filters:
        clauses.append(f"list_contains(h.collections, {quote(filters['collection'])})")
    if "category" in filters:
        clauses.append(f"list_contains(h.categories, {quote(filters['category'])})")
    if "group" in filters:
        gkey = filters["group"]
        prefixes = [k for k, v in GROUP_MAP.items() if v == gkey] or [gkey]
        match = " OR ".join(f"c = {quote(p)} OR c LIKE {quote(p + '.%')}" for p in prefixes)
        clauses.append(f"len(list_filter(h.categories, c -> {match})) > 0")
    if "since" in filters:
        clauses.append(f"h.submitted_at >= TIMESTAMP {quote(filters['since'])}")
    if "before" in filters:
        before = f"h.submitted_at < TIMESTAMP {quote(filters['before'])}"
        if filters.get("undated"):
            before = f"({before} OR h.submitted_at IS NULL)"
        clauses.append(before)
    return " AND ".join(clauses)
