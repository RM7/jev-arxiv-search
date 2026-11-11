from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import duckdb

from arxiv_walker.index.stopwords import STOPWORDS
from arxiv_walker.store.schema import quote

GROUP_MAP: dict[str, str] = {
    "cs": "cs",
    "math": "math",
    "physics": "physics",
    "stat": "stat",
    "eess": "eess",
    "q-bio": "q-bio",
    "q-fin": "q-fin",
    "econ": "econ",
    "astro-ph": "physics",
    "cond-mat": "physics",
    "hep-ph": "physics",
    "hep-th": "physics",
    "hep-ex": "physics",
    "hep-lat": "physics",
    "nucl-ex": "physics",
    "nucl-th": "physics",
    "gr-qc": "physics",
    "quant-ph": "physics",
    "nlin": "physics",
    "cha-dyn": "physics",
    "adap-org": "physics",
    "cmp-lg": "physics",
    "patt-sol": "physics",
    "solv-int": "physics",
    "supr-con": "physics",
    "math-ph": "physics",
    # Legacy arXiv archives (pre-2000), folded into their modern groups.
    "acc-phys": "physics",
    "ao-sci": "physics",
    "atom-ph": "physics",
    "chem-ph": "physics",
    "comp-gas": "physics",
    "mtrl-th": "physics",
    "plasm-ph": "physics",
    "alg-geom": "math",
    "dg-ga": "math",
    "funct-an": "math",
    "q-alg": "math",
    "bayes-an": "stat",
}

GROUP_NAMES: dict[str, str] = {
    "cs": "Computer Science",
    "math": "Mathematics",
    "physics": "Physics",
    "stat": "Statistics",
    "eess": "Electrical Engineering and Systems Science",
    "q-bio": "Quantitative Biology",
    "q-fin": "Quantitative Finance",
    "econ": "Economics",
}

BUCKETS = ("recent", "medium", "older")
TITLES_PER_NODE = 5
TOP_TERMS_PER_NODE = 10
STORED_TERM_COUNTS = 30


@dataclass
class SearchNode:
    id: str
    parent_id: str | None
    filters: dict[str, Any] = field(default_factory=dict)
    count: int = 0
    top_terms: list[str] = field(default_factory=list)
    representative_titles: list[str] = field(default_factory=list)
    centroid: list[float] | None = None
    depth: int = 0
    collection_id: str = ""
    term_counts: dict[str, int] = field(default_factory=dict)


def group_of(category: str) -> str:
    prefix = category.split(".")[0] if "." in category else category
    return GROUP_MAP.get(prefix, prefix)


def group_name(group_key: str) -> str:
    return GROUP_NAMES.get(group_key, group_key.capitalize())


def node_filters_to_sql(filters: dict[str, Any]) -> str:
    """Translate node filters into a WHERE clause over ``papers p``."""
    clauses: list[str] = []
    if "collections" in filters:
        ids = ", ".join(quote(c) for c in filters["collections"]) or "NULL"
        clauses.append(
            "p.paper_id IN (SELECT paper_id FROM collection_members "
            f"WHERE collection_id IN ({ids}))"
        )
    if "collection" in filters:
        clauses.append(
            "p.paper_id IN (SELECT paper_id FROM collection_members "
            f"WHERE collection_id = {quote(filters['collection'])})"
        )
    if "category" in filters:
        clauses.append(
            "p.paper_id IN (SELECT paper_id FROM paper_categories "
            f"WHERE category = {quote(filters['category'])})"
        )
    if "group" in filters:
        gkey = filters["group"]
        prefixes = [k for k, v in GROUP_MAP.items() if v == gkey] or [gkey]
        group_clauses = [
            f"category = {quote(p)} OR category LIKE {quote(p + '.%')}" for p in prefixes
        ]
        clauses.append(
            "p.paper_id IN (SELECT paper_id FROM paper_categories "
            f"WHERE {' OR '.join(group_clauses)})"
        )
    if "since" in filters:
        clauses.append(f"p.submitted_at >= TIMESTAMP {quote(filters['since'])}")
    if "before" in filters:
        before = f"p.submitted_at < TIMESTAMP {quote(filters['before'])}"
        if filters.get("undated"):
            before = f"({before} OR p.submitted_at IS NULL)"
        clauses.append(before)
    return " AND ".join(clauses)


def _bucket_bounds(settings: Any) -> tuple[str, str]:
    yb = settings.ingest.year_buckets
    now = datetime.now().replace(microsecond=0)
    recent = now - timedelta(days=yb.recent_days)
    medium = now - timedelta(days=yb.medium_days)
    return recent.isoformat(sep=" "), medium.isoformat(sep=" ")


def _bucket_filters(bucket: str, recent: str, medium: str) -> dict[str, Any]:
    if bucket == "recent":
        return {"year_bucket": bucket, "since": recent}
    if bucket == "medium":
        return {"year_bucket": bucket, "since": medium, "before": recent}
    return {"year_bucket": bucket, "before": medium, "undated": True}


def _compute_stats(
    con: duckdb.DuckDBPyConnection, levels: list[str], sample_size: int
) -> tuple[dict[str, int], dict[str, list[str]], dict[str, dict[str, int]]]:
    """Counts, newest titles and term counts for every node key.

    Works level by level on the temp table ``base`` instead of running
    queries per node, so a whole collection needs only a handful of scans.
    """
    counts: dict[str, int] = {}
    titles: dict[str, list[str]] = {}
    con.execute("CREATE OR REPLACE TEMP TABLE node_sample (node_key VARCHAR, paper_id VARCHAR)")

    for key_expr in levels:
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE lvl AS
            SELECT DISTINCT {key_expr} AS node_key, paper_id, submitted_at FROM base
        """)
        counts.update(con.execute("SELECT node_key, COUNT(*) FROM lvl GROUP BY 1").fetchall())
        for key, title_list in con.execute(f"""
            SELECT l.node_key, list(p.title ORDER BY l.submitted_at DESC NULLS LAST)
            FROM (
                SELECT * FROM lvl
                QUALIFY row_number() OVER (
                    PARTITION BY node_key ORDER BY submitted_at DESC NULLS LAST
                ) <= {TITLES_PER_NODE}
            ) l
            JOIN papers p ON p.paper_id = l.paper_id
            GROUP BY 1
        """).fetchall():
            titles[key] = [t for t in title_list if t]
        con.execute(f"""
            INSERT INTO node_sample
            SELECT node_key, paper_id FROM lvl
            QUALIFY row_number() OVER (PARTITION BY node_key ORDER BY hash(paper_id))
                <= {sample_size}
        """)

    stopwords = ", ".join(quote(w) for w in sorted(STOPWORDS))
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE sample_terms AS
        SELECT paper_id, term, COUNT(*) AS n FROM (
            SELECT paper_id, unnest(regexp_split_to_array(
                lower(coalesce(title, '') || ' ' || coalesce(abstract, '')), '[^a-z0-9]+'
            )) AS term
            FROM papers
            WHERE paper_id IN (SELECT DISTINCT paper_id FROM node_sample)
        )
        WHERE length(term) > 2
          AND NOT regexp_full_match(term, '[0-9]+')
          AND term NOT IN ({stopwords})
        GROUP BY 1, 2
    """)
    term_counts: dict[str, dict[str, int]] = {}
    for key, term, n in con.execute(f"""
        SELECT node_key, term, n FROM (
            SELECT s.node_key, t.term, SUM(t.n) AS n
            FROM node_sample s JOIN sample_terms t ON t.paper_id = s.paper_id
            GROUP BY 1, 2
        )
        QUALIFY row_number() OVER (PARTITION BY node_key ORDER BY n DESC, term)
            <= {STORED_TERM_COUNTS}
        ORDER BY node_key, n DESC, term
    """).fetchall():
        term_counts.setdefault(key, {})[term] = int(n)

    for table in ("lvl", "node_sample", "sample_terms"):
        con.execute(f"DROP TABLE IF EXISTS {table}")
    return counts, titles, term_counts


def build_collection_subtree(
    con: duckdb.DuckDBPyConnection,
    collection_id: str,
    settings: Any,
    sample_size: int = 500,
) -> list[SearchNode]:
    """Compute and store the search subtree of one collection.

    arXiv collections get group -> category -> year-bucket levels; collections
    from other sources (no arXiv categories) get year buckets only.
    """
    row = con.execute(
        "SELECT source FROM collections WHERE collection_id = ?", [collection_id]
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown collection: {collection_id}")
    has_categories = row[0] == "arxiv"

    recent, medium = _bucket_bounds(settings)
    bucket_sql = (
        f"CASE WHEN p.submitted_at >= TIMESTAMP {quote(recent)} THEN 'recent' "
        f"WHEN p.submitted_at >= TIMESTAMP {quote(medium)} THEN 'medium' ELSE 'older' END"
    )
    members = (
        "SELECT paper_id FROM collection_members "
        f"WHERE collection_id = {quote(collection_id)}"
    )
    col_key = f"collection:{collection_id}"
    prefix = f"{collection_id}/"

    cat_groups: dict[str, str] = {}
    if has_categories:
        cats = con.execute(
            f"SELECT DISTINCT category FROM paper_categories WHERE paper_id IN ({members})"
        ).fetchall()
        cat_groups = {c: group_of(c) for (c,) in cats}
        con.execute("CREATE OR REPLACE TEMP TABLE cat_groups (category VARCHAR, grp VARCHAR)")
        if cat_groups:
            con.executemany("INSERT INTO cat_groups VALUES (?, ?)", list(cat_groups.items()))
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE base AS
            SELECT p.paper_id, p.submitted_at, pc.category, cg.grp, {bucket_sql} AS bucket
            FROM papers p
            JOIN paper_categories pc ON pc.paper_id = p.paper_id
            JOIN cat_groups cg ON cg.category = pc.category
            WHERE p.paper_id IN ({members})
        """)
        levels = [
            quote(col_key),
            f"{quote(prefix + 'group:')} || grp",
            f"{quote(prefix + 'cat:')} || category",
            f"{quote(prefix + 'cat:')} || category || '/' || bucket",
        ]
    else:
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE base AS
            SELECT p.paper_id, p.submitted_at, {bucket_sql} AS bucket
            FROM papers p
            WHERE p.paper_id IN ({members})
        """)
        levels = [quote(col_key), f"{quote(prefix)} || bucket"]

    counts, titles, term_counts = _compute_stats(con, levels, sample_size)
    con.execute("DROP TABLE IF EXISTS base")
    con.execute("DROP TABLE IF EXISTS cat_groups")

    def make(
        node_id: str, parent_id: str, depth: int, filters: dict[str, Any]
    ) -> SearchNode | None:
        if counts.get(node_id, 0) == 0:
            return None
        tc = term_counts.get(node_id, {})
        return SearchNode(
            id=node_id,
            parent_id=parent_id,
            filters={"collection": collection_id, **filters},
            count=counts[node_id],
            top_terms=list(tc)[:TOP_TERMS_PER_NODE],
            representative_titles=titles.get(node_id, []),
            depth=depth,
            collection_id=collection_id,
            term_counts=tc,
        )

    candidates: list[SearchNode | None] = [make(col_key, "root", 1, {})]
    if has_categories:
        for gkey in sorted(set(cat_groups.values())):
            gid = f"{prefix}group:{gkey}"
            candidates.append(make(gid, col_key, 2, {"group": gkey}))
            for cat in sorted(c for c, g in cat_groups.items() if g == gkey):
                cid = f"{prefix}cat:{cat}"
                candidates.append(make(cid, gid, 3, {"category": cat}))
                for bucket in BUCKETS:
                    candidates.append(make(
                        f"{cid}/{bucket}", cid, 4,
                        {"category": cat, **_bucket_filters(bucket, recent, medium)},
                    ))
    else:
        for bucket in BUCKETS:
            candidates.append(make(
                f"{prefix}{bucket}", col_key, 2, _bucket_filters(bucket, recent, medium)
            ))

    nodes = [n for n in candidates if n is not None]
    save_subtree(con, collection_id, nodes)
    return nodes


def save_subtree(
    con: duckdb.DuckDBPyConnection, collection_id: str, nodes: list[SearchNode]
) -> None:
    con.execute("DELETE FROM tree_nodes WHERE collection_id = ?", [collection_id])
    if not nodes:
        return
    con.executemany(
        "INSERT INTO tree_nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                n.id,
                n.parent_id,
                collection_id,
                n.depth,
                json.dumps(n.filters),
                n.count,
                json.dumps(n.top_terms),
                json.dumps(n.term_counts),
                json.dumps(n.representative_titles, ensure_ascii=False),
            )
            for n in nodes
        ],
    )


def build_tree(
    con: duckdb.DuckDBPyConnection, settings: Any, collections: list[str] | None = None
) -> list[SearchNode]:
    """Compute and store subtrees for the given (default: all) collections."""
    if collections is None:
        collections = [
            r[0] for r in con.execute(
                "SELECT collection_id FROM collections ORDER BY collection_id"
            ).fetchall()
        ]
    nodes: list[SearchNode] = []
    for cid in collections:
        nodes.extend(build_collection_subtree(con, cid, settings))
    return nodes


def load_tree(
    con: duckdb.DuckDBPyConnection, collections: list[str] | None = None
) -> list[SearchNode]:
    """Load the stored tree for the active collections, plus a synthetic root.

    Switching collections on or off only changes which stored subtrees are
    loaded; nothing is recomputed.
    """
    sql = (
        "SELECT node_id, parent_id, collection_id, depth, filters_json, paper_count, "
        "top_terms_json, term_counts_json, titles_json FROM tree_nodes"
    )
    params: list[Any] = []
    if collections is not None:
        if not collections:
            return [SearchNode(id="root", parent_id=None, filters={"collections": []})]
        sql += f" WHERE collection_id IN ({', '.join('?' for _ in collections)})"
        params = list(collections)
    sql += " ORDER BY depth, node_id"

    nodes = [
        SearchNode(
            id=node_id,
            parent_id=parent_id,
            filters=json.loads(filters_json),
            count=count,
            top_terms=json.loads(top_terms_json),
            representative_titles=json.loads(titles_json),
            depth=depth,
            collection_id=collection_id,
            term_counts=json.loads(term_counts_json),
        )
        for (
            node_id, parent_id, collection_id, depth, filters_json, count,
            top_terms_json, term_counts_json, titles_json,
        ) in con.execute(sql, params).fetchall()
    ]

    tops = [n for n in nodes if n.parent_id == "root"]
    active = sorted({n.collection_id for n in tops})
    row = con.execute(
        "SELECT COUNT(DISTINCT paper_id) FROM collection_members "
        f"WHERE collection_id IN ({', '.join('?' for _ in active) or 'NULL'})",
        active,
    ).fetchone()

    merged: Counter[str] = Counter()
    for n in tops:
        merged.update(n.term_counts)
    titles: list[str] = []
    for i in range(TITLES_PER_NODE):
        titles.extend(n.representative_titles[i] for n in tops if i < len(n.representative_titles))

    root = SearchNode(
        id="root",
        parent_id=None,
        filters={"collections": active},
        count=row[0] if row else 0,
        top_terms=[t for t, _ in merged.most_common(TOP_TERMS_PER_NODE)],
        representative_titles=titles[:TITLES_PER_NODE],
        depth=0,
        term_counts=dict(merged.most_common(STORED_TERM_COUNTS)),
    )
    return [root, *nodes]


def expand(node: SearchNode, all_nodes: list[SearchNode]) -> list[SearchNode]:
    return [n for n in all_nodes if n.parent_id == node.id]
