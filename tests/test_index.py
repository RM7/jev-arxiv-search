from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from conftest import make_arxiv_db

from arxiv_walker.index.fts import QueryHits
from arxiv_walker.index.metadata import MetadataStore
from arxiv_walker.index.taxonomy import (
    SearchNode,
    build_collection_subtree,
    expand,
    group_of,
    load_tree,
    node_filters_to_sql,
)
from arxiv_walker.store.schema import connect

NOW = datetime.now()

PAPERS = [
    ("2401.0001", "Deep Learning for NLP",
     "We apply transformers to text classification.", "cs.CL", NOW - timedelta(days=30)),
    ("2401.0002", "Reinforcement Learning in Robotics",
     "A survey of RL methods for robotic control.", "cs.RO", NOW - timedelta(days=60)),
    ("2401.0003", "Graph Neural Networks",
     "GNNs for molecular property prediction.", "cs.LG", NOW - timedelta(days=1000)),
    ("2401.0004", "Algebraic Topology",
     "An introduction to homotopy theory.", "math.AT", NOW - timedelta(days=90)),
    ("2401.0005", "Combinatorial Designs",
     "New results in combinatorial design theory.", "math.CO", NOW - timedelta(days=3000)),
    ("2401.0006", "Quantum Error Correction",
     "Surface codes and fault tolerance.", "quant-ph", None),
]

CATEGORIES = [
    ("2401.0001", "cs.CL"),
    ("2401.0001", "cs.AI"),
    ("2401.0002", "cs.RO"),
    ("2401.0002", "cs.AI"),
    ("2401.0003", "cs.LG"),
    ("2401.0003", "cs.AI"),
    ("2401.0004", "math.AT"),
    ("2401.0005", "math.CO"),
    ("2401.0006", "quant-ph"),
]


@pytest.fixture
def db_path(tmp_path: pytest.TempPathFactory) -> str:
    return make_arxiv_db(str(tmp_path / "test.duckdb"), PAPERS, CATEGORIES)


@pytest.fixture
def con(db_path: str):
    c = connect(db_path, read_only=True)
    yield c
    c.close()


class TestGroupOf:
    def test_cs(self) -> None:
        assert group_of("cs.AI") == "cs"

    def test_math(self) -> None:
        assert group_of("math.CO") == "math"

    def test_hep_ph(self) -> None:
        assert group_of("hep-ph") == "physics"

    def test_quant_ph(self) -> None:
        assert group_of("quant-ph") == "physics"

    def test_legacy_archives(self) -> None:
        assert group_of("atom-ph") == "physics"
        assert group_of("alg-geom") == "math"
        assert group_of("bayes-an") == "stat"

    def test_unknown_prefix(self) -> None:
        assert group_of("bio.GN") == "bio"


class TestTree:
    def test_tree_structure(self, con) -> None:
        nodes = load_tree(con)
        node_map = {n.id: n for n in nodes}

        assert node_map["root"].depth == 0
        assert node_map["root"].count == 6

        col = node_map["collection:arxiv"]
        assert col.depth == 1
        assert col.parent_id == "root"
        assert col.count == 6

        assert node_map["arxiv/group:cs"].depth == 2
        assert node_map["arxiv/group:cs"].count == 3
        assert node_map["arxiv/group:math"].count == 2
        assert "arxiv/group:physics" in node_map

        assert node_map["arxiv/cat:cs.AI"].depth == 3
        assert node_map["arxiv/cat:cs.AI"].count == 3
        assert node_map["arxiv/cat:cs.LG"].count == 1

        assert node_map["arxiv/cat:cs.AI/recent"].depth == 4
        assert node_map["arxiv/cat:cs.AI/recent"].count == 2
        assert node_map["arxiv/cat:cs.AI/medium"].count == 1

    def test_empty_buckets_are_skipped(self, con) -> None:
        node_map = {n.id: n for n in load_tree(con)}
        assert "arxiv/cat:cs.AI/older" not in node_map
        # Undated papers land in the 'older' bucket.
        assert node_map["arxiv/cat:quant-ph/older"].count == 1

    def test_bucket_counts_match_filters(self, con) -> None:
        store = MetadataStore(con)
        for node in load_tree(con):
            assert store.count_for_filters(node.filters) == node.count, node.id

    def test_top_terms_and_titles(self, con) -> None:
        node_map = {n.id: n for n in load_tree(con)}
        root = node_map["root"]
        assert len(root.top_terms) > 0
        assert len(root.representative_titles) > 0
        assert "homotopy" in node_map["arxiv/cat:math.AT"].top_terms
        assert node_map["arxiv/cat:cs.AI"].representative_titles[0] == "Deep Learning for NLP"

    def test_rebuild_is_idempotent(self, db_path: str) -> None:
        from arxiv_walker.config import Settings

        c = connect(db_path)
        try:
            before = c.execute("SELECT COUNT(*) FROM tree_nodes").fetchone()[0]
            build_collection_subtree(c, "arxiv", Settings())
            after = c.execute("SELECT COUNT(*) FROM tree_nodes").fetchone()[0]
        finally:
            c.close()
        assert before == after

    def test_inactive_collection_is_not_loaded(self, con) -> None:
        nodes = load_tree(con, collections=[])
        assert [n.id for n in nodes] == ["root"]


class TestExpand:
    def test_expand_root(self, con) -> None:
        nodes = load_tree(con)
        children = expand(nodes[0], nodes)
        assert [n.id for n in children] == ["collection:arxiv"]

    def test_expand_category(self, con) -> None:
        nodes = load_tree(con)
        cat_node = next(n for n in nodes if n.id == "arxiv/cat:cs.AI")
        children = expand(cat_node, nodes)
        assert {n.id for n in children} == {"arxiv/cat:cs.AI/recent", "arxiv/cat:cs.AI/medium"}


class TestNodeFiltersToSql:
    def test_category(self) -> None:
        sql = node_filters_to_sql({"category": "cs.AI"})
        assert "category = 'cs.AI'" in sql

    def test_group(self) -> None:
        sql = node_filters_to_sql({"group": "cs"})
        assert "category = 'cs'" in sql
        assert "LIKE 'cs.%'" in sql

    def test_collection(self) -> None:
        sql = node_filters_to_sql({"collection": "arxiv"})
        assert "collection_id = 'arxiv'" in sql

    def test_quotes_are_escaped(self) -> None:
        sql = node_filters_to_sql({"collection": "it's"})
        assert "'it''s'" in sql

    def test_empty(self) -> None:
        assert node_filters_to_sql({}) == ""

    def test_dates(self) -> None:
        sql = node_filters_to_sql({"since": "2024-01-01 00:00:00"})
        assert "p.submitted_at >= TIMESTAMP '2024-01-01 00:00:00'" in sql
        sql = node_filters_to_sql({"before": "2020-01-01 00:00:00", "undated": True})
        assert "p.submitted_at IS NULL" in sql


class TestQueryHits:
    def test_top_returns_hits(self, con) -> None:
        hits = QueryHits(con, "deep learning transformer")
        node = SearchNode(id="cs.AI", parent_id=None, filters={"category": "cs.AI"})
        top = hits.top(node, top_k=10)
        assert top[0].paper_id == "arxiv:2401.0001"

    def test_node_filter_applies(self, con) -> None:
        hits = QueryHits(con, "homotopy")
        cs = SearchNode(id="cs", parent_id=None, filters={"group": "cs"})
        math = SearchNode(id="math", parent_id=None, filters={"group": "math"})
        assert hits.top(cs) == []
        assert [h.paper_id for h in hits.top(math)] == ["arxiv:2401.0004"]
        assert hits.best_score(math) > 0
        assert hits.best_score(cs) == 0.0

    def test_no_match(self, con) -> None:
        hits = QueryHits(con, "zzzzzzzzzzzzzzzzzzz")
        assert hits.count == 0

    def test_hit_filters_match_node_filters(self, con) -> None:
        # Both filter implementations must select the same hits for every node.
        hits = QueryHits(con, "learning theory homotopy codes networks robotics design")
        assert hits.count == 6
        for node in load_tree(con):
            fast = con.execute(
                f"SELECT COUNT(*) FROM query_hits h{hits._where(node)}"
            ).fetchone()[0]
            where = node_filters_to_sql(node.filters)
            slow = con.execute(
                "SELECT COUNT(*) FROM query_hits h JOIN papers p ON p.paper_id = h.paper_id"
                + (f" WHERE {where}" if where else "")
            ).fetchone()[0]
            assert fast == slow == node.count, node.id

    def test_inactive_collection_excluded(self, con) -> None:
        hits = QueryHits(con, "homotopy", collections=[])
        assert hits.count == 0


class TestMetadataStore:
    def test_get_paper(self, con) -> None:
        paper = MetadataStore(con).get_paper("arxiv:2401.0001")
        assert paper is not None
        assert paper["arxiv_id"] == "2401.0001"
        assert "Deep Learning" in paper["title"]

    def test_get_paper_not_found(self, con) -> None:
        assert MetadataStore(con).get_paper("arxiv:9999.9999") is None

    def test_get_papers_preserves_order(self, con) -> None:
        papers = MetadataStore(con).get_papers(["arxiv:2401.0003", "arxiv:2401.0001"])
        assert [p["paper_id"] for p in papers] == ["arxiv:2401.0003", "arxiv:2401.0001"]

    def test_count_for_filters(self, con) -> None:
        store = MetadataStore(con)
        assert store.count_for_filters({"category": "cs.AI"}) == 3
        assert store.count_for_filters({"group": "math"}) == 2
        assert store.count_for_filters({}) == 6

    def test_titles_for_filters(self, con) -> None:
        titles = MetadataStore(con).titles_for_filters({"category": "cs.AI"}, limit=2)
        assert titles == ["Deep Learning for NLP", "Reinforcement Learning in Robotics"]
