from __future__ import annotations

from datetime import datetime

import pytest
from conftest import make_arxiv_db

from arxiv_walker.config import Settings
from arxiv_walker.decision.mock import MockDecisionEngine
from arxiv_walker.index.fts import QueryHits, build_fts_index
from arxiv_walker.index.taxonomy import build_collection_subtree, load_tree
from arxiv_walker.ingest.collections import (
    collection_stats,
    drop_collection,
    import_collection,
    prune_orphans,
)
from arxiv_walker.search.walker import Walker
from arxiv_walker.sources.base import SourceRecord
from arxiv_walker.store.schema import connect

ARXIV_PAPERS = [
    ("2301.00001", "Deep learning on EEG signals for seizure detection",
     "We train a CNN on scalp EEG.", "eess.SP", datetime(2023, 1, 5)),
    ("2302.00002", "Graph neural networks for molecules",
     "GNNs for molecular property prediction.", "cs.LG", datetime(2023, 2, 1)),
]


def pubmed(pmid: str, title: str, **kw) -> SourceRecord:
    return SourceRecord(source="pubmed", title=title, pmid=pmid,
                        abstract=kw.pop("abstract", f"Abstract of {title}."), **kw)


@pytest.fixture
def db_path(tmp_path: pytest.TempPathFactory) -> str:
    return make_arxiv_db(
        str(tmp_path / "walker.duckdb"),
        ARXIV_PAPERS,
        [(aid, cat) for aid, _t, _a, cat, _d in ARXIV_PAPERS],
    )


@pytest.fixture
def con(db_path: str):
    c = connect(db_path)
    yield c
    c.close()


def members(con, cid: str) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT paper_id FROM collection_members WHERE collection_id = ? ORDER BY 1", [cid]
    ).fetchall()]


class TestImport:
    def test_new_papers_are_stored(self, con) -> None:
        stats = import_collection(con, "eeg_pm", "pubmed", "EEG", [
            pubmed("1", "Resting-state EEG biomarkers of dementia",
                   doi="10.1/a", published=datetime(2024, 3, 1)),
            pubmed("2", "Spectral EEG markers in depression", abstract=""),
        ])
        assert (stats.hits, stats.papers, stats.new_papers, stats.duplicates) == (2, 2, 2, 0)
        assert stats.no_abstract == 1
        assert members(con, "eeg_pm") == ["pmid:1", "pmid:2"]
        row = con.execute(
            "SELECT source, doi, has_abstract, is_preprint FROM papers WHERE paper_id = 'pmid:1'"
        ).fetchone()
        assert row == ("pubmed", "10.1/a", True, False)
        assert con.execute("SELECT COUNT(*) FROM fetch_log WHERE collection_id = 'eeg_pm'"
                           ).fetchone()[0] == 1

    def test_same_pmid_across_sources_is_one_paper(self, con) -> None:
        import_collection(con, "eeg_pm", "pubmed", "q", [pubmed("1", "EEG biomarkers of dementia")])
        stats = import_collection(con, "eeg_epmc", "europepmc", "q", [
            SourceRecord(source="europepmc", title="EEG biomarkers of dementia", pmid="1",
                         pmcid="PMC7"),
        ])
        assert stats.duplicates == 1 and stats.new_papers == 0
        assert members(con, "eeg_epmc") == ["pmid:1"]
        assert con.execute("SELECT pmcid FROM papers WHERE paper_id = 'pmid:1'"
                           ).fetchone()[0] == "PMC7"

    def test_doi_match_against_arxiv_prefers_published_version(self, con) -> None:
        con.execute("UPDATE papers SET doi = '10.9/seizure' WHERE paper_id = 'arxiv:2301.00001'")
        con.execute("INSERT INTO paper_identifiers VALUES "
                    "('arxiv:2301.00001', 'doi', '10.9/seizure')")
        stats = import_collection(con, "eeg_pm", "pubmed", "q", [
            pubmed("9", "Deep learning on scalp EEG for seizure detection (journal version)",
                   doi="10.9/SEIZURE", journal="Epilepsia",
                   abstract="Published abstract."),
        ])
        assert stats.duplicates == 1
        assert members(con, "eeg_pm") == ["arxiv:2301.00001"]
        title, journal, abstract, pmid, preprint = con.execute(
            "SELECT title, journal_ref, abstract, pmid, is_preprint FROM papers "
            "WHERE paper_id = 'arxiv:2301.00001'"
        ).fetchone()
        assert title.endswith("(journal version)")
        assert (journal, abstract, pmid, preprint) == (
            "Epilepsia", "Published abstract.", "9", False
        )

    def test_title_match_within_year(self, con) -> None:
        stats = import_collection(con, "c", "pubmed", "q", [
            pubmed("5", "Deep Learning on EEG Signals for Seizure Detection!",
                   published=datetime(2024, 6, 1)),
        ])
        assert stats.duplicates == 1
        assert members(con, "c") == ["arxiv:2301.00001"]

    def test_title_match_rejected_when_years_far_apart(self, con) -> None:
        stats = import_collection(con, "c", "pubmed", "q", [
            pubmed("5", "Deep Learning on EEG Signals for Seizure Detection",
                   published=datetime(2010, 1, 1)),
        ])
        assert stats.duplicates == 0
        assert members(con, "c") == ["pmid:5"]

    def test_short_titles_never_match(self, con) -> None:
        import_collection(con, "a", "pubmed", "q", [pubmed("1", "Editorial")])
        stats = import_collection(con, "b", "pubmed", "q", [pubmed("2", "Editorial")])
        assert stats.duplicates == 0

    def test_duplicates_within_one_import(self, con) -> None:
        stats = import_collection(con, "epmc", "europepmc", "q", [
            SourceRecord(source="europepmc", title="EEG biomarkers of dementia in older adults",
                         native_id="ppr-PPR1", doi="10.1101/x", is_preprint=True,
                         abstract="Preprint abstract.", published=datetime(2023, 1, 1)),
            SourceRecord(source="europepmc", title="EEG biomarkers of dementia in older adults",
                         pmid="77", doi="10.5/y", journal="Brain",
                         abstract="Published abstract.", published=datetime(2023, 9, 1)),
        ])
        assert (stats.papers, stats.new_papers, stats.duplicates) == (1, 1, 1)
        row = con.execute(
            "SELECT paper_id, pmid, journal_ref, abstract, is_preprint FROM papers "
            "WHERE source = 'europepmc'"
        ).fetchone()
        assert row == ("europepmc:ppr-PPR1", "77", "Brain", "Published abstract.", False)

    def test_refetch_replaces_members(self, con) -> None:
        import_collection(con, "c", "pubmed", "q1", [pubmed("1", "First paper about EEG"),
                                                     pubmed("2", "Second paper about EEG")])
        import_collection(con, "c", "pubmed", "q2", [pubmed("2", "Second paper about EEG")])
        assert members(con, "c") == ["pmid:2"]
        assert con.execute("SELECT query FROM collections WHERE collection_id = 'c'"
                           ).fetchone()[0] == "q2"
        assert con.execute("SELECT COUNT(*) FROM fetch_log WHERE collection_id = 'c'"
                           ).fetchone()[0] == 2

    def test_stats_and_prune(self, con) -> None:
        import_collection(con, "a", "pubmed", "q", [pubmed("1", "Shared EEG paper title"),
                                                    pubmed("2", "Only in A about EEG")])
        import_collection(con, "b", "pubmed", "q", [pubmed("1", "Shared EEG paper title")])
        stats = collection_stats(con)
        assert (stats["a"]["papers"], stats["a"]["unique"], stats["a"]["duplicates"]) == (2, 1, 1)
        assert stats["arxiv"]["unique"] == 2

        drop_collection(con, "a")
        assert prune_orphans(con) == 1
        assert con.execute("SELECT COUNT(*) FROM papers WHERE paper_id = 'pmid:2'"
                           ).fetchone()[0] == 0


class TestCollectionsInSearch:
    def _import_eeg(self, con) -> None:
        import_collection(con, "eeg_pm", "pubmed", "q", [
            pubmed("1", "Resting-state EEG biomarkers of Alzheimer dementia",
                   published=datetime(2025, 3, 1)),
            pubmed("2", "Quantitative EEG markers in depression", published=datetime(2015, 1, 1)),
        ])
        build_fts_index(con)
        build_collection_subtree(con, "eeg_pm", Settings())

    def test_subtree_has_year_buckets(self, con) -> None:
        self._import_eeg(con)
        node_map = {n.id: n for n in load_tree(con)}
        assert node_map["collection:eeg_pm"].count == 2
        assert node_map["eeg_pm/older"].count == 1
        assert node_map["root"].count == 4

    def test_switching_collections_needs_no_rebuild(self, con) -> None:
        self._import_eeg(con)
        assert QueryHits(con, "alzheimer dementia", ["eeg_pm"]).count == 1
        assert QueryHits(con, "alzheimer dementia", ["arxiv"]).count == 0
        assert {n.collection_id for n in load_tree(con, ["arxiv"])[1:]} == {"arxiv"}

    @pytest.mark.asyncio
    async def test_walker_finds_pubmed_paper(self, db_path: str) -> None:
        c = connect(db_path)
        try:
            self._import_eeg(c)
        finally:
            c.close()
        settings = Settings()
        settings.search.candidate_cutoff = 0
        walker = Walker(db_path, settings, MockDecisionEngine(), ["arxiv", "eeg_pm"])
        try:
            result = await walker.search("EEG biomarkers Alzheimer")
        finally:
            walker.close()
        assert result.final_papers[0]["paper_id"] == "pmid:1"
