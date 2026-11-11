from __future__ import annotations

import json
from datetime import datetime

import duckdb
import pyarrow.parquet as pq
import pytest

from arxiv_walker.ingest.kaggle_snapshot import (
    IngestReport,
    ingest_snapshot,
)
from arxiv_walker.ingest.normalize import (
    collapse_ws,
    normalize_arxiv_id,
    normalize_doi,
    normalize_record,
    parse_created,
    split_categories,
    title_key,
)

FAKE_RECORDS = [
    {
        "id": "0704.0001",
        "title": "  Calculation of prompt diphoton\n  cross sections  ",
        "abstract": "  A fully differential calculation\nin perturbative QCD is presented.\n",
        "categories": "hep-ph nucl-th",
        "versions": [
            {"version": "v1", "created": "Mon, 2 Apr 2007 19:18:42 GMT"},
            {"version": "v2", "created": "Tue, 24 Jul 2007 20:10:27 GMT"},
        ],
        "update_date": "2008-11-26",
        "doi": "10.1103/PhysRevD.76.013009",
        "journal-ref": "Phys.Rev.D76:013009,2007",
        "comments": "37 pages, 15 figures",
        "license": None,
        "authors": "C. Balázs, E. L. Berger",
        "authors_parsed": [
            ["Balázs", "C.", ""],
            ["Berger", "E. L.", ""],
        ],
    },
    {
        "id": "0704.0002",
        "title": "  Second paper title  ",
        "abstract": "  Second paper abstract.\n",
        "categories": "astro-ph",
        "versions": [
            {"version": "v1", "created": "Tue, 3 Apr 2007 10:00:00 GMT"},
        ],
        "update_date": "2007-04-03",
        "doi": "",
        "journal-ref": "",
        "comments": "",
        "license": "",
        "authors": "Jane Doe",
        "authors_parsed": None,
    },
    {
        "id": "0704.0003",
        "title": "  Third paper  ",
        "abstract": "  Third abstract.\n",
        "categories": "math.GT math.QA",
        "versions": [],
        "update_date": "2007-04-04",
        "doi": "",
        "journal-ref": "",
        "comments": "",
        "license": "",
        "authors": "John Smith",
        "authors_parsed": None,
    },
]


class TestNormalize:
    def test_collapse_ws(self) -> None:
        assert collapse_ws("  hello\n  world  ") == "hello world"
        assert collapse_ws(None) == ""
        assert collapse_ws("  ") == ""

    def test_split_categories(self) -> None:
        assert split_categories("hep-ph nucl-th") == ["hep-ph", "nucl-th"]
        assert split_categories(None) == []
        assert split_categories("") == []

    def test_parse_created(self) -> None:
        result = parse_created("Mon, 2 Apr 2007 19:18:42 GMT")
        assert result == datetime(2007, 4, 2, 19, 18, 42)
        assert parse_created("invalid") is None

    def test_normalize_doi(self) -> None:
        assert normalize_doi("https://doi.org/10.1103/PhysRevD.76") == "10.1103/physrevd.76"
        assert normalize_doi("doi: 10.1/ABC 10.2/def") == "10.1/abc"
        assert normalize_doi(None) == ""

    def test_normalize_arxiv_id(self) -> None:
        assert normalize_arxiv_id("arXiv:2401.00001v3") == "2401.00001"
        assert normalize_arxiv_id("math-ph/0310041") == "math-ph/0310041"

    def test_title_key(self) -> None:
        assert title_key("EEG Biomarkers: A Review!") == "eegbiomarkersareview"

    def test_normalize_record_valid(self) -> None:
        record = normalize_record(FAKE_RECORDS[0])
        assert record is not None
        assert record["paper_id"] == "arxiv:0704.0001"
        assert record["arxiv_id"] == "0704.0001"
        assert record["source"] == "arxiv"
        assert record["title"] == "Calculation of prompt diphoton cross sections"
        assert record["primary_category"] == "hep-ph"
        assert record["submitted_at"] == datetime(2007, 4, 2, 19, 18, 42)
        assert record["updated_at"] == "2008-11-26"
        assert record["doi"] == "10.1103/physrevd.76.013009"
        assert record["journal_ref"] == "Phys.Rev.D76:013009,2007"
        authors = json.loads(record["authors_json"])
        assert authors[0][0] == "Balázs"

    def test_normalize_record_no_versions(self) -> None:
        record = normalize_record(FAKE_RECORDS[2])
        assert record is not None
        assert record["submitted_at"] is None
        assert record["primary_category"] == "math.GT"

    def test_normalize_record_missing_id(self) -> None:
        assert normalize_record({"title": "x", "abstract": "y"}) is None

    def test_normalize_record_missing_title(self) -> None:
        assert normalize_record({"id": "x", "abstract": "y"}) is None

    def test_normalize_record_missing_abstract(self) -> None:
        assert normalize_record({"id": "x", "title": "y"}) is None


class TestIngestSnapshot:
    def _write_jsonl(self, path, records) -> None:
        with open(path, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    def test_ingest_snapshot(self, tmp_path: pytest.TempPathFactory) -> None:
        jsonl_path = tmp_path / "test.jsonl"
        self._write_jsonl(jsonl_path, FAKE_RECORDS)

        data_dir = str(tmp_path / "data")
        report = ingest_snapshot(
            jsonl_path=str(jsonl_path),
            data_dir=data_dir,
            batch_size=2,
            progress=False,
        )

        assert isinstance(report, IngestReport)
        assert report.papers_written == 3
        assert report.categories_written == 5  # hep-ph, nucl-th, astro-ph, math.GT, math.QA
        assert report.skipped == 0
        assert report.duplicates_dropped == 0

        parquet_path = tmp_path / "data" / "parquet" / "papers.parquet"
        table = pq.read_table(str(parquet_path))
        assert table.column("paper_id").to_pylist() == [
            "arxiv:0704.0001", "arxiv:0704.0002", "arxiv:0704.0003"
        ]

        db_path = tmp_path / "data" / "walker.duckdb"
        assert report.db_path == str(db_path)

        con = duckdb.connect(str(db_path))
        try:
            assert con.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 3
            assert con.execute("SELECT COUNT(*) FROM paper_categories").fetchone()[0] == 5
            assert con.execute(
                "SELECT paper_count, kind FROM collections WHERE collection_id = 'arxiv'"
            ).fetchone() == (3, "base")
            assert con.execute(
                "SELECT COUNT(*) FROM collection_members WHERE collection_id = 'arxiv'"
            ).fetchone()[0] == 3
            ids = con.execute(
                "SELECT id_type, value FROM paper_identifiers "
                "WHERE paper_id = 'arxiv:0704.0001' ORDER BY id_type"
            ).fetchall()
            assert ids == [
                ("arxiv", "0704.0001"),
                ("doi", "10.1103/physrevd.76.013009"),
                ("title_key", "calculationofpromptdiphotoncrosssections"),
            ]
            assert con.execute("SELECT COUNT(*) FROM fetch_log").fetchone()[0] == 1
        finally:
            con.close()

    def test_duplicate_ids_keep_latest(self, tmp_path: pytest.TempPathFactory) -> None:
        newer = {**FAKE_RECORDS[1], "title": "Updated title", "update_date": "2009-01-01"}
        jsonl_path = tmp_path / "dup.jsonl"
        self._write_jsonl(jsonl_path, [FAKE_RECORDS[1], newer])

        report = ingest_snapshot(str(jsonl_path), str(tmp_path / "data"), progress=False)
        assert report.duplicates_dropped == 1

        con = duckdb.connect(report.db_path)
        try:
            assert con.execute("SELECT title FROM papers").fetchall() == [("Updated title",)]
            assert con.execute("SELECT COUNT(*) FROM paper_categories").fetchone()[0] == 1
        finally:
            con.close()

    def test_reingest_keeps_other_collections(self, tmp_path: pytest.TempPathFactory) -> None:
        jsonl_path = tmp_path / "test.jsonl"
        self._write_jsonl(jsonl_path, FAKE_RECORDS)
        data_dir = str(tmp_path / "data")
        report = ingest_snapshot(str(jsonl_path), data_dir, progress=False)

        con = duckdb.connect(report.db_path)
        try:
            con.execute(
                "INSERT INTO papers (paper_id, source, title) VALUES ('pmid:1', 'pubmed', 'X')"
            )
            con.execute("INSERT INTO collection_members VALUES ('eeg', 'pmid:1')")
            con.execute("INSERT INTO collection_members VALUES ('eeg', 'arxiv:0704.0001')")
        finally:
            con.close()

        ingest_snapshot(str(jsonl_path), data_dir, progress=False)

        con = duckdb.connect(report.db_path)
        try:
            assert con.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 4
            assert con.execute(
                "SELECT COUNT(*) FROM collection_members WHERE collection_id = 'eeg'"
            ).fetchone()[0] == 2
            assert con.execute(
                "SELECT COUNT(*) FROM collection_members WHERE collection_id = 'arxiv'"
            ).fetchone()[0] == 3
        finally:
            con.close()
