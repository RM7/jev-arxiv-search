"""Tables, job state and pause handling of the extraction pipeline.

Every step result is written as soon as it exists, so a run can stop at any
point (Ctrl+C, `extract pause`, exhausted Claude quota) and continue later.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

from arxiv_walker.ingest.normalize import normalize_doi, title_key

STEPS = ("triage", "access", "claude", "jev_fields")

EXTRACT_DDL = [
    """
    CREATE TABLE IF NOT EXISTS extract_jobs (
        paper_id VARCHAR,
        step VARCHAR,
        status VARCHAR,          -- pending / done / error
        attempts INTEGER,
        message VARCHAR,
        updated_at TIMESTAMP,
        PRIMARY KEY (paper_id, step)
    )
    """,
    # One row per analyzed paper; `selected` marks papers that go through all steps.
    """
    CREATE TABLE IF NOT EXISTS extract_papers (
        paper_id VARCHAR PRIMARY KEY,
        sample_rank BIGINT,
        duplicate_of VARCHAR,
        relevant_p DOUBLE,
        is_review_p DOUBLE,
        selected BOOLEAN DEFAULT false,
        fulltext_access VARCHAR,
        access_url VARCHAR,
        oa_pdf_url VARCHAR,
        analysis_basis VARCHAR,
        covariates VARCHAR,
        covariates_checked_p DOUBLE,
        paradigm VARCHAR,
        paradigm_conf DOUBLE,
        extraction_version VARCHAR,
        verified VARCHAR DEFAULT 'no',
        notes VARCHAR DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS extract_findings (
        paper_id VARCHAR,
        finding_idx INTEGER,
        biomarker VARCHAR,
        aliases VARCHAR,
        calculation VARCHAR,
        biomarker_property VARCHAR,
        use_case VARCHAR,
        effect_size_performance VARCHAR,
        physiological_interpretation VARCHAR,
        physiological_interpretation_provenance VARCHAR,
        higher_order_physiological_process VARCHAR,
        cognitive_process VARCHAR,
        cognitive_process_provenance VARCHAR,
        higher_order_cognitive_process VARCHAR,
        associated_symptoms VARCHAR,
        associated_symptoms_provenance VARCHAR,
        evidence_quote VARCHAR,
        claude_confidence VARCHAR,
        signal_domain VARCHAR,
        signal_domain_conf DOUBLE,
        condition_category VARCHAR,
        condition_conf DOUBLE,
        biomarker_role VARCHAR,
        roles_json VARCHAR,
        direction VARCHAR,
        direction_conf DOUBLE,
        extraction_version VARCHAR,
        verified VARCHAR DEFAULT 'no',
        notes VARCHAR DEFAULT '',
        PRIMARY KEY (paper_id, finding_idx)
    )
    """,
    # Earlier extractions of a paper, e.g. from the abstract before a PDF was added.
    """
    CREATE TABLE IF NOT EXISTS extract_findings_history AS
    SELECT *, CAST(NULL AS TIMESTAMP) AS replaced_at FROM extract_findings WHERE false
    """,
    """
    CREATE TABLE IF NOT EXISTS extract_pdfs (
        path VARCHAR PRIMARY KEY,
        mtime DOUBLE,
        doi VARCHAR,
        paper_id VARCHAR
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS extract_vocabulary (
        canonical_name VARCHAR PRIMARY KEY,
        aliases VARCHAR,
        signal_domain VARCHAR,
        n_papers INTEGER,
        projects VARCHAR DEFAULT '',
        notes VARCHAR DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS extract_alias_map (
        name VARCHAR PRIMARY KEY,
        canonical_name VARCHAR
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS extract_process_hierarchy (
        process_type VARCHAR,        -- cognitive / physiological
        process VARCHAR,
        higher_order_process VARCHAR,
        PRIMARY KEY (process_type, process)
    )
    """,
    "CREATE TABLE IF NOT EXISTS extract_projects (project VARCHAR PRIMARY KEY)",
]


def create_extract_schema(con: duckdb.DuckDBPyConnection) -> None:
    for ddl in EXTRACT_DDL:
        con.execute(ddl)


def set_status(
    con: duckdb.DuckDBPyConnection, paper_id: str, step: str, status: str, message: str = ""
) -> None:
    con.execute(
        """
        INSERT INTO extract_jobs VALUES (?, ?, ?, 1, ?, now())
        ON CONFLICT (paper_id, step) DO UPDATE SET
            status = excluded.status, message = excluded.message,
            attempts = extract_jobs.attempts + 1, updated_at = now()
        """,
        [paper_id, step, status, message],
    )


def done_steps(con: duckdb.DuckDBPyConnection, paper_id: str) -> set[str]:
    rows = con.execute(
        "SELECT step FROM extract_jobs WHERE paper_id = ? AND status = 'done'", [paper_id]
    ).fetchall()
    return {r[0] for r in rows}


def reset_steps(con: duckdb.DuckDBPyConnection, paper_id: str, steps: tuple[str, ...]) -> None:
    con.execute(
        "DELETE FROM extract_jobs WHERE paper_id = ? "
        f"AND step IN ({', '.join('?' * len(steps))})",
        [paper_id, *steps],
    )


def candidate_papers(con: duckdb.DuckDBPyConnection, collections: list[str]) -> list[dict]:
    """Distinct papers of the collections; each paper appears once whatever its sources."""
    placeholders = ", ".join("?" for _ in collections) or "NULL"
    rows = con.execute(
        f"""
        SELECT p.paper_id, p.doi, p.title, p.submitted_at, p.pmcid, p.is_preprint,
               p.has_abstract
        FROM papers p
        WHERE p.paper_id IN (
            SELECT DISTINCT paper_id FROM collection_members
            WHERE collection_id IN ({placeholders})
        )
        """,
        collections,
    ).fetchall()
    cols = ("paper_id", "doi", "title", "submitted_at", "pmcid", "is_preprint", "has_abstract")
    return [dict(zip(cols, r)) for r in rows]


def duplicate_groups(papers: list[dict]) -> dict[str, str]:
    """Map duplicate paper_id -> representative paper_id.

    Catches what the import dedup missed, e.g. differently written DOIs or the
    same title published twice. The representative is the paper with full text
    (PMCID), else the published (non-preprint) one, else the smallest id.
    """
    parent: dict[str, str] = {p["paper_id"]: p["paper_id"] for p in papers}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_key: dict[str, str] = {}
    for p in papers:
        keys = []
        doi = normalize_doi(p["doi"])
        if doi:
            keys.append("doi:" + doi)
        tk = title_key(p["title"])
        if len(tk) >= 20:
            year = p["submitted_at"].year if p["submitted_at"] else ""
            keys.append(f"title:{tk}:{year}")
        for key in keys:
            if key in by_key:
                a, b = find(by_key[key]), find(p["paper_id"])
                if a != b:
                    parent[b] = a
            else:
                by_key[key] = p["paper_id"]

    groups: dict[str, list[dict]] = {}
    for p in papers:
        groups.setdefault(find(p["paper_id"]), []).append(p)

    duplicates: dict[str, str] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        rep = min(
            members,
            key=lambda p: (not p["pmcid"], bool(p["is_preprint"]), not p["has_abstract"],
                           p["paper_id"]),
        )
        for p in members:
            if p["paper_id"] != rep["paper_id"]:
                duplicates[p["paper_id"]] = rep["paper_id"]
    return duplicates


class RunControl:
    """Stop file and progress file in the work directory.

    DuckDB allows only one writing process, so `extract pause` and `extract
    status` talk to a running `extract run` through these files instead of
    the database.
    """

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.stop_file = work_dir / "STOP"
        self.progress_file = work_dir / "progress.json"
        self.interrupted = False

    def request_stop(self) -> None:
        self.stop_file.write_text(datetime.now().isoformat())

    def clear_stop(self) -> None:
        self.stop_file.unlink(missing_ok=True)

    def should_stop(self) -> bool:
        return self.interrupted or self.stop_file.exists()

    def write_progress(self, **values: Any) -> None:
        values["updated_at"] = datetime.now().isoformat(timespec="seconds")
        tmp = self.progress_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(values, indent=2, default=str))
        tmp.replace(self.progress_file)

    def read_progress(self) -> dict[str, Any] | None:
        if not self.progress_file.exists():
            return None
        try:
            return json.loads(self.progress_file.read_text())
        except json.JSONDecodeError:
            return None
