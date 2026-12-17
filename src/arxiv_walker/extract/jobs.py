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

# analysis_basis of a paper without full text; the abstract alone is never analyzed.
NO_FULLTEXT = "no full text (not analyzed)"

EXTRACT_DDL = [
    """
    CREATE TABLE IF NOT EXISTS extract_jobs (
        paper_id VARCHAR,
        step VARCHAR,
        status VARCHAR,          -- pending / done / error / waiting (for the fallback)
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
    # Whether the evidence quote was found in the text (then it is the exact passage).
    "ALTER TABLE extract_findings ADD COLUMN IF NOT EXISTS quote_in_text VARCHAR",
    "ALTER TABLE extract_findings_history ADD COLUMN IF NOT EXISTS quote_in_text VARCHAR",
    # "yes" if the quote's sentence cites other work: a finding of a cited study.
    "ALTER TABLE extract_findings ADD COLUMN IF NOT EXISTS cites_other_work VARCHAR",
    "ALTER TABLE extract_findings_history ADD COLUMN IF NOT EXISTS cites_other_work VARCHAR",
    "ALTER TABLE extract_findings ADD COLUMN IF NOT EXISTS without_result VARCHAR",
    "ALTER TABLE extract_findings_history ADD COLUMN IF NOT EXISTS without_result VARCHAR",
    # One band or ERP component and one region per finding (prompt v3).
    *(f"ALTER TABLE {t} ADD COLUMN IF NOT EXISTS {c} VARCHAR"
      for t in ("extract_findings", "extract_findings_history")
      for c in ("band_or_component", "region", "condition", "computed_on")),
    # Length of the text the extraction model got (title, abstract, full text).
    "ALTER TABLE extract_papers ADD COLUMN IF NOT EXISTS text_chars BIGINT",
    "ALTER TABLE extract_papers ADD COLUMN IF NOT EXISTS found_biomarkers VARCHAR",
    # Why the fallback model (Claude) extracts the paper: how the Ollama model failed on it.
    "ALTER TABLE extract_papers ADD COLUMN IF NOT EXISTS fallback_reason VARCHAR",
    # Cost of the run per paper and step: Claude tokens and limit utilization, Jev requests.
    """
    CREATE TABLE IF NOT EXISTS extract_usage (
        logged_at TIMESTAMP,
        paper_id VARCHAR,
        step VARCHAR,            -- jev_triage / access / claude / jev_fields / vocabulary
        papers INTEGER,
        wall_ms BIGINT,
        model VARCHAR,
        claude_calls INTEGER,
        input_tokens BIGINT,
        cache_creation_tokens BIGINT,
        cache_read_tokens BIGINT,
        output_tokens BIGINT,
        cost_usd DOUBLE,
        five_hour_util DOUBLE,
        five_hour_resets BIGINT,
        seven_day_util DOUBLE,
        seven_day_resets BIGINT,
        jev_calls INTEGER,
        jev_questions INTEGER
    )
    """,
    # Full texts downloaded ahead by `fulltext fetch` (files in the data directory).
    """
    CREATE TABLE IF NOT EXISTS paper_fulltext (
        paper_id VARCHAR PRIMARY KEY,
        source VARCHAR,          -- pmc_xml / oa_pdf
        status VARCHAR,          -- ok / failed
        text_chars BIGINT,       -- length of the text the extraction model gets
        message VARCHAR,
        fetched_at TIMESTAMP
    )
    """,
    # Full-text access per paper, from `fulltext check` or the extraction step.
    """
    CREATE TABLE IF NOT EXISTS paper_access (
        paper_id VARCHAR PRIMARY KEY,
        route VARCHAR,           -- pmc_xml / oa_pdf / oa_landing_only / none
        status VARCHAR,          -- open access / licensed ... / no access / unknown
        url VARCHAR,
        pdf_url VARCHAR,
        issns VARCHAR,
        checked_at TIMESTAMP
    )
    """,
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


def log_usage(
    con: duckdb.DuckDBPyConnection,
    paper_id: str | None,
    step: str,
    wall_sec: float,
    claude_calls: list[dict[str, Any]] | None = None,
    jev: tuple[int, int] = (0, 0),
    papers: int = 1,
) -> None:
    calls = claude_calls or []
    total = {k: sum(c.get(k) or 0 for c in calls) for k in (
        "input_tokens", "cache_creation_tokens", "cache_read_tokens", "output_tokens",
        "cost_usd")}
    # Utilization after the step: the last call that reported it.
    limits = next((c for c in reversed(calls) if c.get("five_hour_util") is not None), {})
    con.execute(
        "INSERT INTO extract_usage VALUES "
        "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [datetime.now().replace(microsecond=0), paper_id, step, papers, int(wall_sec * 1000),
         calls[-1]["model"] if calls else None, len(calls), total["input_tokens"],
         total["cache_creation_tokens"], total["cache_read_tokens"], total["output_tokens"],
         total["cost_usd"], limits.get("five_hour_util"), limits.get("five_hour_resets"),
         limits.get("seven_day_util"), limits.get("seven_day_resets"), jev[0], jev[1]],
    )


def usage_summary(con: duckdb.DuckDBPyConnection, total_papers: int) -> dict[str, Any]:
    """Averages per extracted paper and the extrapolation to `total_papers` candidates."""
    def one(sql: str, params: list[Any] | None = None) -> tuple:
        return con.execute(sql, params or []).fetchone()

    triaged, selected = one(
        "SELECT COUNT(*) FILTER (WHERE relevant_p IS NOT NULL), COUNT(*) FILTER (WHERE selected) "
        "FROM extract_papers")
    claude = one(
        "SELECT COUNT(DISTINCT paper_id), SUM(wall_ms), SUM(claude_calls), SUM(input_tokens), "
        "SUM(cache_creation_tokens), SUM(cache_read_tokens), SUM(output_tokens), SUM(cost_usd) "
        "FROM extract_usage WHERE step = 'claude'")
    papers = claude[0] or 0
    steps = dict(con.execute(
        "SELECT step, SUM(wall_ms) FROM extract_usage GROUP BY 1").fetchall())
    jev = dict((r[0], (r[1], r[2])) for r in con.execute(
        "SELECT step, SUM(jev_calls), SUM(jev_questions) FROM extract_usage "
        "WHERE step IN ('jev_triage', 'jev_fields') GROUP BY 1").fetchall())

    # Limit utilization: increase between consecutive Claude calls of the same window.
    rows = con.execute(
        "SELECT five_hour_util, five_hour_resets, seven_day_util, seven_day_resets "
        "FROM extract_usage WHERE step = 'claude' AND five_hour_util IS NOT NULL "
        "ORDER BY logged_at").fetchall()
    util: dict[str, float | None] = {}
    for name, col in (("five_hour", 0), ("seven_day", 2)):
        delta, n = 0.0, 0
        for prev, cur in zip(rows, rows[1:]):
            if prev[col + 1] == cur[col + 1]:
                delta += max(0.0, cur[col] - prev[col])
                n += 1
        util[name] = delta / n if n else None
        util[f"{name}_now"] = rows[-1][col] if rows else None

    per = (lambda v: (v or 0) / papers) if papers else (lambda v: 0.0)
    pass_rate = selected / triaged if triaged else 1.0
    remaining_candidates = max(0, total_papers - triaged)
    remaining = papers and (selected - papers) + remaining_candidates * pass_rate
    # Seconds per selected paper, triage spread over the selected papers.
    sec_per_paper = sum(per(steps.get(s)) for s in ("access", "claude", "jev_fields")) / 1000
    sec_per_paper += ((steps.get("jev_triage") or 0) / 1000 / selected) if selected else 0
    jev_per_paper = {
        "fields": per(jev.get("jev_fields", (0, 0))[0]),
        "triage": (jev.get("jev_triage", (0, 0))[0] / selected) if selected else 0.0,
    }

    hours_unlimited = remaining * sec_per_paper / 3600
    rate = 3600 / sec_per_paper if sec_per_paper else 0.0  # papers per hour
    limited = rate
    if util["five_hour"]:
        limited = min(limited, (1 / util["five_hour"]) / 5)
    if util["seven_day"]:
        limited = min(limited, (1 / util["seven_day"]) / 168)
    return {
        "triaged": triaged, "selected": selected, "pass_rate": pass_rate, "extracted": papers,
        "total_candidates": total_papers, "remaining_papers": remaining,
        "sec_per_paper": sec_per_paper,
        "sec_per_step": {s: per(steps.get(s)) / 1000 for s in ("access", "claude", "jev_fields")},
        "claude_calls_per_paper": per(claude[2]),
        "tokens_per_paper": {
            "input": per(claude[3]), "cache_creation": per(claude[4]),
            "cache_read": per(claude[5]), "output": per(claude[6]),
        },
        "cost_usd_per_paper": per(claude[7]),
        "jev_calls_per_paper": jev_per_paper,
        "jev_questions": {k: v[1] for k, v in jev.items()},
        "jev_calls": {k: v[0] for k, v in jev.items()},
        "util_per_paper": {"five_hour": util["five_hour"], "seven_day": util["seven_day"]},
        "util_now": {"five_hour": util["five_hour_now"], "seven_day": util["seven_day_now"]},
        "papers_per_hour": rate,
        "papers_per_hour_with_limits": limited,
        "hours_without_limits": hours_unlimited,
        "hours_with_limits": remaining / limited if limited else None,
    }


def _bar(done: int, total: int, width: int = 30) -> str:
    share = done / total if total else 0.0
    filled = round(share * width)
    return f"[{'#' * filled}{'.' * (width - filled)}] {done:,}/{total:,} ({share:.0%})"


def _duration(hours: float) -> str:
    if hours < 1:
        return f"{hours * 60:.0f} min"
    return f"{hours:.1f} h" if hours < 48 else f"{hours / 24:.1f} days"


def _since(stamp: str | None, now: datetime) -> float | None:
    """Hours since an ISO time stamp."""
    if not stamp:
        return None
    return (now - datetime.fromisoformat(stamp)).total_seconds() / 3600


def progress_lines(title: str, data: dict[str, Any] | None, done: int, total: int,
                   done_at_start: int, now: datetime | None = None,
                   extra: str = "") -> list[str]:
    """Bar, rate, time left and whether the run still writes progress."""
    if data is None:
        return [f"{title}: not started"]
    now = now or datetime.now()
    lines = [f"{title}: {_bar(done, total)}" + (f"  {extra}" if extra else "")]
    age = _since(data.get("updated_at"), now)
    if data.get("running"):
        state = "running" if age is None or age < 0.25 else (
            f"no update for {_duration(age)}: stopped or stuck?")
    else:
        state = "paused: " + data["paused"] if data.get("paused") else "finished"
    hours = _since(data.get("started_at"), now)
    rate = ""
    if data.get("running") and hours and done > done_at_start:
        per_hour = (done - done_at_start) / hours
        rate = f", {per_hour:,.1f}/h, about {_duration((total - done) / per_hour)} left"
    lines.append(f"  {state}{rate} (updated {data.get('updated_at', '-')})")
    return lines

