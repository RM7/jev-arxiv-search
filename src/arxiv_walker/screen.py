"""Jev screening: a collection selected by Jev from the papers of other collections.

Every paper is screened, so nothing is pruned as in the search tree. All
probabilities are stored; the inclusion rule is applied afterwards and can be
changed without asking Jev again.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import duckdb

from arxiv_walker.decision.base import DecisionEngine, DecisionError
from arxiv_walker.extract.access import RETRIEVABLE
from arxiv_walker.extract.jobs import RunControl
from arxiv_walker.index.taxonomy import build_collection_subtree
from arxiv_walker.ingest.collections import drop_collection
from arxiv_walker.searches import SearchEntry

QUESTION_VERSION = "v1"
QUESTIONS = {
    "eeg_marker": (
        "Does this paper report a quantitative measure computed from scalp EEG that is "
        "related to a mental disorder, symptoms, emotion, cognition, regulation, brain states "
        "or neural dynamics, in patients or healthy people?"
    ),
    "erp_main": (
        "Is the paper's main EEG analysis event-related potentials, i.e. averaged time-locked "
        "waveform components such as P300, N200, N400, MMN, ERN, LPP or N170 (amplitudes or "
        "latencies)?"
    ),
    "sleep_main": (
        "Is the EEG mainly recorded during sleep, or are sleep measures (sleep stages, "
        "spindles, slow waves, REM, sleep architecture) the main EEG measures?"
    ),
    "other_measures": (
        "Besides ERPs or sleep measures, does the paper also analyse other EEG measures such "
        "as resting or task spectral power, oscillations, time-frequency, connectivity, "
        "network, complexity, microstates or aperiodic activity?"
    ),
    "excluded_type": "Is the EEG intracranial or invasive, or is the study in animals only?",
    "neuro_only": (
        "Is the study population only patients with a neurological disease (e.g. epilepsy, "
        "stroke, dementia, Parkinson's disease, disorders of consciousness, anaesthesia) "
        "without a psychiatric or healthy-control focus?"
    ),
    "is_review": "Is this paper a review, systematic review or meta-analysis?",
}
DEFAULT_RULE: dict[str, Any] = {
    "eeg_marker_min": 0.3,
    "exclude_min": 0.7,
    "other_measures_min": 0.5,
    "exclude_neuro_only": False,
    "exclude_reviews": False,
    # true: only papers whose full text can be fetched automatically (`fulltext check`).
    "require_open_access": False,
}
INCLUDED = "included"
# Papers per Jev call; each paper adds len(QUESTIONS) questions.
CHUNK_SIZE = 10

SCREEN_DDL = """
CREATE TABLE IF NOT EXISTS screen_results (
    screen_name VARCHAR,
    paper_id VARCHAR,
    question VARCHAR,
    p DOUBLE,
    model VARCHAR,
    question_version VARCHAR,
    screened_at TIMESTAMP,
    PRIMARY KEY (screen_name, paper_id, question)
)
"""


def create_screen_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(SCREEN_DDL)


def answers_of(entry: SearchEntry) -> str:
    """Screen name under which the Jev answers of an entry are stored."""
    return entry.answers_from or entry.name


def rule_of(entry: SearchEntry) -> dict[str, Any]:
    unknown = set(entry.rule) - set(DEFAULT_RULE)
    if unknown:
        raise ValueError(f"{entry.name}: unknown rule keys {', '.join(sorted(unknown))}")
    return {**DEFAULT_RULE, **entry.rule}


def classify(p: dict[str, float], rule: dict[str, Any], route: str | None = None) -> str:
    """'included' or the reason for exclusion (the first rule that applies).

    `route` is the full-text route from `fulltext check` (None: not checked).
    """
    high = rule["exclude_min"]
    if p.get("eeg_marker", 0.0) < rule["eeg_marker_min"]:
        return "no EEG marker"
    if p.get("excluded_type", 0.0) >= high:
        return "invasive or animal"
    mixed = p.get("other_measures", 0.0) >= rule["other_measures_min"]
    if p.get("erp_main", 0.0) >= high and not mixed:
        return "ERP only"
    if p.get("sleep_main", 0.0) >= high and not mixed:
        return "sleep only"
    if rule["exclude_neuro_only"] and p.get("neuro_only", 0.0) >= high:
        return "neurological only"
    if rule["exclude_reviews"] and p.get("is_review", 0.0) >= high:
        return "review"
    if rule["require_open_access"]:
        if route is None:
            return "access not checked"
        if route not in RETRIEVABLE:
            return "no open-access full text"
    return INCLUDED


def access_routes(con: duckdb.DuckDBPyConnection) -> dict[str, str]:
    exists = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'paper_access'"
    ).fetchone()[0]
    if not exists:
        return {}
    return dict(con.execute("SELECT paper_id, route FROM paper_access").fetchall())


def _rank(paper_id: str, seed: int) -> str:
    return hashlib.sha1(f"{seed}:{paper_id}".encode()).hexdigest()


def source_papers(con: duckdb.DuckDBPyConnection, entry: SearchEntry) -> list[str]:
    marks = ", ".join("?" for _ in entry.from_collections)
    return [r[0] for r in con.execute(
        f"SELECT DISTINCT paper_id FROM collection_members WHERE collection_id IN ({marks})",
        entry.from_collections,
    ).fetchall()]


def screened_probs(
    con: duckdb.DuckDBPyConnection, name: str
) -> dict[str, dict[str, float]]:
    probs: dict[str, dict[str, float]] = {}
    exists = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'screen_results'"
    ).fetchone()[0]
    if not exists:
        return probs
    for pid, question, p in con.execute(
        "SELECT paper_id, question, p FROM screen_results WHERE screen_name = ?", [name]
    ).fetchall():
        probs.setdefault(pid, {})[question] = p
    return probs


def _questions(papers: list[dict[str, Any]]) -> dict[str, dict]:
    questions: dict[str, dict] = {}
    for i, paper in enumerate(papers):
        abstract = paper.get("abstract") or "(no abstract available)"
        text = f"Title: {paper.get('title', '')}. Abstract: {abstract}"
        for key, question in QUESTIONS.items():
            questions[f"{key}_{i}"] = {"type": "noul", "instructions": f"{question} {text}"}
    return questions


async def screen_chunk(
    engine: DecisionEngine, papers: list[dict[str, Any]]
) -> list[dict[str, float]]:
    answers = await engine.decide(state={"task": "screening"}, questions=_questions(papers))
    result = []
    for i in range(len(papers)):
        row = {}
        for key in QUESTIONS:
            a = answers.get(f"{key}_{i}")
            row[key] = float(a.get("noul", 0.0)) if isinstance(a, dict) else 0.0
        result.append(row)
    return result


@dataclass
class ScreenResult:
    screened: int = 0
    total_screened: int = 0
    total_papers: int = 0
    paused: str = ""


def run_screen(
    con: duckdb.DuckDBPyConnection,
    engine: DecisionEngine,
    entry: SearchEntry,
    model: str,
    control: RunControl,
    limit: int = 0,
    seed: int = 1,
    parallel: int = 4,
    echo: Callable[[str], None] = print,
) -> ScreenResult:
    """Screen papers in a fixed random order until `limit` are screened in total (0 = all).

    Results are stored after every batch, so a stopped run continues where it ended.
    """
    create_screen_schema(con)
    all_ids = source_papers(con, entry)
    done = set(screened_probs(con, answers_of(entry)))
    target = len(all_ids) if limit <= 0 else min(limit, len(all_ids))
    order = sorted(all_ids, key=lambda pid: _rank(pid, seed))
    # `limit` counts all screened papers, also those of earlier runs.
    todo = [pid for pid in order if pid not in done][: max(0, target - len(done))]
    result = ScreenResult(total_screened=len(done), total_papers=len(all_ids))

    batch = CHUNK_SIZE * parallel
    for start in range(0, len(todo), batch):
        if control.should_stop():
            result.paused = "stopped by user"
            break
        ids = todo[start : start + batch]
        marks = ", ".join("?" for _ in ids)
        rows = con.execute(
            f"SELECT paper_id, title, abstract FROM papers WHERE paper_id IN ({marks})", ids
        ).fetchall()
        papers = [{"paper_id": r[0], "title": r[1], "abstract": r[2]} for r in rows]
        chunks = [papers[i : i + CHUNK_SIZE] for i in range(0, len(papers), CHUNK_SIZE)]

        async def run_chunks(chunks: list[list[dict[str, Any]]] = chunks) -> list[Any]:
            return await asyncio.gather(
                *(screen_chunk(engine, c) for c in chunks), return_exceptions=True
            )

        outcomes = asyncio.run(run_chunks())
        now = datetime.now().replace(microsecond=0)
        values = []
        errors = []
        for chunk, outcome in zip(chunks, outcomes):
            if isinstance(outcome, BaseException):
                errors.append(outcome)
                continue
            for paper, probs in zip(chunk, outcome):
                values.extend(
                    (answers_of(entry), paper["paper_id"], q, p, model, QUESTION_VERSION, now)
                    for q, p in probs.items()
                )
                result.screened += 1
        if values:
            con.executemany(
                "INSERT OR REPLACE INTO screen_results VALUES (?, ?, ?, ?, ?, ?, ?)", values
            )
        result.total_screened = len(done) + result.screened
        control.write_progress(
            screen=entry.name, screened=result.total_screened, target=target,
            total=len(all_ids),
        )
        echo(f"  screened {result.total_screened}/{target}")
        if errors:
            first = errors[0]
            if not isinstance(first, DecisionError):
                raise first
            result.paused = f"Jev error: {first}"
            break
    if result.paused:
        control.write_progress(
            screen=entry.name, screened=result.total_screened, target=target,
            total=len(all_ids), paused=result.paused,
        )
    return result


def outcomes_of(
    con: duckdb.DuckDBPyConnection, entry: SearchEntry
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Probabilities and outcome per screened paper under the entry's rule."""
    rule = rule_of(entry)
    probs = screened_probs(con, answers_of(entry))
    routes = access_routes(con) if rule["require_open_access"] else {}
    return probs, {pid: classify(p, rule, routes.get(pid)) for pid, p in probs.items()}


def screen_summary(
    con: duckdb.DuckDBPyConnection, entry: SearchEntry
) -> dict[str, Any]:
    """Counts per outcome, borderline papers and the extrapolation to all papers."""
    rule = rule_of(entry)
    probs, outcome = outcomes_of(con, entry)
    total = len(source_papers(con, entry))
    outcomes = Counter(outcome.values())
    included = [pid for pid, o in outcome.items() if o == INCLUDED]
    borderline = sum(1 for pid in included if probs[pid].get("eeg_marker", 0.0)
                     < rule["exclude_min"])
    flagged = {
        key: sum(1 for pid in included if probs[pid].get(key, 0.0) >= rule["exclude_min"])
        for key in ("neuro_only", "is_review")
    }
    # Papers the extraction triage judged relevant in the pilot, by screening outcome.
    pilot: dict[str, int] = {}
    has_pilot = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'extract_papers'"
    ).fetchone()[0]
    if has_pilot:
        for (pid,) in con.execute(
            "SELECT paper_id FROM extract_papers WHERE relevant_p >= 0.5"
        ).fetchall():
            key = outcome.get(pid, "not screened yet")
            pilot[key] = pilot.get(key, 0) + 1
    return {
        "pilot_relevant": pilot,
        "screened": len(probs),
        "total": total,
        "outcomes": dict(outcomes),
        "included": len(included),
        "borderline": borderline,
        "included_flagged": flagged,
        "extrapolated": round(len(included) / len(probs) * total) if probs else None,
        "rule": rule,
    }


def materialize(
    con: duckdb.DuckDBPyConnection, entry: SearchEntry, settings: Any
) -> int:
    """Store the included papers as collection `entry.name`; returns its size."""
    create_screen_schema(con)
    rule = rule_of(entry)
    probs, outcome = outcomes_of(con, entry)
    members = sorted(pid for pid, o in outcome.items() if o == INCLUDED)
    query = json.dumps({
        "from": entry.from_collections, "questions": QUESTION_VERSION, "rule": rule,
    })
    now = datetime.now().replace(microsecond=0)
    con.execute("BEGIN")
    try:
        drop_collection(con, entry.name)
        if members:
            con.executemany(
                "INSERT INTO collection_members VALUES (?, ?)",
                [(entry.name, pid) for pid in members],
            )
        no_abstract = con.execute(
            "SELECT COUNT(*) FROM papers WHERE NOT has_abstract AND paper_id IN "
            "(SELECT paper_id FROM collection_members WHERE collection_id = ?)",
            [entry.name],
        ).fetchone()[0]
        con.execute(
            "INSERT INTO collections VALUES (?, 'jev', ?, 'screen', ?, ?)",
            [entry.name, query, len(members), now],
        )
        con.execute(
            "INSERT INTO fetch_log VALUES (?, 'jev', ?, ?, ?, 0, 0, ?)",
            [entry.name, query, now, len(probs), no_abstract],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    if members:
        build_collection_subtree(con, entry.name, settings)
    return len(members)


def review_rows(
    con: duckdb.DuckDBPyConnection, entry: SearchEntry, per_group: int = 30, seed: int = 1
) -> list[dict[str, Any]]:
    """Random papers per exclusion reason plus borderline inclusions, for checking by hand."""
    rule = rule_of(entry)
    probs, outcomes = outcomes_of(con, entry)
    groups: dict[str, list[str]] = {}
    for pid, p in probs.items():
        outcome = outcomes[pid]
        if outcome == INCLUDED:
            if p.get("eeg_marker", 0.0) >= rule["exclude_min"]:
                continue
            outcome = "included (borderline)"
        groups.setdefault(outcome, []).append(pid)
    picked = {
        pid: group
        for group, ids in groups.items()
        for pid in sorted(ids, key=lambda x: _rank(x, seed))[:per_group]
    }
    if not picked:
        return []
    marks = ", ".join("?" for _ in picked)
    meta = {r[0]: r[1:] for r in con.execute(
        f"SELECT paper_id, title, abstract, doi FROM papers WHERE paper_id IN ({marks})",
        list(picked),
    ).fetchall()}
    rows = []
    for pid, group in sorted(picked.items(), key=lambda x: (x[1], x[0])):
        title, abstract, doi = meta.get(pid, ("", "", ""))
        rows.append({
            "group": group, "paper_id": pid, "doi": doi or "", "title": title,
            **{q: round(probs[pid].get(q, 0.0), 3) for q in QUESTIONS},
            "abstract": abstract or "", "correct": "", "notes": "",
        })
    return rows
