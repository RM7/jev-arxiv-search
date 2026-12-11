from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from arxiv_walker.config import Settings
from arxiv_walker.decision.base import DecisionError
from arxiv_walker.extract.jobs import RunControl
from arxiv_walker.screen import (
    DEFAULT_RULE,
    INCLUDED,
    QUESTIONS,
    classify,
    materialize,
    review_rows,
    run_screen,
    screen_summary,
)
from arxiv_walker.searches import SearchEntry, SearchesFileError, load_searches
from arxiv_walker.store.schema import connect, create_schema

# paper_id, title; the fake Jev answers from keywords in the title.
PAPERS = [
    ("pmid:1", "Resting EEG alpha power in depression"),
    ("pmid:2", "P300 amplitude in schizophrenia"),
    ("pmid:3", "Sleep spindles in insomnia"),
    ("pmid:4", "P300 and resting EEG alpha power in ADHD"),
    ("pmid:5", "Cardiac outcomes after surgery"),
    ("pmid:6", "Theta power in epilepsy patients"),
]


class KeywordJev:
    def __init__(self, fail_after: int | None = None) -> None:
        self.calls = 0
        self.fail_after = fail_after

    async def decide(self, state: Any, questions: dict[str, dict]) -> dict[str, Any]:
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise DecisionError("HTTP 503")
        answers = {}
        for key, q in questions.items():
            title = q["instructions"].split("Title:")[1].split("Abstract:")[0]
            question = key.rsplit("_", 1)[0]
            yes = {
                "eeg_marker": "Cardiac" not in title,
                "erp_main": "P300" in title,
                "sleep_main": "Sleep" in title,
                "other_measures": "power" in title,
                "excluded_type": False,
                "neuro_only": "epilepsy" in title,
                "is_review": False,
            }[question]
            answers[key] = {"type": "noul", "noul": 0.9 if yes else 0.1}
        return answers


def _entry(**rule: Any) -> SearchEntry:
    return SearchEntry(name="eeg_jev", source="jev", query="", enabled=True,
                       from_collections=["src_a", "src_b"], rule=rule)


@pytest.fixture
def con(tmp_path: Path):
    con = connect(str(tmp_path / "walker.duckdb"))
    create_schema(con)
    for i, (pid, title) in enumerate(PAPERS):
        con.execute(
            "INSERT INTO papers (paper_id, source, title, abstract, has_abstract, is_preprint, "
            "submitted_at) VALUES (?, 'pubmed', ?, 'An abstract.', true, false, ?)",
            [pid, title, datetime(2022, 1, 1)],
        )
        # Papers in both source collections are screened once.
        con.execute("INSERT INTO collection_members VALUES ('src_a', ?)", [pid])
        if i % 2:
            con.execute("INSERT INTO collection_members VALUES ('src_b', ?)", [pid])
    yield con
    con.close()


def _members(con) -> set[str]:
    return {r[0] for r in con.execute(
        "SELECT paper_id FROM collection_members WHERE collection_id = 'eeg_jev'").fetchall()}


def test_classify_keeps_mixed_and_uncertain_papers() -> None:
    rule = dict(DEFAULT_RULE)
    base = {q: 0.1 for q in QUESTIONS} | {"eeg_marker": 0.9}
    assert classify(base, rule) == INCLUDED
    assert classify(base | {"erp_main": 0.9}, rule) == "ERP only"
    assert classify(base | {"erp_main": 0.9, "other_measures": 0.6}, rule) == INCLUDED
    # Exclusions need high certainty, inclusion only a low probability.
    assert classify(base | {"erp_main": 0.6}, rule) == INCLUDED
    assert classify(base | {"eeg_marker": 0.35}, rule) == INCLUDED
    assert classify(base | {"eeg_marker": 0.2}, rule) == "no EEG marker"
    assert classify(base | {"neuro_only": 0.9}, rule) == INCLUDED
    assert classify(base | {"neuro_only": 0.9}, rule | {"exclude_neuro_only": True}) \
        == "neurological only"


def test_screen_builds_collection(con, tmp_path: Path) -> None:
    engine = KeywordJev()
    control = RunControl(tmp_path / "work")
    result = run_screen(con, engine, _entry(), "jev", control, echo=lambda s: None)
    assert result.screened == 6 and not result.paused

    assert materialize(con, _entry(), Settings()) == 3
    assert _members(con) == {"pmid:1", "pmid:4", "pmid:6"}
    assert con.execute(
        "SELECT source, kind FROM collections WHERE collection_id = 'eeg_jev'"
    ).fetchone() == ("jev", "screen")
    assert con.execute(
        "SELECT COUNT(*) FROM tree_nodes WHERE collection_id = 'eeg_jev'").fetchone()[0] > 0

    summary = screen_summary(con, _entry())
    assert summary["outcomes"] == {INCLUDED: 3, "ERP only": 1, "sleep only": 1,
                                   "no EEG marker": 1}
    assert summary["included_flagged"]["neuro_only"] == 1

    # A changed rule is applied without asking Jev again.
    calls = engine.calls
    assert materialize(con, _entry(exclude_neuro_only=True), Settings()) == 2
    assert engine.calls == calls
    assert "pmid:6" not in _members(con)

    rows = review_rows(con, _entry(), per_group=1)
    assert {r["group"] for r in rows} == {"ERP only", "sleep only", "no EEG marker"}


def test_entry_reuses_answers_of_another_screen(con, tmp_path: Path) -> None:
    engine = KeywordJev()
    run_screen(con, engine, _entry(), "jev", RunControl(tmp_path / "work"), echo=lambda s: None)
    materialize(con, _entry(), Settings())
    calls = engine.calls
    strict = SearchEntry(name="eeg_jev_strict", source="jev", query="", enabled=True,
                         from_collections=["src_a", "src_b"], answers_from="eeg_jev",
                         rule={"exclude_neuro_only": True})
    assert materialize(con, strict, Settings()) == 2
    assert engine.calls == calls
    # The original collection is unchanged.
    assert _members(con) == {"pmid:1", "pmid:4", "pmid:6"}


def test_screen_limit_is_cumulative_and_resumes(con, tmp_path: Path) -> None:
    control = RunControl(tmp_path / "work")
    engine = KeywordJev()
    run_screen(con, engine, _entry(), "jev", control, limit=2, parallel=1,
               echo=lambda s: None)
    assert screen_summary(con, _entry())["screened"] == 2
    result = run_screen(con, engine, _entry(), "jev", control, limit=4, parallel=1,
                        echo=lambda s: None)
    assert result.screened == 2 and result.total_screened == 4
    result = run_screen(con, engine, _entry(), "jev", control, echo=lambda s: None)
    assert result.screened == 2 and result.total_screened == 6


def test_jev_errors_and_stop_pause_the_run(con, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("arxiv_walker.screen.CHUNK_SIZE", 2)
    control = RunControl(tmp_path / "work")
    result = run_screen(con, KeywordJev(fail_after=1), _entry(), "jev", control, parallel=1,
                        echo=lambda s: None)
    assert result.paused.startswith("Jev error") and result.total_screened == 2

    control.request_stop()
    result = run_screen(con, KeywordJev(), _entry(), "jev", control, echo=lambda s: None)
    assert result.paused == "stopped by user" and result.screened == 0
    control.clear_stop()
    result = run_screen(con, KeywordJev(), _entry(), "jev", control, echo=lambda s: None)
    assert result.total_screened == 6


def test_searches_file_accepts_jev_entries(tmp_path: Path) -> None:
    path = tmp_path / "s.yaml"
    path.write_text(
        "searches:\n"
        "  - name: eeg_jev\n    source: jev\n    from: [a, b]\n"
        "    rule: {exclude_min: 0.8}\n"
    )
    (entry,) = load_searches(str(path))
    assert entry.from_collections == ["a", "b"] and entry.rule == {"exclude_min": 0.8}

    path.write_text("searches:\n  - name: eeg_jev\n    source: jev\n")
    with pytest.raises(SearchesFileError):
        load_searches(str(path))
