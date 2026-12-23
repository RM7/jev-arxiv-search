from __future__ import annotations

import base64
import json
import stat
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from openpyxl import load_workbook

from arxiv_walker.config import Settings
from arxiv_walker.extract import fulltext
from arxiv_walker.extract.access import AccessChecker, parse_jop_states
from arxiv_walker.extract.backup import BackupError, BackupTarget
from arxiv_walker.extract.claude_cli import (
    ClaudeCLI,
    ClaudeOutputError,
    ClaudeUnavailableError,
    UsageLimitError,
)
from arxiv_walker.extract.compare import (
    export_compare,
    match_findings,
    quote_in_text,
    run_compare,
)
from arxiv_walker.extract.export import collect, export_xlsx, import_xlsx
from arxiv_walker.extract.jobs import (
    RunControl,
    create_extract_schema,
    duplicate_groups,
    reset_steps,
    usage_summary,
)
from arxiv_walker.extract.ollama_backend import ContextTooSmallError, OllamaBackend
from arxiv_walker.extract.pipeline import NO_FULLTEXT, ExtractionPipeline, run_pipeline
from arxiv_walker.extract.schema import PaperExtraction, json_schema
from arxiv_walker.extract.vocabulary import (
    HierarchyResult,
    NameMapping,
    ProcessMapping,
    VocabularyResult,
    build_all,
    build_vocabulary,
    canonical_variants,
    check_vocabulary,
    misassigned,
    names_text,
    similar_canonical,
    similar_examples,
)
from arxiv_walker.store.schema import connect, create_schema

EXTRACTION = {
    "covariates": ["age", "sex", "medication"],
    "found_biomarkers": ["frontal alpha asymmetry"],
    "biomarkers": [
        {
            "band_or_component": "alpha",
            "region": "frontal",
            "condition": "eyes-closed rest",
            "computed_on": "-",
            "biomarker": "frontal alpha asymmetry",
            "aliases": ["FAA"],
            "calculation": "ln(right alpha power) - ln(left alpha power)",
            "biomarker_property": "",
            "use_case": "Distinguishes depressed patients from controls.",
            "effect_size_performance": "d = 0.5",
            "physiological_interpretation": "reduced left frontal activation",
            "physiological_interpretation_provenance": "stated in paper",
            "higher_order_physiological_process": "cortical arousal regulation",
            "cognitive_process": "approach motivation",
            "cognitive_process_provenance": "inferred",
            "higher_order_cognitive_process": "positive valence processing",
            "associated_symptoms": ["anhedonia"],
            "associated_symptoms_provenance": "stated in paper",
            "evidence_quote": "Frontal alpha asymmetry was reduced in depression.",
            "confidence": "high",
        }
    ],
}

# Stand-in for `claude -p`: behaviour is set by a mode file, every call is logged.
FAKE_CLAUDE = """#!{python}
import json, sys, pathlib
here = pathlib.Path({here!r})
sys.stdin.read()
with open(here / "calls.log", "a") as f:
    f.write("call\\n")
mode = (here / "mode").read_text().strip()
if mode == "limit":
    print(json.dumps({{"type": "result", "subtype": "success", "is_error": True,
        "api_error_status": 429,
        "result": "Claude AI usage limit reached|1764003600"}}))
    sys.exit(1)
if mode == "invalid":
    print(json.dumps({{"type": "result", "subtype": "success", "is_error": False,
        "result": "no json", "structured_output": {{"covariates": "wrong"}}}}))
    sys.exit(0)
n = sum(1 for _ in open(here / "calls.log"))
# Every call uses 2 % of the 5-hour window and 0.5 % of the week.
print(json.dumps({{"type": "rate_limit_event", "rate_limit_info": {{"unifiedWindows": {{
    "five_hour": {{"utilization": 0.02 * n, "resetsAt": 1796217600}},
    "seven_day": {{"utilization": 0.005 * n, "resetsAt": 1796515200}}}}}}}}))
print(json.dumps({{"type": "result", "subtype": "success", "is_error": False,
    "result": "", "total_cost_usd": 0.05, "duration_ms": 1000,
    "usage": {{"input_tokens": 10, "cache_creation_input_tokens": 3000,
              "cache_read_input_tokens": 600, "output_tokens": 800}},
    "structured_output": json.loads((here / "output.json").read_text())}}))
"""


class FakeJev:
    """Relevant if 'EEG' is in the title; first category for every choice."""

    def __init__(self) -> None:
        self.calls = 0

    async def decide(self, state: Any, questions: dict[str, dict]) -> dict[str, Any]:
        self.calls += 1
        answers: dict[str, Any] = {}
        for key, q in questions.items():
            if q["type"] == "choice":
                first = next(iter(q["criteria"]))
                answers[key] = {"type": "choice", "choice": first,
                                "probabilities": {first: 0.9}, "confidence": 0.9}
            elif key.startswith("relevant_"):
                title = q["instructions"].split("Title:")[1].split("Abstract:")[0]
                relevant = "EEG" in title
                answers[key] = {"type": "noul", "noul": 0.95 if relevant else 0.05}
            else:
                answers[key] = {"type": "noul", "noul": 0.2 if key.startswith("review") else 0.8}
        return answers


def _no_network() -> AccessChecker:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    return AccessChecker({"FHHN": "licensed HHN"}, _transport=httpx.MockTransport(handler),
                         _sleep=lambda s: None)


# The real text lookup, before the `env` fixture replaces it.
TEXT_FOR = ExtractionPipeline._text_for


PAPERS = [
    # paper_id, doi, title
    ("pmid:1", "10.1000/AAA", "Frontal EEG asymmetry in major depression"),
    ("pmid:2", "10.1000/bbb", "Resting EEG power in schizophrenia patients"),
    ("pmid:3", "10.1000/ccc", "Cardiac outcomes after bypass surgery in older adults"),
    ("pmid:4", "10.1000/aaa", "Frontal EEG asymmetry in major depression (reprint)"),
    ("pmid:5", "10.1000/eee", "EEG microstates in adolescent anxiety disorders"),
]


@pytest.fixture
def env(tmp_path: Path, monkeypatch) -> dict[str, Any]:
    # Without a full text a paper is not analyzed; the test papers get one.
    monkeypatch.setattr(ExtractionPipeline, "_text_for", lambda self, paper, row: (
        f"# {paper['title']}\n\n# Full text\nAn article.", "fulltext (PMC XML)"))
    db = str(tmp_path / "walker.duckdb")
    con = connect(db)
    create_schema(con)
    for pid, doi, title in PAPERS:
        con.execute(
            "INSERT INTO papers (paper_id, source, pmid, pmcid, doi, title, abstract, "
            "has_abstract, is_preprint, submitted_at, journal_ref, authors_json) "
            "VALUES (?, 'pubmed', ?, '', ?, ?, 'An abstract.', true, false, ?, 'J', ?)",
            [pid, pid[5:], doi, title, datetime(2022, 1, 1), json.dumps(["Ann Smith", "Bo Li"])],
        )
        con.execute("INSERT INTO collection_members VALUES ('eeg_biomarker_pubmed', ?)", [pid])

    fake_dir = tmp_path / "fake_claude"
    fake_dir.mkdir()
    script = fake_dir / "claude"
    script.write_text(FAKE_CLAUDE.format(python=sys.executable, here=str(fake_dir)))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    (fake_dir / "mode").write_text("ok")
    (fake_dir / "output.json").write_text(json.dumps(EXTRACTION))

    control = RunControl(tmp_path / "extract_work")
    claude = ClaudeCLI(control.work_dir, claude_bin=str(script))
    engine = FakeJev()

    def pipeline() -> ExtractionPipeline:
        return ExtractionPipeline(con, Settings(), engine, claude, _no_network(), control,
                                  tmp_path, echo=lambda s: None)

    yield {"con": con, "pipeline": pipeline, "fake": fake_dir, "control": control,
           "tmp": tmp_path, "engine": engine}
    con.close()


def _calls(fake: Path) -> int:
    log = fake / "calls.log"
    return len(log.read_text().splitlines()) if log.exists() else 0


def test_duplicate_groups_keep_one_paper() -> None:
    papers = [
        {"paper_id": "pmid:1", "doi": "10.1/AAA", "title": "A long enough title for matching",
         "submitted_at": None, "pmcid": "", "is_preprint": False, "has_abstract": True},
        {"paper_id": "pmid:4", "doi": "10.1/aaa", "title": "Other", "submitted_at": None,
         "pmcid": "PMC9", "is_preprint": False, "has_abstract": True},
        {"paper_id": "pmid:7", "doi": "", "title": "A long enough title for matching",
         "submitted_at": None, "pmcid": "", "is_preprint": True, "has_abstract": True},
    ]
    # One group of three; the paper with full text (PMCID) is analyzed.
    assert duplicate_groups(papers) == {"pmid:1": "pmid:4", "pmid:7": "pmid:4"}


def test_run_extracts_relevant_papers_once(env: dict[str, Any]) -> None:
    result = run_pipeline(env["pipeline"](), limit=10, seed=1)
    con = env["con"]

    assert not result.paused and not result.errors
    selected = {r[0] for r in con.execute(
        "SELECT paper_id FROM extract_papers WHERE selected").fetchall()}
    # pmid:3 is not about EEG, pmid:4 duplicates pmid:1 (same DOI) and is skipped.
    assert selected == {"pmid:1", "pmid:2", "pmid:5"}
    dup = con.execute("SELECT duplicate_of FROM extract_papers WHERE paper_id = 'pmid:4'")
    assert dup.fetchone()[0] == "pmid:1"
    assert _calls(env["fake"]) == 3

    row = con.execute(
        "SELECT calculation, signal_domain, condition_category, direction, biomarker_role "
        "FROM extract_findings WHERE paper_id = 'pmid:1'"
    ).fetchone()
    assert row == ("ln(right alpha power) - ln(left alpha power)", "spectral", "depression",
                   "increased", "diagnostic; prognostic; treatment response; monitoring; "
                   "risk-endophenotype; state marker")
    paper = con.execute(
        "SELECT covariates, paradigm, analysis_basis, verified, fulltext_access "
        "FROM extract_papers WHERE paper_id = 'pmid:1'"
    ).fetchone()
    assert paper == ("age; sex; medication", "resting eyes closed", "fulltext (PMC XML)", "no",
                     "unknown")

    # A second run has nothing left to do.
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    assert _calls(env["fake"]) == 3


def test_limit_counts_relevant_papers(env: dict[str, Any]) -> None:
    result = run_pipeline(env["pipeline"](), limit=2, seed=1)
    assert result.selected == 2
    assert _calls(env["fake"]) == 2


def test_usage_limit_pauses_and_resume_continues(env: dict[str, Any]) -> None:
    (env["fake"] / "mode").write_text("limit")
    result = run_pipeline(env["pipeline"](), limit=10, seed=1)
    assert "usage limit" in result.paused.lower()
    assert result.reset == datetime.fromtimestamp(1764003600).strftime("%Y-%m-%d %H:%M")
    con = env["con"]
    # Nothing is marked as failed; the paper stays pending.
    errors = con.execute("SELECT COUNT(*) FROM extract_jobs WHERE status = 'error'")
    assert errors.fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM extract_findings").fetchone()[0] == 0
    assert env["control"].read_progress()["paused"] == result.paused

    (env["fake"] / "mode").write_text("ok")
    result = run_pipeline(env["pipeline"](), limit=10, seed=1)
    assert not result.paused and result.completed == 3
    assert con.execute(
        "SELECT COUNT(*) FROM extract_jobs WHERE step = 'claude' AND status = 'done'"
    ).fetchone()[0] == 3


def test_invalid_output_is_retried_then_error(env: dict[str, Any]) -> None:
    (env["fake"] / "mode").write_text("invalid")
    result = run_pipeline(env["pipeline"](), limit=1, seed=1)
    assert len(result.errors) == 1 and not result.paused
    assert _calls(env["fake"]) == 2  # first attempt + one retry
    msg = env["con"].execute(
        "SELECT message FROM extract_jobs WHERE step = 'claude' AND status = 'error'"
    ).fetchone()[0]
    assert "invalid output" in msg

    (env["fake"] / "mode").write_text("ok")
    result = run_pipeline(env["pipeline"](), limit=1, seed=1)
    assert result.completed == 0  # failed papers wait for --retry-errors
    result = run_pipeline(env["pipeline"](), limit=1, seed=1, retry_errors=True)
    assert result.completed == 1


def test_stop_file_pauses_before_next_paper(env: dict[str, Any]) -> None:
    env["control"].request_stop()
    result = run_pipeline(env["pipeline"](), limit=10, seed=1)
    assert result.paused == "paused by user"
    assert _calls(env["fake"]) == 0


def test_export_import_roundtrip(env: dict[str, Any]) -> None:
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    con = env["con"]
    con.execute("INSERT INTO extract_vocabulary (canonical_name, n_papers) "
                "VALUES ('frontal alpha asymmetry', 3)")
    path = env["tmp"] / "out.xlsx"
    counts = export_xlsx(con, path)
    assert counts["Biomarkers"] == 3 and counts["Papers"] == 3

    wb = load_workbook(path)
    papers = wb["Papers"]
    header = [c.value for c in papers[1]]
    row1 = next(r for r in papers.iter_rows(min_row=2) if r[0].value == "pmid:1")
    assert row1[header.index("first_author")].value == "Smith et al."
    assert row1[header.index("duplicates")].value == "pmid:4"
    assert row1[header.index("verified")].value == "no"
    row1[header.index("verified")].value = "yes"
    row1[header.index("notes")].value = "checked"
    vocab = wb["Vocabulary"]
    vh = [c.value for c in vocab[1]]
    vocab.cell(row=2, column=vh.index("projects") + 1, value="ProjectA; ProjectB")
    wb["Projects"].append(["ProjectA"])
    wb["Projects"].append(["ProjectB"])
    wb.save(path)

    counts = import_xlsx(con, path)
    assert counts["Papers"] == 3 and counts["Projects"] == 2
    assert con.execute(
        "SELECT verified, notes FROM extract_papers WHERE paper_id = 'pmid:1'"
    ).fetchone() == ("yes", "checked")
    assert con.execute("SELECT projects FROM extract_vocabulary").fetchone()[0] == \
        "ProjectA; ProjectB"

    # Manual columns survive a re-extraction of the paper.
    con.execute("DELETE FROM extract_jobs WHERE paper_id = 'pmid:1' AND step = 'claude'")
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    assert con.execute(
        "SELECT verified FROM extract_papers WHERE paper_id = 'pmid:1'").fetchone()[0] == "yes"
    assert con.execute(
        "SELECT COUNT(*) FROM extract_findings_history WHERE paper_id = 'pmid:1'"
    ).fetchone()[0] == 1


class StubVocabularyClaude:
    """Maps every name to a fixed canonical name / higher-order process."""

    def __init__(self) -> None:
        self.calls = 0

    def ask(self, system_prompt: str, user_text: str, model_cls: Any, schema: Any) -> Any:
        self.calls += 1
        names = [line[2:].split(" (")[0] for line in user_text.splitlines()
                 if line.startswith("- ")]
        if model_cls is VocabularyResult:
            return VocabularyResult(mappings=[
                NameMapping(name=n, canonical_name="frontal alpha asymmetry (FAA)")
                for n in names])
        return HierarchyResult(mappings=[
            ProcessMapping(process=n, higher_order_process="agreed process") for n in names])


def test_export_contains_vocabulary_and_hierarchy(env: dict[str, Any]) -> None:
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    con = env["con"]
    claude = StubVocabularyClaude()
    assert build_all(con, claude) == (1, 2)
    path = env["tmp"] / "out.xlsx"
    export_xlsx(con, path)

    wb = load_workbook(path)
    ws = wb["Biomarkers"]
    header = [c.value for c in ws[1]]
    row = [c.value for c in ws[2]]
    assert row[header.index("canonical_name")] == "frontal alpha asymmetry (FAA)"
    # The extraction's own suggestion stays; the unified one is next to it.
    assert row[header.index("higher_order_cognitive_process")] == "positive valence processing"
    assert row[header.index("higher_order_cognitive_process_unified")] == "agreed process"
    assert row[header.index("higher_order_physiological_process")] == \
        "cortical arousal regulation"
    assert row[header.index("higher_order_physiological_process_unified")] == "agreed process"
    vocab = wb["Vocabulary"]
    vh = [c.value for c in vocab[1]]
    assert vocab.cell(row=2, column=vh.index("n_papers") + 1).value == 3
    assert wb["Process hierarchy"].max_row == 3

    # A second export only sends new names to Claude.
    calls = claude.calls
    assert build_all(con, claude) == (0, 0)
    assert claude.calls == calls


def test_similar_examples_take_the_closest_names_in_turn() -> None:
    known = {"frontal alpha asymmetry index": "frontal alpha asymmetry",
             "FAA score": "frontal alpha asymmetry",
             "relative alpha power": "relative alpha power",
             "theta/beta ratio": "theta/beta ratio",
             "P300 latency": "P300 latency"}
    ex = similar_examples(["alpha asymmetry", "theta beta ratio (TBR)"], known, limit=3)
    # Each name's closest first, then the next closest; unrelated names never.
    assert ex == [("frontal alpha asymmetry index", "frontal alpha asymmetry"),
                  ("theta/beta ratio", "theta/beta ratio"),
                  ("relative alpha power", "relative alpha power")]
    # A name of the batch is never its own example.
    assert ("P300 latency", "P300 latency") not in similar_examples(["P300 latency"], known)


def test_only_similar_canonical_names_are_sent(env: dict[str, Any]) -> None:
    con = env["con"]
    create_extract_schema(con)
    for name, canon in (("FAA index", "frontal alpha asymmetry"),
                        ("TBR", "theta/beta ratio"),
                        ("P3b latency", "P300 latency")):
        con.execute("INSERT INTO extract_alias_map VALUES (?, ?)", [name, canon])
        con.execute("INSERT INTO extract_vocabulary (canonical_name) VALUES (?) "
                    "ON CONFLICT DO NOTHING", [canon])
    variants = canonical_variants(con)
    # A name and its alias both count, as do the names already mapped to a canonical name.
    assert similar_canonical(variants, {"alpha asymmetry": [], "theta beta": ["TBR"]},
                             k=1) == ["frontal alpha asymmetry", "theta/beta ratio"]
    assert similar_canonical(variants, {"P3b peak latency": []}, k=1) == ["P300 latency"]
    # Candidates are shown with the names mapped to them, to tell abbreviations apart.
    assert "P300 latency (also: P3b latency)" in names_text({"P3 latency": []}, variants, {})


def test_answer_written_next_to_another_name_is_not_mapped() -> None:
    variants = {"NT amplitude": {"NT amplitude"},
                "total number of state transitions": {"total number of state transitions"},
                "ERD": {"ERD"}, "alpha power": {"alpha power"},
                "parietal alpha-band power": {"parietal alpha-band power"}}
    assert misassigned("total number of state transitions", "NT amplitude", variants)
    assert not misassigned("NT amplitude", "NT amplitude", variants)
    # Merging into a name of the same batch is what the rule asks for.
    assert not misassigned("parietal alpha-band power", "alpha power", variants)
    # An expanded abbreviation shares nothing with the name but fits no other name either.
    assert not misassigned("ERD", "event-related desynchronization", variants)


class RecordingVocabularyModel(StubVocabularyClaude):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.texts: list[str] = []
        self.fail = fail

    def ask(self, system_prompt: str, user_text: str, model_cls: Any, schema: Any) -> Any:
        self.texts.append(user_text)
        if self.fail:
            raise ClaudeOutputError("invalid output", "{")
        return super().ask(system_prompt, user_text, model_cls, schema)


def test_answer_with_a_copied_suggestion_is_still_matched(env: dict[str, Any]) -> None:
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    con = env["con"]

    class CopiesSuggestion(StubVocabularyClaude):
        def ask(self, system_prompt: str, user_text: str, model_cls: Any, schema: Any) -> Any:
            lines = [line[2:] for line in user_text.splitlines() if line.startswith("- ")]
            if model_cls is VocabularyResult:
                return VocabularyResult(mappings=[
                    NameMapping(name=n.upper(), canonical_name="FAA") for n in lines])
            return HierarchyResult(mappings=[
                ProcessMapping(process=n, higher_order_process="agreed") for n in lines])

    build_all(con, CopiesSuggestion())
    assert con.execute("SELECT COUNT(*) FROM extract_alias_map").fetchone()[0] == 1
    assert con.execute("SELECT COUNT(*) FROM extract_process_hierarchy").fetchone()[0] == 2


def test_new_names_get_stored_mappings_as_examples(env: dict[str, Any]) -> None:
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    con = env["con"]
    con.execute("INSERT INTO extract_alias_map VALUES ('frontal alpha asymmetry index', 'FAA')")
    model = RecordingVocabularyModel()
    assert build_vocabulary(con, model, batch_size=40) == 1
    assert "Earlier mappings:\nfrontal alpha asymmetry index -> FAA" in model.texts[0]


def test_failed_batch_is_skipped_and_sent_again(env: dict[str, Any]) -> None:
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    con = env["con"]
    warnings: list[str] = []
    assert build_all(con, RecordingVocabularyModel(fail=True), warn=warnings.append) == (1, 2)
    assert len(warnings) == 3
    assert con.execute("SELECT COUNT(*) FROM extract_alias_map").fetchone()[0] == 0
    # The next run sends the same names again.
    assert build_all(con, StubVocabularyClaude()) == (1, 2)


def test_check_vocabulary_compares_without_writing(env: dict[str, Any]) -> None:
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    con = env["con"]
    build_all(con, StubVocabularyClaude())
    con.execute("UPDATE extract_alias_map SET canonical_name = 'FAA'")
    rows = check_vocabulary(con, StubVocabularyClaude())
    assert [(r["type"], r["stored"], r["same"]) for r in rows] == [
        ("biomarker", "FAA", "no"), ("cognitive", "agreed process", "yes"),
        ("physiological", "agreed process", "yes")]
    assert con.execute("SELECT DISTINCT canonical_name FROM extract_alias_map").fetchall() == [
        ("FAA",)]


class RunVocabularyModel(RecordingVocabularyModel):
    version_tag = "stub"

    def pop_calls(self) -> list[dict[str, Any]]:
        return []


def test_run_maps_new_names_every_n_papers(env: dict[str, Any]) -> None:
    model = RunVocabularyModel()
    pipeline = ExtractionPipeline(env["con"], Settings(), env["engine"],
                                  env["pipeline"]().claude, _no_network(), env["control"],
                                  env["tmp"], echo=lambda s: None, vocabulary=(model, 40))
    pipeline.cfg.checkpoint_every = 2
    result = run_pipeline(pipeline, limit=10, seed=1)
    assert result.completed == 3
    # After the second paper: the name and both processes; at the end the third paper
    # brought nothing new to ask about.
    assert len(model.texts) == 3
    assert "(aliases: FAA)" in model.texts[0]
    con = env["con"]
    assert con.execute("SELECT COUNT(*) FROM extract_alias_map").fetchone()[0] == 1
    assert con.execute("SELECT COUNT(*) FROM extract_process_hierarchy").fetchone()[0] == 2


def test_failed_name_mapping_does_not_stop_the_run(env: dict[str, Any]) -> None:
    pipeline = ExtractionPipeline(env["con"], Settings(), env["engine"],
                                  env["pipeline"]().claude, _no_network(), env["control"],
                                  env["tmp"], echo=lambda s: None,
                                  vocabulary=(RunVocabularyModel(fail=True), 40))
    pipeline.cfg.checkpoint_every = 1
    result = run_pipeline(pipeline, limit=10, seed=1)
    assert result.completed == 3 and not result.errors and not result.paused


def test_backup_restores_into_a_new_database_that_continues(env: dict[str, Any],
                                                            tmp_path: Path) -> None:
    from arxiv_walker.extract.backup import restore, write_papers, write_snapshot

    run_pipeline(env["pipeline"](), limit=2, seed=1)
    con = env["con"]
    calls = _calls(env["fake"])
    collections = Settings().extract.collections
    snap = write_snapshot(con, tmp_path / "bak", collections)
    papers = write_papers(con, tmp_path / "bak", collections)
    db = tmp_path / "restored" / "walker.duckdb"
    db.parent.mkdir()
    counts = restore([snap, papers], db)
    for table in ("extract_findings", "extract_jobs", "extract_papers", "papers"):
        assert counts[table] == con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    with pytest.raises(BackupError):
        restore([snap, papers], db)  # never into an existing file

    # The restored database continues where the run stopped: only the third paper is new.
    con2 = connect(str(db))
    claude = env["pipeline"]().claude
    pipeline = ExtractionPipeline(con2, Settings(), env["engine"], claude, _no_network(),
                                  env["control"], tmp_path, echo=lambda s: None)
    result = run_pipeline(pipeline, limit=10, seed=1)
    con2.close()
    assert result.completed == 1 and _calls(env["fake"]) == calls + 1


def test_upload_puts_the_file_into_the_file_drop(tmp_path: Path) -> None:
    from arxiv_walker.extract.backup import upload

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201)

    f = tmp_path / "extract_backup_2026-12-14_10-00-00.zip"
    f.write_bytes(b"zip")
    upload(f, "https://bwsyncandshare.kit.edu/s/AbC123", _transport=httpx.MockTransport(handler))
    req = seen[0]
    assert req.method == "PUT" and str(req.url) == (
        "https://bwsyncandshare.kit.edu/public.php/dav/files/AbC123/"
        "extract_backup_2026-12-14_10-00-00.zip")
    assert req.headers["authorization"] == "Basic " + base64.b64encode(b"anonymous:").decode()
    assert req.content == b"zip"

    # An older Nextcloud without that endpoint gets the legacy WebDAV form.
    seen.clear()
    def old_server(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(404 if "/dav/files/" in str(request.url) else 201)

    upload(f, "https://h/s/AbC123", password="pw", _transport=httpx.MockTransport(old_server))
    assert str(seen[1].url) == "https://h/public.php/webdav/extract_backup_2026-12-14_10-00-00.zip"
    assert seen[1].headers["authorization"] == "Basic " + base64.b64encode(b"AbC123:pw").decode()
    with pytest.raises(BackupError, match="HTTP 403"):
        upload(f, "https://h/s/x", _transport=httpx.MockTransport(lambda r: httpx.Response(403)))
    with pytest.raises(BackupError, match="must look like"):
        upload(f, "https://h/index.php/apps/files")


def test_checkpoint_backs_up_and_resends_failed_paper_metadata(env: dict[str, Any],
                                                               tmp_path: Path,
                                                               monkeypatch) -> None:
    from arxiv_walker.extract import backup

    sent: list[str] = []
    fail = {"papers": True}

    def fake_upload(path: Path, url: str, password: str = "") -> None:
        if fail["papers"] and path.name.startswith(backup.PAPERS_PREFIX):
            raise BackupError("upload failed: HTTP 500")
        sent.append(path.name.split("_2")[0])

    monkeypatch.setattr(backup, "upload", fake_upload)
    target = BackupTarget(tmp_path / "bak", Settings().extract.collections,
                          share_url="https://h/s/t", keep=1)
    pipeline = ExtractionPipeline(env["con"], Settings(), env["engine"],
                                  env["pipeline"]().claude, _no_network(), env["control"],
                                  env["tmp"], echo=lambda s: None, backup=target)
    pipeline.cfg.checkpoint_every = 2
    run_pipeline(pipeline, limit=10, seed=1)
    # Two checkpoints (after paper 2 and at the end); the metadata upload failed both times.
    assert sent == ["extract_backup", "extract_export"] * 2
    fail["papers"] = False
    backup.run_backup(env["con"], target, echo=lambda s: None)
    assert sent[-3:] == ["extract_backup", "extract_export", "papers_metadata"]
    backup.run_backup(env["con"], target, echo=lambda s: None)
    assert sent[-2:] == ["extract_backup", "extract_export"]  # metadata unchanged: not again
    # Only the newest local file of each kind is kept.
    assert len(list((tmp_path / "bak").glob("extract_backup_*"))) == 1


def test_progress_shows_rate_time_left_and_a_stuck_run() -> None:
    from arxiv_walker.extract.jobs import progress_lines

    now = datetime(2026, 12, 15, 12, 0, 0)
    data = {"running": True, "started_at": "2026-12-15T10:00:00",
            "updated_at": "2026-12-15T11:59:00"}
    lines = progress_lines("Download", data, 1400, 13400, 1000, now=now)
    assert "1,400/13,400 (10%)" in lines[0]
    # 400 in 2 hours: 200/h, 12,000 left: 60 h.
    assert lines[1].startswith("  running, 200.0/h, about 2.5 days left")
    data["updated_at"] = "2026-12-15T11:00:00"
    assert "no update for 1.0 h" in progress_lines("Download", data, 1400, 13400, 1000,
                                                    now=now)[1]
    assert progress_lines("Download", None, 0, 0, 0) == ["Download: not started"]
    assert "paused: stopped by user" in progress_lines(
        "Download", {"running": False, "paused": "stopped by user"}, 5, 10, 0, now=now)[1]


def test_run_writes_progress_for_the_progress_command(env: dict[str, Any]) -> None:
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    data = env["control"].read_progress()
    assert data["running"] is False and data["done_per_step"]["claude"] == 3
    assert data["selected"] == 3


def test_triage_writes_its_own_progress(env: dict[str, Any]) -> None:
    pipeline = env["pipeline"]()
    writes: list[dict[str, Any]] = []
    write = pipeline.control.write_progress
    pipeline.control.write_progress = lambda **v: (writes.append(v), write(**v))
    run_pipeline(pipeline, limit=10, seed=1)
    triage = [w for w in writes if w.get("stage") == "triage"]
    assert triage and triage[-1]["triaged"] == triage[-1]["candidates"]
    assert triage[0]["triaged_at_start"] == 0 and triage[-1]["triage_started_at"]


def test_usage_is_measured_and_extrapolated(env: dict[str, Any]) -> None:
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    con = env["con"]
    rows = con.execute(
        "SELECT COUNT(*), SUM(output_tokens), SUM(claude_calls) FROM extract_usage "
        "WHERE step = 'claude'").fetchone()
    assert rows == (3, 2400, 3)
    u = usage_summary(con, total_papers=8)
    assert u["extracted"] == 3 and u["tokens_per_paper"]["cache_creation"] == 3000
    assert u["cost_usd_per_paper"] == pytest.approx(0.05)
    assert u["util_per_paper"]["five_hour"] == pytest.approx(0.02)
    assert u["util_per_paper"]["seven_day"] == pytest.approx(0.005)
    # Paper fields and finding fields: two Jev requests per paper; triage in chunks of ten.
    assert u["jev_calls_per_paper"]["fields"] == 2
    assert u["jev_calls"]["jev_triage"] == 1
    # 3 of 4 triaged non-duplicates kept; 4 of 8 candidates not triaged yet: 3 left.
    assert u["remaining_papers"] == pytest.approx(3)
    # 50 papers per 5 hours = 10/h, but 200 per week = 1.19/h: the weekly limit binds.
    assert u["papers_per_hour_with_limits"] == pytest.approx(200 / 168)


def test_missing_fulltext_is_retried_instead_of_using_the_abstract(
        env: dict[str, Any], monkeypatch) -> None:
    monkeypatch.setattr(ExtractionPipeline, "_text_for", TEXT_FOR)
    con = env["con"]
    create_extract_schema(con)
    for pid in ("pmid:1", "pmid:2", "pmid:5"):
        con.execute("INSERT INTO paper_access VALUES (?, 'pmc_xml', 'open access', '', '', '', "
                    "NULL)", [pid])
    # Europe PMC does not answer (the test transport returns 404 for everything).
    result = run_pipeline(env["pipeline"](), limit=10, seed=1)
    assert result.completed == 0 and len(result.errors) == 3
    assert _calls(env["fake"]) == 0
    assert con.execute(
        "SELECT COUNT(*) FROM extract_jobs WHERE step = 'claude' AND status = 'error' "
        "AND message LIKE 'full text (pmc_xml)%'").fetchone()[0] == 3


def test_paper_without_full_text_is_marked_not_analyzed(env: dict[str, Any], monkeypatch,
                                                         tmp_path: Path) -> None:
    from arxiv_walker.extract.export import export_xlsx

    monkeypatch.setattr(ExtractionPipeline, "_text_for", TEXT_FOR)
    result = run_pipeline(env["pipeline"](), limit=10, seed=1)
    # No access route at all: the abstract is never sent to Claude.
    assert result.completed == 0 and len(result.errors) == 3
    assert _calls(env["fake"]) == 0
    con = env["con"]
    assert con.execute(
        "SELECT DISTINCT analysis_basis FROM extract_papers WHERE selected").fetchall() == [
        (NO_FULLTEXT,)]
    assert con.execute(
        "SELECT COUNT(*) FROM extract_jobs WHERE step = 'claude' AND status = 'error' "
        "AND message = 'no full text'").fetchone()[0] == 3
    # The papers are listed in the Excel file, without biomarkers.
    xlsx = tmp_path / "out.xlsx"
    export_xlsx(con, xlsx)
    ws = load_workbook(xlsx)["Papers"]
    header = [c.value for c in ws[1]]
    rows = [dict(zip(header, (c.value for c in r))) for r in ws.iter_rows(min_row=2)]
    assert len(rows) == 3
    assert {(r["analysis_basis"], r["n_biomarkers"]) for r in rows} == {(NO_FULLTEXT, 0)}


def test_pdf_folder_matches_by_doi(tmp_path: Path, env: dict[str, Any]) -> None:
    from pypdf import PdfWriter

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir(exist_ok=True)
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_metadata({"/Subject": "Published as doi:10.1000/BBB"})
    with open(pdf_dir / "any_name.pdf", "wb") as f:
        writer.write(f)

    con = env["con"]
    create_extract_schema(con)
    matched, unmatched = fulltext.scan_pdf_folder(con, pdf_dir, ["pmid:1", "pmid:2"])
    assert (matched, unmatched) == (1, [])
    assert fulltext.pdf_for_paper(con, "pmid:2") == pdf_dir / "any_name.pdf"
    # Unchanged files are not read again.
    assert fulltext.scan_pdf_folder(con, pdf_dir, ["pmid:1", "pmid:2"]) == (0, [])


def test_claude_limit_message_is_detected(env: dict[str, Any]) -> None:
    (env["fake"] / "mode").write_text("limit")
    claude = ClaudeCLI(env["control"].work_dir, claude_bin=str(env["fake"] / "claude"))

    with pytest.raises(UsageLimitError) as e:
        claude.ask("system", "text", PaperExtraction, json_schema())
    assert e.value.reset
    assert claude.last_reset_epoch == 1764003600


JOP_XML = """<?xml version="1.0"?><OpenURLResponseXML><Full>
<ElectronicData><ResultList><Result state="4"/><Result state="2"/></ResultList></ElectronicData>
<PrintData><ResultList><Result state="0"/></ResultList></PrintData>
</Full></OpenURLResponseXML>"""


def test_jop_states_ignore_print_holdings() -> None:
    assert parse_jop_states(JOP_XML) == [4, 2]


def test_access_check_reports_library_licence() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "unpaywall" in request.url.host:
            return httpx.Response(200, json={"is_oa": False})
        if "crossref" in request.url.host:
            return httpx.Response(200, json={"message": {"ISSN": ["0006-3223"]}})
        if "dnb.de" in request.url.host:
            licensed = "bibid=FHHN" in str(request.url.params.get("pid"))
            return httpx.Response(200, text=JOP_XML if licensed else JOP_XML.replace(
                'state="2"', 'state="4"'))
        return httpx.Response(404)

    checker = AccessChecker({"FHHN": "licensed HHN", "UBHE": "licensed UB Heidelberg"},
                            unpaywall_email="test@example.org",
                            _transport=httpx.MockTransport(handler), _sleep=lambda s: None)
    acc = checker.check("10.1016/x", "", 2020, has_pmc_xml=False)
    assert acc.status == "licensed HHN"
    assert acc.url == "https://doi.org/10.1016/x"


def test_raising_the_limit_selects_already_triaged_papers(env: dict[str, Any]) -> None:
    run_pipeline(env["pipeline"](), limit=1, seed=1)
    con = env["con"]
    triaged = con.execute(
        "SELECT COUNT(*) FROM extract_jobs WHERE step = 'triage' AND status = 'done'"
    ).fetchone()[0]
    assert triaged == 4  # one chunk triaged; three relevant, one selected
    calls_before = env["engine"].calls

    result = run_pipeline(env["pipeline"](), limit=3, seed=1)
    assert result.selected == 3 and result.triaged == 0
    assert _calls(env["fake"]) == 3
    # No new triage call was needed (only the Jev field calls of the two new papers).
    assert env["engine"].calls - calls_before == 4


def test_extraction_reuses_checked_access(env: dict[str, Any]) -> None:
    con = env["con"]
    create_extract_schema(con)
    con.execute("INSERT INTO paper_access VALUES ('pmid:1', 'oa_pdf', 'open access', "
                "'https://doi.org/10.1000/AAA', 'https://repo/1.pdf', '', NULL)")
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    assert con.execute(
        "SELECT fulltext_access, oa_pdf_url FROM extract_papers WHERE paper_id = 'pmid:1'"
    ).fetchone() == ("open access", "https://repo/1.pdf")
    # Papers checked by the extraction itself are stored for later runs too.
    assert con.execute(
        "SELECT COUNT(*) FROM paper_access WHERE paper_id = 'pmid:2'").fetchone()[0] == 1


COMPARE_TEXT = ("# Title\nFrontal EEG asymmetry in major depression\n\n# Full text\n"
        "Frontal alpha asymmetry was reduced in depression. Theta power was unchanged.")


def _ollama(answers: list[dict[str, Any]], seen: list[dict] | None = None) -> OllamaBackend:
    replies = iter(answers)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        return httpx.Response(200, json=next(replies))

    return OllamaBackend(url="http://100.64.0.1:11434", _transport=httpx.MockTransport(handler))


def _reply(content: Any, done_reason: str = "stop") -> dict[str, Any]:
    return {"message": {"content": content if isinstance(content, str) else json.dumps(content)},
            "prompt_eval_count": 1200, "eval_count": 300, "done_reason": done_reason}


def test_ollama_backend_sends_schema_and_context() -> None:
    seen: list[dict] = []
    backend = _ollama([_reply(EXTRACTION)], seen)
    result = backend.ask("Extract.", COMPARE_TEXT, PaperExtraction, json_schema())
    assert result.biomarkers[0].biomarker == "frontal alpha asymmetry"
    body = seen[0]
    assert body["format"] == json_schema() and body["think"] is False
    assert body["options"] == {"num_ctx": 49152, "num_predict": 8192, "temperature": 0.0,
                               "seed": 42}
    # The schema is also part of the prompt, since the model only sees the messages.
    assert '"biomarkers"' in body["messages"][0]["content"]
    assert backend.pop_calls()[0]["output_tokens"] == 300


def test_ollama_backend_errors() -> None:
    backend = _ollama([_reply("not json"), _reply(EXTRACTION)])
    assert backend.ask("Extract.", COMPARE_TEXT, PaperExtraction, json_schema()).biomarkers
    with pytest.raises(ClaudeOutputError) as cut:
        _ollama([_reply('{"biomarkers": [', done_reason="length")]).ask(
            "Extract.", COMPARE_TEXT, PaperExtraction, json_schema())
    # The cut answer is kept, to see whether the model was repeating itself.
    assert cut.value.raw == '{"biomarkers": ['
    with pytest.raises(ContextTooSmallError):
        _ollama([]).ask("Extract.", "x" * 200_000, PaperExtraction, json_schema())

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host")

    offline = OllamaBackend(_transport=httpx.MockTransport(down))
    with pytest.raises(ClaudeUnavailableError):
        offline.ask("Extract.", COMPARE_TEXT, PaperExtraction, json_schema())

    def no_memory(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "llama runner: cudaMalloc failed: out of "
                                                  "memory"})

    full = OllamaBackend(_transport=httpx.MockTransport(no_memory))
    with pytest.raises(ClaudeUnavailableError, match="could not load"):
        full.ask("Extract.", COMPARE_TEXT, PaperExtraction, json_schema())


def test_ollama_num_gpu_is_sent_only_when_set() -> None:
    seen: list[dict] = []
    backend = _ollama([_reply(EXTRACTION)], seen)
    backend.num_gpu = 99
    backend.ask("Extract.", COMPARE_TEXT, PaperExtraction, json_schema())
    assert seen[0]["options"]["num_gpu"] == 99


def test_model_text_has_no_surrogates() -> None:
    # pypdf can yield a math letter as a UTF-16 surrogate pair, or half of one.
    text = fulltext.compose_text("T", "A", "alpha \ud835\udefc, broken \ud835 end", "Full text")
    assert "alpha \U0001d6fc, broken \ufffd end" in text
    text.encode("utf-8")  # raised UnicodeEncodeError in the request before


def test_quotes_and_matching() -> None:
    assert quote_in_text("Frontal  alpha asymmetry was REDUCED in depression.", COMPARE_TEXT)
    assert quote_in_text("Frontal alpha asymmetry ... Theta power was unchanged", COMPARE_TEXT)
    assert quote_in_text("Alpha asymmetry was increased in depression", COMPARE_TEXT) is False
    # An added comma is not a different quote, a changed word is.
    assert quote_in_text("Frontal alpha asymmetry was reduced, in depression", COMPARE_TEXT)
    assert quote_in_text("Frontal alpha asymmetry was lowered in depression", COMPARE_TEXT) \
        is False
    assert quote_in_text("", COMPARE_TEXT) is None
    left = [{"biomarker": "frontal alpha asymmetry"}, {"biomarker": "P300 amplitude"}]
    right = [{"biomarker": "Frontal alpha asymmetry (FAA)"}, {"biomarker": "theta power"}]
    pairs = match_findings(left, right)
    assert (left[0], right[0]) == pairs[0][:2]
    # All words of the shorter name in the longer one; other bands are no match.
    assert match_findings([{"biomarker": "N2pc laterality difference"}],
                          [{"biomarker": "N2pc"}])[0][2] == 1.0
    assert match_findings([{"biomarker": "alpha band power"}],
                          [{"biomarker": "beta band power"}])[0][1] is None
    assert {(a and a["biomarker"], b and b["biomarker"]) for a, b, _ in pairs[1:]} == {
        ("P300 amplitude", None), (None, "theta power")}


def test_compare_run_and_export(env: dict[str, Any], tmp_path: Path) -> None:
    run_pipeline(env["pipeline"](), limit=10, seed=1)
    con = env["con"]
    other = dict(EXTRACTION)
    other["biomarkers"] = [dict(EXTRACTION["biomarkers"][0], biomarker="Frontal alpha asymmetry",
                                evidence_quote="An invented sentence.")]
    backend = _ollama([_reply(other)] * 3)
    texts: list[str] = []

    def text_for(pid: str) -> tuple[str, str]:
        texts.append(pid)
        return COMPARE_TEXT, "fulltext (PMC XML)"

    control = RunControl(tmp_path / "w")
    result = run_compare(con, "gemma", backend, text_for, control, limit=2, echo=lambda s: None)
    assert result.done == 2
    # Resumes; the Claude results are untouched.
    result = run_compare(con, "gemma", backend, text_for, control, echo=lambda s: None)
    assert result.done == 1 and len(texts) == 3
    assert con.execute("SELECT COUNT(*) FROM extract_findings").fetchone()[0] == 3

    totals = {t["metric"]: t["value"] for t in export_compare(con, "gemma", tmp_path / "c.xlsx")}
    assert totals["Matched one-to-one"] == 3
    assert totals["Claude findings with a similar finding of the other model"] == "100%"
    assert totals["Claude quotes found verbatim in the text"] == "100%"
    assert totals["Other model's quotes found verbatim in the text"] == "0%"
    wb = load_workbook(tmp_path / "c.xlsx")
    assert wb.sheetnames == ["Totals", "Summary", "Side by side"]
    assert wb["Side by side"].max_row == 4


JATS = """<article><front><article-meta><abstract><p>Abstract text.</p></abstract>
</article-meta></front><body>
<sec><title>Introduction</title><p>Alpha asymmetry has been linked to depression.</p></sec>
<sec><title>Methods</title><p>We recorded resting EEG.</p>
<table-wrap><caption><p>Table 1</p></caption><table><tr><td>FAA</td><td>0.12</td></tr></table>
</table-wrap></sec>
<sec><title>Discussion</title><p>Asymmetry was reduced.</p></sec>
</body><back><ack><p>We thank the funders.</p></ack><ref-list><ref>Ref 1</ref></ref-list></back>
</article>"""


def test_jats_body_keeps_the_whole_article() -> None:
    text = fulltext.jats_body(JATS)
    for part in ("## Introduction", "linked to depression", "## Methods", "FAA 0.12",
                 "## Discussion"):
        assert part in text
    # Abstract (added by the pipeline), acknowledgements and references are outside the body.
    assert "Abstract text" not in text and "funders" not in text and "Ref 1" not in text


def test_long_full_text_is_an_error_not_cut(env: dict[str, Any], monkeypatch) -> None:
    monkeypatch.setattr(ExtractionPipeline, "_text_for",
                        lambda self, paper, row: ("x" * 500, "fulltext (PMC XML)"))
    pipeline = env["pipeline"]()
    pipeline.cfg.max_fulltext_chars = 400
    result = run_pipeline(pipeline, limit=10, seed=1)
    assert result.completed == 0 and len(result.errors) == 3
    assert _calls(env["fake"]) == 0
    con = env["con"]
    assert con.execute(
        "SELECT COUNT(*) FROM extract_jobs WHERE step = 'claude' AND status = 'error' "
        "AND message LIKE 'full text has 500 characters%'").fetchone()[0] == 3
    assert con.execute(
        "SELECT MAX(text_chars) FROM extract_papers").fetchone()[0] == 500


def test_ollama_reports_a_cut_prompt() -> None:
    reply = _reply(EXTRACTION)
    reply["prompt_eval_count"] = 45000  # Ollama filled the whole context: prompt was cut
    with pytest.raises(ContextTooSmallError, match="needs num_ctx >= 53,192"):
        _ollama([reply]).ask("Extract.", COMPARE_TEXT, PaperExtraction, json_schema())


PAPER_TEXT = ("Nonlinear metrics, such as Higuchi’s Fractal Dimension (10%) and the Hurst (12%) "
              "and Lyapunov (10%) exponents, were crucial for capturing the complexity of EEG "
              "signals. Theta power (4–7 Hz) was higher in MDD.")


def test_locate_quote_returns_the_passage_of_the_paper() -> None:
    # The model added a comma and changed the apostrophe: the paper's own wording comes back.
    quote = ("Nonlinear metrics, such as Higuchi's Fractal Dimension (10%), and the Hurst (12%) "
             "and Lyapunov (10%) exponents")
    assert fulltext.locate_quote(quote, PAPER_TEXT) == (
        "Nonlinear metrics, such as Higuchi’s Fractal Dimension (10%) and the Hurst (12%) "
        "and Lyapunov (10%) exponents")
    assert fulltext.locate_quote("Nonlinear metrics ... Theta power (4-7 Hz)", PAPER_TEXT) == (
        "Nonlinear metrics ... Theta power (4–7 Hz")
    assert fulltext.locate_quote("Theta power was lower in MDD", PAPER_TEXT) is None
    assert fulltext.locate_quote("", PAPER_TEXT) is None


def test_pipeline_stores_the_exact_quote(env: dict[str, Any], monkeypatch) -> None:
    out = json.loads(json.dumps(EXTRACTION))
    out["biomarkers"][0]["evidence_quote"] = "Frontal alpha asymmetry was reduced, in depression"
    out["biomarkers"].append(dict(out["biomarkers"][0], biomarker="theta power",
                                  evidence_quote="Theta power was strongly increased."))
    (env["fake"] / "output.json").write_text(json.dumps(out))
    monkeypatch.setattr(
        ExtractionPipeline, "_text_for",
        lambda self, paper, row: (f"# Full text\n{COMPARE_TEXT}", "fulltext (PMC XML)"))
    run_pipeline(env["pipeline"](), limit=1, seed=1)
    rows = env["con"].execute(
        "SELECT evidence_quote, quote_in_text FROM extract_findings ORDER BY finding_idx"
    ).fetchall()
    assert rows == [("Frontal alpha asymmetry was reduced in depression", "yes"),
                    ("Theta power was strongly increased.", "no")]
    # A second extraction keeps the first one in the history, with the new column.
    env["con"].execute("DELETE FROM extract_jobs WHERE step = 'claude'")
    run_pipeline(env["pipeline"](), limit=1, seed=1)
    assert env["con"].execute(
        "SELECT COUNT(*) FROM extract_findings_history WHERE quote_in_text = 'yes'"
    ).fetchone()[0] == 1


def test_cell_value_drops_control_characters() -> None:
    from arxiv_walker.extract.export import cell_value
    # JSON "\beta" without escaping decodes to a backspace followed by "eta".
    assert cell_value(json.loads('"$\\beta = 0.4$"')) == "$eta = 0.4$"
    assert cell_value(3) == 3


def test_locate_quote_reads_latex_and_skips_line_numbers() -> None:
    text = ("The frequency bands of interest are θ (4–8 Hz) and β (12–30 Hz): RP.\n"
            "relative power in alpha [8,13), beta  120 [13,30), and gamma [30,45) Hz.")
    assert fulltext.locate_quote("are $\\theta$ (4–8 Hz) and $\\beta$ (12–30 Hz)", text) \
        == "are θ (4–8 Hz) and β (12–30 Hz"
    # "\beta" written into JSON unescaped decodes to a backspace.
    assert fulltext.locate_quote(json.loads('"and \\beta (12"'), text) == "and β (12"
    # The line number 120 of the PDF is kept in the stored passage.
    assert fulltext.locate_quote("alpha [8,13), beta [13,30), and gamma", text) \
        == "alpha [8,13), beta  120 [13,30), and gamma"
    # Numbers are only skipped inside a passage, and the quote's own numbers must match.
    assert fulltext.locate_quote("beta [13,31)", text) is None


def test_cites_other_work_reads_the_whole_sentence() -> None:
    text = ("Insomnia is common. It was found by Merica et al. that delta power is lower in "
            "insomnia [ 39 ]. Beta power was higher in REM sleep [60–62]. We found that ITPC "
            "rose after stimulation (Fig. 2). Beta [13, 30] Hz power was unchanged. Our result "
            "matches earlier work (Smith & Lee, 2016).")
    assert fulltext.cites_other_work("delta power is lower in insomnia", text)
    assert fulltext.cites_other_work("Beta power was higher in REM sleep", text)
    assert fulltext.cites_other_work("Our result matches earlier work", text)
    # Own results, a frequency range in brackets, and quotes not in the text are not marked.
    assert not fulltext.cites_other_work("ITPC rose after stimulation", text)
    assert not fulltext.cites_other_work("power was unchanged", text)
    assert not fulltext.cites_other_work("not in the text", text)


def test_checked_quote_repairs_small_changes() -> None:
    text = ("Methods follow. It was found by Merica et al. that the spectral power in chronic "
            "insomnia patients is lower for delta and theta band frequencies. Results follow.")
    # One word added by the model: the paper's own sentence is stored instead.
    assert fulltext.checked_quote(
        "It was found that by Merica et al. that the spectral power in chronic insomnia "
        "patients is lower for delta and theta band frequencies.", text) == (
        "It was found by Merica et al. that the spectral power in chronic insomnia patients "
        "is lower for delta and theta band frequencies", "repaired")
    assert fulltext.checked_quote("the spectral power in chronic insomnia", text) == (
        "the spectral power in chronic insomnia", "yes")
    # Too few words in common: not repaired.
    assert fulltext.checked_quote("spectral power was higher in healthy sleepers", text) == (
        "spectral power was higher in healthy sleepers", "no")
    assert fulltext.checked_quote("", text) == ("", "")


def test_matching_ignores_band_and_region_words_in_names() -> None:
    from arxiv_walker.extract.compare import finding_similarity
    claude = {"biomarker": "frontal alpha asymmetry", "band_or_component": "alpha",
              "region": "frontal (F4-F3)"}
    gemma = {"biomarker": "alpha wave asymmetry (AA) at F4-F3", "band_or_component": "alpha",
             "region": "F4-F3"}
    assert finding_similarity(claude, gemma) >= 1.0
    # An electrode lies over a lobe; another lobe, band or measure is another finding.
    assert finding_similarity(claude, dict(gemma, region="F3")) >= 1.0
    assert finding_similarity(claude, dict(gemma, region="PO2-PO1")) == 0.0
    assert finding_similarity(claude, dict(gemma, band_or_component="beta")) == 0.0
    assert finding_similarity(claude, dict(gemma, biomarker="alpha power")) == 0.0
    # No region on one side is no contradiction.
    assert finding_similarity(claude, dict(gemma, region="-")) >= 1.0
    assert finding_similarity(
        {"biomarker": "alpha band spectral power", "band_or_component": "alpha"},
        {"biomarker": "spectral entropy", "band_or_component": "-"}) == 0.0
    assert finding_similarity({"biomarker": "power", "band_or_component": "delta (0.5–3.9 Hz)"},
                              {"biomarker": "power", "band_or_component": "0.75 Hz"}) == 0.0


def test_display_name_is_built_from_the_fields() -> None:
    from arxiv_walker.extract.schema import display_name
    assert display_name({"biomarker": "energy", "computed_on": "coherence adjacency matrix",
                         "band_or_component": "alpha", "region": "whole scalp",
                         "condition": "eyes-closed rest"}) == (
        "alpha energy of coherence adjacency matrix [whole scalp; eyes-closed rest]")
    # No band twice, nothing for "-".
    assert display_name({"biomarker": "theta/beta ratio", "computed_on": "-",
                         "band_or_component": "theta", "region": "-", "condition": "-"}) \
        == "theta/beta ratio"
    assert display_name({"biomarker": "amplitude", "computed_on": "-",
                         "band_or_component": "P300", "region": "parietal (Pz)",
                         "condition": "oddball task"}) \
        == "P300 amplitude [parietal (Pz); oddball task]"


def test_unique_findings_drops_only_exact_repeats() -> None:
    from arxiv_walker.extract.schema import BiomarkerFinding, unique_findings
    first = BiomarkerFinding.model_validate(EXTRACTION["biomarkers"][0])
    other_result = first.model_copy(update={"effect_size_performance": "r = 0.2"})
    assert unique_findings([first, first.model_copy(), other_result]) == [first, other_result]


def test_matching_keeps_bands_apart() -> None:
    left = [{"biomarker": "path length", "band_or_component": "alpha"},
            {"biomarker": "path length", "band_or_component": "theta"}]
    right = [{"biomarker": "Path length L", "band_or_component": "theta"},
             {"biomarker": "Path length L", "band_or_component": "alpha"}]
    pairs = match_findings(left, right)
    assert {(a["band_or_component"], b["band_or_component"]) for a, b, _ in pairs} \
        == {("alpha", "alpha"), ("theta", "theta")}


def test_without_entry_finds_listed_biomarkers_missing_from_the_entries() -> None:
    from arxiv_walker.extract.compare import without_entry
    entries = [
        {"biomarker": "relative power", "band_or_component": "delta", "region": "-",
         "computed_on": "-", "condition": "-"},
        {"biomarker": "AvgEnt", "band_or_component": "-", "region": "frontal (FL)",
         "computed_on": "mMSE vectors", "condition": "-"},
    ]
    assert without_entry(
        ["relative delta power", "relative theta power", "AvgEnt, left frontal",
         "spindle density, NREM sleep"], entries,
    ) == ["relative theta power", "spindle density, NREM sleep"]


def test_without_result_marks_method_descriptions_not_null_results() -> None:
    from arxiv_walker.extract.fulltext import without_result
    method = ("For each channel, relative power was calculated in delta [1,4), theta [4,8) "
              "and alpha [8,13) Hz")
    assert without_result("", method)
    assert without_result("", "m4 = sum k^4 Pk / sum Pk")
    assert without_result("", "")
    # Words that only share a stem with a result word.
    assert without_result("", "Specifically, theta and alpha bands were extracted")
    assert without_result("", "They used differential entropy features as input")
    assert without_result("", "The features are concatenated as shown in Figure 2")
    # A number in the effect field, a direction or a null result is a result.
    assert not without_result("d = 0.62", method)
    assert not without_result("", "Theta power was higher in patients")
    assert not without_result("", "Spindle counts did not differ between conditions")


def test_only_a_list_first_backend_gets_the_list() -> None:
    from arxiv_walker.extract.claude_cli import ClaudeCLI, extraction_prompt
    from arxiv_walker.extract.ollama_backend import OllamaBackend
    assert OllamaBackend.list_first and not ClaudeCLI.list_first
    with_list, without = json_schema(list_first=True), json_schema(list_first=False)
    assert "found_biomarkers" in with_list["required"]
    assert "found_biomarkers" not in without["properties"]
    assert "found_biomarkers" in extraction_prompt(True)
    assert "found_biomarkers" not in extraction_prompt(False)
    assert "list-first" not in extraction_prompt(True) + extraction_prompt(False)
    # A Claude answer without the list is still a valid extraction.
    assert PaperExtraction.model_validate(
        {"covariates": [], "biomarkers": []}).found_biomarkers == []


# ---------- Claude as fallback for papers the Ollama model fails on ----------

def _gemma(behaviour: dict[str, str], calls: list[str]) -> OllamaBackend:
    """Ollama per paper (by a word of its title): 'ok', 'cut' (answer too long) or 'hang'."""

    def handler(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content)["messages"][1]["content"]
        word = next((w for w in behaviour if w in text), "")
        calls.append(word)
        kind = behaviour.get(word, "ok")
        if kind == "hang":
            raise httpx.ReadTimeout("no answer", request=request)
        if kind == "cut":
            return httpx.Response(200, json=_reply('{"biomarkers": [', done_reason="length"))
        return httpx.Response(200, json=_reply(EXTRACTION))

    return OllamaBackend(_transport=httpx.MockTransport(handler))


def _fallback_pipeline(env: dict[str, Any], gemma: OllamaBackend,
                       settings: Settings | None = None, fallback: bool = True):
    claude = ClaudeCLI(env["control"].work_dir, claude_bin=str(env["fake"] / "claude"))
    return ExtractionPipeline(env["con"], settings or Settings(), env["engine"], gemma,
                              _no_network(), env["control"], env["tmp"], echo=lambda s: None,
                              fallback=claude if fallback else None)


def _versions(con) -> dict[str, str]:
    return dict(con.execute(
        "SELECT paper_id, split_part(extraction_version, ' / ', 1) FROM extract_papers "
        "WHERE extraction_version IS NOT NULL").fetchall())


def test_claude_extracts_what_gemma_fails_on(env: dict[str, Any]) -> None:
    calls: list[str] = []
    gemma = _gemma({"schizophrenia": "cut", "microstates": "hang"}, calls)
    result = run_pipeline(_fallback_pipeline(env, gemma), limit=10, seed=1)
    con = env["con"]
    assert result.completed == 3 and not result.errors and not result.waiting
    assert _versions(con) == {"pmid:1": "ollama-gemma4:26b", "pmid:2": "claude-sonnet",
                              "pmid:5": "claude-sonnet"}
    assert _calls(env["fake"]) == 2
    reasons = dict(con.execute("SELECT paper_id, fallback_reason FROM extract_papers "
                               "WHERE fallback_reason IS NOT NULL").fetchall())
    assert "answer cut" in reasons["pmid:2"] and "no answer from Ollama" in reasons["pmid:5"]
    # Both models are in the export, with the reason for the fallback.
    data = collect(con)
    rows = {r["paper_id"]: r for r in data["Papers"]}
    assert rows["pmid:1"]["extraction_model"] == "gemma4:26b"
    assert rows["pmid:1"]["extraction_route"] == "primary model"
    assert rows["pmid:2"]["extraction_model"] == "claude-sonnet"
    assert rows["pmid:2"]["extraction_route"].startswith("fallback after: ollama-gemma4:26b")
    assert {r["extraction_model"] for r in data["Biomarkers"]} == {"gemma4:26b",
                                                                   "claude-sonnet"}


def test_paper_too_long_for_gemma_goes_to_claude_without_asking_gemma(
        env: dict[str, Any]) -> None:
    calls: list[str] = []
    gemma = _gemma({}, calls)
    gemma.num_ctx = 9000  # nothing fits
    result = run_pipeline(_fallback_pipeline(env, gemma), limit=10, seed=1)
    assert result.completed == 3 and calls == [] and _calls(env["fake"]) == 3


def test_texts_too_long_for_the_fallback_stay_errors(env: dict[str, Any]) -> None:
    calls: list[str] = []
    gemma = _gemma({}, calls)
    gemma.num_ctx = 9000
    settings = Settings()
    settings.extract.fallback_max_chars = 10
    result = run_pipeline(_fallback_pipeline(env, gemma, settings), limit=10, seed=1)
    assert len(result.errors) == 3 and _calls(env["fake"]) == 0
    message = env["con"].execute("SELECT message FROM extract_jobs WHERE step = 'claude' "
                                 "LIMIT 1").fetchone()[0]
    assert message.startswith("too long for the fallback") and "needs num_ctx" in message


def test_papers_wait_while_claude_is_above_the_limit(env: dict[str, Any]) -> None:
    con = env["con"]
    create_extract_schema(con)
    future = int(datetime(2030, 1, 1).timestamp())
    con.execute("INSERT INTO extract_usage (logged_at, step, five_hour_util, five_hour_resets, "
                "seven_day_util, seven_day_resets) VALUES (now(), 'vocabulary', 0.8, ?, 0.1, ?)",
                [future, future])
    calls: list[str] = []
    gemma = _gemma({"schizophrenia": "cut"}, calls)
    result = run_pipeline(_fallback_pipeline(env, gemma), limit=10, seed=1)
    assert result.waiting == ["pmid:2"] and result.completed == 2 and _calls(env["fake"]) == 0
    assert con.execute("SELECT status FROM extract_jobs WHERE paper_id = 'pmid:2' "
                       "AND step = 'claude'").fetchone() == ("waiting",)
    # A higher limit (e.g. at the weekend): the waiting paper goes to Claude, without Gemma.
    settings = Settings()
    settings.extract.claude_max_five_hour_util = 90
    calls.clear()
    result = run_pipeline(_fallback_pipeline(env, gemma, settings), limit=10, seed=1)
    assert result.completed == 1 and calls == [] and _calls(env["fake"]) == 1
    assert _versions(con)["pmid:2"] == "claude-sonnet"


def test_claude_usage_limit_lets_papers_wait_and_gemma_go_on(env: dict[str, Any]) -> None:
    (env["fake"] / "mode").write_text("limit")
    calls: list[str] = []
    gemma = _gemma({"schizophrenia": "cut", "microstates": "cut"}, calls)
    result = run_pipeline(_fallback_pipeline(env, gemma), limit=10, seed=1)
    assert not result.paused and result.completed == 1
    assert sorted(result.waiting) == ["pmid:2", "pmid:5"]
    assert _calls(env["fake"]) == 1  # not asked again until the reset


def test_retry_sends_cut_answers_straight_to_claude(env: dict[str, Any]) -> None:
    calls: list[str] = []
    gemma = _gemma({"schizophrenia": "cut"}, calls)
    result = run_pipeline(_fallback_pipeline(env, gemma, fallback=False), limit=10, seed=1)
    assert result.errors == ["pmid:2"]
    calls.clear()
    result = run_pipeline(_fallback_pipeline(env, gemma), limit=10, seed=1, retry_errors=True)
    assert result.completed == 1 and calls == [] and _calls(env["fake"]) == 1


def _claude_order(con) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT e.paper_id FROM extract_papers e JOIN extract_jobs j USING (paper_id) "
        "WHERE j.step = 'claude' AND j.status = 'done' "
        "AND e.extraction_version LIKE 'claude%' ORDER BY j.updated_at").fetchall()]


def test_claude_queue_by_priority_over_all_papers(env: dict[str, Any]) -> None:
    con = env["con"]
    calls: list[str] = []
    gemma = _gemma({"schizophrenia": "cut"}, calls)
    run_pipeline(_fallback_pipeline(env, gemma, fallback=False), limit=10, seed=1)
    # Papers 1 and 5 not extracted yet, with stored full-text lengths: pmid:5 does not fit
    # even the local context (priority 2), pmid:1 only not the current one (priority 3).
    for pid in ("pmid:1", "pmid:5"):
        reset_steps(con, pid, ("claude", "jev_fields"))
    con.execute("UPDATE extract_papers SET text_chars = NULL")
    con.execute("INSERT INTO paper_fulltext (paper_id, source, status, text_chars) VALUES "
                "('pmid:1', 'pmc_xml', 'ok', 40000), ('pmid:5', 'pmc_xml', 'ok', 100000)")
    gemma.num_ctx = 20000
    settings = Settings()
    settings.extract.fallback_local_ctx = 30000
    calls.clear()
    result = run_pipeline(_fallback_pipeline(env, gemma, settings), limit=10, seed=1,
                          retry_errors=True)
    assert result.completed == 3 and calls == []  # none of them is given to Gemma
    assert _claude_order(con) == ["pmid:2", "pmid:5", "pmid:1"]


def test_queue_waits_for_the_reset_and_goes_on_in_the_same_run(env: dict[str, Any]) -> None:
    con = env["con"]
    create_extract_schema(con)
    future = int(datetime(2030, 1, 1).timestamp())
    con.execute("INSERT INTO extract_usage (logged_at, step, five_hour_util, five_hour_resets, "
                "seven_day_util, seven_day_resets) VALUES (now(), 'vocabulary', 0.8, ?, 0.1, ?)",
                [future, future])
    calls: list[str] = []
    pipeline = _fallback_pipeline(env, _gemma({"schizophrenia": "cut"}, calls))
    pipeline.wait_for_fallback = True
    waits: list[float] = []

    def sleep(sec: float) -> None:  # the 5-hour window resets meanwhile
        waits.append(sec)
        con.execute("UPDATE extract_usage SET five_hour_resets = 1")

    pipeline._sleep = sleep
    result = run_pipeline(pipeline, limit=10, seed=1)
    # Gemma went on while Claude was above the limit; then Claude took the queue.
    assert result.completed == 3 and not result.waiting and len(waits) == 1
    assert _versions(con)["pmid:2"] == "claude-sonnet" and _calls(env["fake"]) == 1


def test_retry_gives_papers_back_to_gemma_when_the_context_fits_now(
        env: dict[str, Any]) -> None:
    calls: list[str] = []
    gemma = _gemma({}, calls)
    gemma.num_ctx = 9000
    result = run_pipeline(_fallback_pipeline(env, gemma, fallback=False), limit=10, seed=1)
    assert len(result.errors) == 3
    gemma.num_ctx = 49152
    result = run_pipeline(_fallback_pipeline(env, gemma), limit=10, seed=1, retry_errors=True)
    assert result.completed == 3 and len(calls) == 3 and _calls(env["fake"]) == 0


def test_ollama_stuck_on_every_paper_pauses_the_run(env: dict[str, Any]) -> None:
    calls: list[str] = []
    gemma = _gemma({"EEG": "hang"}, calls)
    pipeline = _fallback_pipeline(env, gemma, fallback=False)
    # A third paper so that three time out in a row.
    env["con"].execute("INSERT INTO papers (paper_id, source, title, abstract, has_abstract, "
                       "is_preprint) VALUES ('pmid:6', 'pubmed', 'Sleep EEG spindles', 'A.', "
                       "true, false)")
    env["con"].execute("INSERT INTO collection_members VALUES ('eeg_biomarker_pubmed', 'pmid:6')")
    result = run_pipeline(pipeline, limit=10, seed=1)
    assert "without an answer from Ollama" in result.paused and len(result.errors) == 2


def test_export_lists_every_paper_not_extracted_with_the_reason(env: dict[str, Any]) -> None:
    calls: list[str] = []
    gemma = _gemma({"schizophrenia": "cut"}, calls)
    run_pipeline(_fallback_pipeline(env, gemma, fallback=False), limit=10, seed=1)
    data = collect(env["con"])
    status = {r["paper_id"]: r["status"] for r in data["Not extracted"]}
    assert status == {"pmid:2": "answer cut", "pmid:3": "not relevant (triage)",
                      "pmid:4": "duplicate"}
    row = next(r for r in data["Not extracted"] if r["paper_id"] == "pmid:2")
    assert row["reason"].startswith("answer cut") and row["triage_relevant_p"] is not None
    assert all(r["triage_relevant_p"] is not None for r in data["Papers"])
