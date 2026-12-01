from __future__ import annotations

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
from arxiv_walker.extract.claude_cli import ClaudeCLI, UsageLimitError
from arxiv_walker.extract.export import export_xlsx, import_xlsx
from arxiv_walker.extract.jobs import RunControl, create_extract_schema, duplicate_groups
from arxiv_walker.extract.pipeline import ExtractionPipeline, run_pipeline
from arxiv_walker.store.schema import connect, create_schema

EXTRACTION = {
    "covariates": ["age", "sex", "medication"],
    "biomarkers": [
        {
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
print(json.dumps({{"type": "result", "subtype": "success", "is_error": False,
    "result": "", "structured_output": json.loads((here / "output.json").read_text())}}))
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


PAPERS = [
    # paper_id, doi, title
    ("pmid:1", "10.1000/AAA", "Frontal EEG asymmetry in major depression"),
    ("pmid:2", "10.1000/bbb", "Resting EEG power in schizophrenia patients"),
    ("pmid:3", "10.1000/ccc", "Cardiac outcomes after bypass surgery in older adults"),
    ("pmid:4", "10.1000/aaa", "Frontal EEG asymmetry in major depression (reprint)"),
    ("pmid:5", "10.1000/eee", "EEG microstates in adolescent anxiety disorders"),
]


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Any]:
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
    assert paper == ("age; sex; medication", "resting eyes closed", "abstract", "no", "unknown")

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
    from arxiv_walker.extract.schema import PaperExtraction, json_schema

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
