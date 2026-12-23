"""The extraction run: triage -> access -> claude -> jev_fields, resumable per paper."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

from arxiv_walker.config import Settings
from arxiv_walker.decision.base import DecisionEngine, DecisionError
from arxiv_walker.extract import fulltext
from arxiv_walker.extract.access import (
    OPEN_ACCESS,
    RETRIEVABLE,
    ROUTE_OA_PDF,
    Access,
    AccessChecker,
)
from arxiv_walker.extract.access_run import store_access
from arxiv_walker.extract.backup import BackupError, BackupTarget, run_backup
from arxiv_walker.extract.claude_cli import (
    ClaudeCLI,
    ClaudeError,
    ClaudeUnavailableError,
    UsageLimitError,
    extraction_prompt,
)
from arxiv_walker.extract.jev_fields import finding_fields, paper_fields, triage
from arxiv_walker.extract.jobs import (
    NO_FULLTEXT,
    RunControl,
    candidate_papers,
    create_extract_schema,
    done_steps,
    duplicate_groups,
    log_usage,
    reset_steps,
    set_status,
)
from arxiv_walker.extract.ollama_backend import (
    CHARS_PER_TOKEN,
    OllamaBackend,
    OllamaTimeoutError,
    system_text,
)
from arxiv_walker.extract.schema import (
    PROMPT_VERSION,
    PaperExtraction,
    json_schema,
    unique_findings,
)
from arxiv_walker.extract.vocabulary import build_all

logger = logging.getLogger(__name__)

FINDING_FIELDS = (
    "band_or_component", "region", "condition", "biomarker", "computed_on", "aliases",
    "calculation",
    "biomarker_property", "use_case",
    "effect_size_performance", "physiological_interpretation",
    "physiological_interpretation_provenance", "higher_order_physiological_process",
    "cognitive_process", "cognitive_process_provenance", "higher_order_cognitive_process",
    "associated_symptoms", "associated_symptoms_provenance", "evidence_quote",
)


class CountingEngine:
    """Counts Jev requests and questions for the usage report."""

    def __init__(self, engine: DecisionEngine) -> None:
        self.engine = engine
        self.calls = 0
        self.questions = 0

    async def decide(self, state: Any, questions: dict[str, dict]) -> dict[str, Any]:
        self.calls += 1
        self.questions += len(questions)
        return await self.engine.decide(state, questions)

    def mark(self) -> tuple[int, int]:
        return self.calls, self.questions

    def since(self, mark: tuple[int, int]) -> tuple[int, int]:
        return self.calls - mark[0], self.questions - mark[1]


class FulltextMissingError(Exception):
    """No full text for the paper; it is marked as not analyzed (and retried with
    --retry-errors, e.g. when the full text was only temporarily away)."""


class FulltextTooLongError(ClaudeError):
    """The full text exceeds `max_fulltext_chars`; it is not cut, the paper is an error."""


class FallbackWaitingError(Exception):
    """The paper needs the fallback model, which may not run now; it waits in its queue."""


# Ollama answers that need no Gemma retry: the same text gives the same answer again.
# Papers too long for the context go to the fallback only if they need more than the
# current --num-ctx (see CTX_RE).
FALLBACK_AT_RETRY = ("answer cut%", "invalid output%", "no answer from Ollama%",
                     "Ollama HTTP%", "Claude fallback failed%", "needs num_ctx%")
# The context a paper needs, from Ollama's count (`ContextTooSmallError`).
CTX_RE = re.compile(r"needs num_ctx >= ([\d,]+)")
CTX_SQL = (r"TRY_CAST(replace(regexp_extract(COALESCE(e.fallback_reason, ''), "
           r"'needs num_ctx >= ([0-9,]+)', 1), ',', '') AS BIGINT)")
# Order of the fallback queue: failures other than the context first, then papers that
# not even `fallback_local_ctx` fits, last those Gemma could do with that context.
QUEUE_PRIORITIES = {1: "failed", 2: "above local ctx", 3: "above num_ctx"}
# Seconds between checks while only papers for Claude are left and Claude may not run.
WAIT_STEP_SEC = 60.0
# Timeouts in a row after which Ollama itself is taken to be stuck.
MAX_TIMEOUTS = 3


class PipelinePausedError(Exception):
    """Stop the run cleanly; everything done so far is saved."""

    def __init__(self, reason: str, reset: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.reset = reset


@dataclass
class RunResult:
    selected: int = 0
    completed: int = 0
    triaged: int = 0
    errors: list[str] = field(default_factory=list)
    waiting: list[str] = field(default_factory=list)
    paused: str = ""
    reset: str = ""
    duplicates_skipped: int = 0


def _rank(paper_id: str, seed: int) -> int:
    """Deterministic random order of papers for a given seed."""
    return int(hashlib.sha1(f"{seed}:{paper_id}".encode()).hexdigest()[:15], 16)


def _join(values: list[str]) -> str:
    return "; ".join(v.strip() for v in values if v and v.strip())


class ExtractionPipeline:
    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        settings: Settings,
        engine: DecisionEngine,
        claude: ClaudeCLI | OllamaBackend,
        access: AccessChecker,
        control: RunControl,
        data_dir: Path,
        echo: Callable[[str], None] = print,
        vocabulary: tuple[Any, int] | None = None,
        backup: BackupTarget | None = None,
        fallback: ClaudeCLI | None = None,
        wait_for_fallback: bool = False,
    ) -> None:
        """At every checkpoint (`extract.checkpoint_every` papers and the end of the run):
        `vocabulary`, model and batch size that map new names and processes, and `backup`;
        None leaves either out. `fallback` extracts the papers the Ollama model fails on or
        that do not fit its context, from a queue by priority whenever Claude may run;
        `wait_for_fallback` waits for Claude when only such papers are left."""
        self.con = con
        self.settings = settings
        self.cfg = settings.extract
        self.engine = CountingEngine(engine)
        self.claude = claude
        self.access = access
        self.control = control
        self.pdf_dir = data_dir / "pdfs"
        if self.access.xml_dir is None:
            self.access.xml_dir = data_dir / "fulltext_xml"
        self.echo = echo
        self.vocabulary = vocabulary
        self.backup = backup
        # For the rate in `progress`: the extraction loop's start and what was done before.
        self._started: str | None = None
        self._done_at_start = 0
        self.system_prompt = extraction_prompt(claude.list_first)
        self.schema = json_schema(claude.list_first)
        self.fallback = fallback if isinstance(claude, OllamaBackend) else None
        if self.fallback:
            self.fallback_prompt = extraction_prompt(self.fallback.list_first)
            self.fallback_schema = json_schema(self.fallback.list_first)
        self._timeouts = 0
        # Claude refused (limit reached, not logged in): no fallback until then.
        self._blocked_until = 0.0
        self._blocked = ""
        self.wait_for_fallback = wait_for_fallback
        self._sleep = time.sleep
        create_extract_schema(con)

    # ---------- selection ----------

    def prepare(self, seed: int) -> int:
        """Register all candidate papers once, with sample order and duplicate links."""
        papers = candidate_papers(self.con, self.cfg.collections)
        known = {r[0] for r in self.con.execute("SELECT paper_id FROM extract_papers").fetchall()}
        duplicates = duplicate_groups(papers)
        new_rows = [
            (p["paper_id"], _rank(p["paper_id"], seed), duplicates.get(p["paper_id"]))
            for p in papers if p["paper_id"] not in known
        ]
        if new_rows:
            self.con.executemany(
                "INSERT INTO extract_papers (paper_id, sample_rank, duplicate_of) VALUES (?, ?, ?)",
                new_rows,
            )
        for dup, rep in duplicates.items():
            self.con.execute(
                "UPDATE extract_papers SET duplicate_of = ? WHERE paper_id = ?", [rep, dup]
            )
        return len(duplicates)

    def _selected_count(self) -> int:
        return self.con.execute(
            "SELECT COUNT(*) FROM extract_papers WHERE selected"
        ).fetchone()[0]

    def _papers(self, ids: list[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        rows = self.con.execute(
            "SELECT paper_id, title, abstract, doi, pmcid, submitted_at FROM papers "
            f"WHERE paper_id IN ({', '.join('?' for _ in ids)})",
            ids,
        ).fetchall()
        cols = ("paper_id", "title", "abstract", "doi", "pmcid", "submitted_at")
        by_id = {r[0]: dict(zip(cols, r)) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    async def _triage_until(self, limit: int) -> int:
        """Triage papers in sample order until `limit` relevant ones are selected (0 = all)."""
        triaged = 0
        count_sql = (
            "SELECT COUNT(*) FROM extract_papers e WHERE e.duplicate_of IS NULL AND EXISTS ("
            "SELECT 1 FROM extract_jobs j WHERE j.paper_id = e.paper_id "
            "AND j.step = 'triage' AND j.status = 'done')"
        )
        candidates = self.con.execute(
            "SELECT COUNT(*) FROM extract_papers WHERE duplicate_of IS NULL").fetchone()[0]
        triage_started = datetime.now().isoformat(timespec="seconds")
        triaged_at_start = self.con.execute(count_sql).fetchone()[0]
        # Relevant papers triaged earlier but left out by a smaller limit come first.
        missing = None if limit == 0 else limit - self._selected_count()
        if missing is None or missing > 0:
            self.con.execute(
                f"""
                UPDATE extract_papers SET selected = true WHERE paper_id IN (
                    SELECT paper_id FROM extract_papers
                    WHERE NOT selected AND duplicate_of IS NULL AND relevant_p >= ?
                    ORDER BY sample_rank {'' if missing is None else 'LIMIT ' + str(missing)}
                )
                """,
                [self.cfg.triage_threshold],
            )
        while limit == 0 or self._selected_count() < limit:
            self._check_stop()
            ids = [
                r[0] for r in self.con.execute(
                    """
                    SELECT e.paper_id FROM extract_papers e
                    LEFT JOIN extract_jobs j ON j.paper_id = e.paper_id AND j.step = 'triage'
                    WHERE e.duplicate_of IS NULL AND (j.status IS NULL OR j.status <> 'done')
                    ORDER BY e.sample_rank LIMIT ?
                    """,
                    [self.cfg.triage_chunk_size],
                ).fetchall()
            ]
            if not ids:
                break
            papers = self._papers(ids)
            start, mark = time.monotonic(), self.engine.mark()
            try:
                scores = await triage(self.engine, papers)
            except DecisionError as e:
                raise PipelinePausedError(f"Jev not reachable during triage: {e}") from e
            log_usage(self.con, None, "jev_triage", time.monotonic() - start,
                      jev=self.engine.since(mark), papers=len(papers))
            for paper, (p_rel, p_rev) in zip(papers, scores):
                relevant = p_rel >= self.cfg.triage_threshold
                select = relevant and (limit == 0 or self._selected_count() < limit)
                self.con.execute(
                    "UPDATE extract_papers SET relevant_p = ?, is_review_p = ?, "
                    "selected = selected OR ? WHERE paper_id = ?",
                    [p_rel, p_rev, select, paper["paper_id"]],
                )
                set_status(self.con, paper["paper_id"], "triage", "done")
                triaged += 1
            self._progress(stage="triage", triaged_now=triaged,
                           triaged=self.con.execute(count_sql).fetchone()[0],
                           candidates=candidates, triage_started_at=triage_started,
                           triaged_at_start=triaged_at_start)
        return triaged

    # ---------- per paper ----------

    def _check_stop(self) -> None:
        if self.control.should_stop():
            raise PipelinePausedError("paused by user")

    def _progress(self, **extra: Any) -> None:
        counts = dict(self.con.execute(
            "SELECT step, COUNT(*) FROM extract_jobs WHERE status = 'done' GROUP BY 1"
        ).fetchall())
        errors, waiting = self.con.execute(
            "SELECT COUNT(*) FILTER (WHERE status = 'error'), "
            "COUNT(*) FILTER (WHERE status = 'waiting') FROM extract_jobs WHERE step = 'claude'"
        ).fetchone()
        queue = self._queue_counts() if self.fallback else {}
        self.control.write_progress(
            running=True,
            selected=self._selected_count(),
            done_per_step=counts,
            errors_total=errors,
            waiting_total=sum(queue.values()) if self.fallback else waiting,
            claude_queue={QUEUE_PRIORITIES[k]: v for k, v in sorted(queue.items())},
            started_at=self._started,
            done_at_start=self._done_at_start,
            **extra,
        )

    def _text_for(self, paper: dict[str, Any], access_row: tuple) -> tuple[str, str]:
        """(text for the extraction model, analysis_basis); the full text is never cut."""
        title, abstract = paper["title"], paper["abstract"]

        pdf = fulltext.pdf_for_paper(self.con, paper["paper_id"])
        if pdf is not None:
            text = fulltext.pdf_text(pdf)
            if text:
                return (fulltext.compose_text(title, abstract, text, "Full text (PDF)"),
                        "fulltext (PDF)")

        # Europe PMC knows PMCIDs that the PubMed record lacks; `fulltext check` stored them.
        route = self.con.execute(
            "SELECT route FROM paper_access WHERE paper_id = ?", [paper["paper_id"]]
        ).fetchone()
        pmcid = paper["pmcid"] or self._checked_pmcid(paper["paper_id"])
        # A paper checked as PDF-only has no open XML; asking would only wait for a 404.
        if pmcid and not (route and route[0] == ROUTE_OA_PDF):
            xml = self.access.epmc_fulltext_xml(pmcid)
            if xml:
                text = fulltext.jats_body(xml)
                if text:
                    return (fulltext.compose_text(title, abstract, text, "Full text"),
                            "fulltext (PMC XML)")

        status, pdf_url = access_row
        if status == OPEN_ACCESS and pdf_url:
            path = fulltext.oa_pdf_path(self.pdf_dir, paper["paper_id"])
            if path.exists() or self.access.download(pdf_url, path):
                text = fulltext.pdf_text(path)
                if text:
                    return (fulltext.compose_text(title, abstract, text,
                                                  "Full text (open-access PDF)"),
                            "fulltext (PDF)")
        return fulltext.compose_text(title, abstract), "abstract"

    def _checked_pmcid(self, paper_id: str) -> str:
        row = self.con.execute(
            "SELECT url FROM paper_access WHERE paper_id = ? AND route = 'pmc_xml'", [paper_id]
        ).fetchone()
        return row[0].rsplit("/", 1)[-1] if row and row[0] else ""

    def paper_text(self, paper_id: str) -> tuple[dict[str, Any], str, str]:
        """(paper, text for the extraction model, analysis_basis), as in `_step_claude`."""
        (paper,) = self._papers([paper_id])
        row = self.con.execute(
            "SELECT fulltext_access, oa_pdf_url FROM extract_papers WHERE paper_id = ?",
            [paper_id],
        ).fetchone()
        text, basis = self._text_for(paper, (row[0] or "", row[1] or "") if row else ("", ""))
        self._check_length(paper_id, text)
        return paper, text, basis

    def _check_length(self, paper_id: str, text: str) -> None:
        """Store the text length; a text above `max_fulltext_chars` is an error, never cut."""
        self.con.execute("UPDATE extract_papers SET text_chars = ? WHERE paper_id = ?",
                         [len(text), paper_id])
        if len(text) > self.cfg.max_fulltext_chars:
            raise FulltextTooLongError(
                f"full text has {len(text):,} characters, more than max_fulltext_chars "
                f"({self.cfg.max_fulltext_chars:,}); raise the limit to analyze it")

    def _step_access(self, paper: dict[str, Any]) -> None:
        start = time.monotonic()
        # Taken over from `fulltext check` when it already checked the paper.
        row = self.con.execute(
            "SELECT status, url, pdf_url FROM paper_access WHERE paper_id = ?",
            [paper["paper_id"]],
        ).fetchone()
        if row is not None:
            acc = Access(row[0], url=row[1] or "", pdf_url=row[2] or "")
        else:
            year = paper["submitted_at"].year if paper["submitted_at"] else None
            has_xml = (bool(paper["pmcid"])
                       and self.access.epmc_fulltext_xml(paper["pmcid"]) is not None)
            acc = self.access.check(paper["doi"] or "", paper["pmcid"] or "", year, has_xml)
            store_access(self.con, paper["paper_id"], acc)
        self.con.execute(
            "UPDATE extract_papers SET fulltext_access = ?, access_url = ?, oa_pdf_url = ? "
            "WHERE paper_id = ?",
            [acc.status, acc.url, acc.pdf_url, paper["paper_id"]],
        )
        set_status(self.con, paper["paper_id"], "access", "done")
        log_usage(self.con, paper["paper_id"], "access", time.monotonic() - start)

    def _step_claude(self, paper: dict[str, Any], via_fallback: bool = False) -> None:
        start = time.monotonic()
        try:
            self._extract(paper, via_fallback)
        finally:
            # Also failed and paused calls count against the plan.
            calls = self.claude.pop_calls() + (self.fallback.pop_calls() if self.fallback
                                               else [])
            if calls:
                log_usage(self.con, paper["paper_id"], "claude", time.monotonic() - start,
                          calls)

    def _extract(self, paper: dict[str, Any], via_fallback: bool = False) -> None:
        """Gemma, or the fallback for a paper from its queue (`via_fallback`)."""
        row = self.con.execute(
            "SELECT fulltext_access, oa_pdf_url FROM extract_papers WHERE paper_id = ?",
            [paper["paper_id"]],
        ).fetchone()
        text, basis = self._text_for(paper, (row[0] or "", row[1] or "") if row else ("", ""))
        route = self.con.execute(
            "SELECT route FROM paper_access WHERE paper_id = ?", [paper["paper_id"]]
        ).fetchone()
        if basis == "abstract":
            if route and route[0] in RETRIEVABLE:
                message = f"full text ({route[0]}) not retrievable right now"
            else:
                message = "no full text"
            # Findings of an earlier extraction would no longer match the marking.
            self.con.execute(
                "INSERT INTO extract_findings_history BY NAME "
                "SELECT *, now() AS replaced_at FROM extract_findings WHERE paper_id = ?",
                [paper["paper_id"]],
            )
            self.con.execute("DELETE FROM extract_findings WHERE paper_id = ?",
                             [paper["paper_id"]])
            self.con.execute(
                "UPDATE extract_papers SET analysis_basis = ?, extraction_version = NULL "
                "WHERE paper_id = ?", [NO_FULLTEXT, paper["paper_id"]])
            set_status(self.con, paper["paper_id"], "claude", "error", message)
            self.echo(f"  {message}: not analyzed; --retry-errors tries again")
            raise FulltextMissingError(message)
        try:
            self._check_length(paper["paper_id"], text)
        except FulltextTooLongError as e:
            set_status(self.con, paper["paper_id"], "claude", "error", str(e))
            self.echo(f"  {e}")
            raise
        pid = paper["paper_id"]
        reason = self._fallback_reason(pid) if self.fallback else None
        if via_fallback and reason is None:
            # Never sent to Gemma: the text alone does not fit its context.
            assert isinstance(self.claude, OllamaBackend)
            reason = (f"{self.claude.version_tag}: needs num_ctx >= "
                      f"{self._estimated_ctx(len(text)):,} (estimated from the text), has "
                      f"{self.claude.num_ctx:,}")
            self.con.execute("UPDATE extract_papers SET fallback_reason = ? "
                             "WHERE paper_id = ?", [reason, pid])
        elif not via_fallback and reason is not None:
            via_fallback = True
        if not via_fallback:
            try:
                result = self.claude.ask(self.system_prompt, text, PaperExtraction, self.schema)
                backend = self.claude
                self._timeouts = 0
            except UsageLimitError as e:
                raise PipelinePausedError(f"Claude usage limit reached: {e}", e.reset) from e
            except ClaudeUnavailableError as e:
                raise PipelinePausedError(str(e), e.reset) from e
            except ClaudeError as e:
                if isinstance(e, OllamaTimeoutError):
                    self._timeouts += 1
                    if self._timeouts >= MAX_TIMEOUTS:
                        raise PipelinePausedError(
                            f"{MAX_TIMEOUTS} papers in a row without an answer from Ollama; "
                            "check `ollama ps` or restart Ollama") from e
                if not self.fallback:
                    set_status(self.con, pid, "claude", "error", str(e)[:500])
                    raise
                reason = f"{self.claude.version_tag}: {e}"[:500]
                self.con.execute("UPDATE extract_papers SET fallback_reason = ? "
                                 "WHERE paper_id = ?", [reason, pid])
                # Into the queue: Claude takes it by priority, maybe right away.
                set_status(self.con, pid, "claude", "waiting",
                           f"queued for {self.fallback.version_tag}")
                self.echo(f"  {e}; queued for {self.fallback.version_tag}")
                raise FallbackWaitingError(reason) from e
        if via_fallback:
            assert reason is not None
            result = self._ask_fallback(pid, text, reason)
            backend = self.fallback
        else:
            self.con.execute("UPDATE extract_papers SET fallback_reason = NULL "
                             "WHERE paper_id = ?", [pid])
        version = f"{backend.version_tag} / prompt {PROMPT_VERSION} / {datetime.now():%Y-%m-%d}"
        self._replace_findings(paper["paper_id"], result, version, text)
        self.con.execute(
            "UPDATE extract_papers SET analysis_basis = ?, covariates = ?, "
            "found_biomarkers = ?, extraction_version = ? WHERE paper_id = ?",
            [basis, _join(result.covariates), _join(result.found_biomarkers), version,
             paper["paper_id"]],
        )
        set_status(self.con, paper["paper_id"], "claude", "done")

    def _fallback_reason(self, paper_id: str) -> str | None:
        """How the Ollama model failed on the paper before; then it goes to the fallback.
        Not a context that the current --num-ctx fits: then Gemma tries again."""
        row = self.con.execute("SELECT fallback_reason FROM extract_papers WHERE paper_id = ?",
                               [paper_id]).fetchone()
        if not row or not row[0]:
            return None
        needed = CTX_RE.search(row[0])
        if needed and int(needed.group(1).replace(",", "")) <= self._num_ctx():
            return None
        return row[0]

    def _num_ctx(self) -> int:
        return self.claude.num_ctx if isinstance(self.claude, OllamaBackend) else 0

    def _estimated_ctx(self, text_chars: int) -> int:
        """Context Gemma needs for a text, as its own check before sending it."""
        assert isinstance(self.claude, OllamaBackend)
        system = len(system_text(self.system_prompt, self.schema))
        return int((system + text_chars) / CHARS_PER_TOKEN + self.claude.num_predict)

    def _queue_sql(self) -> tuple[str, list[Any]]:
        """Papers for the fallback with their priority: those Gemma failed on (not by a
        context the current --num-ctx fits) and those whose text does not fit it."""
        assert isinstance(self.claude, OllamaBackend)
        # Stored lengths: of the text sent before, else of the fetched full text.
        estimated = (f"(({len(system_text(self.system_prompt, self.schema))} "
                     f"+ COALESCE(e.text_chars, f.text_chars, 0)) / {CHARS_PER_TOKEN} "
                     f"+ {self.claude.num_predict})")
        sql = f"""
            WITH q AS (
                SELECT e.paper_id, e.sample_rank, e.fallback_reason IS NOT NULL AS failed,
                       {CTX_SQL} AS reason_ctx, {estimated} AS estimated_ctx
                FROM extract_papers e LEFT JOIN paper_fulltext f ON f.paper_id = e.paper_id
                WHERE e.selected AND NOT EXISTS (
                    SELECT 1 FROM extract_jobs j WHERE j.paper_id = e.paper_id
                    AND j.step = 'claude' AND j.status IN ('done', 'error'))
            )
            SELECT paper_id, CASE WHEN failed AND reason_ctx IS NULL THEN 1
                                  WHEN COALESCE(reason_ctx, estimated_ctx) > ? THEN 2
                                  ELSE 3 END AS priority
            FROM q
            WHERE (failed AND (reason_ctx IS NULL OR reason_ctx > ?))
               OR (NOT failed AND estimated_ctx > ?)
        """
        num_ctx = self.claude.num_ctx
        return sql, [self.cfg.fallback_local_ctx, num_ctx, num_ctx]

    def _queue(self, limit: int | None = None) -> list[tuple[str, int]]:
        sql, params = self._queue_sql()
        return [(r[0], r[1]) for r in self.con.execute(
            f"SELECT paper_id, priority FROM ({sql}) JOIN extract_papers USING (paper_id) "
            f"ORDER BY priority, sample_rank {f'LIMIT {int(limit)}' if limit else ''}",
            params).fetchall()]

    def _queue_counts(self) -> dict[int, int]:
        sql, params = self._queue_sql()
        return dict(self.con.execute(
            f"SELECT priority, COUNT(*) FROM ({sql}) GROUP BY 1", params).fetchall())

    def claude_over_limit(self) -> str:
        """Why the fallback may not run now ('' if it may): a Claude refusal, or the last
        reported utilization of a window that has not reset yet above its maximum."""
        now = time.time()
        if now < self._blocked_until:
            return self._blocked
        row = self.con.execute(
            "SELECT five_hour_util, five_hour_resets, seven_day_util, seven_day_resets "
            "FROM extract_usage WHERE five_hour_util IS NOT NULL OR seven_day_util IS NOT NULL "
            "ORDER BY logged_at DESC LIMIT 1").fetchone()
        if row is None:
            return ""
        for name, util, resets, limit in (
                ("5-hour", row[0], row[1], self.cfg.claude_max_five_hour_util),
                ("weekly", row[2], row[3], self.cfg.claude_max_seven_day_util)):
            if util is None or (resets and resets <= now) or util * 100 < limit:
                continue
            until = f", resets {datetime.fromtimestamp(resets):%Y-%m-%d %H:%M}" if resets else ""
            return f"Claude {name} usage at {util:.0%} (max {limit:.0f}%{until})"
        return ""

    def _ask_fallback(self, paper_id: str, text: str, reason: str) -> PaperExtraction:
        assert self.fallback is not None
        limit = self.cfg.fallback_max_chars
        if len(text) > limit:
            message = (f"too long for the fallback ({len(text):,} characters, more than "
                       f"fallback_max_chars {limit:,}; maybe a whole issue: add the article's "
                       f"PDF); after {reason}")[:500]
            set_status(self.con, paper_id, "claude", "error", message)
            self.echo(f"  {message[:120]}")
            raise ClaudeError(message)
        over = self.claude_over_limit()
        if not over:
            try:
                return self.fallback.ask(self.fallback_prompt, text, PaperExtraction,
                                         self.fallback_schema)
            except UsageLimitError as e:
                over = f"Claude usage limit reached{f' (resets {e.reset})' if e.reset else ''}"
                epoch = self.fallback.last_reset_epoch
                self._blocked_until = epoch if epoch and epoch > time.time() else (
                    time.time() + 3600)
                self._blocked = over
            except ClaudeUnavailableError as e:
                over = f"Claude not available: {e}"[:300]
                self._blocked_until, self._blocked = time.time() + 3600, over
            except ClaudeError as e:
                set_status(self.con, paper_id, "claude", "error",
                           f"Claude fallback failed: {e}; after {reason}"[:500])
                raise
        set_status(self.con, paper_id, "claude", "waiting", f"waiting: {over}"[:500])
        self.echo(f"  waits for {self.fallback.version_tag}: {over}")
        raise FallbackWaitingError(over)

    def _replace_findings(self, paper_id: str, result: PaperExtraction, version: str,
                          text: str) -> None:
        self.con.execute(
            "INSERT INTO extract_findings_history BY NAME "
            "SELECT *, now() AS replaced_at FROM extract_findings WHERE paper_id = ?",
            [paper_id],
        )
        self.con.execute("DELETE FROM extract_findings WHERE paper_id = ?", [paper_id])
        for i, f in enumerate(unique_findings(result.biomarkers)):
            values = f.model_dump()
            # Store the passage exactly as in the paper, so it can be searched there.
            values["evidence_quote"], found = fulltext.checked_quote(values["evidence_quote"], text)
            row = [
                _join(v) if isinstance(v, list) else v
                for v in (values[k] for k in FINDING_FIELDS)
            ]
            self.con.execute(
                "INSERT INTO extract_findings (paper_id, finding_idx, "
                f"{', '.join(FINDING_FIELDS)}, claude_confidence, extraction_version, "
                f"quote_in_text, cites_other_work, without_result) "
                f"VALUES (?, ?, {', '.join('?' for _ in FINDING_FIELDS)}, ?, ?, ?, ?, ?)",
                [paper_id, i, *row, f.confidence, version, found,
                 "yes" if fulltext.cites_other_work(values["evidence_quote"], text) else "",
                 "yes" if fulltext.without_result(values["effect_size_performance"],
                                                  values["evidence_quote"]) else ""],
            )

    async def _step_jev_fields(self, paper: dict[str, Any]) -> None:
        cov = self.con.execute(
            "SELECT covariates FROM extract_papers WHERE paper_id = ?", [paper["paper_id"]]
        ).fetchone()[0] or ""
        rows = self.con.execute(
            "SELECT finding_idx, biomarker, calculation, use_case, physiological_interpretation, "
            "evidence_quote FROM extract_findings WHERE paper_id = ? ORDER BY finding_idx",
            [paper["paper_id"]],
        ).fetchall()
        findings = [
            dict(zip(("finding_idx", "biomarker", "calculation", "use_case",
                      "physiological_interpretation", "evidence_quote"), r))
            for r in rows
        ]
        start, mark = time.monotonic(), self.engine.mark()
        try:
            pf = await paper_fields(self.engine, paper, [c for c in cov.split("; ") if c])
            ff = await finding_fields(self.engine, paper, findings) if findings else []
        except DecisionError as e:
            raise PipelinePausedError(f"Jev not reachable: {e}") from e
        self.con.execute(
            "UPDATE extract_papers SET paradigm = ?, paradigm_conf = ?, covariates_checked_p = ? "
            "WHERE paper_id = ?",
            [pf["paradigm"], pf["paradigm_conf"], pf["covariates_checked_p"], paper["paper_id"]],
        )
        for f, v in zip(findings, ff):
            roles = [r for r, p in v["roles"].items() if p >= 0.5]
            self.con.execute(
                "UPDATE extract_findings SET signal_domain = ?, signal_domain_conf = ?, "
                "condition_category = ?, condition_conf = ?, direction = ?, direction_conf = ?, "
                "biomarker_role = ?, roles_json = ? WHERE paper_id = ? AND finding_idx = ?",
                [v["signal_domain"], v["signal_domain_conf"], v["condition_category"],
                 v["condition_conf"], v["direction"], v["direction_conf"], _join(roles),
                 json.dumps(v["roles"]), paper["paper_id"], f["finding_idx"]],
            )
        set_status(self.con, paper["paper_id"], "jev_fields", "done")
        log_usage(self.con, paper["paper_id"], "jev_fields", time.monotonic() - start,
                  jev=self.engine.since(mark))

    def _step_vocabulary(self) -> None:
        """Map new biomarker names and processes (cognitive and physiological hierarchy);
        a failure never stops the extraction."""
        model, batch = self.vocabulary
        self.echo(f"Mapping new biomarker names and processes with {model.version_tag} ...")
        start = time.monotonic()
        try:
            names, processes = build_all(
                self.con, model, batch,
                warn=lambda s: self.echo(f"  Warning: {s}; sent again next time."))
            self.echo(f"  {names} new biomarker names and {processes} new processes sent.")
        except ClaudeError as e:
            self.echo(f"  Names not mapped now ({e}); the next time maps them.")
        finally:
            log_usage(self.con, None, "vocabulary", time.monotonic() - start, model.pop_calls())

    def _checkpoint(self) -> None:
        if self.vocabulary:
            self._step_vocabulary()
        if self.backup:
            self.echo("Backing up ...")
            start = time.monotonic()
            try:
                run_backup(self.con, self.backup, self.echo)
            except (OSError, duckdb.Error, BackupError) as e:
                self.echo(f"  Warning: backup failed ({e}); the next checkpoint tries again.")
            log_usage(self.con, None, "backup", time.monotonic() - start)

    async def _process(self, paper: dict[str, Any], via_fallback: bool = False) -> bool | None:
        """Run the missing steps of one paper; False if the extraction failed, None if the
        paper waits for the fallback model."""
        done = done_steps(self.con, paper["paper_id"])
        if "access" not in done:
            self._step_access(paper)
        if "claude" not in done:
            try:
                self._step_claude(paper, via_fallback)
            except FallbackWaitingError:
                return None
            except (ClaudeError, FulltextMissingError):
                return False
        if "jev_fields" not in done:
            await self._step_jev_fields(paper)
        return True

    # ---------- run ----------

    async def run(self, limit: int, seed: int, retry_errors: bool = False) -> RunResult:
        result = RunResult()
        try:
            result.duplicates_skipped = self.prepare(seed)
            selected_ids = [
                r[0] for r in self.con.execute(
                    "SELECT paper_id FROM extract_papers WHERE selected"
                ).fetchall()
            ]
            matched, unmatched = fulltext.scan_pdf_folder(
                self.con, self.pdf_dir, selected_ids or ["-"]
            )
            if matched:
                self.echo(f"{matched} new PDF(s) matched; these papers are re-extracted.")
                for (pid,) in self.con.execute(
                    "SELECT DISTINCT paper_id FROM extract_pdfs WHERE paper_id IS NOT NULL"
                ).fetchall():
                    basis = self.con.execute(
                        "SELECT analysis_basis FROM extract_papers WHERE paper_id = ?", [pid]
                    ).fetchone()
                    if basis and basis[0] != "fulltext (PDF)":
                        reset_steps(self.con, pid, ("claude", "jev_fields"))
            if unmatched:
                self.echo(f"{len(unmatched)} PDF(s) could not be matched: "
                          + ", ".join(p.name for p in unmatched[:10]))

            result.triaged = await self._triage_until(limit)

            if retry_errors:
                if self.fallback:
                    # Gemma would give the same answer again: straight to the fallback
                    # (papers too long for the context only if --num-ctx is still too small).
                    self.con.execute(
                        "UPDATE extract_papers e SET fallback_reason = COALESCE("
                        "e.fallback_reason, j.message) FROM extract_jobs j "
                        "WHERE j.paper_id = e.paper_id AND j.step = 'claude' "
                        "AND j.status = 'error' AND ("
                        + " OR ".join("j.message LIKE ?" for _ in FALLBACK_AT_RETRY) + ")",
                        list(FALLBACK_AT_RETRY))
                self.con.execute("DELETE FROM extract_jobs WHERE status = 'error'")
            todo = [
                r[0] for r in self.con.execute(
                    """
                    SELECT e.paper_id FROM extract_papers e WHERE e.selected
                    AND (SELECT COUNT(*) FROM extract_jobs j WHERE j.paper_id = e.paper_id
                         AND j.status = 'done' AND j.step IN ('access', 'claude', 'jev_fields')) < 3
                    AND NOT EXISTS (SELECT 1 FROM extract_jobs j WHERE j.paper_id = e.paper_id
                         AND j.step = 'claude' AND j.status = 'error')
                    ORDER BY EXISTS (SELECT 1 FROM extract_jobs j WHERE j.paper_id = e.paper_id
                         AND j.step = 'claude' AND j.status = 'waiting') DESC, e.sample_rank
                    """
                ).fetchall()
            ]
            if self.fallback:
                # Gemma gets the rest; the queue is asked again before every paper.
                queued = {pid for pid, _ in self._queue()}
                todo = [pid for pid in todo if pid not in queued]
                counts = self._queue_counts()
                self.echo(f"For {self.fallback.version_tag}: " + ", ".join(
                    f"{counts.get(k, 0):,} {name}" for k, name in QUEUE_PRIORITIES.items())
                    + f"; for {self.claude.version_tag}: {len(todo):,}")
            result.selected = self._selected_count()
            self._started = datetime.now().isoformat(timespec="seconds")
            self._done_at_start = self.con.execute(
                "SELECT COUNT(*) FROM extract_jobs WHERE step = 'claude' AND status = 'done'"
            ).fetchone()[0]
            gemma = self._papers(todo)
            i = 0
            while True:
                self._check_stop()
                paper, via_fallback, label = None, False, ""
                if self.fallback and not self.claude_over_limit():
                    nxt = self._queue(1)
                    if nxt:
                        (paper,), via_fallback = self._papers([nxt[0][0]]), True
                        label = f" ({self.fallback.version_tag}: {QUEUE_PRIORITIES[nxt[0][1]]})"
                if paper is None and gemma:
                    paper = gemma.pop(0)
                if paper is None:
                    over = self.claude_over_limit() if self.fallback else ""
                    if over and self.wait_for_fallback and self._queue(1):
                        self._progress(stage="waiting for Claude", current="", position="",
                                       waiting_reason=over)
                        self._sleep(WAIT_STEP_SEC)
                        continue
                    break
                i += 1
                self.echo(f"[{i}] {paper['paper_id']}{label}  {paper['title'][:80]}")
                outcome = await self._process(paper, via_fallback)
                if outcome:
                    result.completed += 1
                    every = self.cfg.checkpoint_every
                    if every and result.completed % every == 0:
                        self._checkpoint()
                elif outcome is False:
                    result.errors.append(paper["paper_id"])
                self._progress(stage="extract", current=paper["paper_id"],
                               position=f"{i}/{i + len(gemma)}")
            if self.fallback:
                result.waiting = [pid for pid, _ in self._queue()]
            else:
                result.waiting = [r[0] for r in self.con.execute(
                    "SELECT paper_id FROM extract_jobs WHERE step = 'claude' "
                    "AND status = 'waiting'").fetchall()]
        except PipelinePausedError as e:
            result.paused, result.reset = e.reason, e.reset
        finally:
            every = self.cfg.checkpoint_every
            if every and result.completed % every:
                self._checkpoint()
            self.control.write_progress(
                running=False, paused=result.paused, reset=result.reset,
                selected=self._selected_count(), completed_this_run=result.completed,
                errors=result.errors,
                done_per_step=dict(self.con.execute(
                    "SELECT step, COUNT(*) FROM extract_jobs WHERE status = 'done' GROUP BY 1"
                ).fetchall()),
            )
        return result


def run_pipeline(pipeline: ExtractionPipeline, limit: int, seed: int,
                 retry_errors: bool = False) -> RunResult:
    return asyncio.run(pipeline.run(limit, seed, retry_errors))
