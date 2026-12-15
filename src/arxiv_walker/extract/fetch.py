"""`fulltext fetch`: download the open-access full texts of a collection ahead of time.

Europe PMC XML (gzip) and open-access PDFs are kept in the data directory under
names derived from PMCID and paper id, so the folder can be copied to another
machine. The extraction then reads them from there instead of waiting for the
download, and the stored text lengths show which context a model needs.
"""

from __future__ import annotations

import statistics
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

from arxiv_walker.extract import fulltext
from arxiv_walker.extract.access import ROUTE_OA_PDF, ROUTE_PMC_XML, AccessChecker
from arxiv_walker.extract.claude_cli import load_prompt
from arxiv_walker.extract.jobs import RunControl, create_extract_schema
from arxiv_walker.extract.ollama_backend import estimated_prompt_tokens, system_text
from arxiv_walker.extract.schema import json_schema

# Papers downloaded between two writes to the database.
BATCH = 40
# Ollama contexts the length report counts papers for.
CONTEXT_STEPS = (32768, 49152, 65536, 98304, 131072)


@dataclass
class FetchResult:
    fetched: int = 0
    failed: int = 0
    total_done: int = 0
    total: int = 0
    paused: str = ""


def fetch_candidates(
    con: duckdb.DuckDBPyConnection, collection: str, ids: list[str] | None = None
) -> list[dict[str, Any]]:
    """Papers of the collection with an open-access full text, in a fixed random order.

    Papers already selected for extraction come first, so test runs find their texts.
    """
    id_filter = f"AND p.paper_id IN ({', '.join('?' for _ in ids)})" if ids else ""
    rows = con.execute(
        f"""
        SELECT p.paper_id, p.title, p.abstract, coalesce(p.pmcid, ''), a.route,
               coalesce(a.url, ''), coalesce(a.pdf_url, '')
        FROM collection_members m JOIN papers p USING (paper_id)
        JOIN paper_access a USING (paper_id)
        LEFT JOIN extract_papers e USING (paper_id)
        WHERE m.collection_id = ? AND a.route IN (?, ?) {id_filter}
        ORDER BY coalesce(e.selected, false) DESC, md5(p.paper_id)
        """,
        [collection, ROUTE_PMC_XML, ROUTE_OA_PDF, *(ids or [])],
    ).fetchall()
    cols = ("paper_id", "title", "abstract", "pmcid", "route", "url", "pdf_url")
    return [dict(zip(cols, r)) for r in rows]


def fetch_one(access: AccessChecker, pdf_dir: Path, paper: dict[str, Any]) -> tuple:
    """(source, status, text_chars, message) after making sure the file is stored."""
    title, abstract = paper["title"], paper["abstract"]
    if paper["route"] == ROUTE_PMC_XML:
        pmcid = paper["pmcid"] or paper["url"].rsplit("/", 1)[-1]
        xml = access.epmc_fulltext_xml(pmcid) if pmcid.startswith("PMC") else None
        body = fulltext.jats_body(xml) if xml else ""
        if not body:
            return ROUTE_PMC_XML, "failed", None, f"no XML from Europe PMC for {pmcid}"
        return (ROUTE_PMC_XML, "ok",
                len(fulltext.compose_text(title, abstract, body, "Full text")), "")
    path = fulltext.oa_pdf_path(pdf_dir, paper["paper_id"])
    if not path.exists() and not access.download(paper["pdf_url"], path):
        return ROUTE_OA_PDF, "failed", None, f"no PDF from {paper['pdf_url']}"
    body = fulltext.pdf_text(path)
    if not body:
        return ROUTE_OA_PDF, "failed", None, "PDF without extractable text"
    return (ROUTE_OA_PDF, "ok",
            len(fulltext.compose_text(title, abstract, body, "Full text (open-access PDF)")), "")


def run_fetch(
    con: duckdb.DuckDBPyConnection,
    collection: str,
    make_access: Callable[[], AccessChecker],
    pdf_dir: Path,
    control: RunControl,
    limit: int = 0,
    ids: list[str] | None = None,
    parallel: int = 4,
    retry_failed: bool = False,
    echo: Callable[[str], None] = print,
) -> FetchResult:
    """Download missing full texts; `limit` counts all fetched papers of the collection."""
    create_extract_schema(con)
    papers = fetch_candidates(con, collection, ids)
    status = dict(con.execute("SELECT paper_id, status FROM paper_fulltext").fetchall())
    done = sum(1 for p in papers if status.get(p["paper_id"]) == "ok"
               or (status.get(p["paper_id"]) == "failed" and not retry_failed))
    todo = [p for p in papers if p["paper_id"] not in status
            or (retry_failed and status[p["paper_id"]] == "failed")]
    if limit > 0:
        todo = todo[: max(0, limit - done)]
    result = FetchResult(total_done=done, total=len(papers))
    started = datetime.now().isoformat(timespec="seconds")

    def progress(running: bool) -> None:
        control.write_progress(collection=collection, fetched=result.total_done,
                               total=len(papers), failed=result.failed, running=running,
                               started_at=started, done_at_start=done,
                               paused=result.paused)

    progress(True)

    local = threading.local()

    def fetch(paper: dict[str, Any]) -> tuple:
        if not hasattr(local, "access"):
            local.access = make_access()
        try:
            return fetch_one(local.access, pdf_dir, paper)
        except Exception as e:  # a broken file or answer must not stop the whole run
            return paper["route"], "failed", None, f"{type(e).__name__}: {e}"[:300]

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        for start in range(0, len(todo), BATCH):
            if control.should_stop():
                result.paused = "stopped by user"
                break
            batch = todo[start : start + BATCH]
            now = datetime.now().replace(microsecond=0)
            for paper, (source, st, chars, message) in zip(batch, pool.map(fetch, batch)):
                con.execute("INSERT OR REPLACE INTO paper_fulltext VALUES (?, ?, ?, ?, ?, ?)",
                            [paper["paper_id"], source, st, chars, message, now])
                if st == "ok":
                    result.fetched += 1
                else:
                    result.failed += 1
            result.total_done = done + result.fetched + result.failed
            progress(True)
            echo(f"  fetched {result.total_done}/{len(papers)} ({result.failed} failed)")
    progress(False)
    return result


def fetch_summary(
    con: duckdb.DuckDBPyConnection, collection: str, max_chars: int, num_predict: int
) -> dict[str, Any]:
    """Fetched texts of the collection, their lengths and the Ollama context they need."""
    exists = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'paper_fulltext'"
    ).fetchone()[0]
    if not exists:
        return {"fetched": 0}
    rows = con.execute(
        "SELECT f.source, f.status, f.text_chars FROM collection_members m "
        "JOIN paper_fulltext f USING (paper_id) WHERE m.collection_id = ?", [collection]
    ).fetchall()
    chars = sorted(r[2] for r in rows if r[1] == "ok")
    system = len(system_text(load_prompt("extract_prompt_en.md"), json_schema()))
    needed = [estimated_prompt_tokens(system, c) + num_predict for c in chars]

    def pct(q: float) -> int:
        return chars[min(len(chars) - 1, int(q * len(chars)))] if chars else 0

    return {
        "fetched": len(rows),
        "by_status": dict(Counter((r[0], r[1]) for r in rows)),
        "chars": {"median": int(statistics.median(chars)) if chars else 0,
                  "p90": pct(0.9), "p99": pct(0.99), "max": chars[-1] if chars else 0},
        "over_max_chars": sum(1 for c in chars if c > max_chars),
        "fits_context": {ctx: sum(1 for n in needed if n <= ctx) for ctx in CONTEXT_STEPS},
        "ok": len(chars),
    }
