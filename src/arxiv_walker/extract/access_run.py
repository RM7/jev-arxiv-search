"""`fulltext check`: full-text access for all papers of a collection.

Europe PMC is asked in batches (full-text XML and open-access PDF links for
many papers per request); Unpaywall and the EZB licence check run per paper,
in parallel, only for papers without a full text from Europe PMC.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import duckdb

from arxiv_walker.extract.access import UNKNOWN, Access, AccessChecker, EpmcRecord, epmc_key
from arxiv_walker.extract.jobs import RunControl, create_extract_schema

# Papers per Europe PMC request and per write to the database.
EPMC_BATCH = 200


@dataclass
class AccessRunResult:
    checked: int = 0
    total_checked: int = 0
    total: int = 0
    paused: str = ""


def collection_papers(con: duckdb.DuckDBPyConnection, collection: str) -> list[dict[str, Any]]:
    rows = con.execute(
        """
        SELECT p.paper_id, coalesce(p.pmid, ''), coalesce(p.pmcid, ''), coalesce(p.doi, ''),
               p.submitted_at
        FROM collection_members m JOIN papers p USING (paper_id)
        WHERE m.collection_id = ?
        -- Fixed random order, so a --limit run is a fair sample.
        ORDER BY md5(p.paper_id)
        """,
        [collection],
    ).fetchall()
    return [
        {"paper_id": r[0], "pmid": r[1], "pmcid": r[2], "doi": r[3],
         "year": r[4].year if r[4] else None}
        for r in rows
    ]


def store_access(con: duckdb.DuckDBPyConnection, paper_id: str, acc: Access) -> None:
    con.execute(
        "INSERT OR REPLACE INTO paper_access VALUES (?, ?, ?, ?, ?, ?, ?)",
        [paper_id, acc.route, acc.status, acc.url, acc.pdf_url, "; ".join(acc.issns),
         datetime.now().replace(microsecond=0)],
    )


def run_access_check(
    con: duckdb.DuckDBPyConnection,
    collection: str,
    make_checker: Callable[[], AccessChecker],
    control: RunControl,
    limit: int = 0,
    parallel: int = 8,
    echo: Callable[[str], None] = print,
) -> AccessRunResult:
    """Check papers not checked yet; `limit` counts all checked papers (0 = all)."""
    create_extract_schema(con)
    papers = collection_papers(con, collection)
    done = {r[0] for r in con.execute("SELECT paper_id FROM paper_access").fetchall()}
    checked_before = sum(1 for p in papers if p["paper_id"] in done)
    todo = [p for p in papers if p["paper_id"] not in done]
    if limit > 0:
        todo = todo[: max(0, limit - checked_before)]
    result = AccessRunResult(total_checked=checked_before, total=len(papers))

    main = make_checker()
    local = threading.local()

    def checker() -> AccessChecker:
        # One client per thread, each with its own rate limit; the licence cache is shared.
        if not hasattr(local, "checker"):
            local.checker = make_checker()
            local.checker.jop_cache = main.jop_cache
            local.checker._jop_lock = main._jop_lock
        return local.checker

    def check(paper: dict[str, Any], epmc: EpmcRecord | None) -> Access:
        try:
            return checker().check(
                paper["doi"], (epmc.pmcid if epmc else "") or paper["pmcid"], paper["year"],
                has_pmc_xml=bool(epmc and epmc.xml), epmc=epmc,
            )
        except (ValueError, KeyError, AttributeError):
            # Unexpected answer of a service (e.g. broken JSON): unknown, not a crash.
            return Access(UNKNOWN)

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        for start in range(0, len(todo), EPMC_BATCH):
            if control.should_stop():
                result.paused = "stopped by user"
                break
            batch = todo[start : start + EPMC_BATCH]
            keys = {p["paper_id"]: epmc_key(p["paper_id"], p["pmid"]) for p in batch}
            records = main.epmc_records([k for k in keys.values() if k])
            epmc = {pid: records.get(k) if k else None for pid, k in keys.items()}
            accesses = list(pool.map(lambda p: check(p, epmc[p["paper_id"]]), batch))
            for paper, acc in zip(batch, accesses):
                store_access(con, paper["paper_id"], acc)
            result.checked += len(batch)
            result.total_checked = checked_before + result.checked
            control.write_progress(collection=collection, checked=result.total_checked,
                                   total=len(papers))
            echo(f"  checked {result.total_checked}/{len(papers)}")
    if result.paused:
        control.write_progress(collection=collection, checked=result.total_checked,
                               total=len(papers), paused=result.paused)
    return result


def access_summary(con: duckdb.DuckDBPyConnection, collection: str) -> dict[str, Any]:
    exists = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'paper_access'"
    ).fetchone()[0]
    total = con.execute(
        "SELECT COUNT(*) FROM collection_members WHERE collection_id = ?", [collection]
    ).fetchone()[0]
    if not exists:
        return {"total": total, "checked": 0, "routes": {}, "status": {}}
    rows = con.execute(
        "SELECT a.route, a.status FROM collection_members m "
        "JOIN paper_access a USING (paper_id) WHERE m.collection_id = ?",
        [collection],
    ).fetchall()
    return {
        "total": total,
        "checked": len(rows),
        "routes": dict(Counter(r[0] for r in rows)),
        "status": dict(Counter(r[1] for r in rows)),
    }
