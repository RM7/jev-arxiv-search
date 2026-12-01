from __future__ import annotations

import html
import re
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import Any

import httpx

from arxiv_walker.ingest.normalize import collapse_ws
from arxiv_walker.sources.base import HttpSource, ProgressCallback, SourceRecord

# POST variant of /search: long queries exceed the URL limit of GET (HTTP 414).
SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/searchPOST"
PAGE_SIZE = 1000


def strip_markup(text: str | None) -> str:
    """Europe PMC abstracts contain HTML such as <h4>Background</h4>."""
    if not text:
        return ""
    text = re.sub(r"</h\d>", ": ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return collapse_ws(html.unescape(text)).replace(" :", ":")


def _parse_date(item: dict[str, Any]) -> datetime | None:
    first = item.get("firstPublicationDate")
    if first:
        try:
            return datetime.strptime(first, "%Y-%m-%d")
        except ValueError:
            pass
    year = item.get("pubYear")
    return datetime(int(year), 1, 1) if year and str(year).isdigit() else None


def parse_europepmc_result(item: dict[str, Any]) -> SourceRecord:
    src = item.get("source", "")
    journal = ((item.get("journalInfo") or {}).get("journal") or {}).get("title") or (
        (item.get("bookOrReportDetails") or {}).get("publisher") or ""
    )
    authors = [
        a.get("fullName", "")
        for a in (item.get("authorList") or {}).get("author", [])
        if a.get("fullName")
    ]
    return SourceRecord(
        source="europepmc",
        title=strip_markup(item.get("title")),
        abstract=strip_markup(item.get("abstractText")),
        doi=item.get("doi") or "",
        pmid=item.get("pmid") or "",
        pmcid=item.get("pmcid") or "",
        # Non-MED records (preprints, patents, ...) are keyed by source + id.
        native_id=f"{src.lower()}-{item.get('id', '')}" if src != "MED" else "",
        journal=collapse_ws(journal),
        published=_parse_date(item),
        authors=authors,
        is_preprint=src == "PPR",
    )


class EuropePMCSource(HttpSource):
    """Europe PMC REST search with cursor paging (includes medRxiv/bioRxiv)."""

    name = "europepmc"
    min_interval_sec = 0.1

    def __init__(
        self,
        _transport: httpx.BaseTransport | None = None,
        _sleep: Callable[[float], None] | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {"_transport": _transport}
        if _sleep is not None:
            kwargs["_sleep"] = _sleep
        super().__init__(**kwargs)

    def _search(self, query: str, cursor: str, page_size: int, result_type: str) -> dict:
        response = self._request(
            "POST",
            SEARCH_URL,
            data={
                "query": query,
                "format": "json",
                "resultType": result_type,
                "pageSize": page_size,
                "cursorMark": cursor,
            },
        )
        return response.json()

    def count(self, query: str) -> int:
        return int(self._search(query, "*", 1, "idlist").get("hitCount", 0))

    def fetch(
        self, query: str, progress: ProgressCallback | None = None
    ) -> Iterator[SourceRecord]:
        cursor = "*"
        done = 0
        while True:
            data = self._search(query, cursor, PAGE_SIZE, "core")
            results = (data.get("resultList") or {}).get("result", [])
            total = int(data.get("hitCount", 0))
            for item in results:
                yield parse_europepmc_result(item)
            done += len(results)
            if progress:
                progress(done, total)
            next_cursor = data.get("nextCursorMark")
            if not results or not next_cursor or next_cursor == cursor:
                return
            cursor = next_cursor
