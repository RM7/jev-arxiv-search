from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

import httpx

from arxiv_walker.ingest.normalize import normalize_arxiv_id, normalize_doi, title_key

ProgressCallback = Callable[[int, int], None]


class SourceError(Exception):
    pass


@dataclass
class SourceRecord:
    """One paper as returned by an external source, already normalized."""

    source: str
    title: str
    abstract: str = ""
    doi: str = ""
    pmid: str = ""
    pmcid: str = ""
    arxiv_id: str = ""
    native_id: str = ""
    journal: str = ""
    published: datetime | None = None
    authors: list[str] = field(default_factory=list)
    is_preprint: bool = False

    def __post_init__(self) -> None:
        self.doi = normalize_doi(self.doi)
        self.pmcid = self.pmcid.strip().upper()
        self.arxiv_id = normalize_arxiv_id(self.arxiv_id)

    @property
    def paper_id(self) -> str:
        """Id for a new paper. PubMed ids win, so PubMed and Europe PMC agree."""
        if self.pmid:
            return f"pmid:{self.pmid}"
        if self.pmcid:
            return f"pmc:{self.pmcid}"
        if self.arxiv_id:
            return f"arxiv:{self.arxiv_id}"
        if self.native_id:
            return f"{self.source}:{self.native_id}"
        return f"doi:{self.doi}"

    def identifiers(self) -> list[tuple[str, str]]:
        ids = [
            ("pmid", self.pmid),
            ("doi", self.doi),
            ("pmcid", self.pmcid),
            ("arxiv", self.arxiv_id),
            ("title_key", title_key(self.title)),
        ]
        return [(t, v) for t, v in ids if v]


@runtime_checkable
class SourceAdapter(Protocol):
    name: str

    def count(self, query: str) -> int:
        ...

    def fetch(
        self, query: str, progress: ProgressCallback | None = None
    ) -> Iterator[SourceRecord]:
        ...


class HttpSource:
    """Shared HTTP handling: rate limiting and retries on 429/5xx."""

    min_interval_sec: float = 0.0

    def __init__(
        self,
        timeout_sec: float = 60.0,
        max_retries: int = 4,
        _transport: httpx.BaseTransport | None = None,
        _sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = httpx.Client(
            transport=_transport,
            timeout=httpx.Timeout(timeout_sec),
            headers={"User-Agent": "arxiv-walker (literature search tool)"},
        )
        self._max_retries = max_retries
        self._sleep = _sleep
        self._last_request = 0.0

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(self._max_retries + 1):
            wait = self.min_interval_sec - (time.monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = time.monotonic()
            try:
                response = self._client.request(method, url, **kwargs)
            except httpx.TransportError as e:
                if attempt < self._max_retries:
                    self._sleep(2 ** attempt)
                    continue
                raise SourceError(f"Request to {url} failed: {e}") from e

            if response.status_code == 200:
                return response
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < self._max_retries:
                    self._sleep(2 ** attempt)
                    continue
            raise SourceError(f"HTTP {response.status_code} from {url}: {response.text[:300]}")
        raise SourceError(f"Max retries exceeded for {url}")

    def close(self) -> None:
        self._client.close()
