from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from datetime import datetime
from typing import Any

import httpx

from arxiv_walker.ingest.normalize import collapse_ws
from arxiv_walker.sources.base import HttpSource, ProgressCallback, SourceError, SourceRecord

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# PubMed's ESearch cannot page past the first 10,000 results, so larger
# queries are split into publication-date ranges below this size.
MAX_PER_QUERY = 9999

MONTHS = {
    m: i for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
        start=1,
    )
}


def _text(el: ET.Element | None) -> str:
    return collapse_ws("".join(el.itertext())) if el is not None else ""


def _parse_date(el: ET.Element | None) -> datetime | None:
    if el is None:
        return None
    year_text = el.findtext("Year")
    if not year_text:
        # e.g. <MedlineDate>2019 Nov-Dec</MedlineDate>
        match = re.search(r"(1[89]|20)\d\d", el.findtext("MedlineDate") or "")
        return datetime(int(match.group(0)), 1, 1) if match else None
    month_text = (el.findtext("Month") or "1").strip().lower()
    month = int(month_text) if month_text.isdigit() else MONTHS.get(month_text[:3], 1)
    day_text = el.findtext("Day") or "1"
    try:
        return datetime(int(year_text), month, int(day_text) if day_text.isdigit() else 1)
    except ValueError:
        return datetime(int(year_text), 1, 1)


def parse_pubmed_xml(xml_text: str) -> list[SourceRecord]:
    root = ET.fromstring(xml_text)
    records: list[SourceRecord] = []
    for article in root.iter("PubmedArticle"):
        citation = article.find("MedlineCitation")
        if citation is None:
            continue
        art = citation.find("Article")
        if art is None:
            continue

        sections = []
        for part in art.findall("Abstract/AbstractText"):
            text = _text(part)
            label = part.get("Label")
            if text:
                sections.append(f"{label.capitalize()}: {text}" if label else text)

        ids = {
            a.get("IdType"): (a.text or "").strip()
            for a in article.findall("PubmedData/ArticleIdList/ArticleId")
        }
        doi = ids.get("doi") or next(
            (
                (e.text or "")
                for e in art.findall("ELocationID")
                if e.get("EIdType") == "doi"
            ),
            "",
        )

        authors = []
        for author in art.findall("AuthorList/Author"):
            name = author.findtext("CollectiveName") or " ".join(
                p for p in (author.findtext("ForeName"), author.findtext("LastName")) if p
            )
            if name:
                authors.append(collapse_ws(name))

        published = _parse_date(art.find("ArticleDate")) or _parse_date(
            art.find("Journal/JournalIssue/PubDate")
        )
        # PubMed also indexes bioRxiv/medRxiv preprints under their own PMID.
        pub_types = {t.text for t in art.findall("PublicationTypeList/PublicationType")}

        records.append(SourceRecord(
            source="pubmed",
            title=_text(art.find("ArticleTitle")),
            abstract=" ".join(sections),
            doi=doi,
            pmid=(citation.findtext("PMID") or "").strip(),
            pmcid=ids.get("pmc", ""),
            journal=collapse_ws(art.findtext("Journal/Title") or ""),
            published=published,
            authors=authors,
            is_preprint="Preprint" in pub_types,
        ))
    return records


class PubMedSource(HttpSource):
    """NCBI E-utilities: ESearch (history server) + EFetch XML."""

    name = "pubmed"

    def __init__(
        self,
        api_key: str | None = None,
        email: str | None = None,
        batch_size: int = 200,
        _transport: httpx.BaseTransport | None = None,
        _sleep: Callable[[float], None] | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {"_transport": _transport}
        if _sleep is not None:
            kwargs["_sleep"] = _sleep
        super().__init__(**kwargs)
        # NCBI allows 3 requests/s without an API key and 10/s with one.
        self.min_interval_sec = 0.11 if api_key else 0.34
        self._batch_size = batch_size
        self._base_params: dict[str, str] = {"db": "pubmed", "tool": "arxiv-walker"}
        if api_key:
            self._base_params["api_key"] = api_key
        if email:
            self._base_params["email"] = email

    def _esearch(self, query: str, history: bool = False) -> dict[str, Any]:
        data = {**self._base_params, "term": query, "retmode": "json", "retmax": "0"}
        if history:
            data["usehistory"] = "y"
        response = self._request("POST", f"{EUTILS}/esearch.fcgi", data=data)
        result = response.json().get("esearchresult", {})
        if "ERROR" in result:
            raise SourceError(f"PubMed rejected the query: {result['ERROR']}")
        return result

    def count(self, query: str) -> int:
        return int(self._esearch(query).get("count", 0))

    def _date_slices(self, query: str, total: int) -> Iterator[tuple[str, int]]:
        """Yield sub-queries of at most MAX_PER_QUERY results each."""
        if total <= MAX_PER_QUERY:
            yield query, total
            return

        def ranged(start: str, end: str) -> str:
            return f"({query}) AND ({start}:{end}[dp])"

        def split_years(lo: int, hi: int) -> Iterator[tuple[str, int]]:
            sub = ranged(f"{lo}/01/01", f"{hi}/12/31")
            n = self.count(sub)
            if n == 0:
                return
            if n <= MAX_PER_QUERY:
                yield sub, n
            elif lo < hi:
                mid = (lo + hi) // 2
                yield from split_years(lo, mid)
                yield from split_years(mid + 1, hi)
            else:
                for month in range(1, 13):
                    msub = ranged(f"{lo}/{month:02d}/01", f"{lo}/{month:02d}/31")
                    mn = self.count(msub)
                    if mn > MAX_PER_QUERY:
                        raise SourceError(
                            f"More than {MAX_PER_QUERY} PubMed results in {lo}/{month:02d}; "
                            "please narrow the search string."
                        )
                    if mn:
                        yield msub, mn

        yield from split_years(1800, datetime.now().year)

    def fetch(
        self, query: str, progress: ProgressCallback | None = None
    ) -> Iterator[SourceRecord]:
        total = self.count(query)
        done = 0
        for sub_query, sub_total in self._date_slices(query, total):
            result = self._esearch(sub_query, history=True)
            webenv, query_key = result.get("webenv"), result.get("querykey")
            for start in range(0, sub_total, self._batch_size):
                response = self._request(
                    "POST",
                    f"{EUTILS}/efetch.fcgi",
                    data={
                        **self._base_params,
                        "WebEnv": webenv,
                        "query_key": query_key,
                        "retstart": str(start),
                        "retmax": str(self._batch_size),
                        "retmode": "xml",
                    },
                )
                batch = parse_pubmed_xml(response.text)
                done += len(batch)
                if progress:
                    progress(done, total)
                yield from batch
