"""Where the full text of a paper can be read: open access or a library licence.

Only checks and records access; licensed full texts are never downloaded
automatically (publisher licences forbid bulk downloads), they come in via the
PDF folder instead.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote as urlquote

import httpx

from arxiv_walker.sources.base import HttpSource, SourceError

EPMC_REST = "https://www.ebi.ac.uk/europepmc/webservices/rest"
NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
# NCBI allows 3 requests/s without an API key and 10 with one, for all threads together.
_ncbi_lock = threading.Lock()
_ncbi_last = [0.0]


def _has_body(xml: str) -> bool:
    """True if a JATS file contains article text (not only the front matter)."""
    try:
        body = ET.fromstring(xml).find(".//body")
    except ET.ParseError:
        return False
    return body is not None and bool("".join(body.itertext()).strip())
UNPAYWALL = "https://api.unpaywall.org/v2"
CROSSREF = "https://api.crossref.org/works"
# EZB/ZDB availability service ("Journals Online & Print").
JOP = "https://services.dnb.de/fize-service/gvr/full.xml"

# JOP electronic states: 0 free, 1 partly free, 2 licensed, 3 partly licensed,
# 4 not licensed, 5 not in EZB, 10 unknown.
JOP_FREE = {0, 1}
JOP_LICENSED = {2, 3}

OPEN_ACCESS = "open access"
NO_ACCESS = "no access"
UNKNOWN = "unknown"


# How a full text can be fetched automatically.
ROUTE_PMC_XML = "pmc_xml"
ROUTE_OA_PDF = "oa_pdf"
ROUTE_LANDING = "oa_landing_only"  # open access, but no direct PDF or XML link
ROUTE_NONE = "none"
RETRIEVABLE = (ROUTE_PMC_XML, ROUTE_OA_PDF)


@dataclass
class Access:
    status: str
    url: str = ""
    pdf_url: str = ""
    route: str = ROUTE_NONE
    issns: list[str] = field(default_factory=list)
    # All PDF links Unpaywall knows, best first; the first that delivers a PDF is used.
    pdf_candidates: list[str] = field(default_factory=list)


@dataclass
class EpmcRecord:
    """Full-text flags of one Europe PMC record."""

    pmcid: str = ""
    xml: bool = False  # in Europe PMC and open access: fullTextXML works
    pdf_url: str = ""  # open-access PDF link listed by Europe PMC (e.g. from Unpaywall)
    issns: list[str] = field(default_factory=list)


def parse_epmc_record(item: dict[str, Any]) -> EpmcRecord:
    pmcid = item.get("pmcid") or ""
    # inEPMC alone is not enough: closed papers are in Europe PMC without XML.
    xml = bool(pmcid) and item.get("inEPMC") == "Y" and item.get("isOpenAccess") == "Y"
    pdf_url = ""
    for u in (item.get("fullTextUrlList") or {}).get("fullTextUrl", []):
        if u.get("documentStyle") == "pdf" and u.get("availabilityCode") == "OA":
            pdf_url = u.get("url") or ""
            break
    journal = (item.get("journalInfo") or {}).get("journal") or {}
    issns = [i for i in (journal.get("issn"), journal.get("essn")) if i]
    return EpmcRecord(pmcid=pmcid, xml=xml, pdf_url=pdf_url, issns=sorted(set(issns)))


def epmc_key(paper_id: str, pmid: str) -> tuple[str, str] | None:
    """(SRC, EXT_ID) of a paper in Europe PMC, e.g. ('MED', '123') or ('PPR', 'PPR1')."""
    if pmid:
        return "MED", pmid
    if paper_id.startswith("europepmc:") and "-" in paper_id:
        src, ext = paper_id[len("europepmc:"):].split("-", 1)
        return src.upper(), ext
    return None


class AccessChecker(HttpSource):
    min_interval_sec = 0.1

    def __init__(
        self, libraries: dict[str, str], unpaywall_email: str = "", verify_pdf: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.libraries = libraries
        self.unpaywall_email = unpaywall_email
        # Test PDF links: only links that really deliver a PDF count as full text.
        self.verify_pdf = verify_pdf
        self._xml_cache: dict[str, str | None] = {}
        # Folder where fetched Europe PMC XML is kept (gzip), so it is downloaded only once.
        self.xml_dir: Path | None = None
        # Licence per (bibid, issn, year); shared by checkers in other threads.
        self.jop_cache: dict[tuple[str, str, int | None], list[int]] = {}
        self._jop_lock = threading.Lock()

    def _get(self, url: str, **params) -> str | None:
        try:
            return self._request("GET", url, params=params or None).text
        except SourceError:
            return None

    def epmc_fulltext_xml(self, pmcid: str) -> str | None:
        """JATS XML of an open-access paper in Europe PMC, or None."""
        if not pmcid:
            return None
        if pmcid not in self._xml_cache:
            self._xml_cache.clear()  # only the paper in progress is needed
            self._xml_cache[pmcid] = self._cached_xml(pmcid)
        return self._xml_cache[pmcid]

    def _cached_xml(self, pmcid: str) -> str | None:
        path = self.xml_dir / f"{pmcid}.xml.gz" if self.xml_dir else None
        if path is not None and path.exists():
            return gzip.decompress(path.read_bytes()).decode()
        # PubMed Central at NCBI answers in well under a second; Europe PMC often takes a
        # minute or fails with HTTP 500, so it is only asked when NCBI has no full text.
        xml = self._ncbi_xml(pmcid) or self._get(f"{EPMC_REST}/{pmcid}/fullTextXML")
        if xml and path is not None:
            # Failed downloads are not stored, so they are tried again next time.
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(xml.encode()))
            tmp.replace(path)
        return xml

    def _ncbi_xml(self, pmcid: str) -> str | None:
        """JATS XML from PubMed Central (NCBI E-utilities), or None without article text."""
        key = os.environ.get("NCBI_API_KEY", "")
        with _ncbi_lock:
            wait = (0.1 if key else 0.34) - (time.monotonic() - _ncbi_last[0])
            if wait > 0:
                self._sleep(wait)
            _ncbi_last[0] = time.monotonic()
        params = {"db": "pmc", "id": pmcid, "tool": "arxiv-walker"}
        if key:
            params["api_key"] = key
        if os.environ.get("NCBI_EMAIL"):
            params["email"] = os.environ["NCBI_EMAIL"]
        xml = self._get(NCBI_EFETCH, **params)
        return xml if xml and _has_body(xml) else None

    def download(self, url: str, path: Path) -> bool:
        """Save an open-access PDF; False if the link does not deliver a PDF."""
        try:
            response = self._request("GET", url, follow_redirects=True)
        except SourceError:
            return False
        if not response.content.startswith(b"%PDF"):
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        return True

    def pdf_available(self, url: str, probe_bytes: int = 2048) -> bool:
        """True if the link delivers a PDF; only the first KB are downloaded."""
        if not self.verify_pdf:
            return bool(url)
        if not url:
            return False
        try:
            with self._client.stream(
                "GET", url, headers={"Range": f"bytes=0-{probe_bytes - 1}"},
                follow_redirects=True, timeout=30.0,
            ) as response:
                if response.status_code not in (200, 206):
                    return False
                head = b""
                for chunk in response.iter_bytes():
                    head += chunk
                    if len(head) >= 8:
                        break
                return head.lstrip()[:4] == b"%PDF"
        except httpx.HTTPError:
            return False

    def unpaywall(self, doi: str) -> Access | None:
        """Open-access status from Unpaywall; None if not asked or not found."""
        if not doi or not self.unpaywall_email:
            return None
        text = self._get(f"{UNPAYWALL}/{urlquote(doi)}", email=self.unpaywall_email)
        if text is None:
            return None
        data = json.loads(text)
        issns = [i.strip() for i in (data.get("journal_issns") or "").split(",") if i.strip()]
        if not data.get("is_oa"):
            return Access(NO_ACCESS, issns=issns)
        best = data.get("best_oa_location") or {}
        # The best location often is a landing page; another one may have the PDF.
        locations = [best, *(data.get("oa_locations") or [])]
        candidates = list(dict.fromkeys(
            loc["url_for_pdf"] for loc in locations if loc.get("url_for_pdf")))
        return Access(
            OPEN_ACCESS,
            url=best.get("url_for_landing_page") or best.get("url") or "",
            pdf_url=candidates[0] if candidates else "",
            route=ROUTE_OA_PDF if candidates else ROUTE_LANDING,
            issns=issns,
            pdf_candidates=candidates,
        )

    def epmc_records(self, keys: list[tuple[str, str]]) -> dict[tuple[str, str], EpmcRecord]:
        """Full-text flags for many papers with one Europe PMC search per source."""
        found: dict[tuple[str, str], EpmcRecord] = {}
        by_src: dict[str, list[str]] = {}
        for src, ext in keys:
            by_src.setdefault(src, []).append(ext)
        for src, ids in by_src.items():
            query = f"SRC:{src} AND EXT_ID:({' OR '.join(ids)})"
            try:
                response = self._request("POST", f"{EPMC_REST}/searchPOST", data={
                    "query": query, "format": "json", "resultType": "core",
                    "pageSize": 1000,
                })
            except SourceError:
                continue
            for item in (response.json().get("resultList") or {}).get("result", []):
                found[(item.get("source", ""), str(item.get("id", "")))] = parse_epmc_record(item)
        return found

    def issns(self, doi: str) -> list[str]:
        if not doi:
            return []
        text = self._get(f"{CROSSREF}/{urlquote(doi)}")
        if text is None:
            return []
        return list(json.loads(text).get("message", {}).get("ISSN") or [])

    def library_states(self, issns: list[str], year: int | None) -> dict[str, int]:
        """Best electronic JOP state per library for the journal and year."""
        states: dict[str, int] = {}
        for bibid in self.libraries:
            for issn in issns:
                key = (bibid, issn, year)
                with self._jop_lock:
                    cached = self.jop_cache.get(key)
                if cached is None:
                    params = {"genre": "article", "issn": issn, "pid": f"bibid={bibid}"}
                    if year:
                        params["date"] = str(year)
                    text = self._get(JOP, **params)
                    if text is None:
                        continue
                    cached = parse_jop_states(text)
                    with self._jop_lock:
                        self.jop_cache[key] = cached
                for state in cached:
                    best = states.get(bibid)
                    if best is None or _rank(state) < _rank(best):
                        states[bibid] = state
        return states

    def check(
        self, doi: str, pmcid: str, year: int | None, has_pmc_xml: bool,
        epmc: EpmcRecord | None = None,
    ) -> Access:
        """Route and status: PMC XML > open-access PDF > library licence (EZB)."""
        if has_pmc_xml:
            return Access(OPEN_ACCESS, url=f"https://europepmc.org/article/PMC/{pmcid}",
                          route=ROUTE_PMC_XML)
        known_issns = list(epmc.issns) if epmc else []
        doi_url = f"https://doi.org/{doi}" if doi else ""
        tried: set[str] = set()
        if epmc and epmc.pdf_url:
            tried.add(epmc.pdf_url)
            if self.pdf_available(epmc.pdf_url):
                return Access(OPEN_ACCESS, url=doi_url or epmc.pdf_url, pdf_url=epmc.pdf_url,
                              route=ROUTE_OA_PDF, issns=known_issns)
        oa = self.unpaywall(doi)
        if oa is not None:
            for url in oa.pdf_candidates:
                if url not in tried and self.pdf_available(url):
                    oa.pdf_url, oa.route = url, ROUTE_OA_PDF
                    oa.issns = known_issns or oa.issns
                    return oa
                tried.add(url)
        if tried or (oa is not None and oa.status == OPEN_ACCESS):
            # Free to read, but no link that delivers a PDF automatically.
            return Access(OPEN_ACCESS, url=(oa.url if oa else "") or doi_url,
                          route=ROUTE_LANDING,
                          issns=known_issns or (oa.issns if oa else []))
        issns = known_issns or (oa.issns if oa else []) or self.issns(doi)
        url = f"https://doi.org/{doi}" if doi else ""
        if not issns:
            return Access(UNKNOWN if oa is None else NO_ACCESS, url=url)
        states = self.library_states(issns, year)
        licensed = [self.libraries[b] for b, s in states.items() if s in JOP_LICENSED]
        if any(s in JOP_FREE for s in states.values()):
            return Access(OPEN_ACCESS, url=url, route=ROUTE_LANDING, issns=issns)
        if licensed:
            return Access("; ".join(licensed), url=url, issns=issns)
        return Access(NO_ACCESS if states else UNKNOWN, url=url, issns=issns)


def _rank(state: int) -> int:
    order = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 10: 6}
    return order.get(state, 7)


def parse_jop_states(xml_text: str) -> list[int]:
    """States of the electronic results (print holdings are ignored)."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    states = []
    electronic = root.find(".//ElectronicData")
    if electronic is None:
        return []
    for result in electronic.iter("Result"):
        try:
            states.append(int(result.get("state", "")))
        except ValueError:
            continue
    return states
