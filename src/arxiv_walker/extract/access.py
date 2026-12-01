"""Where the full text of a paper can be read: open access or a library licence.

Only checks and records access; licensed full texts are never downloaded
automatically (publisher licences forbid bulk downloads), they come in via the
PDF folder instead.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote as urlquote

from arxiv_walker.sources.base import HttpSource, SourceError

EPMC_REST = "https://www.ebi.ac.uk/europepmc/webservices/rest"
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


@dataclass
class Access:
    status: str
    url: str = ""
    pdf_url: str = ""


class AccessChecker(HttpSource):
    min_interval_sec = 0.1

    def __init__(
        self, libraries: dict[str, str], unpaywall_email: str = "", **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.libraries = libraries
        self.unpaywall_email = unpaywall_email
        self._xml_cache: dict[str, str | None] = {}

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
            self._xml_cache[pmcid] = self._get(f"{EPMC_REST}/{pmcid}/fullTextXML")
        return self._xml_cache[pmcid]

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

    def unpaywall(self, doi: str) -> Access | None:
        if not doi or not self.unpaywall_email:
            return None
        text = self._get(f"{UNPAYWALL}/{urlquote(doi)}", email=self.unpaywall_email)
        if text is None:
            return None
        data = json.loads(text)
        if not data.get("is_oa"):
            return Access(NO_ACCESS)
        loc = data.get("best_oa_location") or {}
        return Access(
            OPEN_ACCESS,
            url=loc.get("url_for_landing_page") or loc.get("url") or "",
            pdf_url=loc.get("url_for_pdf") or "",
        )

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
                params = {"genre": "article", "issn": issn, "pid": f"bibid={bibid}"}
                if year:
                    params["date"] = str(year)
                text = self._get(JOP, **params)
                if text is None:
                    continue
                for state in parse_jop_states(text):
                    best = states.get(bibid)
                    if best is None or _rank(state) < _rank(best):
                        states[bibid] = state
        return states

    def check(self, doi: str, pmcid: str, year: int | None, has_pmc_xml: bool) -> Access:
        if has_pmc_xml:
            return Access(OPEN_ACCESS, url=f"https://europepmc.org/article/PMC/{pmcid}")
        oa = self.unpaywall(doi)
        if oa is not None and oa.status == OPEN_ACCESS:
            return oa
        issns = self.issns(doi)
        if not issns:
            return Access(UNKNOWN if oa is None else NO_ACCESS,
                          url=f"https://doi.org/{doi}" if doi else "")
        states = self.library_states(issns, year)
        url = f"https://doi.org/{doi}"
        if any(s in JOP_FREE for s in states.values()):
            return Access(OPEN_ACCESS, url=url)
        licensed = [self.libraries[b] for b, s in states.items() if s in JOP_LICENSED]
        if licensed:
            return Access("; ".join(licensed), url=url)
        return Access(NO_ACCESS if states else UNKNOWN, url=url)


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
