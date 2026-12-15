from __future__ import annotations

from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from arxiv_walker.config import Settings
from arxiv_walker.extract import fulltext
from arxiv_walker.extract.access import (
    ROUTE_LANDING,
    ROUTE_NONE,
    ROUTE_OA_PDF,
    ROUTE_PMC_XML,
    AccessChecker,
    epmc_key,
)
from arxiv_walker.extract.access_run import access_summary, run_access_check
from arxiv_walker.extract.fetch import fetch_summary, run_fetch
from arxiv_walker.extract.jobs import RunControl
from arxiv_walker.screen import create_screen_schema, materialize
from arxiv_walker.searches import SearchEntry
from arxiv_walker.store.schema import connect, create_schema

JOP_LICENSED = """<?xml version="1.0"?><OpenURLResponseXML><Full><ElectronicData>
<ResultList><Result state="2"/></ResultList></ElectronicData></Full></OpenURLResponseXML>"""

JATS = """<article><body><sec><title>Introduction</title><p>Alpha asymmetry.</p></sec>
<sec><title>Results</title><p>Asymmetry was reduced.</p></sec></body></article>"""

# paper_id, pmid, doi
PAPERS = [
    ("pmid:1", "1", "10.1000/xml"),        # open access in Europe PMC: XML
    ("pmid:2", "2", "10.1000/epmcpdf"),    # Europe PMC lists an OA PDF
    ("pmid:3", "3", "10.1000/uppdf"),      # Unpaywall: PDF in a second location
    ("pmid:4", "4", "10.1000/landing"),    # Unpaywall: landing page only
    ("pmid:5", "5", "10.1000/closed"),     # closed, journal licensed by the library
    ("pmid:6", "6", "10.1000/blocked"),    # PDF link that delivers no PDF
    ("europepmc:ppr-PPR9", "", "10.1000/preprint"),
]

EPMC = {
    "1": {"source": "MED", "id": "1", "pmcid": "PMC1", "inEPMC": "Y", "isOpenAccess": "Y"},
    "2": {"source": "MED", "id": "2", "inEPMC": "N", "isOpenAccess": "N",
          "fullTextUrlList": {"fullTextUrl": [
              {"documentStyle": "pdf", "availabilityCode": "OA", "url": "https://x/2.pdf"}]}},
    "3": {"source": "MED", "id": "3", "journalInfo": {"journal": {"issn": "1111-1111"}}},
    "4": {"source": "MED", "id": "4"},
    # Closed paper in Europe PMC: no XML although it has a PMCID.
    "5": {"source": "MED", "id": "5", "pmcid": "PMC5", "inEPMC": "Y", "isOpenAccess": "N",
          "journalInfo": {"journal": {"issn": "5555-5555"}}},
    "6": {"source": "MED", "id": "6", "fullTextUrlList": {"fullTextUrl": [
        {"documentStyle": "pdf", "availabilityCode": "OA", "url": "https://blocked/6.pdf"}]}},
    "PPR9": {"source": "PPR", "id": "PPR9"},
}


class Services:
    def __init__(self) -> None:
        self.epmc_requests = 0
        self.jop_requests = 0
        self.pdf_ranges: list[str] = []
        self.xml_requests = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/fullTextXML"):
            self.xml_requests += 1
            return httpx.Response(200, text=JATS)
        if request.url.host in ("x", "repo"):
            self.pdf_ranges.append(request.headers.get("Range", ""))
            # Partial content for the access check, the whole file for a download.
            status = 206 if request.headers.get("Range") else 200
            return httpx.Response(status, content=b"%PDF-1.7 partial")
        if request.url.host == "blocked":
            return httpx.Response(200, content=b"<html>Please verify you are human</html>")
        if request.url.path.endswith("/searchPOST"):
            self.epmc_requests += 1
            query = parse_qs(request.content.decode())["query"][0]
            ids = query.split("EXT_ID:(")[1].rstrip(")").split(" OR ")
            return httpx.Response(200, json={"resultList": {
                "result": [EPMC[i] for i in ids if i in EPMC]}})
        if "unpaywall" in request.url.host:
            doi = request.url.path.split("/v2/")[1].replace("%2F", "/")
            if doi == "10.1000/uppdf":
                return httpx.Response(200, json={
                    "is_oa": True, "journal_issns": "1111-1111",
                    "best_oa_location": {"url_for_landing_page": "https://land/3",
                                         "url_for_pdf": "https://blocked/3.pdf"},
                    "oa_locations": [{"url_for_pdf": "https://repo/3.pdf"}]})
            if doi == "10.1000/landing":
                return httpx.Response(200, json={
                    "is_oa": True, "journal_issns": "4444-4444",
                    "best_oa_location": {"url_for_landing_page": "https://land/4"}})
            return httpx.Response(200, json={"is_oa": False, "journal_issns": "5555-5555"})
        if "dnb.de" in request.url.host:
            self.jop_requests += 1
            return httpx.Response(200, text=JOP_LICENSED)
        return httpx.Response(404)


@pytest.fixture
def con(tmp_path: Path):
    con = connect(str(tmp_path / "walker.duckdb"))
    create_schema(con)
    for pid, pmid, doi in PAPERS:
        con.execute(
            "INSERT INTO papers (paper_id, source, pmid, doi, title, abstract, has_abstract, "
            "is_preprint, submitted_at) VALUES (?, 'pubmed', ?, ?, 'T', 'A', true, false, ?)",
            [pid, pmid, doi, datetime(2021, 1, 1)],
        )
        con.execute("INSERT INTO collection_members VALUES ('eeg_jev', ?)", [pid])
    yield con
    con.close()


def _factory(services: Services, email: str = "test@example.org"):
    def make() -> AccessChecker:
        return AccessChecker({"FHHN": "licensed HHN"}, unpaywall_email=email,
                             _transport=httpx.MockTransport(services.handler),
                             _sleep=lambda s: None)
    return make


def _routes(con) -> dict[str, tuple[str, str]]:
    return {r[0]: (r[1], r[2]) for r in con.execute(
        "SELECT paper_id, route, status FROM paper_access").fetchall()}


def test_epmc_keys() -> None:
    assert epmc_key("pmid:7", "7") == ("MED", "7")
    assert epmc_key("europepmc:ppr-PPR9", "") == ("PPR", "PPR9")
    assert epmc_key("arxiv:2101.1", "") is None


def test_access_check_routes(con, tmp_path: Path) -> None:
    services = Services()
    result = run_access_check(con, "eeg_jev", _factory(services), RunControl(tmp_path / "w"),
                              parallel=1, echo=lambda s: None)
    assert result.checked == 7 and not result.paused
    # One Europe PMC request per source (MED, PPR) for the whole batch.
    assert services.epmc_requests == 2
    routes = _routes(con)
    assert routes["pmid:1"] == (ROUTE_PMC_XML, "open access")
    assert routes["pmid:2"] == (ROUTE_OA_PDF, "open access")
    # The first Unpaywall link is blocked, the second delivers a PDF.
    assert routes["pmid:3"] == (ROUTE_OA_PDF, "open access")
    assert con.execute(
        "SELECT pdf_url FROM paper_access WHERE paper_id = 'pmid:3'").fetchone()[0] \
        == "https://repo/3.pdf"
    assert routes["pmid:6"] == (ROUTE_LANDING, "open access")
    # Only the first KB of a PDF are requested.
    assert services.pdf_ranges and all(r == "bytes=0-2047" for r in services.pdf_ranges)
    assert routes["pmid:4"] == (ROUTE_LANDING, "open access")
    assert routes["pmid:5"] == (ROUTE_NONE, "licensed HHN")
    assert routes["europepmc:ppr-PPR9"] == (ROUTE_NONE, "licensed HHN")
    # The licence of a journal and year is asked once (pmid:5 and the preprint share it).
    assert services.jop_requests == 1
    assert access_summary(con, "eeg_jev")["routes"] == {
        ROUTE_PMC_XML: 1, ROUTE_OA_PDF: 2, ROUTE_LANDING: 2, ROUTE_NONE: 2}


def test_access_check_limit_and_resume(con, tmp_path: Path) -> None:
    services = Services()
    control = RunControl(tmp_path / "w")
    r = run_access_check(con, "eeg_jev", _factory(services), control, limit=2,
                         echo=lambda s: None)
    assert r.checked == 2
    control.request_stop()
    r = run_access_check(con, "eeg_jev", _factory(services), control, echo=lambda s: None)
    assert r.paused and r.checked == 0
    control.clear_stop()
    r = run_access_check(con, "eeg_jev", _factory(services), control, echo=lambda s: None)
    assert r.checked == 5 and r.total_checked == 7


def test_screen_rule_requires_open_access(con, tmp_path: Path) -> None:
    create_screen_schema(con)
    for pid, _, _ in PAPERS:
        con.execute("INSERT INTO collection_members VALUES ('src', ?)", [pid])
        con.executemany(
            "INSERT INTO screen_results VALUES ('eeg_screen', ?, ?, ?, 'jev', 'v1', NULL)",
            [(pid, "eeg_marker", 0.9), (pid, "erp_main", 0.1)],
        )
    entry = SearchEntry(name="eeg_screen", source="jev", query="", enabled=True,
                        from_collections=["src"], rule={"require_open_access": True})
    # Not checked yet: nothing is included.
    assert materialize(con, entry, Settings()) == 0
    run_access_check(con, "eeg_jev", _factory(Services()), RunControl(tmp_path / "w"),
                     echo=lambda s: None)
    assert materialize(con, entry, Settings()) == 3  # pmid:1, pmid:2, pmid:3


def test_fetch_stores_full_texts_once(con, tmp_path: Path, monkeypatch) -> None:
    services = Services()
    run_access_check(con, "eeg_jev", _factory(services), RunControl(tmp_path / "w"),
                     parallel=1, echo=lambda s: None)
    monkeypatch.setattr(fulltext, "pdf_text", lambda path: "Text of the open-access PDF.")
    xml_dir, pdf_dir = tmp_path / "fulltext_xml", tmp_path / "pdfs"

    def make_access() -> AccessChecker:
        access = _factory(services)()
        access.xml_dir = xml_dir
        return access

    control = RunControl(tmp_path / "f")
    # Only the chosen paper.
    r = run_fetch(con, "eeg_jev", make_access, pdf_dir, control, ids=["pmid:2"],
                  echo=lambda s: None)
    assert (r.fetched, r.total) == (1, 1)
    assert fulltext.oa_pdf_path(pdf_dir, "pmid:2").exists()
    # A limit counts all fetched papers of the collection: pmid:1 (XML), pmid:2, pmid:3 (PDF).
    r = run_fetch(con, "eeg_jev", make_access, pdf_dir, control, limit=2, echo=lambda s: None)
    assert r.fetched == 1 and r.total_done == 2
    r = run_fetch(con, "eeg_jev", make_access, pdf_dir, control, echo=lambda s: None)
    assert r.fetched == 1 and r.total_done == 3
    assert services.xml_requests == 1 and (xml_dir / "PMC1.xml.gz").exists()

    # The extraction reads the stored XML without asking Europe PMC again.
    offline = AccessChecker({}, _transport=httpx.MockTransport(lambda r: httpx.Response(500)),
                            _sleep=lambda s: None)
    offline.xml_dir = xml_dir
    assert "Asymmetry was reduced" in offline.epmc_fulltext_xml("PMC1")

    summary = fetch_summary(con, "eeg_jev", max_chars=400_000, num_predict=8192)
    assert summary["ok"] == 3 and summary["over_max_chars"] == 0
    assert summary["fits_context"][32768] == 3
    text_chars = dict(con.execute("SELECT paper_id, text_chars FROM paper_fulltext").fetchall())
    expected = fulltext.compose_text("T", "A", fulltext.jats_body(JATS), "Full text")
    assert text_chars["pmid:1"] == len(expected)


NCBI_JATS = """<pmc-articleset><article><front><article-meta><title-group>
<article-title>T</article-title></title-group></article-meta></front><body>
<sec><title>Results</title><p>Theta power was higher (Table 1).</p></sec></body>
<floats-group><table-wrap><label>Table 1</label><table><tr><td>theta</td><td>0.42</td></tr>
</table></table-wrap><fig><label>Figure 1</label><caption><p>Spectra.</p></caption></fig>
</floats-group></article></pmc-articleset>"""

NCBI_NO_TEXT = """<pmc-articleset><article><front><article-meta><title-group>
<article-title>T</article-title></title-group></article-meta></front>
<!--The publisher of this article does not allow downloading of the full text in XML form.-->
</article></pmc-articleset>"""


def test_jats_body_keeps_figures_and_tables_kept_outside_the_body() -> None:
    text = fulltext.jats_body(NCBI_JATS)
    assert text.startswith("## Results\nResults Theta power was higher")
    assert "## Figures and tables\nTable 1 theta 0.42\nFigure 1 Spectra." in text


def test_pmc_xml_comes_from_ncbi_and_europe_pmc_only_without_text(tmp_path: Path) -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        asked.append(host)
        if host == "eutils.ncbi.nlm.nih.gov":
            pmcid = request.url.params["id"]
            return httpx.Response(200, text=NCBI_JATS if pmcid == "PMC1" else NCBI_NO_TEXT)
        return httpx.Response(200, text=JATS)

    access = AccessChecker({}, _transport=httpx.MockTransport(handler), _sleep=lambda s: None)
    access.xml_dir = tmp_path
    assert "floats-group" in access.epmc_fulltext_xml("PMC1")
    assert asked == ["eutils.ncbi.nlm.nih.gov"]
    # NCBI has only the front matter (publisher does not allow XML): Europe PMC is asked.
    assert "Asymmetry was reduced" in access.epmc_fulltext_xml("PMC2")
    assert asked[1:] == ["eutils.ncbi.nlm.nih.gov", "www.ebi.ac.uk"]
