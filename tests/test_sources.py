from __future__ import annotations

import json
from datetime import datetime
from urllib.parse import parse_qs

import httpx
import pytest

from arxiv_walker.sources.base import SourceError, SourceRecord
from arxiv_walker.sources.europepmc import (
    EuropePMCSource,
    parse_europepmc_result,
    strip_markup,
)
from arxiv_walker.sources.pubmed import MAX_PER_QUERY, PubMedSource, parse_pubmed_xml

PUBMED_XML = """<?xml version="1.0" ?>
<PubmedArticleSet>
<PubmedArticle>
  <MedlineCitation>
    <PMID Version="1">111</PMID>
    <Article>
      <Journal>
        <JournalIssue><PubDate><Year>2024</Year><Month>Mar</Month></PubDate></JournalIssue>
        <Title>Clinical Neurophysiology</Title>
      </Journal>
      <ArticleTitle>Resting-state <i>EEG</i> biomarkers of dementia.</ArticleTitle>
      <ELocationID EIdType="doi" ValidYN="Y">10.1000/ABC.1</ELocationID>
      <Abstract>
        <AbstractText Label="BACKGROUND">EEG slowing is common.</AbstractText>
        <AbstractText Label="RESULTS">Theta power increased.</AbstractText>
      </Abstract>
      <AuthorList>
        <Author><LastName>Doe</LastName><ForeName>Jane</ForeName></Author>
        <Author><CollectiveName>EEG Consortium</CollectiveName></Author>
      </AuthorList>
    </Article>
  </MedlineCitation>
  <PubmedData>
    <ArticleIdList>
      <ArticleId IdType="pubmed">111</ArticleId>
      <ArticleId IdType="pmc">PMC999</ArticleId>
    </ArticleIdList>
  </PubmedData>
</PubmedArticle>
<PubmedArticle>
  <MedlineCitation>
    <PMID Version="1">222</PMID>
    <Article>
      <Journal>
        <JournalIssue><PubDate><MedlineDate>2019 Nov-Dec</MedlineDate></PubDate></JournalIssue>
        <Title>bioRxiv</Title>
      </Journal>
      <ArticleTitle>No abstract here</ArticleTitle>
      <PublicationTypeList>
        <PublicationType UI="D000076942">Preprint</PublicationType>
      </PublicationTypeList>
    </Article>
  </MedlineCitation>
</PubmedArticle>
</PubmedArticleSet>
"""


class TestSourceRecord:
    def test_normalizes_ids(self) -> None:
        rec = SourceRecord(source="x", title="T", doi="https://doi.org/10.1/AB", pmcid="pmc1",
                           arxiv_id="arXiv:2401.00001v2")
        assert rec.doi == "10.1/ab"
        assert rec.pmcid == "PMC1"
        assert rec.arxiv_id == "2401.00001"

    def test_paper_id_prefers_pmid(self) -> None:
        assert SourceRecord(source="x", title="T", pmid="5", doi="10.1/a").paper_id == "pmid:5"
        assert SourceRecord(source="x", title="T", doi="10.1/a").paper_id == "doi:10.1/a"
        assert SourceRecord(source="europepmc", title="T", native_id="ppr-1").paper_id == (
            "europepmc:ppr-1"
        )


class TestPubMedParser:
    def test_parse(self) -> None:
        first, second = parse_pubmed_xml(PUBMED_XML)
        assert first.pmid == "111"
        assert first.paper_id == "pmid:111"
        assert first.pmcid == "PMC999"
        assert first.doi == "10.1000/abc.1"
        assert first.title == "Resting-state EEG biomarkers of dementia."
        assert first.abstract == (
            "Background: EEG slowing is common. Results: Theta power increased."
        )
        assert first.journal == "Clinical Neurophysiology"
        assert first.published == datetime(2024, 3, 1)
        assert first.authors == ["Jane Doe", "EEG Consortium"]
        assert not first.is_preprint

        assert second.abstract == ""
        assert second.published == datetime(2019, 1, 1)
        assert second.is_preprint


def _pubmed_transport(counts: dict[str, int], calls: list[str]) -> httpx.MockTransport:
    """Fake E-utilities: esearch counts by exact term, efetch returns PUBMED_XML."""

    def handler(request: httpx.Request) -> httpx.Response:
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        calls.append(request.url.path)
        if request.url.path.endswith("esearch.fcgi"):
            term = form["term"]
            count = counts.get(term, 0)
            return httpx.Response(200, json={"esearchresult": {
                "count": str(count), "webenv": "W", "querykey": "1",
            }})
        return httpx.Response(200, text=PUBMED_XML)

    return httpx.MockTransport(handler)


class TestPubMedSource:
    def test_fetch_pages_with_history(self) -> None:
        calls: list[str] = []
        src = PubMedSource(batch_size=2, _transport=_pubmed_transport({"q": 4}, calls),
                           _sleep=lambda s: None)
        records = list(src.fetch("q"))
        # 4 hits in batches of 2 -> two efetch calls with 2 parsed records each.
        assert len(records) == 4
        assert calls.count("/entrez/eutils/efetch.fcgi") == 2

    def test_large_queries_are_split_by_date(self) -> None:
        current = datetime.now().year
        mid = (1800 + current) // 2
        counts = {
            "q": MAX_PER_QUERY + 1,
            f"(q) AND (1800/01/01:{current}/12/31[dp])": MAX_PER_QUERY + 1,
            f"(q) AND (1800/01/01:{mid}/12/31[dp])": 1,
            f"(q) AND ({mid + 1}/01/01:{current}/12/31[dp])": MAX_PER_QUERY,
        }
        src = PubMedSource(_transport=_pubmed_transport(counts, []), _sleep=lambda s: None)
        slices = list(src._date_slices("q", counts["q"]))
        assert [n for _q, n in slices] == [1, MAX_PER_QUERY]

    def test_query_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"esearchresult": {"ERROR": "bad syntax"}})

        src = PubMedSource(_transport=httpx.MockTransport(handler), _sleep=lambda s: None)
        with pytest.raises(SourceError, match="bad syntax"):
            src.count("((")

    def test_retries_on_server_error(self) -> None:
        responses = iter([httpx.Response(503), httpx.Response(429),
                          httpx.Response(200, json={"esearchresult": {"count": "7"}})])
        src = PubMedSource(_transport=httpx.MockTransport(lambda r: next(responses)),
                           _sleep=lambda s: None)
        assert src.count("q") == 7


EPMC_ITEMS = [
    {
        "id": "111", "source": "MED", "pmid": "111", "pmcid": "PMC999", "doi": "10.1000/abc.1",
        "title": "Resting-state EEG biomarkers of dementia.",
        "abstractText": "<h4>Background</h4>EEG slowing is common &amp; frequent.",
        "authorList": {"author": [{"fullName": "Doe J"}]},
        "journalInfo": {"journal": {"title": "Clinical Neurophysiology"}},
        "firstPublicationDate": "2024-03-05", "pubYear": "2024",
    },
    {
        "id": "PPR42", "source": "PPR", "doi": "10.1101/2023.01.01.1",
        "title": "Resting-state EEG biomarkers of dementia",
        "abstractText": "Preprint version.",
        "bookOrReportDetails": {"publisher": "medRxiv"},
        "pubYear": "2023",
    },
]


class TestEuropePMC:
    def test_strip_markup(self) -> None:
        assert strip_markup("<h4>Background</h4>Text &amp; more") == "Background: Text & more"

    def test_parse(self) -> None:
        med = parse_europepmc_result(EPMC_ITEMS[0])
        assert med.paper_id == "pmid:111"
        assert med.abstract == "Background: EEG slowing is common & frequent."
        assert med.published == datetime(2024, 3, 5)
        assert med.journal == "Clinical Neurophysiology"
        assert not med.is_preprint

        ppr = parse_europepmc_result(EPMC_ITEMS[1])
        assert ppr.paper_id == "europepmc:ppr-PPR42"
        assert ppr.is_preprint
        assert ppr.journal == "medRxiv"
        assert ppr.published == datetime(2023, 1, 1)

    def test_fetch_follows_cursor(self) -> None:
        pages = {
            "*": {"hitCount": 2, "nextCursorMark": "c1", "resultList": {"result": EPMC_ITEMS[:1]}},
            "c1": {"hitCount": 2, "nextCursorMark": "c2", "resultList": {"result": EPMC_ITEMS[1:]}},
            "c2": {"hitCount": 2, "nextCursorMark": "c2", "resultList": {"result": []}},
        }

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert request.url.path.endswith("/searchPOST")
            form = parse_qs(request.content.decode())
            assert form["query"] == ["q"]
            return httpx.Response(200, text=json.dumps(pages[form["cursorMark"][0]]))

        src = EuropePMCSource(_transport=httpx.MockTransport(handler), _sleep=lambda s: None)
        progress: list[tuple[int, int]] = []
        records = list(src.fetch("q", lambda d, t: progress.append((d, t))))
        assert [r.paper_id for r in records] == ["pmid:111", "europepmc:ppr-PPR42"]
        assert progress[-1] == (2, 2)
