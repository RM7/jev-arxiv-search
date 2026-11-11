from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from arxiv_walker.searches import SearchesFileError, enabled_names, load_searches, write_stats

YAML_TEXT = """\
# my comment
searches:
  - name: arxiv
    source: arxiv
    enabled: true
  - name: eeg_pm   # inline comment
    source: pubmed
    query: 'EEG[tiab] AND biomarker*[tiab]'
    enabled: false
"""


@pytest.fixture
def path(tmp_path: Path) -> str:
    p = tmp_path / "searches.yaml"
    p.write_text(YAML_TEXT)
    return str(p)


def test_load(path: str) -> None:
    entries = load_searches(path)
    assert [(e.name, e.source, e.enabled) for e in entries] == [
        ("arxiv", "arxiv", True), ("eeg_pm", "pubmed", False)
    ]
    assert entries[1].query == "EEG[tiab] AND biomarker*[tiab]"
    assert enabled_names(path) == ["arxiv"]


def test_write_stats_keeps_comments(path: str) -> None:
    write_stats(path, {"eeg_pm": {
        "papers": 10, "unique": 7, "duplicates": 3, "no_abstract": 1,
        "fetched_at": datetime(2026, 11, 11, 9, 30),
    }})
    text = Path(path).read_text()
    assert "# my comment" in text
    assert "# inline comment" in text
    assert "query: 'EEG[tiab] AND biomarker*[tiab]'" in text
    assert "papers: 10" in text and "unique: 7" in text
    assert "fetched_at: 2026-11-11 09:30" in text
    assert load_searches(path)[1].enabled is False


@pytest.mark.parametrize("bad, message", [
    ("searches:\n  - name: x y\n    source: pubmed\n    query: q\n", "name"),
    ("searches:\n  - name: x\n    source: scopus\n    query: q\n", "unknown source"),
    ("searches:\n  - name: x\n    source: pubmed\n", "needs a 'query'"),
    ("searches:\n  - {name: x, source: arxiv}\n  - {name: x, source: arxiv}\n", "duplicate"),
    ("foo: 1\n", "searches"),
])
def test_validation(tmp_path: Path, bad: str, message: str) -> None:
    p = tmp_path / "s.yaml"
    p.write_text(bad)
    with pytest.raises(SearchesFileError, match=message):
        load_searches(str(p))


def test_partial_update_keeps_other_stats_and_order(path: str) -> None:
    write_stats(path, {"eeg_pm": {"papers": 10, "fetched_at": datetime(2026, 11, 11, 9, 30)}})
    write_stats(path, {"eeg_pm": {"hits": 12, "counted_at": datetime(2026, 11, 12, 8, 0)}})
    text = Path(path).read_text()
    assert "papers: 10" in text
    assert text.index("hits: 12") < text.index("counted_at:") < text.index("papers: 10")
    assert load_searches(path)[1].hits == 12


def test_new_stats_stay_above_blank_line(tmp_path: Path) -> None:
    p = tmp_path / "s.yaml"
    p.write_text(
        "searches:\n"
        "  - name: a\n    source: pubmed\n    query: q\n    enabled: true  # keep me\n\n"
        "  - name: b\n    source: pubmed\n    query: q\n    enabled: true\n"
    )
    write_stats(str(p), {"a": {"hits": 1}, "b": {"hits": 2}})
    assert p.read_text() == (
        "searches:\n"
        "  - name: a\n    source: pubmed\n    query: q\n    enabled: true  # keep me\n"
        "    hits: 1\n\n"
        "  - name: b\n    source: pubmed\n    query: q\n    enabled: true\n    hits: 2\n"
    )


def test_multiline_query_keeps_line_breaks(tmp_path: Path) -> None:
    p = tmp_path / "s.yaml"
    original = (
        "searches:\n"
        "  - name: a\n    source: pubmed\n    query: >-\n"
        "      (EEG[tw] OR electroencephalogra*[tw] OR\n"
        "      \"event related potential*\"[tw] OR qEEG[tw])\n"
        "      AND\n"
        "      (biomarker*[tw] OR \"mental health\"[tw])\n"
        "    enabled: true\n"
    )
    p.write_text(original)
    assert load_searches(str(p))[0].query == (
        '(EEG[tw] OR electroencephalogra*[tw] OR "event related potential*"[tw] OR qEEG[tw]) '
        'AND (biomarker*[tw] OR "mental health"[tw])'
    )
    write_stats(str(p), {"a": {"hits": 5}})
    assert p.read_text() == original + "    hits: 5\n"
