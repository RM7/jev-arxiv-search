from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from conftest import make_arxiv_db
from typer.testing import CliRunner

from arxiv_walker import cli
from arxiv_walker.sources.base import SourceRecord
from arxiv_walker.store.schema import DB_FILENAME

PAPERS = [
    ("2301.00001", "Deep learning on EEG signals for seizure detection",
     "We train a CNN on scalp EEG.", "eess.SP", datetime(2023, 1, 5)),
    ("2302.00002", "Graph neural networks for molecules",
     "GNNs for molecular property prediction.", "cs.LG", datetime(2023, 2, 1)),
]

SEARCHES = """\
searches:
  - name: arxiv
    source: arxiv
    enabled: true
  - name: eeg_pm
    source: pubmed
    query: 'EEG[tiab]'
    enabled: true
"""


class FakeSource:
    name = "pubmed"

    def count(self, query: str) -> int:
        return 1

    def fetch(self, query, progress=None):
        if progress:
            progress(1, 1)
        yield SourceRecord(source="pubmed", pmid="42", title="Resting-state EEG in dementia",
                           abstract="Theta power rises in Alzheimer dementia.",
                           published=datetime(2025, 1, 1))


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    make_arxiv_db(str(data_dir / DB_FILENAME), PAPERS, [(p[0], p[3]) for p in PAPERS])
    searches = tmp_path / "searches.yaml"
    searches.write_text(SEARCHES)
    monkeypatch.setenv("ARXIV_WALKER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("ARXIV_WALKER_SEARCHES_FILE", str(searches))
    monkeypatch.setattr(cli, "make_source", lambda name: FakeSource())
    return tmp_path


def run(*args: str):
    result = CliRunner().invoke(cli.app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_fetch_lists_search(env: Path) -> None:
    assert "eeg_pm [pubmed]: 1 hits" in run("fetch", "--all", "--count-only")
    text = (env / "searches.yaml").read_text()
    assert "hits: 1" in text and "papers:" not in text

    out = run("fetch", "--name", "eeg_pm")
    assert "1 hits -> 1 papers (1 new" in out
    assert "papers: 1" in (env / "searches.yaml").read_text()

    out = run("lists")
    assert "eeg_pm" in out and "arxiv" in out
    assert out.splitlines()[0].split()[:4] == ["name", "source", "enabled", "hits"]

    out = run("search", "EEG dementia", "--backend", "mock", "--verbose")
    assert "[pmid:42]" in out
    assert "Collections: arxiv, eeg_pm" in out

    out = run("search", "EEG dementia", "--backend", "mock", "--verbose",
              "--collection", "arxiv")
    assert "[pmid:42]" not in out


def test_search_warns_about_unfetched_collection(env: Path) -> None:
    result = CliRunner().invoke(cli.app, ["search", "EEG", "--backend", "mock"])
    assert result.exit_code == 0
    assert "skipped: eeg_pm" in result.output


def test_prune_removes_dropped_collection(env: Path) -> None:
    run("fetch", "--name", "eeg_pm")
    (env / "searches.yaml").write_text(SEARCHES.split("  - name: eeg_pm")[0])
    out = run("prune", "--yes")
    assert "Removed 1 collections and 1 papers." in out
