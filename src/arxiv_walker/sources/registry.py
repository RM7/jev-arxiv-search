from __future__ import annotations

import os

from arxiv_walker.sources.base import SourceAdapter
from arxiv_walker.sources.europepmc import EuropePMCSource
from arxiv_walker.sources.pubmed import PubMedSource

# To add a database: implement SourceAdapter in a new module and register it here.
SOURCE_NAMES = ("pubmed", "europepmc")


def make_source(name: str) -> SourceAdapter:
    if name == "pubmed":
        return PubMedSource(
            api_key=os.environ.get("NCBI_API_KEY") or None,
            email=os.environ.get("NCBI_EMAIL") or None,
        )
    if name == "europepmc":
        return EuropePMCSource()
    raise ValueError(f"Unknown source: {name} (available: {', '.join(SOURCE_NAMES)})")
