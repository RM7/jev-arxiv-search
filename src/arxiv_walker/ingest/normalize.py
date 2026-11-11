from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any


def collapse_ws(s: str | None) -> str:
    if s is None:
        return ""
    return re.sub(r"\s+", " ", s).strip()


def split_categories(s: str | None) -> list[str]:
    if not s:
        return []
    return s.split()


def parse_created(s: str) -> datetime | None:
    """Parse an arXiv version date into a naive UTC datetime."""
    try:
        dt = parsedate_to_datetime(s)
    except Exception:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def normalize_doi(doi: str | None) -> str:
    if not doi:
        return ""
    doi = doi.strip().lower()
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi)
    doi = re.sub(r"^doi:\s*", "", doi)
    # arXiv's doi field sometimes lists several DOIs; keep the first.
    return doi.split()[0] if doi else ""


def normalize_arxiv_id(arxiv_id: str | None) -> str:
    if not arxiv_id:
        return ""
    arxiv_id = arxiv_id.strip().lower()
    arxiv_id = re.sub(r"^arxiv:", "", arxiv_id)
    return re.sub(r"v\d+$", "", arxiv_id)


def title_key(title: str | None) -> str:
    """Lowercase alphanumerics only, used for fuzzy-free duplicate matching."""
    if not title:
        return ""
    return re.sub(r"[^a-z0-9]", "", title.lower())


def normalize_record(raw: dict[str, Any]) -> dict[str, Any] | None:
    arxiv_id = raw.get("id")
    title = collapse_ws(raw.get("title"))
    abstract = collapse_ws(raw.get("abstract"))
    if not arxiv_id or not title or not abstract:
        return None

    categories = split_categories(raw.get("categories"))
    primary_category = categories[0] if categories else ""

    versions: list[dict[str, str]] = raw.get("versions") or []
    submitted_at = parse_created(versions[0]["created"]) if versions else None
    updated_at = raw.get("update_date", "")

    authors_parsed = raw.get("authors_parsed")
    if authors_parsed:
        authors_json = json.dumps(authors_parsed, ensure_ascii=False)
    else:
        authors_json = json.dumps(raw.get("authors", ""), ensure_ascii=False)

    versions_json = json.dumps(versions, ensure_ascii=False)

    return {
        "paper_id": f"arxiv:{arxiv_id}",
        "source": "arxiv",
        "arxiv_id": arxiv_id,
        "pmid": "",
        "pmcid": "",
        "doi": normalize_doi(raw.get("doi")),
        "title": title,
        "abstract": abstract,
        "has_abstract": True,
        "is_preprint": True,
        "primary_category": primary_category,
        "categories": categories,
        "submitted_at": submitted_at,
        "updated_at": updated_at,
        "journal_ref": raw.get("journal-ref") or "",
        "comments": raw.get("comments") or "",
        "license": raw.get("license") or "",
        "authors_json": authors_json,
        "versions_json": versions_json,
    }
