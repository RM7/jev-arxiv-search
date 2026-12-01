"""Full text for the extraction: Europe PMC XML, open-access PDFs, the PDF folder."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import duckdb

from arxiv_walker.ingest.normalize import collapse_ws, normalize_doi, title_key

logger = logging.getLogger(__name__)

SECTION_RE = re.compile(r"method|material|result|discussion|finding|conclusion", re.I)
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.I)
REFERENCES_RE = re.compile(r"\n\s*(references|bibliography|literature cited)\s*\n", re.I)


def jats_sections(xml_text: str, max_chars: int) -> str:
    """Methods, results and discussion of a JATS article as plain text."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return ""
    body = root.find(".//body")
    if body is None:
        return ""
    parts: list[str] = []
    for sec in body.findall("sec"):
        title = collapse_ws("".join(sec.findtext("title") or ""))
        if title and not SECTION_RE.search(title):
            continue
        text = collapse_ws(" ".join(sec.itertext()))
        if text:
            parts.append(f"## {title or 'Section'}\n{text}")
    if not parts:  # unlabeled sections: take the whole body
        parts.append(collapse_ws(" ".join(body.itertext())))
    return "\n\n".join(parts)[:max_chars]


def pdf_text(path: Path, max_chars: int) -> str:
    """Text of a PDF without the reference list."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as e:  # pypdf raises many exception types on broken files
        logger.warning("Could not read %s: %s", path, e)
        return ""
    matches = list(REFERENCES_RE.finditer(text))
    if matches and matches[-1].start() > len(text) * 0.5:
        text = text[: matches[-1].start()]
    return text[:max_chars]


def pdf_doi(path: Path) -> str:
    """DOI from the PDF metadata or the first two pages."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        meta = reader.metadata or {}
        candidates = [str(v) for v in meta.values() if v]
        for page in reader.pages[:2]:
            candidates.append(page.extract_text() or "")
    except Exception as e:
        logger.warning("Could not read %s: %s", path, e)
        return ""
    for text in candidates:
        m = DOI_RE.search(text)
        if m:
            return normalize_doi(m.group(1).rstrip(".,;)"))
    return ""


def pdf_first_page_key(path: Path) -> str:
    from pypdf import PdfReader

    try:
        return title_key(PdfReader(str(path)).pages[0].extract_text() or "")
    except Exception:
        return ""


def scan_pdf_folder(
    con: duckdb.DuckDBPyConnection, pdf_dir: Path, paper_ids: list[str]
) -> tuple[int, list[Path]]:
    """Match new or changed PDFs to papers; returns (newly matched, unmatched files)."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    known = {
        r[0]: r[1] for r in con.execute("SELECT path, mtime FROM extract_pdfs").fetchall()
    }
    files = [p for p in pdf_dir.glob("*.pdf") if p.is_file()]
    todo = [p for p in files if known.get(str(p)) != p.stat().st_mtime]
    if not todo:
        unmatched = [
            Path(r[0]) for r in con.execute(
                "SELECT path FROM extract_pdfs WHERE paper_id IS NULL"
            ).fetchall()
        ]
        return 0, unmatched

    placeholders = ", ".join("?" for _ in paper_ids) or "NULL"
    rows = con.execute(
        f"SELECT paper_id, doi, title FROM papers WHERE paper_id IN ({placeholders})",
        paper_ids,
    ).fetchall()
    by_doi = {normalize_doi(d): pid for pid, d, _ in rows if d}
    by_title = {title_key(t): pid for pid, _, t in rows if t and len(title_key(t)) >= 30}

    matched = 0
    unmatched: list[Path] = []
    for path in todo:
        doi = pdf_doi(path)
        paper_id = by_doi.get(doi) if doi else None
        if paper_id is None:
            page_key = pdf_first_page_key(path)
            paper_id = next((pid for tk, pid in by_title.items() if tk in page_key), None)
        con.execute(
            "INSERT OR REPLACE INTO extract_pdfs VALUES (?, ?, ?, ?)",
            [str(path), path.stat().st_mtime, doi, paper_id],
        )
        if paper_id:
            matched += 1
        else:
            unmatched.append(path)
    return matched, unmatched


def pdf_for_paper(con: duckdb.DuckDBPyConnection, paper_id: str) -> Path | None:
    row = con.execute(
        "SELECT path FROM extract_pdfs WHERE paper_id = ? ORDER BY mtime DESC LIMIT 1",
        [paper_id],
    ).fetchone()
    return Path(row[0]) if row and Path(row[0]).exists() else None
