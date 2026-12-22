"""Full text for the extraction: Europe PMC XML, open-access PDFs, the PDF folder."""

from __future__ import annotations

import logging
import re
import unicodedata
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from pathlib import Path

import duckdb

from arxiv_walker.ingest.normalize import collapse_ws, normalize_doi, title_key

logger = logging.getLogger(__name__)

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.I)
REFERENCES_RE = re.compile(r"\n\s*(references|bibliography|literature cited)\s*\n", re.I)


def valid_unicode(text: str) -> str:
    """Join UTF-16 surrogate pairs (as some PDFs yield them) into one character and replace
    lone surrogates by U+FFFD; such text cannot be encoded as UTF-8 for a request."""
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def compose_text(title: str, abstract: str | None, body: str = "", label: str = "") -> str:
    """The text an extraction model gets: title, abstract and (if any) the full text."""
    header = f"# Title\n{title}\n\n# Abstract\n{abstract or '(none)'}"
    return valid_unicode(f"{header}\n\n# {label}\n{body}" if body else header)


WORD_RE = re.compile(r"\w+")
# Ways a model marks an omission inside a quote.
ELLIPSIS_RE = re.compile(r"\s*(?:\.\.\.|\u2026|\[\.\.\.\]|\[\u2026\])\s*")


def _word_key(word: str) -> str:
    return unicodedata.normalize("NFKC", word).casefold()


LATEX_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "varphi": "φ",
    "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ",
    "Lambda": "Λ", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "times": "×", "pm": "±", "leq": "≤", "geq": "≥", "le": "≤", "ge": "≥", "sim": "~",
}
LATEX_RE = re.compile(r"\\([A-Za-z]+)")
# "\beta" or "\theta" written into JSON without escaping arrive as a control character.
JSON_ESCAPE_RE = re.compile(r"\x08|\x0c|\t(?=heta|au)|\r(?=ho)|\n(?=u\b)")
JSON_ESCAPES = {"\x08": "\\b", "\x0c": "\\f", "\t": "\\t", "\r": "\\r", "\n": "\\n"}


def _plain_symbols(quote: str) -> str:
    """Undo the LaTeX a model writes for symbols: "$\\theta$" -> "θ", "_{x}" -> " x"."""
    quote = JSON_ESCAPE_RE.sub(lambda m: JSON_ESCAPES[m.group()], quote)
    quote = LATEX_RE.sub(lambda m: LATEX_SYMBOLS.get(m.group(1), m.group(0)), quote)
    return re.sub(r"[$_^{}]", " ", quote)


def _match_end(keys: list[str], start: int, target: list[str]) -> int | None:
    """Index of the last text word if `target` starts at `start`, else None.

    Number-only words in the text may be skipped inside the passage: PDFs of
    preprints carry line numbers in the middle of sentences.
    """
    i = start
    for k, word in enumerate(target):
        while i < len(keys) and keys[i] != word:
            if k == 0 or not keys[i].isdigit():
                return None
            i += 1
        if i == len(keys):
            return None
        i += 1
    return i - 1


def locate_quote(quote: str | None, text: str) -> str | None:
    """The passage of `text` a model's quote stands for, copied from the text itself.

    Words must match in order; case, spaces and punctuation may differ (models add
    commas or change quote marks), symbols may be written as LaTeX, and line numbers
    of the text are skipped. Parts around '...' are located one after the other and
    joined with ' ... '. None if a part is not in the text.
    """
    parts = [p for p in ELLIPSIS_RE.split(_plain_symbols(quote or "")) if WORD_RE.search(p)]
    if not parts:
        return None
    words = list(WORD_RE.finditer(text))
    keys = [_word_key(m.group()) for m in words]
    found, start_at = [], 0
    for part in parts:
        target = [_word_key(w) for w in WORD_RE.findall(part)]
        hit = end = None
        for i in range(start_at, len(keys)):
            if keys[i] == target[0] and (end := _match_end(keys, i, target)) is not None:
                hit = i
                break
        if hit is None or end is None:
            return None
        found.append(text[words[hit].start():words[end].end()])
        start_at = end + 1
    return " ... ".join(found)


# Share of a quote's words a repaired passage must contain, in order.
REPAIR_MIN = 0.8


def _best_span(keys: list[str], target: list[str], start_at: int) -> tuple[int, int, int] | None:
    """(first, last, matched words) of the text stretch sharing most words with `target`."""
    anchor = SequenceMatcher(None, keys, target, autojunk=False).find_longest_match(
        start_at, len(keys), 0, len(target))
    if anchor.size == 0:
        return None
    # Room around the anchor for the words before and after it, plus some changed ones.
    lo = max(start_at, anchor.a - anchor.b - len(target) // 2)
    hi = min(len(keys), anchor.a + len(target) - anchor.b + len(target) // 2)
    blocks = [b for b in SequenceMatcher(None, keys[lo:hi], target, autojunk=False)
              .get_matching_blocks() if b.size]
    # A single common word ("the", "of") far off at either end is not part of the passage.
    while len(blocks) > 1 and blocks[0].size == 1 and blocks[1].a - blocks[0].a > 3:
        blocks.pop(0)
    while len(blocks) > 1 and blocks[-1].size == 1 and blocks[-1].a - blocks[-2].a - \
            blocks[-2].size > 2:
        blocks.pop()
    return (lo + blocks[0].a, lo + blocks[-1].a + blocks[-1].size - 1,
            sum(b.size for b in blocks))


def repair_quote(quote: str | None, text: str) -> str | None:
    """The passage of `text` a slightly altered quote stands for, copied from the text.

    For quotes `locate_quote` does not find: a changed or garbled word, a rewritten
    formula, a table row in another order. Each part around '...' is matched to the
    stretch of text sharing the most words with it, in order; together they must hold
    at least REPAIR_MIN of the quote's words. None otherwise.
    """
    parts = [p for p in ELLIPSIS_RE.split(_plain_symbols(quote or "")) if WORD_RE.search(p)]
    if not parts:
        return None
    words = list(WORD_RE.finditer(text))
    keys = [_word_key(m.group()) for m in words]
    found, start_at, matched, total = [], 0, 0, 0
    for part in parts:
        target = [_word_key(w) for w in WORD_RE.findall(part)]
        span = _best_span(keys, target, start_at)
        if span is None:
            return None
        first, last, n = span
        matched += n
        total += len(target)
        found.append(text[words[first].start():words[last].end()])
        start_at = last + 1
    return " ... ".join(found) if matched >= REPAIR_MIN * total else None


def checked_quote(quote: str | None, text: str) -> tuple[str, str]:
    """The quote to store and its state: "yes" (found), "repaired", "no", or "" (none)."""
    if not WORD_RE.search(quote or ""):
        return quote or "", ""
    if exact := locate_quote(quote, text):
        return exact, "yes"
    if repaired := repair_quote(quote, text):
        return repaired, "repaired"
    return quote or "", "no"


# A reference to other work: "Smith et al.", "[39]", "[60–62]", "(Smith & Lee, 2016)".
CITATION_RE = re.compile(
    r"\bet al\b|\[\s*\d+(?:\s*[,;\u2013-]\s*\d+)*\s*\](?!\s*Hz)"
    r"|\(\s*[A-Z][^()]{0,80}?\b(?:19|20)\d{2}[a-z]?\s*\)")
SENTENCE_END_RE = re.compile(r"[.!?](?=\s+[A-Z(\[]|\s*$)")


def cites_other_work(quote: str | None, text: str) -> bool:
    """True if the sentence holding the quote refers to other work.

    Marks findings a paper reports from the studies it cites (introduction,
    discussion). `quote` is a passage as stored, i.e. copied from `text`.
    """
    passage = (quote or "").split(" ... ")[0]
    start = text.find(passage) if passage else -1
    if start < 0:
        return False
    end = start + len(passage)
    before = [m.end() for m in SENTENCE_END_RE.finditer(text, max(0, start - 400), start)]
    after = SENTENCE_END_RE.search(text, end, end + 400)
    first = before[-1] if before else max(0, start - 400)
    sentence = text[first:after.end() if after else end + 400]
    return bool(CITATION_RE.search(sentence))


# Words of a reported result: statistics, a direction, a relation or a finding verb. The
# stems start a word and leave out words that only share them: "specifically",
# "differential entropy", "as shown in Figure", "alternative", "effective connectivity".
RESULT_RE = re.compile(
    r"\bp\s*[<=>\u2264]|\br\s*=|\bF\s*[(\d]|\bt\s*\d|\bd\s*=|\bAUC\b"
    r"|\b(?:signific|accura|sensitiv|specificit|increas|decreas|higher|lower|reduc|enhanc"
    r"|elevat|attenuat|greater|smaller|larger|less\b|more\b|strong|weak|worse|better|best\b"
    r"|outperform|correlat|associat|differ(?!ential)|predict|improv|impair|discriminat"
    r"|related to|linked|relationship|effect(?!ive)|change|alter(?!nati)|abnormal|deficit"
    r"|slowing|delay|shift|immature|activation|importan|contribut|found\b|reveal"
    r"|observ|demonstrat|emerg|(?<!as\s)show(?!n\s+in\s+(?:fig|table|eq|sec))"
    r"|no\s+\w+\s+(?:between|in)\b|(?:did|was|were)\s+not\b)",
    re.I)


def without_result(effect: str | None, quote: str | None) -> bool:
    """True if an entry reports no result: no effect size and a quote without one.

    Catches entries a model makes from a method description ("relative power was
    calculated in delta, theta, ..."), a formula or a list of classifier features. A
    null result ("did not differ") counts as a result.
    """
    effect = effect or ""
    if re.search(r"\d", effect) or RESULT_RE.search(effect):
        return False
    return not RESULT_RE.search(quote or "")


def oa_pdf_path(pdf_dir: Path, paper_id: str) -> Path:
    """Where the open-access PDF of a paper is kept."""
    return pdf_dir / "oa" / f"{paper_id.replace(':', '_').replace('/', '_')}.pdf"


def jats_body(xml_text: str) -> str:
    """The whole article body of a JATS file as plain text, section by section.

    Introduction to conclusion, with tables and figure captions. Abstract, references
    and acknowledgements are outside the body (the abstract is added by the pipeline).
    Figures and tables that a file keeps outside the body (`floats-group`, as in the
    XML from NCBI) follow at the end.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return ""
    body = root.find(".//body")
    if body is None:
        return ""
    parts: list[str] = []
    for child in body:
        if child.tag == "sec":
            title = collapse_ws(child.findtext("title") or "")
            text = collapse_ws(" ".join(child.itertext()))
            if text:
                parts.append(f"## {title or 'Section'}\n{text}")
        else:
            text = collapse_ws(" ".join(child.itertext()))
            if text:
                parts.append(text)
    floats = root.find(".//floats-group")
    if floats is not None:
        text = "\n".join(t for t in (collapse_ws(" ".join(f.itertext())) for f in floats) if t)
        if text:
            parts.append(f"## Figures and tables\n{text}")
    return "\n\n".join(parts)


def pdf_text(path: Path) -> str:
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
    return text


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
