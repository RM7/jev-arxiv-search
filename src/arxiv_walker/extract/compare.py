"""Compare another extraction model (e.g. a local Ollama model) with the Claude results.

The other model gets exactly the text and prompt Claude got; its findings go to
separate tables, so the Claude results stay untouched. The export puts both
side by side and checks whether evidence quotes really occur in the text.
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from arxiv_walker.extract import fulltext
from arxiv_walker.extract.claude_cli import ClaudeError, ClaudeUnavailableError, extraction_prompt
from arxiv_walker.extract.export import cell_value
from arxiv_walker.extract.jobs import RunControl, create_extract_schema
from arxiv_walker.extract.schema import (
    PaperExtraction,
    display_name,
    json_schema,
    unique_findings,
)

COMPARE_DDL = [
    """
    CREATE TABLE IF NOT EXISTS extract_compare_texts (
        paper_id VARCHAR PRIMARY KEY,
        analysis_basis VARCHAR,
        text VARCHAR
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS extract_compare_runs (
        run VARCHAR,
        paper_id VARCHAR,
        model VARCHAR,
        status VARCHAR,          -- done / error
        message VARCHAR,
        seconds DOUBLE,
        prompt_tokens INTEGER,
        output_tokens INTEGER,
        covariates VARCHAR,
        finished_at TIMESTAMP,
        PRIMARY KEY (run, paper_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS extract_compare_findings (
        run VARCHAR,
        paper_id VARCHAR,
        finding_idx INTEGER,
        biomarker VARCHAR,
        aliases VARCHAR,
        calculation VARCHAR,
        biomarker_property VARCHAR,
        use_case VARCHAR,
        effect_size_performance VARCHAR,
        physiological_interpretation VARCHAR,
        physiological_interpretation_provenance VARCHAR,
        higher_order_physiological_process VARCHAR,
        cognitive_process VARCHAR,
        cognitive_process_provenance VARCHAR,
        higher_order_cognitive_process VARCHAR,
        associated_symptoms VARCHAR,
        associated_symptoms_provenance VARCHAR,
        evidence_quote VARCHAR,
        claude_confidence VARCHAR,
        PRIMARY KEY (run, paper_id, finding_idx)
    )
    """,
    "ALTER TABLE extract_compare_findings ADD COLUMN IF NOT EXISTS quote_in_text VARCHAR",
    "ALTER TABLE extract_compare_findings ADD COLUMN IF NOT EXISTS band_or_component VARCHAR",
    "ALTER TABLE extract_compare_findings ADD COLUMN IF NOT EXISTS region VARCHAR",
    "ALTER TABLE extract_compare_findings ADD COLUMN IF NOT EXISTS condition VARCHAR",
    "ALTER TABLE extract_compare_findings ADD COLUMN IF NOT EXISTS computed_on VARCHAR",
    "ALTER TABLE extract_compare_findings ADD COLUMN IF NOT EXISTS cites_other_work VARCHAR",
    "ALTER TABLE extract_compare_findings ADD COLUMN IF NOT EXISTS without_result VARCHAR",
    "ALTER TABLE extract_compare_runs ADD COLUMN IF NOT EXISTS found_biomarkers VARCHAR",
    "ALTER TABLE extract_compare_runs ADD COLUMN IF NOT EXISTS unlisted VARCHAR",
    "ALTER TABLE extract_compare_runs ADD COLUMN IF NOT EXISTS raw_answer VARCHAR",
]

FIELDS = (
    "band_or_component", "region", "condition", "biomarker", "computed_on", "aliases",
    "calculation",
    "biomarker_property", "use_case",
    "effect_size_performance", "physiological_interpretation",
    "physiological_interpretation_provenance", "higher_order_physiological_process",
    "cognitive_process", "cognitive_process_provenance", "higher_order_cognitive_process",
    "associated_symptoms", "associated_symptoms_provenance", "evidence_quote",
)
# Fields shown side by side in the export.
SIDE_BY_SIDE = (
    "band_or_component", "region", "condition", "biomarker", "computed_on", "calculation",
    "effect_size_performance",
    "physiological_interpretation",
    "cognitive_process", "higher_order_cognitive_process", "associated_symptoms",
    "evidence_quote",
)
# Similarity from which two biomarkers count as the same finding.
MATCH_MIN = 0.5


@dataclass
class CompareResult:
    done: int = 0
    errors: list[str] = field(default_factory=list)
    paused: str = ""


def create_compare_schema(con: duckdb.DuckDBPyConnection) -> None:
    """The compare tables, and the Claude tables up to date (new columns are read)."""
    create_extract_schema(con)
    for ddl in COMPARE_DDL:
        con.execute(ddl)


def _join(values: list[str]) -> str:
    return "; ".join(v.strip() for v in values if v and v.strip())


def claude_papers(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Papers with a finished Claude extraction, in sample order."""
    return [r[0] for r in con.execute(
        "SELECT e.paper_id FROM extract_papers e WHERE e.selected AND EXISTS ("
        "SELECT 1 FROM extract_jobs j WHERE j.paper_id = e.paper_id AND j.step = 'claude' "
        "AND j.status = 'done') ORDER BY e.sample_rank"
    ).fetchall()]


def run_compare(
    con: duckdb.DuckDBPyConnection,
    run: str,
    backend: Any,
    text_for: Callable[[str], tuple[str, str]],
    control: RunControl,
    limit: int = 0,
    echo: Callable[[str], None] = print,
) -> CompareResult:
    """Extract the Claude-extracted papers again with `backend`; finished papers are skipped."""
    create_compare_schema(con)
    done = {r[0] for r in con.execute(
        "SELECT paper_id FROM extract_compare_runs WHERE run = ? AND status = 'done'", [run]
    ).fetchall()}
    todo = [pid for pid in claude_papers(con) if pid not in done]
    if limit > 0:
        todo = todo[: max(0, limit - len(done))]
    system_prompt = extraction_prompt(backend.list_first)
    schema = json_schema(backend.list_first)
    result = CompareResult()
    for i, pid in enumerate(todo, 1):
        if control.should_stop():
            result.paused = "stopped by user"
            break
        cached = con.execute(
            "SELECT text, analysis_basis FROM extract_compare_texts WHERE paper_id = ?", [pid]
        ).fetchone()
        if cached:
            text, basis = cached
        else:
            try:
                text, basis = text_for(pid)
            except ClaudeError as e:
                result.errors.append(pid)
                echo(f"[{i}/{len(todo)}] {pid} error: {e}")
                continue
            con.execute("INSERT INTO extract_compare_texts VALUES (?, ?, ?)", [pid, basis, text])
        echo(f"[{i}/{len(todo)}] {pid} ({basis}, {len(text):,} chars)")
        start = time.monotonic()
        status, message, extraction, raw = "done", "", None, ""
        try:
            extraction = backend.ask(system_prompt, text, PaperExtraction, schema)
        except ClaudeUnavailableError as e:
            result.paused = str(e)
            backend.pop_calls()
            break
        except ClaudeError as e:
            status, message = "error", str(e)[:500]
            raw = getattr(e, "raw", "")
            result.errors.append(pid)
            echo(f"  error: {message}")
        calls = backend.pop_calls()
        con.execute("DELETE FROM extract_compare_findings WHERE run = ? AND paper_id = ?",
                    [run, pid])
        for idx, f in enumerate(unique_findings(extraction.biomarkers) if extraction else []):
            values = f.model_dump()
            values["evidence_quote"], found = fulltext.checked_quote(values["evidence_quote"], text)
            row = [_join(v) if isinstance(v, list) else v for v in (values[k] for k in FIELDS)]
            con.execute(
                f"INSERT INTO extract_compare_findings (run, paper_id, finding_idx, "
                f"{', '.join(FIELDS)}, claude_confidence, quote_in_text, cites_other_work, "
                f"without_result) VALUES (?, ?, ?, {', '.join('?' for _ in FIELDS)}, ?, ?, ?, ?)",
                [run, pid, idx, *row, f.confidence, found,
                 "yes" if fulltext.cites_other_work(values["evidence_quote"], text) else "",
                 "yes" if fulltext.without_result(values["effect_size_performance"],
                                                  values["evidence_quote"]) else ""],
            )
        found = extraction.found_biomarkers if extraction else []
        missing = without_entry(found, [f.model_dump() for f in extraction.biomarkers]
                                ) if extraction else []
        con.execute(
            "INSERT OR REPLACE INTO extract_compare_runs (run, paper_id, model, status, "
            "message, seconds, prompt_tokens, output_tokens, covariates, finished_at, "
            "found_biomarkers, unlisted, raw_answer) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [run, pid, backend.model, status, message, time.monotonic() - start,
             sum(c["input_tokens"] for c in calls), sum(c["output_tokens"] for c in calls),
             _join(extraction.covariates) if extraction else "",
             datetime.now().replace(microsecond=0), _join(found), _join(missing), raw],
        )
        if status == "done":
            result.done += 1
            echo(f"  {len(extraction.biomarkers)} biomarkers in "
                 f"{time.monotonic() - start:.0f} s ({len(found)} listed, "
                 f"{len(missing)} without entry)")
    return result


# ---------- comparison ----------

def _norm(text: str | None) -> str:
    """Lower case, unified dashes/quotes/spaces, for quote and name matching."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"[‐-―−]", "-", text)
    text = re.sub(r"[‘’“”`´]", "'", text).replace('"', "'")
    return re.sub(r"\s+", " ", text).strip()


def quote_in_text(quote: str | None, text: str) -> bool | None:
    """True if the quote's words occur in this order in the text (see `locate_quote`).

    None for an empty quote.
    """
    if not re.search(r"\w", quote or ""):
        return None
    return fulltext.locate_quote(quote, text) is not None


# Words that do not tell which measure a name means.
NAME_STOP = {
    "of", "the", "in", "at", "a", "an", "and", "or", "to", "for", "with", "from", "by", "on",
    "during", "v", "vs", "versus", "between", "eeg", "band", "activity", "measure", "index",
    "level", "value", "signal", "participant", "patient", "group", "correlated", "correlation",
    "associated", "hz", "site", "electrode", "channel", "region", "area",
}
BAND_WORDS = {"delta", "theta", "alpha", "beta", "gamma", "sigma", "mu", "smr", "spindle"}
# Electrode names to the lobes they lie over, so "F3" and "frontal" count as one region.
LOBES = {"fp": "frontal", "af": "frontal", "f": "frontal", "fc": "frontal central",
         "ft": "frontal temporal", "c": "central", "cp": "central parietal", "t": "temporal",
         "tp": "temporal parietal", "p": "parietal", "po": "parietal occipital", "o": "occipital"}
ELECTRODE_RE = re.compile(r"(fp|af|fc|ft|cp|tp|po|f|c|t|p|o)(?:\d+|z)")
WHOLE_SCALP = {"whole", "scalp", "brain", "global", "all"}


def _words(text: str | None) -> set[str]:
    """Words with plural s removed; numbers count whole (bands like "0.75 Hz")."""
    words = re.findall(r"\d+(?:[.,]\d+)?|[^\W\d_]\w*", _norm(text))
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words}


def _band(finding: dict[str, Any]) -> set[str]:
    """Words of the band field, else band words of the name ("theta/beta ratio")."""
    band = (finding.get("band_or_component") or "").strip()
    words = _words(band) - NAME_STOP if band != "-" else set()
    return words or _words(finding["biomarker"]) & BAND_WORDS


def _region(finding: dict[str, Any]) -> set[str]:
    """Region words plus the lobes of named electrodes; empty if none or the whole scalp."""
    words = _words(finding.get("region")) - NAME_STOP
    if words & WHOLE_SCALP:
        return set()
    lobes = {lobe for w in words if (m := ELECTRODE_RE.fullmatch(w))
             for lobe in LOBES[m.group(1)].split()}
    return words | lobes


def finding_similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    """How likely two findings of one paper are the same, from 0 to about 1.2.

    Different bands or regions (where both are given) are never the same finding. The
    names are compared without band, region and condition words, since one model puts
    them into the name and the other into their own fields: "frontal alpha asymmetry"
    (region frontal) and "alpha asymmetry at F4-F3" share "asymmetry". Share of the
    shorter name's words in the other (at least two shared words unless a name has
    only one), plus 0.1 each for a shared region and condition.
    """
    band_a, band_b = _band(a), _band(b)
    region_a, region_b = _region(a), _region(b)
    if (band_a and band_b and not band_a & band_b) or (
            region_a and region_b and not region_a & region_b):
        return 0.0

    def core(f: dict[str, Any], band: set[str], region: set[str]) -> set[str]:
        name = (_words(f["biomarker"]) | _words(f.get("computed_on"))) - NAME_STOP
        return name - band - region - _words(f.get("condition")) or name

    core_a, core_b = core(a, band_a, region_a), core(b, band_b, region_b)
    if not core_a or not core_b:
        return 0.0
    shared = len(core_a & core_b)
    # One shared word is enough only for a one-word name: "spectral power" is not
    # "spectral entropy".
    if shared < min(2, len(core_a), len(core_b)):
        return 0.0
    score = shared / min(len(core_a), len(core_b))
    condition_a = _words(a.get("condition")) - NAME_STOP - {"-"}
    condition_b = _words(b.get("condition")) - NAME_STOP - {"-"}
    return score + 0.1 * bool(region_a & region_b) + 0.1 * bool(condition_a & condition_b)


def without_entry(found: list[str], findings: list[dict[str, Any]]) -> list[str]:
    """Items of the model's list of found biomarkers that no entry matches.

    An item is a short label such as "AvgEnt, left frontal", so it is compared both with
    the entry's fields and with its full name built from them.
    """
    def matches(item: str, f: dict[str, Any]) -> bool:
        label = {"biomarker": item}
        return max(finding_similarity(label, f),
                   finding_similarity(label, {"biomarker": display_name(f)})) >= MATCH_MIN

    return [item for item in found if not any(matches(item, f) for f in findings)]


def match_findings(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> list[tuple[dict[str, Any] | None, dict[str, Any] | None, float]]:
    """Greedy one-to-one pairs by `finding_similarity`; unmatched findings stay alone."""
    pairs = sorted(
        ((finding_similarity(a, b), i, j)
         for i, a in enumerate(left) for j, b in enumerate(right)),
        reverse=True,
    )
    used_l: set[int] = set()
    used_r: set[int] = set()
    matched: list[tuple[dict[str, Any] | None, dict[str, Any] | None, float]] = []
    for score, i, j in pairs:
        if score < MATCH_MIN or i in used_l or j in used_r:
            continue
        used_l.add(i)
        used_r.add(j)
        matched.append((left[i], right[j], score))
    matched += [(a, None, 0.0) for i, a in enumerate(left) if i not in used_l]
    matched += [(None, b, 0.0) for j, b in enumerate(right) if j not in used_r]
    return matched


def _findings(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any]) -> dict[str, list]:
    cols = ["paper_id", *FIELDS]
    out: dict[str, list[dict[str, Any]]] = {}
    for r in con.execute(sql, params).fetchall():
        f = dict(zip(cols, r))
        out.setdefault(f["paper_id"], []).append(f)
    return out


def compare_rows(con: duckdb.DuckDBPyConnection, run: str) -> dict[str, list[dict[str, Any]]]:
    create_compare_schema(con)
    runs = {r[0]: r[1:] for r in con.execute(
        "SELECT paper_id, model, status, message, seconds, prompt_tokens, output_tokens, "
        "covariates FROM extract_compare_runs WHERE run = ?", [run]
    ).fetchall()}
    texts = dict(con.execute(
        "SELECT paper_id, text FROM extract_compare_texts").fetchall())
    meta = {r[0]: r[1:] for r in con.execute(
        "SELECT e.paper_id, p.title, e.analysis_basis, e.covariates FROM extract_papers e "
        "JOIN papers p USING (paper_id)").fetchall()}
    fields = ", ".join(FIELDS)
    claude = _findings(con, f"SELECT paper_id, {fields} FROM extract_findings "
                            "ORDER BY paper_id, finding_idx", [])
    other = _findings(con, f"SELECT paper_id, {fields} FROM extract_compare_findings "
                           "WHERE run = ? ORDER BY paper_id, finding_idx", [run])

    summary, side = [], []
    for pid in [p for p in claude_papers(con) if p in runs]:
        model, status, message, seconds, p_tok, o_tok, cov = runs[pid]
        title, basis, claude_cov = meta.get(pid, ("", "", ""))
        text = texts.get(pid, "")
        mine, theirs = claude.get(pid, []), other.get(pid, [])
        pairs = match_findings(mine, theirs)
        q_claude = [quote_in_text(a["evidence_quote"], text) for a, _, _ in pairs if a]
        q_other = [quote_in_text(b["evidence_quote"], text) for _, b, _ in pairs if b]
        summary.append({
            "paper_id": pid, "title": title, "analysis_basis": basis, "status": status,
            "message": message, "seconds": round(seconds or 0, 1),
            "prompt_tokens": p_tok, "output_tokens": o_tok,
            "n_claude": len(claude.get(pid, [])), "n_other": len(other.get(pid, [])),
            "matched": sum(1 for a, b, _ in pairs if a and b),
            "only_claude": sum(1 for a, b, _ in pairs if a and not b),
            "only_other": sum(1 for a, b, _ in pairs if b and not a),
            # Not one-to-one: one model may split per electrode what the other reports once.
            "claude_covered": _covered(mine, theirs),
            "other_covered": _covered(theirs, mine),
            "claude_quotes_verbatim": sum(1 for q in q_claude if q),
            "claude_quotes_checked": sum(1 for q in q_claude if q is not None),
            "other_quotes_verbatim": sum(1 for q in q_other if q),
            "other_quotes_checked": sum(1 for q in q_other if q is not None),
            "claude_covariates": claude_cov or "", "other_covariates": cov or "",
            "your_verdict": "", "notes": "",
        })
        for a, b, score in pairs:
            row: dict[str, Any] = {
                "paper_id": pid, "title": title,
                "match": "both" if a and b else ("only Claude" if a else f"only {model}"),
                "name_similarity": round(score, 2) if a and b else None,
            }
            row["claude_display_name"] = display_name(a) if a else ""
            row["other_display_name"] = display_name(b) if b else ""
            for f in SIDE_BY_SIDE:
                row[f"claude_{f}"] = a[f] if a else ""
                row[f"other_{f}"] = b[f] if b else ""
            row["claude_quote_verbatim"] = _yes_no(quote_in_text(a["evidence_quote"], text)
                                                   if a else None)
            row["other_quote_verbatim"] = _yes_no(quote_in_text(b["evidence_quote"], text)
                                                  if b else None)
            row["claude_cites_other_work"] = _cites(a, text)
            row["other_cites_other_work"] = _cites(b, text)
            row["claude_without_result"] = _without_result(a)
            row["other_without_result"] = _without_result(b)
            row["your_verdict"] = ""
            row["notes"] = ""
            side.append(row)
    return {"Summary": summary, "Side by side": side, "Totals": _totals(summary, runs)}


def _cites(finding: dict[str, Any] | None, text: str) -> str:
    """Live, so Claude findings stored before the check have it too."""
    return _yes_no(fulltext.cites_other_work(finding["evidence_quote"], text)) if finding else ""


def _without_result(finding: dict[str, Any] | None) -> str:
    """Live, like `_cites`."""
    if not finding:
        return ""
    return _yes_no(fulltext.without_result(finding["effect_size_performance"],
                                           finding["evidence_quote"]))


def _covered(findings: list[dict[str, Any]], others: list[dict[str, Any]]) -> int:
    """How many of `findings` have a similar finding among `others`."""
    return sum(1 for a in findings
               if any(finding_similarity(a, b) >= MATCH_MIN for b in others))


def _yes_no(value: bool | None) -> str:
    return "" if value is None else ("yes" if value else "no")


def _totals(summary: list[dict[str, Any]], runs: dict[str, tuple]) -> list[dict[str, Any]]:
    done = [s for s in summary if s["status"] == "done"]

    def total(key: str) -> int:
        return sum(s[key] for s in done)

    def share(a: int, b: int) -> str:
        return f"{a / b:.0%}" if b else "-"

    model = next(iter(runs.values()))[0] if runs else ""
    n_claude, n_other, matched = total("n_claude"), total("n_other"), total("matched")
    rows = [
        ("Papers compared (done / error)",
         f"{len(done)} / {sum(1 for s in summary if s['status'] != 'done')}"),
        ("Model", model),
        ("Seconds per paper (mean)",
         f"{sum(s['seconds'] for s in done) / len(done):.0f}" if done else "-"),
        ("Biomarkers Claude / other", f"{n_claude} / {n_other}"),
        ("Matched one-to-one", matched),
        ("Claude findings also found by the other model", share(matched, n_claude)),
        ("Other model's findings also found by Claude", share(matched, n_other)),
        ("Claude findings with a similar finding of the other model",
         share(total("claude_covered"), n_claude)),
        ("Other model's findings with a similar Claude finding",
         share(total("other_covered"), n_other)),
        ("Claude quotes found verbatim in the text",
         share(total("claude_quotes_verbatim"), total("claude_quotes_checked"))),
        ("Other model's quotes found verbatim in the text",
         share(total("other_quotes_verbatim"), total("other_quotes_checked"))),
    ]
    return [{"metric": k, "value": v} for k, v in rows]


def export_compare(con: duckdb.DuckDBPyConnection, run: str, path: Path) -> list[dict]:
    data = compare_rows(con, run)
    wb = Workbook()
    wb.remove(wb.active)
    for name in ("Totals", "Summary", "Side by side"):
        rows = data[name]
        ws = wb.create_sheet(name)
        columns = list(rows[0]) if rows else ["(empty)"]
        ws.append(columns)
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for row in rows:
            ws.append([cell_value(row.get(c)) for c in columns])
        for i, col in enumerate(columns, 1):
            wide = col.endswith(("quote", "interpretation", "title", "calculation", "message"))
            ws.column_dimensions[get_column_letter(i)].width = 50 if wide else (
                45 if name == "Totals" and i == 1 else 18)
        if name == "Side by side":
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = "C2"
        if rows:
            ws.auto_filter.ref = ws.dimensions
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return data["Totals"]
