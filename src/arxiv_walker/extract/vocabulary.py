"""Canonical biomarker names and the two-level process hierarchy, built by Claude.

Runs over all extracted names at once (in batches), so the same biomarker gets
one name across papers. Existing projects, notes and hand-corrected entries
are kept.
"""

from __future__ import annotations

from collections import Counter

import duckdb
from pydantic import BaseModel

from arxiv_walker.extract.claude_cli import ClaudeCLI
from arxiv_walker.extract.schema import inline_schema

BATCH = 150

VOCAB_PROMPT = """You normalize names of EEG biomarkers for a literature database.
You get a list of biomarker names (with aliases) as they appear in papers, and the
canonical names that already exist. Map every input name to one canonical name:
reuse an existing canonical name when it is the same measure, otherwise create a
short, standard English name (e.g. "relative alpha power", "frontal alpha asymmetry",
"P300 amplitude", "theta/beta ratio"). Measures in different bands or ERP components
are different biomarkers. Answer only with the requested JSON."""

PROCESS_PROMPT = """You build a two-level hierarchy of processes for a literature database
on EEG biomarkers. You get process names of one type ({kind}) as extracted from papers,
each with a suggested higher-order process, and the higher-order processes that already
exist. Assign every process to one higher-order process: reuse existing ones where they
fit, otherwise create a short English name one level more general (e.g. "reward
anticipation" -> "reward processing", "error monitoring" -> "cognitive control").
Keep the number of higher-order processes small. Answer only with the requested JSON."""


class NameMapping(BaseModel):
    name: str
    canonical_name: str


class VocabularyResult(BaseModel):
    mappings: list[NameMapping]


class ProcessMapping(BaseModel):
    process: str
    higher_order_process: str


class HierarchyResult(BaseModel):
    mappings: list[ProcessMapping]


def _split(values: str | None) -> list[str]:
    return [v.strip() for v in (values or "").split(";") if v.strip()]


def build_vocabulary(con: duckdb.DuckDBPyConnection, claude: ClaudeCLI) -> int:
    rows = con.execute(
        "SELECT paper_id, biomarker, aliases, signal_domain FROM extract_findings"
    ).fetchall()
    known = {r[0] for r in con.execute("SELECT name FROM extract_alias_map").fetchall()}
    names: dict[str, list[str]] = {}
    for _pid, name, aliases, _dom in rows:
        if name and name not in known:
            names.setdefault(name, []).extend(_split(aliases))

    schema = inline_schema(VocabularyResult)
    items = sorted(names)
    for start in range(0, len(items), BATCH):
        batch = items[start : start + BATCH]
        existing = [r[0] for r in con.execute(
            "SELECT canonical_name FROM extract_vocabulary ORDER BY 1"
        ).fetchall()]
        text = "Existing canonical names:\n" + "\n".join(existing or ["(none)"])
        text += "\n\nNames to map:\n" + "\n".join(
            f"- {n}" + (f" (aliases: {', '.join(names[n])})" if names[n] else "") for n in batch
        )
        result = claude.ask(VOCAB_PROMPT, text, VocabularyResult, schema)
        for m in result.mappings:
            if m.name in names and m.canonical_name.strip():
                con.execute(
                    "INSERT OR REPLACE INTO extract_alias_map VALUES (?, ?)",
                    [m.name, m.canonical_name.strip()],
                )
                con.execute(
                    "INSERT INTO extract_vocabulary (canonical_name) VALUES (?) "
                    "ON CONFLICT DO NOTHING",
                    [m.canonical_name.strip()],
                )

    _refresh_vocabulary_stats(con)
    return len(items)


def _refresh_vocabulary_stats(con: duckdb.DuckDBPyConnection) -> None:
    alias_map = dict(con.execute("SELECT name, canonical_name FROM extract_alias_map").fetchall())
    papers: dict[str, set[str]] = {}
    aliases: dict[str, set[str]] = {}
    domains: dict[str, Counter] = {}
    for pid, name, als, dom in con.execute(
        "SELECT paper_id, biomarker, aliases, signal_domain FROM extract_findings"
    ).fetchall():
        canon = alias_map.get(name)
        if not canon:
            continue
        papers.setdefault(canon, set()).add(pid)
        aliases.setdefault(canon, set()).update([name, *_split(als)])
        if dom:
            domains.setdefault(canon, Counter())[dom] += 1
    for canon in papers:
        als = sorted(a for a in aliases[canon] if a.lower() != canon.lower())
        dom = domains[canon].most_common(1)[0][0] if canon in domains else ""
        con.execute(
            "UPDATE extract_vocabulary SET aliases = ?, signal_domain = ?, n_papers = ? "
            "WHERE canonical_name = ?",
            ["; ".join(als), dom, len(papers[canon]), canon],
        )


def build_process_hierarchy(con: duckdb.DuckDBPyConnection, claude: ClaudeCLI) -> int:
    total = 0
    schema = inline_schema(HierarchyResult)
    for kind, col, higher in (
        ("cognitive", "cognitive_process", "higher_order_cognitive_process"),
        ("physiological", "physiological_interpretation", "higher_order_physiological_process"),
    ):
        known = {r[0] for r in con.execute(
            "SELECT process FROM extract_process_hierarchy WHERE process_type = ?", [kind]
        ).fetchall()}
        suggested: dict[str, Counter] = {}
        for proc, hi in con.execute(f"SELECT {col}, {higher} FROM extract_findings").fetchall():
            if proc and proc not in known:
                suggested.setdefault(proc, Counter())[hi or ""] += 1
        items = sorted(suggested)
        for start in range(0, len(items), BATCH):
            batch = items[start : start + BATCH]
            existing = [r[0] for r in con.execute(
                "SELECT DISTINCT higher_order_process FROM extract_process_hierarchy "
                "WHERE process_type = ? ORDER BY 1", [kind]
            ).fetchall()]
            text = "Existing higher-order processes:\n" + "\n".join(existing or ["(none)"])
            text += "\n\nProcesses:\n" + "\n".join(
                f"- {p} (suggested: {suggested[p].most_common(1)[0][0] or 'none'})"
                for p in batch
            )
            result = claude.ask(PROCESS_PROMPT.format(kind=kind), text, HierarchyResult, schema)
            for m in result.mappings:
                if m.process in suggested and m.higher_order_process.strip():
                    con.execute(
                        "INSERT OR REPLACE INTO extract_process_hierarchy VALUES (?, ?, ?)",
                        [kind, m.process, m.higher_order_process.strip()],
                    )
        total += len(items)
    return total


def build_all(con: duckdb.DuckDBPyConnection, claude: ClaudeCLI) -> tuple[int, int]:
    """Canonical names, then the process hierarchy; only new names are sent to Claude."""
    return build_vocabulary(con, claude), build_process_hierarchy(con, claude)
