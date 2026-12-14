"""Canonical biomarker names and the two-level process hierarchy, built by Claude or Gemma.

Runs over all extracted names at once (in batches), so the same biomarker gets
one name across papers. Only names not mapped yet are sent to the model; each
batch gets only the existing canonical names most similar to its names (not the
whole vocabulary) and the stored mappings of similar names as examples. Existing
projects, notes and hand-corrected entries are kept.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from typing import Any

import duckdb
from pydantic import BaseModel

from arxiv_walker.extract.claude_cli import ClaudeOutputError
from arxiv_walker.extract.schema import inline_schema

BATCH = 150
# Stored mappings sent along with each batch; the closest ones per name, in turn.
MAX_EXAMPLES = 20
# Existing canonical names sent per name to map: on the 50 test papers the right one
# was among the 10 most similar for 99-100% of the names.
SIMILAR_CANONICAL = 10

VOCAB_PROMPT = """You normalize names of EEG biomarkers for a literature database.
You get biomarker names as they appear in papers (with aliases), the most similar canonical
names that already exist (with the names and aliases already mapped to them) and, if any,
earlier mappings as examples. Map every name to one canonical name: reuse an existing one
when it denotes the same measure, otherwise create a short, standard English name.

A canonical name names the measure itself:
- Keep what defines the measure: what is computed and how, the frequency band or sub-band,
  the ERP component and the subtype of an event or state.
- Leave out where and under which circumstances it was measured: electrode, region,
  hemisphere, sleep stage, task, condition and group. These are stored in separate fields.
  Keep a location only when the measure is defined by it, such as an asymmetry index.
- Spellings, abbreviations and established alternative names of the same measure or
  component get the same canonical name. Reading out the same measure in a slightly
  different way (e.g. peak or mean value) does not make it a different measure.
- An abbreviation can stand for different measures in different papers: decide by the
  full name and aliases, not by the abbreviation alone.
- Map similar names the same way as the earlier mappings.
Answer only with the requested JSON."""

PROCESS_PROMPT = """You build a two-level hierarchy of processes for a literature database
on EEG biomarkers. You get process names of one type ({kind}) as extracted from papers,
each with a suggested higher-order process, and the higher-order processes that already
exist. Assign every process to one higher-order process: reuse existing ones where they
fit, otherwise create a short English name one level more general (e.g. "reward
anticipation" -> "reward processing", "error monitoring" -> "cognitive control").
Keep the number of higher-order processes small. Earlier assignments, if given, show
how similar processes were assigned: assign new ones the same way. Answer only with the
requested JSON."""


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


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def similar_examples(names: list[str], known: dict[str, str],
                     limit: int = MAX_EXAMPLES) -> list[tuple[str, str]]:
    """Up to `limit` stored mappings whose names share the most words with `names`.

    Taken in turn per name (each name's closest, then each name's second closest, ...),
    so every name of the batch gets examples; names of the batch itself are left out.
    """
    batch = set(names)
    pool = [(k, _words(k)) for k in known if k not in batch]
    ranked = []
    for name in names:
        w = _words(name)
        scored = sorted(((len(w & kw) / len(w | kw), k) for k, kw in pool if w & kw),
                        key=lambda t: (-t[0], t[1]))
        ranked.append([k for _, k in scored])
    chosen: list[str] = []
    for rank in range(max((len(r) for r in ranked), default=0)):
        for r in ranked:
            if len(chosen) == limit:
                return [(k, known[k]) for k in chosen]
            if rank < len(r) and r[rank] not in chosen:
                chosen.append(r[rank])
    return [(k, known[k]) for k in chosen]


def _grams(text: str) -> set[str]:
    text = " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "
    return {text[i : i + 3] for i in range(len(text) - 2)}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def canonical_variants(con: duckdb.DuckDBPyConnection) -> dict[str, set[str]]:
    """Every canonical name with the names and aliases mapped to it."""
    variants: dict[str, set[str]] = {}
    for canon, aliases in con.execute(
        "SELECT canonical_name, aliases FROM extract_vocabulary"
    ).fetchall():
        variants[canon] = {canon, *_split(aliases)}
    for name, canon in con.execute(
        "SELECT name, canonical_name FROM extract_alias_map"
    ).fetchall():
        variants.setdefault(canon, {canon}).add(name)
    return variants


def similar_canonical(variants: dict[str, set[str]], names: dict[str, list[str]],
                      k: int = SIMILAR_CANONICAL) -> list[str]:
    """The canonical names among the `k` most similar to each of `names`.

    Similarity: mean of shared words and shared letter triples, best over the name with
    its aliases against each canonical name with the names mapped to it.
    """
    pool = [(c, [(_words(v), _grams(v)) for v in vs]) for c, vs in variants.items()]
    chosen: set[str] = set()
    for name, aliases in names.items():
        query = [(_words(q), _grams(q)) for q in (name, *aliases)]
        scored = sorted(
            ((max((_jaccard(qw, w) + _jaccard(qg, g)) / 2 for qw, qg in query for w, g in vs),
              c) for c, vs in pool),
            key=lambda t: (-t[0], t[1]))
        chosen.update(c for score, c in scored[:k] if score > 0)
    return sorted(chosen)


def names_text(batch: dict[str, list[str]], variants: dict[str, set[str]],
               known: dict[str, str]) -> str:
    """The user text for one batch: similar canonical names, examples, names to map."""
    lines = []
    for c in similar_canonical(variants, batch):
        also = sorted(v for v in variants[c] if v.lower() != c.lower())[:6]
        lines.append(c + (f" (also: {', '.join(also)})" if also else ""))
    text = "Existing canonical names most similar to these names:\n" + "\n".join(
        lines or ["(none)"])
    text += _examples_text("Earlier mappings", similar_examples(list(batch), known))
    text += "\n\nNames to map:\n" + "\n".join(
        f"- {n}" + (f" (aliases: {', '.join(a)})" if a else "") for n, a in batch.items())
    return text


def _fit(variants: set[str], canon: str) -> float:
    """How well a canonical name fits a name with its aliases (shared words and triples)."""
    w, g = _words(canon), _grams(canon)
    return max((_jaccard(_words(v), w) + _jaccard(_grams(v), g)) / 2 for v in variants)


def misassigned(name: str, canon: str, variants: dict[str, set[str]]) -> bool:
    """True if `canon` shares (almost) nothing with the name but clearly fits another name
    of the batch: the model wrote the answer for one name next to another (seen with Gemma
    on batches of 40). Merging into a name that is also in the batch stays allowed."""
    if _fit(variants[name], canon) >= 0.1:
        return False
    return max((_fit(v, canon) for n, v in variants.items() if n != name), default=0.0) >= 0.5


def _key(name: str) -> str:
    """Name as compared with the model's answer: without a copied "(suggested: ...)" or
    "(aliases: ...)", case and spacing."""
    name = re.sub(r"\s*\((?:suggested|aliases):[^)]*\)\s*$", "", name, flags=re.I)
    return " ".join(name.lower().split())


def _matcher(names: Any) -> Callable[[str], str | None]:
    """The input name an answered name stands for (exactly, else as `_key`)."""
    by_key = {_key(n): n for n in names}
    return lambda answered: answered if answered in names else by_key.get(_key(answered))


def _examples_text(title: str, examples: list[tuple[str, str]]) -> str:
    if not examples:
        return ""
    return f"\n\n{title}:\n" + "\n".join(f"{a} -> {b}" for a, b in examples)


def _map_names(con: duckdb.DuckDBPyConnection, model: Any, names: dict[str, list[str]],
               known: dict[str, str], batch_size: int, store: bool,
               warn: Callable[[str], None]) -> dict[str, str]:
    """Canonical name per name; with `store`, written to the database batch by batch."""
    schema = inline_schema(VocabularyResult)
    items = sorted(names)
    mapped: dict[str, str] = {}
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        text = names_text({n: names[n] for n in batch}, canonical_variants(con), known)
        try:
            result = model.ask(VOCAB_PROMPT, text, VocabularyResult, schema)
        except ClaudeOutputError as e:
            # The batch stays unmapped and is sent again by the next run.
            warn(f"names {start + 1}-{start + len(batch)} not mapped: {e}")
            continue
        match = _matcher(batch)
        variants = {n: {n, *names[n]} for n in batch}
        for m in result.mappings:
            name, canon = match(m.name), m.canonical_name.strip()
            if name is None or not canon:
                continue
            if misassigned(name, canon, variants):
                warn(f"'{name}' -> '{canon}' fits another name of the batch; not mapped")
                continue
            mapped[name] = canon
            if store:
                con.execute("INSERT OR REPLACE INTO extract_alias_map VALUES (?, ?)",
                            [name, canon])
                con.execute("INSERT INTO extract_vocabulary (canonical_name) VALUES (?) "
                            "ON CONFLICT DO NOTHING", [canon])
                known[name] = canon
    return mapped


def build_vocabulary(con: duckdb.DuckDBPyConnection, model: Any, batch_size: int = BATCH,
                     warn: Callable[[str], None] = lambda s: None) -> int:
    rows = con.execute(
        "SELECT paper_id, biomarker, aliases, signal_domain FROM extract_findings"
    ).fetchall()
    known = dict(con.execute("SELECT name, canonical_name FROM extract_alias_map").fetchall())
    names: dict[str, list[str]] = {}
    for _pid, name, aliases, _dom in rows:
        if name and name not in known:
            names[name] = sorted(set(names.get(name, [])) | set(_split(aliases)))
    _map_names(con, model, names, known, batch_size, True, warn)
    _refresh_vocabulary_stats(con)
    return len(names)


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


PROCESS_KINDS = (
    ("cognitive", "cognitive_process", "higher_order_cognitive_process"),
    ("physiological", "physiological_interpretation", "higher_order_physiological_process"),
)


def _suggested(con: duckdb.DuckDBPyConnection, col: str, higher: str) -> dict[str, Counter]:
    suggested: dict[str, Counter] = {}
    for proc, hi in con.execute(f"SELECT {col}, {higher} FROM extract_findings").fetchall():
        if proc:
            suggested.setdefault(proc, Counter())[hi or ""] += 1
    return suggested


def _map_processes(con: duckdb.DuckDBPyConnection, model: Any, kind: str,
                   suggested: dict[str, Counter], known: dict[str, str], batch_size: int,
                   store: bool, warn: Callable[[str], None]) -> dict[str, str]:
    schema = inline_schema(HierarchyResult)
    items = sorted(suggested)
    mapped: dict[str, str] = {}
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        existing = [r[0] for r in con.execute(
            "SELECT DISTINCT higher_order_process FROM extract_process_hierarchy "
            "WHERE process_type = ? ORDER BY 1", [kind]
        ).fetchall()]
        text = "Existing higher-order processes:\n" + "\n".join(existing or ["(none)"])
        text += _examples_text("Earlier assignments", similar_examples(batch, known))
        text += "\n\nProcesses:\n" + "\n".join(
            f"- {p} (suggested: {(suggested[p].most_common(1) or [('', 0)])[0][0] or 'none'})"
            for p in batch
        )
        try:
            result = model.ask(PROCESS_PROMPT.format(kind=kind), text, HierarchyResult, schema)
        except ClaudeOutputError as e:
            warn(f"{kind} processes {start + 1}-{start + len(batch)} not assigned: {e}")
            continue
        match = _matcher(batch)
        for m in result.mappings:
            process, hi = match(m.process), m.higher_order_process.strip()
            if process is None or not hi:
                continue
            mapped[process] = hi
            if store:
                con.execute("INSERT OR REPLACE INTO extract_process_hierarchy VALUES (?, ?, ?)",
                            [kind, process, hi])
                known[process] = hi
    return mapped


def build_process_hierarchy(con: duckdb.DuckDBPyConnection, model: Any,
                            batch_size: int = BATCH,
                            warn: Callable[[str], None] = lambda s: None) -> int:
    total = 0
    for kind, col, higher in PROCESS_KINDS:
        known = dict(con.execute(
            "SELECT process, higher_order_process FROM extract_process_hierarchy "
            "WHERE process_type = ?", [kind]
        ).fetchall())
        suggested = {p: c for p, c in _suggested(con, col, higher).items() if p not in known}
        _map_processes(con, model, kind, suggested, known, batch_size, True, warn)
        total += len(suggested)
    return total


def build_all(con: duckdb.DuckDBPyConnection, model: Any, batch_size: int = BATCH,
              warn: Callable[[str], None] = lambda s: None) -> tuple[int, int]:
    """Canonical names, then the process hierarchy; only new names are sent to the model."""
    return (build_vocabulary(con, model, batch_size, warn),
            build_process_hierarchy(con, model, batch_size, warn))


def check_vocabulary(con: duckdb.DuckDBPyConnection, model: Any, batch_size: int = BATCH,
                     limit: int = 0,
                     warn: Callable[[str], None] = lambda s: None) -> list[dict[str, str]]:
    """Map all stored names and processes again with `model`; nothing is written.

    Each batch gets the other stored mappings as examples, never its own, like new
    names would; aliases and suggestions come from current and replaced extractions.
    One row per name: what is stored and what `model` answered.
    """
    rows: list[dict[str, str]] = []
    known = dict(con.execute("SELECT name, canonical_name FROM extract_alias_map").fetchall())
    names: dict[str, list[str]] = {n: [] for n in sorted(known)[:limit or None]}
    for name, aliases in con.execute(
        "SELECT biomarker, aliases FROM extract_findings "
        "UNION SELECT biomarker, aliases FROM extract_findings_history"
    ).fetchall():
        if name in names:
            names[name] = sorted(set(names[name]) | set(_split(aliases)))
    answer = _map_names(con, model, names, known, batch_size, False, warn)
    rows += [{"type": "biomarker", "name": n, "stored": known[n], "answer": answer.get(n, "")}
             for n in names]
    for kind, col, higher in PROCESS_KINDS:
        known = dict(con.execute(
            "SELECT process, higher_order_process FROM extract_process_hierarchy "
            "WHERE process_type = ?", [kind]
        ).fetchall())
        suggested: dict[str, Counter] = {p: Counter() for p in sorted(known)[:limit or None]}
        for proc, hi in con.execute(
            f"SELECT {col}, {higher} FROM extract_findings "
            f"UNION ALL SELECT {col}, {higher} FROM extract_findings_history"
        ).fetchall():
            if proc in suggested:
                suggested[proc][hi or ""] += 1
        answer = _map_processes(con, model, kind, suggested, known, batch_size, False, warn)
        rows += [{"type": kind, "name": p, "stored": known[p], "answer": answer.get(p, "")}
                 for p in suggested]
    for r in rows:
        r["same"] = "yes" if r["answer"].lower() == r["stored"].lower() else "no"
    return rows
