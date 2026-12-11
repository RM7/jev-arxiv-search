from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from arxiv_walker.sources.registry import SOURCE_NAMES

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
# Maintained automatically, in this order after the user's keys:
#   hits/counted_at - results of the search string in the database (before dedup),
#                     written by `fetch` and `fetch --count-only`
#   papers ... fetched_at - the stored collection, written after fetch/ingest
STAT_KEYS = ("hits", "counted_at", "papers", "unique", "duplicates", "no_abstract", "fetched_at")
DATE_KEYS = ("counted_at", "fetched_at")


@dataclass
class SearchEntry:
    name: str
    source: str
    query: str
    enabled: bool
    hits: int | None = None
    # source: jev - collections whose papers Jev screens, and the inclusion rule.
    from_collections: list[str] = field(default_factory=list)
    rule: dict[str, Any] = field(default_factory=dict)
    # Reuse the stored Jev answers of another `source: jev` entry instead of own ones.
    answers_from: str = ""


class SearchesFileError(Exception):
    pass


def _yaml() -> YAML:
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.indent(mapping=2, sequence=4, offset=2)
    # Never re-wrap lines; multi-line queries keep the user's line breaks.
    yaml.width = 100_000
    return yaml


def _load_doc(path: str) -> Any:
    with open(path) as f:
        doc = _yaml().load(f)
    if not doc or "searches" not in doc:
        raise SearchesFileError(f"{path}: expected a top-level 'searches:' list")
    return doc


def load_searches(path: str) -> list[SearchEntry]:
    entries: list[SearchEntry] = []
    seen: set[str] = set()
    for i, raw in enumerate(_load_doc(path)["searches"] or []):
        name = str(raw.get("name", "")).strip()
        source = str(raw.get("source", "")).strip()
        query = str(raw.get("query") or "").strip()
        if not NAME_RE.match(name):
            raise SearchesFileError(
                f"{path}: entry {i + 1} needs a 'name' of letters, digits, '_', '-' or '.'"
            )
        if name in seen:
            raise SearchesFileError(f"{path}: duplicate name '{name}'")
        seen.add(name)
        if source not in ("arxiv", "jev") and source not in SOURCE_NAMES:
            raise SearchesFileError(
                f"{path}: '{name}' has unknown source '{source}' "
                f"(use arxiv, jev, {', '.join(SOURCE_NAMES)})"
            )
        if source not in ("arxiv", "jev") and not query:
            raise SearchesFileError(f"{path}: '{name}' needs a 'query'")
        from_collections = [str(c) for c in (raw.get("from") or [])]
        if source == "jev" and not from_collections:
            raise SearchesFileError(f"{path}: '{name}' needs 'from' (collections to screen)")
        hits = raw.get("hits")
        entries.append(SearchEntry(
            name=name, source=source, query=query, enabled=bool(raw.get("enabled", True)),
            hits=int(hits) if isinstance(hits, int) else None,
            from_collections=from_collections, rule=dict(raw.get("rule") or {}),
            answers_from=str(raw.get("answers_from") or ""),
        ))
    return entries


def enabled_names(path: str) -> list[str]:
    return [e.name for e in load_searches(path) if e.enabled]


def _set_stat(raw: Any, key: str, value: Any) -> None:
    if key in DATE_KEYS and value is not None:
        value = value.strftime("%Y-%m-%d %H:%M")
    if key in raw:
        raw[key] = value
        return
    # Insert after the preceding stat key, so the order stays as in STAT_KEYS.
    keys = list(raw.keys())
    earlier = [keys.index(k) for k in STAT_KEYS[: STAT_KEYS.index(key)] if k in raw]
    later = [keys.index(k) for k in STAT_KEYS[STAT_KEYS.index(key) + 1:] if k in raw]
    if earlier:
        raw.insert(max(earlier) + 1, key, value)
    elif later:
        raw.insert(min(later), key, value)
    else:
        raw[key] = value


def _move_trailing_blank_lines(raw: Any, old_last: str, new_last: str) -> None:
    """Keep the blank line that separates entries at the end of the entry.

    ruamel stores it in the comment of the entry's last key; keys appended
    after that key would otherwise end up below the blank line.
    """
    if old_last == new_last or old_last not in raw.ca.items:
        return
    token = raw.ca.items[old_last][2]
    if token is None or token.value.count("\n") < 2:
        return
    # e.g. "# inline comment\n\n": the first line stays, the blank lines move.
    inline, rest = token.value.split("\n", 1)
    moved = copy.copy(token)
    moved.value = "\n" + rest
    if inline.strip():
        token.value = inline + "\n"
    else:
        raw.ca.items[old_last][2] = None
    raw.ca.items.setdefault(new_last, [None, None, None, None])[2] = moved


def write_stats(path: str, stats: dict[str, dict[str, Any]]) -> None:
    """Write the automatically maintained numbers back, keeping user comments.

    Only the keys present in ``stats[name]`` are updated.
    """
    doc = _load_doc(path)
    for raw in doc["searches"] or []:
        values = stats.get(str(raw.get("name", "")))
        if values is None:
            continue
        last_before = list(raw.keys())[-1]
        for key in STAT_KEYS:
            if key in values:
                _set_stat(raw, key, values[key])
        _move_trailing_blank_lines(raw, last_before, list(raw.keys())[-1])
    tmp = Path(path).with_suffix(".yaml.tmp")
    with open(tmp, "w") as f:
        _yaml().dump(doc, f)
    tmp.replace(path)
