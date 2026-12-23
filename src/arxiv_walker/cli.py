from __future__ import annotations

import asyncio
import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import tqdm
import typer
from dotenv import load_dotenv

from arxiv_walker.config import Settings, load_settings, project_path
from arxiv_walker.decision.base import DecisionEngine, DecisionError
from arxiv_walker.decision.factory import make_decision_engine
from arxiv_walker.extract.access import AccessChecker
from arxiv_walker.extract.access_run import access_summary, run_access_check
from arxiv_walker.extract.backup import BackupError, BackupTarget, restore, run_backup
from arxiv_walker.extract.claude_cli import ClaudeCLI, ClaudeUnavailableError
from arxiv_walker.extract.compare import export_compare, run_compare
from arxiv_walker.extract.export import export_xlsx, import_xlsx
from arxiv_walker.extract.fetch import fetch_summary, run_fetch
from arxiv_walker.extract.jobs import (
    STEPS,
    RunControl,
    candidate_papers,
    create_extract_schema,
    log_usage,
    progress_lines,
    usage_summary,
)
from arxiv_walker.extract.ollama_backend import OllamaBackend
from arxiv_walker.extract.pipeline import NO_FULLTEXT, ExtractionPipeline, run_pipeline
from arxiv_walker.extract.vocabulary import BATCH as VOCABULARY_BATCH
from arxiv_walker.extract.vocabulary import build_all, check_vocabulary
from arxiv_walker.index.fts import build_fts_index
from arxiv_walker.index.metadata import MetadataStore
from arxiv_walker.index.taxonomy import build_collection_subtree, build_tree
from arxiv_walker.ingest.collections import (
    collection_stats,
    drop_collection,
    import_collection,
    prune_orphans,
)
from arxiv_walker.ingest.kaggle_snapshot import ingest_snapshot
from arxiv_walker.screen import materialize, review_rows, run_screen, screen_summary
from arxiv_walker.search.rerank import rerank_papers
from arxiv_walker.search.walker import Walker
from arxiv_walker.searches import (
    SearchEntry,
    SearchesFileError,
    enabled_names,
    load_searches,
    write_stats,
)
from arxiv_walker.sources.base import SourceError
from arxiv_walker.sources.registry import make_source
from arxiv_walker.store.schema import connect, db_path_for

# Load .env from the project root, so OPENROUTER_API_KEY and ARXIV_WALKER_*
# settings work without `uv run --env-file .env`.
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

app = typer.Typer(no_args_is_help=True)


def _db_path(settings: Settings, data_dir: str | None) -> str:
    return db_path_for(data_dir or settings.data_dir)


def _require_db(db_path: str) -> None:
    if not Path(db_path).exists():
        typer.echo(
            f"Error: database not found at {db_path}. Run `arxiv-walker ingest` first "
            "or pass --data-dir.",
            err=True,
        )
        raise typer.Exit(1)


def _make_engine(settings: Settings, backend: str | None) -> DecisionEngine:
    if backend is not None:
        settings.decision.backend = backend

    if settings.decision.backend == "jev" and not os.environ.get("OPENROUTER_API_KEY"):
        typer.echo(
            "Error: OPENROUTER_API_KEY is not set. "
            "Copy .env.example to .env and add your key, or use --backend mock.",
            err=True,
        )
        raise typer.Exit(1)

    try:
        return make_decision_engine(settings.decision)
    except DecisionError as e:
        typer.echo(f"Error creating decision engine: {e}", err=True)
        raise typer.Exit(1)


def _searches_path(settings: Settings) -> str | None:
    path = project_path(settings.searches_file)
    return path if Path(path).exists() else None


def _load_entries(settings: Settings) -> list[SearchEntry]:
    path = _searches_path(settings)
    if path is None:
        typer.echo(f"Error: {project_path(settings.searches_file)} not found.", err=True)
        raise typer.Exit(1)
    try:
        return load_searches(path)
    except SearchesFileError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)


def _sync_stats(settings: Settings, con: duckdb.DuckDBPyConnection) -> None:
    path = _searches_path(settings)
    if path is not None:
        write_stats(path, collection_stats(con))


def _active_collections(
    settings: Settings, db_path: str, override: list[str] | None
) -> list[str]:
    """Enabled collections from searches.yaml (or --collection), that have a tree."""
    con = connect(db_path, read_only=True)
    try:
        built = {
            r[0] for r in con.execute("SELECT DISTINCT collection_id FROM tree_nodes").fetchall()
        }
    finally:
        con.close()

    if override:
        names = override
    elif _searches_path(settings) is not None:
        try:
            names = enabled_names(_searches_path(settings) or "")
        except SearchesFileError as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)
    else:
        names = sorted(built)

    missing = [n for n in names if n not in built]
    if missing:
        typer.echo(
            f"Warning: not fetched/indexed yet, skipped: {', '.join(missing)} "
            "(run `arxiv-walker fetch` or `build-index`)",
            err=True,
        )
    return [n for n in names if n in built]


def paper_link(paper: dict[str, Any]) -> str:
    if paper.get("arxiv_id"):
        return f"https://arxiv.org/abs/{paper['arxiv_id']}"
    if paper.get("pmid"):
        return f"https://pubmed.ncbi.nlm.nih.gov/{paper['pmid']}/"
    if paper.get("doi"):
        return f"https://doi.org/{paper['doi']}"
    return ""


def _run_build_index(db_path: str, settings: Settings) -> None:
    con = connect(db_path)
    try:
        t = time.time()
        build_fts_index(con)
        typer.echo(f"Full-text index built in {time.time() - t:.1f}s")

        t = time.time()
        nodes = build_tree(con, settings)
        typer.echo(f"Search tree built in {time.time() - t:.1f}s ({len(nodes)} nodes)")
    finally:
        con.close()


@app.command()
def ingest(
    jsonl: str = typer.Option(..., "--jsonl", help="Path to arxiv-metadata-oai-snapshot.json"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
    batch_size: int | None = typer.Option(None, "--batch-size", help="Batch size for ingestion"),
    no_progress: bool = typer.Option(False, "--no-progress", help="Disable progress bar"),
) -> None:
    settings = load_settings()
    data_dir_val = data_dir or settings.data_dir
    batch_size_val = batch_size or settings.ingest.batch_size

    report = ingest_snapshot(
        jsonl_path=jsonl,
        data_dir=data_dir_val,
        batch_size=batch_size_val,
        progress=not no_progress,
    )

    typer.echo(f"Papers written: {report.papers_written}")
    typer.echo(f"Categories written: {report.categories_written}")
    typer.echo(f"Skipped: {report.skipped}")
    typer.echo(f"Duplicate ids dropped: {report.duplicates_dropped}")
    typer.echo(f"Parquet path: {report.parquet_path}")
    typer.echo(f"DuckDB path: {report.db_path}")

    _run_build_index(report.db_path, settings)
    con = connect(report.db_path, read_only=True)
    try:
        _sync_stats(settings, con)
    finally:
        con.close()


@app.command(name="build-index")
def build_index(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Rebuild the full-text index and the stored search tree."""
    settings = load_settings()
    db_path = _db_path(settings, data_dir)
    _require_db(db_path)
    _run_build_index(db_path, settings)

    con = connect(db_path, read_only=True)
    try:
        rows = con.execute("SELECT depth, paper_count, node_id FROM tree_nodes").fetchall()
    finally:
        con.close()

    depth_counts: Counter[int] = Counter(r[0] for r in rows)
    typer.echo("\nBreakdown by depth:")
    for depth in sorted(depth_counts):
        typer.echo(f"  depth {depth}: {depth_counts[depth]} nodes")

    typer.echo("\nTop 10 largest nodes by paper count:")
    for _depth, count, node_id in sorted(rows, key=lambda r: r[1], reverse=True)[:10]:
        typer.echo(f"  {node_id}: {count} papers")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
    backend: str | None = typer.Option(None, "--backend", help="Decision backend (jev or mock)"),
    top_k: int | None = typer.Option(None, "--top-k", help="Number of final results"),
    verbose: bool = typer.Option(False, "--verbose", help="Show traversal stats"),
    collection: list[str] | None = typer.Option(
        None, "--collection", help="Search only these collections (overrides searches.yaml)"
    ),
) -> None:
    settings = load_settings()
    db_path = _db_path(settings, data_dir)
    _require_db(db_path)

    if top_k is not None:
        settings.search.final_top_k = top_k

    engine = _make_engine(settings, backend)
    collections = _active_collections(settings, db_path, collection)

    t = time.time()
    walker = Walker(db_path, settings, engine, collections)
    load_sec = time.time() - t
    if not walker.collections:
        walker.close()
        typer.echo(
            "Error: no active collection with a search tree. Check `arxiv-walker lists`.",
            err=True,
        )
        raise typer.Exit(1)
    try:
        t = time.time()
        result = asyncio.run(walker.search(query))
        search_sec = time.time() - t
    finally:
        walker.close()

    typer.echo(f"\nResults ({len(result.final_papers)} papers):")
    for i, paper in enumerate(result.final_papers, 1):
        submitted = paper["submitted_at"].date().isoformat() if paper["submitted_at"] else "n/a"
        category = paper.get("primary_category") or paper.get("journal_ref") or ""
        typer.echo(
            f"  {i}. [{paper['paper_id']}] {paper['title']}\n"
            f"     {category}  Submitted: {submitted}  {paper_link(paper)}"
        )

    if verbose:
        typer.echo("\nTraversal stats:")
        typer.echo(f"  Collections: {', '.join(walker.collections)}")
        typer.echo(f"  Nodes visited: {result.nodes_visited}")
        typer.echo(f"  Decision calls: {result.decision_calls}")
        typer.echo(f"  Branches scored: {result.branches_scored}")
        typer.echo(f"  Lexical hits: {result.lexical_hits}")
        typer.echo(f"  Total candidates: {len(result.candidates)}")
        typer.echo(f"  Tree load: {load_sec:.1f}s, search: {search_sec:.1f}s")


@app.command()
def rerank(
    query: str = typer.Argument(..., help="Search query for reranking context"),
    ids: list[str] = typer.Option(
        ..., "--ids", help="Paper ids (e.g. arxiv:2001.08361 or pmid:12345)"
    ),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
    backend: str | None = typer.Option(None, "--backend", help="Decision backend (jev or mock)"),
) -> None:
    settings = load_settings()
    db_path = _db_path(settings, data_dir)
    _require_db(db_path)
    engine = _make_engine(settings, backend)

    # Bare arXiv ids are accepted for convenience.
    paper_ids = [i if ":" in i else f"arxiv:{i}" for i in ids]
    con = connect(db_path, read_only=True)
    try:
        papers = MetadataStore(con).get_papers(paper_ids)
    finally:
        con.close()

    if not papers:
        typer.echo("No papers found for the given IDs.", err=True)
        raise typer.Exit(1)

    typer.echo(f"Reranking {len(papers)} papers...")
    reranked = asyncio.run(rerank_papers(engine, query, papers))

    typer.echo("\nReranked results:")
    for paper, score in reranked:
        typer.echo(
            f"  [{paper['paper_id']}] {paper['title']}  "
            f"(score: {score:.4f})"
        )


@app.command()
def fetch(
    name: list[str] | None = typer.Option(None, "--name", help="Entry name in searches.yaml"),
    all_entries: bool = typer.Option(False, "--all", help="Fetch every database entry"),
    count_only: bool = typer.Option(
        False, "--count-only", help="Only show the number of hits, download nothing"
    ),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Run search strings from searches.yaml and store the results as collections."""
    settings = load_settings()
    entries = [e for e in _load_entries(settings) if e.source not in ("arxiv", "jev")]
    if not all_entries:
        unknown = set(name or []) - {e.name for e in entries}
        if unknown or not name:
            typer.echo(
                "Error: pass --all or --name with one of: "
                f"{', '.join(e.name for e in entries)}",
                err=True,
            )
            raise typer.Exit(1)
        entries = [e for e in entries if e.name in set(name)]

    if count_only:
        counts: dict[str, dict[str, Any]] = {}
        for e in entries:
            try:
                n = make_source(e.source).count(e.query)
            except SourceError as err:
                typer.echo(f"  {e.name}: error: {err}", err=True)
                continue
            counts[e.name] = {"hits": n, "counted_at": datetime.now()}
            typer.echo(f"  {e.name} [{e.source}]: {n} hits")
        path = _searches_path(settings)
        if path is not None:
            write_stats(path, counts)
        return

    data_dir_val = data_dir or settings.data_dir
    Path(data_dir_val).mkdir(parents=True, exist_ok=True)
    db_path = db_path_for(data_dir_val)
    con = connect(db_path)
    hit_counts: dict[str, dict[str, Any]] = {}
    try:
        fetched: list[str] = []
        for e in entries:
            typer.echo(f"\n{e.name} [{e.source}]: {e.query}")
            source = make_source(e.source)
            bar = tqdm.tqdm(unit="papers", desc="  Fetching")

            def progress(done: int, total: int, bar: tqdm.tqdm = bar) -> None:
                bar.total = total
                bar.n = done
                bar.refresh()

            t = time.time()
            try:
                stats = import_collection(
                    con, e.name, e.source, e.query, source.fetch(e.query, progress)
                )
            except SourceError as err:
                bar.close()
                typer.echo(f"  Error: {err} (collection left unchanged)", err=True)
                continue
            bar.close()
            fetched.append(e.name)
            hit_counts[e.name] = {"hits": stats.hits, "counted_at": datetime.now()}
            typer.echo(
                f"  {stats.hits} hits -> {stats.papers} papers "
                f"({stats.new_papers} new, {stats.duplicates} already known, "
                f"{stats.no_abstract} without abstract) in {time.time() - t:.1f}s"
            )

        if fetched:
            t = time.time()
            build_fts_index(con)
            for cid in fetched:
                build_collection_subtree(con, cid, settings)
            typer.echo(f"\nIndex and search tree updated in {time.time() - t:.1f}s")
            _sync_stats(settings, con)
            path = _searches_path(settings)
            if path is not None:
                write_stats(path, hit_counts)
    finally:
        con.close()


@app.command(name="lists")
def lists_cmd(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Show all collections with their numbers and whether they are enabled."""
    settings = load_settings()
    entries = {e.name: e for e in _load_entries(settings)}
    db_path = _db_path(settings, data_dir)
    stats: dict[str, dict[str, Any]] = {}
    if Path(db_path).exists():
        con = connect(db_path, read_only=True)
        try:
            stats = collection_stats(con)
            _sync_stats(settings, con)
        finally:
            con.close()

    names = [*entries, *sorted(set(stats) - set(entries))]
    w = max([len("name"), *(len(n) for n in names)])
    header = (
        f"{'name':{w}} {'source':10} {'enabled':7} {'hits':>9} {'papers':>9} {'unique':>9} "
        f"{'dupl.':>7} {'no abs.':>7}  fetched"
    )
    typer.echo(header)
    typer.echo("-" * len(header))
    for name in names:
        e = entries.get(name)
        st = stats.get(name)
        enabled = ("yes" if e.enabled else "no") if e else "-"
        source = e.source if e else st["source"] if st else ""
        # The arXiv snapshot is stored completely, so its hits are its papers.
        hits = st["papers"] if st and source == "arxiv" else (e.hits if e else None)
        hits_str = "" if hits is None else str(hits)
        if st is None:
            typer.echo(f"{name:{w}} {source:10} {enabled:7} {hits_str:>9}  not fetched yet")
            continue
        fetched_at = st["fetched_at"].strftime("%Y-%m-%d %H:%M") if st["fetched_at"] else ""
        note = "" if e else "  (not in searches.yaml; removed by `prune`)"
        typer.echo(
            f"{name:{w}} {source:10} {enabled:7} {hits_str:>9} {st['papers']:>9} {st['unique']:>9} "
            f"{st['duplicates']:>7} {st['no_abstract']:>7}  {fetched_at}{note}"
        )


@app.command()
def prune(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
    yes: bool = typer.Option(False, "--yes", help="Do not ask for confirmation"),
) -> None:
    """Remove collections no longer in searches.yaml and papers in no collection."""
    settings = load_settings()
    names = {e.name for e in _load_entries(settings)}
    db_path = _db_path(settings, data_dir)
    _require_db(db_path)
    con = connect(db_path)
    try:
        stored = [r[0] for r in con.execute("SELECT collection_id FROM collections").fetchall()]
        removed = [c for c in stored if c not in names]
        if removed:
            typer.echo(f"Collections to remove: {', '.join(removed)}")
        if not yes and not typer.confirm("Delete them and all papers in no collection?"):
            raise typer.Exit(0)
        for cid in removed:
            drop_collection(con, cid)
        count = prune_orphans(con)
        typer.echo(f"Removed {len(removed)} collections and {count} papers.")
        if removed or count:
            build_fts_index(con)
        _sync_stats(settings, con)
    finally:
        con.close()


screen_app = typer.Typer(
    no_args_is_help=True,
    help="Let Jev select papers from other collections into a new collection (source: jev).",
)
app.add_typer(screen_app, name="screen")


def _screen_entry(settings: Settings, name: str | None) -> SearchEntry:
    entries = [e for e in _load_entries(settings) if e.source == "jev"]
    if name is None and len(entries) == 1:
        return entries[0]
    match = [e for e in entries if e.name == name]
    if not match:
        typer.echo(
            "Error: pass --name with one of the `source: jev` entries: "
            f"{', '.join(e.name for e in entries) or '(none in the searches file)'}",
            err=True,
        )
        raise typer.Exit(1)
    return match[0]


def _screen_context(settings: Settings, data_dir: str | None) -> tuple[str, RunControl]:
    db_path = _db_path(settings, data_dir)
    _require_db(db_path)
    return db_path, RunControl(Path(db_path).parent / "screen_work")


def _echo_summary(summary: dict[str, Any]) -> None:
    typer.echo(f"Screened {summary['screened']} of {summary['total']} papers.")
    for outcome, n in sorted(summary["outcomes"].items(), key=lambda x: -x[1]):
        typer.echo(f"  {outcome:20} {n:7}")
    typer.echo(f"Included: {summary['included']}, of these borderline "
               f"(p(EEG marker) below {summary['rule']['exclude_min']}): {summary['borderline']}")
    flagged = summary["included_flagged"]
    typer.echo(f"  included but likely neurological only: {flagged['neuro_only']}, "
               f"reviews: {flagged['is_review']}")
    if summary["extrapolated"] is not None and summary["screened"] < summary["total"]:
        typer.echo(f"Extrapolated to all {summary['total']} papers: "
                   f"about {summary['extrapolated']} included.")
    if summary["pilot_relevant"]:
        typer.echo("Papers relevant in the extraction pilot: " + ", ".join(
            f"{k} {v}" for k, v in sorted(summary["pilot_relevant"].items())))


def _materialize(settings: Settings, con: duckdb.DuckDBPyConnection, entry: SearchEntry) -> None:
    # The papers are already in the full-text index; only membership changes.
    n = materialize(con, entry, settings)
    _sync_stats(settings, con)
    path = _searches_path(settings)
    summary = screen_summary(con, entry)
    if path is not None:
        write_stats(path, {entry.name: {"hits": summary["screened"],
                                        "counted_at": datetime.now()}})
    typer.echo(f"Collection {entry.name}: {n} papers.")
    _echo_summary(summary)


@screen_app.command("run")
def screen_run(
    name: str | None = typer.Option(None, "--name", help="`source: jev` entry"),
    limit: int = typer.Option(
        0, "--limit", help="Papers to screen in total, in random order (0 = all)"
    ),
    seed: int = typer.Option(1, "--seed", help="Seed of the random paper order"),
    parallel: int = typer.Option(4, "--parallel", help="Jev calls at the same time"),
    backend: str | None = typer.Option(None, "--backend", help="Jev backend (jev or mock)"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Screen (or continue screening) and store the included papers as a collection."""
    import signal

    settings = load_settings()
    entry = _screen_entry(settings, name)
    db_path, control = _screen_context(settings, data_dir)
    engine = _make_engine(settings, backend)

    def on_sigint(signum: int, frame: Any) -> None:
        if control.interrupted:
            raise KeyboardInterrupt
        control.interrupted = True
        typer.echo("\nStopping after the current batch (Ctrl+C again to abort now) ...")

    signal.signal(signal.SIGINT, on_sigint)
    control.clear_stop()
    con = _connect_or_explain(db_path, control)
    try:
        t = time.time()
        result = run_screen(
            con, engine, entry, settings.decision.model, control,
            limit=limit, seed=seed, parallel=parallel, echo=typer.echo,
        )
        sec = time.time() - t
        if result.screened:
            typer.echo(f"Screened {result.screened} papers in {sec / 60:.1f} min "
                       f"({sec / result.screened:.2f} s per paper).")
        _materialize(settings, con, entry)
    finally:
        con.close()
    if result.paused:
        control.clear_stop()
        typer.echo(f"Paused: {result.paused}. Continue with `arxiv-walker screen run`.")


@screen_app.command("rebuild")
def screen_rebuild(
    name: str | None = typer.Option(None, "--name", help="`source: jev` entry"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Apply the (changed) rule from the searches file again, without Jev calls."""
    settings = load_settings()
    entry = _screen_entry(settings, name)
    db_path, control = _screen_context(settings, data_dir)
    con = _connect_or_explain(db_path, control)
    try:
        _materialize(settings, con, entry)
    finally:
        con.close()


@screen_app.command("stats")
def screen_stats(
    name: str | None = typer.Option(None, "--name", help="`source: jev` entry"),
    xlsx: str | None = typer.Option(
        None, "--xlsx", help="Also write random papers per outcome to check by hand"
    ),
    per_group: int = typer.Option(30, "--per-group", help="Papers per outcome in --xlsx"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Outcomes of the screening under the current rule."""
    from openpyxl import Workbook

    settings = load_settings()
    entry = _screen_entry(settings, name)
    db_path, control = _screen_context(settings, data_dir)
    con = _connect_or_explain(db_path, control, read_only=True)
    try:
        _echo_summary(screen_summary(con, entry))
        rows = review_rows(con, entry, per_group) if xlsx else []
    finally:
        con.close()
    if xlsx:
        wb = Workbook()
        ws = wb.active
        ws.title = "Check"
        if rows:
            ws.append(list(rows[0]))
            for row in rows:
                ws.append(list(row.values()))
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
        wb.save(xlsx)
        typer.echo(f"Written {xlsx}: {len(rows)} papers to check.")


@screen_app.command("pause")
def screen_pause(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Ask a running `screen run` to stop after the current batch."""
    settings = load_settings()
    _, control = _screen_context(settings, data_dir)
    control.request_stop()
    typer.echo("Stop requested; the screening stops after the current batch.")


fulltext_app = typer.Typer(
    no_args_is_help=True,
    help="Check where the full texts of a collection can be read (open access, licences).",
)
app.add_typer(fulltext_app, name="fulltext")


def _unpaywall_email() -> str:
    email = os.environ.get("UNPAYWALL_EMAIL", "")
    if not email:
        typer.echo("Note: UNPAYWALL_EMAIL is not set in .env; open-access PDFs are only found "
                   "via Europe PMC.", err=True)
    return email


def _echo_access(summary: dict[str, Any]) -> None:
    typer.echo(f"Checked {summary['checked']} of {summary['total']} papers.")
    labels = {
        "pmc_xml": "full text as PMC XML", "oa_pdf": "open-access PDF link",
        "oa_landing_only": "open access, no direct link", "none": "no open-access full text",
    }
    typer.echo("Full-text route:")
    for route, n in sorted(summary["routes"].items(), key=lambda x: -x[1]):
        typer.echo(f"  {labels.get(route, route):30} {n:7}")
    typer.echo("Access:")
    for status, n in sorted(summary["status"].items(), key=lambda x: -x[1]):
        typer.echo(f"  {status:40} {n:7}")


@fulltext_app.command("check")
def fulltext_check(
    collection: str = typer.Option("eeg_biomarker_jev", "--collection", help="Collection"),
    limit: int = typer.Option(0, "--limit", help="Papers to check in total (0 = all)"),
    parallel: int = typer.Option(8, "--parallel", help="Papers checked at the same time"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Check (or continue checking) full-text access; stop with Ctrl+C or `fulltext pause`."""
    import signal

    settings = load_settings()
    db_path = _db_path(settings, data_dir)
    _require_db(db_path)
    control = RunControl(Path(db_path).parent / "fulltext_work")
    email = _unpaywall_email()

    def make_checker() -> AccessChecker:
        return AccessChecker(settings.extract.libraries, unpaywall_email=email)

    def on_sigint(signum: int, frame: Any) -> None:
        if control.interrupted:
            raise KeyboardInterrupt
        control.interrupted = True
        typer.echo("\nStopping after the current batch (Ctrl+C again to abort now) ...")

    signal.signal(signal.SIGINT, on_sigint)
    control.clear_stop()
    con = _connect_or_explain(db_path, control)
    try:
        t = time.time()
        result = run_access_check(con, collection, make_checker, control, limit=limit,
                                  parallel=parallel, echo=typer.echo)
        sec = time.time() - t
        if result.checked:
            typer.echo(f"Checked {result.checked} papers in {sec / 60:.1f} min "
                       f"({sec / result.checked:.2f} s per paper).")
        _echo_access(access_summary(con, collection))
    finally:
        con.close()
    if result.paused:
        control.clear_stop()
        typer.echo(f"Paused: {result.paused}. Continue with `arxiv-walker fulltext check`.")


@fulltext_app.command("fetch")
def fulltext_fetch(
    collection: str = typer.Option("eeg_biomarker_jev", "--collection", help="Collection"),
    limit: int = typer.Option(0, "--limit", help="Papers to fetch in total (0 = all)"),
    paper_id: list[str] = typer.Option(
        [], "--paper-id", help="Only this paper (repeatable)"),
    ids_file: str | None = typer.Option(
        None, "--ids-file", help="Only the paper ids in this file (one per line)"),
    parallel: int = typer.Option(4, "--parallel", help="Downloads at the same time"),
    retry_failed: bool = typer.Option(False, "--retry-failed", help="Try failed papers again"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Download open-access full texts ahead of the extraction (XML and PDFs, kept on disk)."""
    import signal

    settings = load_settings()
    db_path = _db_path(settings, data_dir)
    _require_db(db_path)
    data = Path(db_path).parent
    control = RunControl(data / "fulltext_work")
    ids = list(paper_id)
    if ids_file:
        ids += [line.strip() for line in Path(ids_file).read_text().splitlines()
                if line.strip() and not line.startswith("#")]
    email = _unpaywall_email()

    def make_access() -> AccessChecker:
        access = AccessChecker(settings.extract.libraries, unpaywall_email=email)
        access.xml_dir = data / "fulltext_xml"
        return access

    def on_sigint(signum: int, frame: Any) -> None:
        if control.interrupted:
            raise KeyboardInterrupt
        control.interrupted = True
        typer.echo("\nStopping after the current batch (Ctrl+C again to abort now) ...")

    signal.signal(signal.SIGINT, on_sigint)
    control.clear_stop()
    con = _connect_or_explain(db_path, control)
    try:
        t = time.time()
        result = run_fetch(con, collection, make_access, data / "pdfs", control, limit=limit,
                           ids=ids or None, parallel=parallel, retry_failed=retry_failed,
                           echo=typer.echo)
        n = result.fetched + result.failed
        if n:
            sec = time.time() - t
            typer.echo(f"Fetched {result.fetched} full texts, {result.failed} failed, in "
                       f"{sec / 60:.1f} min ({sec / n:.1f} s per paper).")
        _echo_fetch(fetch_summary(con, collection, settings.extract.max_fulltext_chars,
                                  settings.extract.ollama_num_predict))
    finally:
        con.close()
    if result.paused:
        control.clear_stop()
        typer.echo(f"Paused: {result.paused}. Continue with `arxiv-walker fulltext fetch`.")


def _echo_fetch(summary: dict[str, Any]) -> None:
    if not summary["fetched"]:
        return
    typer.echo(f"\nFetched full texts: {summary['fetched']}")
    for (source, status), n in sorted(summary["by_status"].items()):
        typer.echo(f"  {source:10} {status:7} {n:7}")
    if not summary["ok"]:
        return
    c = summary["chars"]
    typer.echo(f"Text length in characters: median {c['median']:,}, 90 % up to {c['p90']:,}, "
               f"99 % up to {c['p99']:,}, longest {c['max']:,}")
    typer.echo(f"Longer than max_fulltext_chars (would be errors): {summary['over_max_chars']}")
    typer.echo("Papers that fit into an Ollama context (prompt + text + answer):")
    for ctx, n in summary["fits_context"].items():
        typer.echo(f"  num_ctx {ctx:7,}: {n:6} of {summary['ok']} ({n / summary['ok']:.1%})")


@fulltext_app.command("stats")
def fulltext_stats(
    collection: str = typer.Option("eeg_biomarker_jev", "--collection", help="Collection"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Papers per full-text route and access status, and lengths of fetched texts."""
    settings = load_settings()
    db_path = _db_path(settings, data_dir)
    _require_db(db_path)
    control = RunControl(Path(db_path).parent / "fulltext_work")
    con = _connect_or_explain(db_path, control, read_only=True)
    try:
        _echo_access(access_summary(con, collection))
        _echo_fetch(fetch_summary(con, collection, settings.extract.max_fulltext_chars,
                                  settings.extract.ollama_num_predict))
    finally:
        con.close()


@fulltext_app.command("pause")
def fulltext_pause(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Ask a running `fulltext check` or `fulltext fetch` to stop after the current batch."""
    settings = load_settings()
    db_path = _db_path(settings, data_dir)
    RunControl(Path(db_path).parent / "fulltext_work").request_stop()
    typer.echo("Stop requested; the check stops after the current batch.")


extract_app = typer.Typer(
    no_args_is_help=True,
    help="Extract biomarkers from the collection papers (Jev + Claude Code).",
)
app.add_typer(extract_app, name="extract")


def _make_extractor(settings: Settings, control: RunControl, extractor: str | None,
                    model: str | None, url: str | None = None,
                    num_ctx: int | None = None,
                    num_gpu: int | None = None) -> ClaudeCLI | OllamaBackend:
    cfg = settings.extract
    kind = extractor or cfg.extractor
    if kind == "ollama":
        return OllamaBackend(
            url=url or cfg.ollama_url, model=model or cfg.ollama_model,
            num_ctx=num_ctx or cfg.ollama_num_ctx, num_predict=cfg.ollama_num_predict,
            num_gpu=cfg.ollama_num_gpu if num_gpu is None else num_gpu,
            temperature=cfg.ollama_temperature, seed=cfg.ollama_seed, think=cfg.ollama_think,
            timeout_sec=cfg.ollama_timeout_sec,
        )
    if kind != "claude":
        typer.echo(f"Error: unknown extractor '{kind}' (use claude or ollama)", err=True)
        raise typer.Exit(1)
    return ClaudeCLI(control.work_dir, model=model or cfg.claude_model,
                     claude_bin=cfg.claude_bin, timeout_sec=cfg.claude_timeout_sec)


def _backup_target(settings: Settings, data: Path) -> BackupTarget:
    cfg = settings.extract
    return BackupTarget(
        out_dir=Path(cfg.backup_dir) if cfg.backup_dir else data / "backups",
        collections=cfg.collections,
        share_url=os.environ.get("BACKUP_UPLOAD_URL") or "",
        password=os.environ.get("BACKUP_UPLOAD_PASSWORD") or "",
        keep=cfg.backup_keep,
    )


def _extract_context(settings: Settings, data_dir: str | None) -> tuple[str, Path, RunControl]:
    db_path = _db_path(settings, data_dir)
    _require_db(db_path)
    data = Path(db_path).parent
    return db_path, data, RunControl(data / "extract_work")


def _connect_or_explain(db_path: str, control: RunControl, read_only: bool = False):
    try:
        return connect(db_path, read_only=read_only)
    except duckdb.IOException:
        typer.echo(
            "Error: the database is in use, probably by a running `extract run`, `screen run` "
            "or `fulltext check` (DuckDB allows one writer). Wait for it, or stop it with "
            "`arxiv-walker extract|screen|fulltext pause`.",
            err=True,
        )
        raise typer.Exit(1)


@extract_app.command("run")
def extract_run(
    limit: int = typer.Option(50, "--limit", help="Relevant papers to extract in total (0 = all)"),
    seed: int = typer.Option(1, "--seed", help="Seed of the random paper order"),
    model: str | None = typer.Option(
        None, "--model", help="Extraction model (Claude: opus, sonnet, haiku; Ollama: name)"),
    extractor: str | None = typer.Option(
        None, "--extractor", help="claude or ollama (default: extract.extractor)"),
    num_ctx: int | None = typer.Option(
        None, "--num-ctx", help="Ollama context in tokens (default: extract.ollama_num_ctx)"),
    num_gpu: int | None = typer.Option(
        None, "--num-gpu", help="Ollama model layers on the GPU, e.g. 99 = all; 0 = Ollama "
        "decides (default: extract.ollama_num_gpu)"),
    backend: str | None = typer.Option(None, "--backend", help="Jev backend (jev or mock)"),
    fallback: str | None = typer.Option(
        None, "--fallback", help="Model for papers the Ollama model fails on: claude or none "
        "(default: extract.fallback_model)"),
    claude_max_5h: float | None = typer.Option(
        None, "--claude-max-5h", help="Fallback only below this 5-hour usage in percent "
        "(default: extract.claude_max_five_hour_util)"),
    claude_max_week: float | None = typer.Option(
        None, "--claude-max-week", help="Fallback only below this weekly usage in percent "
        "(default: extract.claude_max_seven_day_util)"),
    claude_local_ctx: int | None = typer.Option(
        None, "--claude-local-ctx", help="Papers needing more context than this go to Claude "
        "before those Gemma could do with it (default: extract.fallback_local_ctx)"),
    retry_errors: bool = typer.Option(False, "--retry-errors", help="Retry failed papers"),
    wait_for_reset: bool = typer.Option(
        False, "--wait-for-reset", help="When the Claude quota is used up, wait and continue"
    ),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Run (or continue) the extraction; stop any time with Ctrl+C or `extract pause`."""
    import signal

    settings = load_settings()
    db_path, data, control = _extract_context(settings, data_dir)
    engine = _make_engine(settings, backend)
    cfg = settings.extract
    claude = _make_extractor(settings, control, extractor, model, num_ctx=num_ctx,
                             num_gpu=num_gpu)
    if claude_max_5h is not None:
        cfg.claude_max_five_hour_util = claude_max_5h
    if claude_max_week is not None:
        cfg.claude_max_seven_day_util = claude_max_week
    if claude_local_ctx is not None:
        cfg.fallback_local_ctx = claude_local_ctx
    fallback_kind = fallback or cfg.fallback_model
    if fallback_kind not in ("claude", "none"):
        typer.echo(f"Error: unknown fallback '{fallback_kind}' (use claude or none)", err=True)
        raise typer.Exit(1)
    fallback_model = None
    if fallback_kind == "claude" and isinstance(claude, OllamaBackend):
        fallback_model = _make_extractor(settings, control, "claude", None)
        typer.echo(f"Fallback: {fallback_model.version_tag} below "
                   f"{cfg.claude_max_five_hour_util:.0f} % (5 hours) and "
                   f"{cfg.claude_max_seven_day_util:.0f} % (week) of the Claude plan; "
                   f"queue: failures, above {cfg.fallback_local_ctx:,} tokens, above "
                   f"--num-ctx.")
    email = os.environ.get("UNPAYWALL_EMAIL") or os.environ.get("NCBI_EMAIL") or ""
    if not email:
        typer.echo("Note: UNPAYWALL_EMAIL is not set, the open-access check uses Europe PMC "
                   "and the EZB only.", err=True)
    access = AccessChecker(cfg.libraries, unpaywall_email=email)

    def on_sigint(signum: int, frame: Any) -> None:
        if control.interrupted:
            raise KeyboardInterrupt
        control.interrupted = True
        typer.echo("\nPausing after the current paper (Ctrl+C again to abort now) ...")

    signal.signal(signal.SIGINT, on_sigint)
    control.clear_stop()

    vocabulary = backup = None
    if cfg.checkpoint_every:
        if cfg.vocabulary_model != "none":
            vocabulary = _vocabulary_model(settings, control, cfg.vocabulary_model, None, None)
        backup = _backup_target(settings, data)
        if not backup.share_url:
            typer.echo(f"Note: BACKUP_UPLOAD_URL is not set; backups stay in {backup.out_dir}.",
                       err=True)

    while True:
        con = _connect_or_explain(db_path, control)
        try:
            pipeline = ExtractionPipeline(
                con, settings, engine, claude, access, control, data, echo=typer.echo,
                vocabulary=vocabulary, backup=backup, fallback=fallback_model,
                wait_for_fallback=fallback_model is not None,
            )
            result = run_pipeline(pipeline, limit, seed, retry_errors)
        finally:
            con.close()
        retry_errors = False

        typer.echo(
            f"\nSelected (relevant) papers: {result.selected}; triaged this run: "
            f"{result.triaged}; extracted this run: {result.completed}; "
            f"duplicates skipped: {result.duplicates_skipped}"
        )
        if result.errors:
            typer.echo(f"Failed: {', '.join(result.errors)} (retry with --retry-errors)")
        if result.waiting:
            typer.echo(f"Waiting for Claude: {len(result.waiting)} papers; the next "
                       "`extract run --fallback claude` takes them.")
        if not result.paused:
            typer.echo("Done. Export with `arxiv-walker extract export --xlsx <file>`.")
            return
        typer.echo(f"Paused: {result.paused}")
        if result.reset:
            typer.echo(f"Claude reports reset: {result.reset}")
        quota = "usage limit" in result.paused.lower()
        if not (wait_for_reset and quota) or control.should_stop():
            control.clear_stop()
            typer.echo("Resume with `arxiv-walker extract run`.")
            return
        wake = (claude.last_reset_epoch or time.time() + 1800) + 60
        typer.echo(f"Waiting until {datetime.fromtimestamp(wake):%H:%M} ...")
        while time.time() < wake and not control.should_stop():
            time.sleep(30)


@extract_app.command("pause")
def extract_pause(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Ask a running `extract run` to stop after the current paper."""
    settings = load_settings()
    _, _, control = _extract_context(settings, data_dir)
    control.request_stop()
    typer.echo("Stop requested; the run pauses after the current paper.")


@extract_app.command("status")
def extract_status(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Progress per step, last pause and errors."""
    settings = load_settings()
    db_path, _, control = _extract_context(settings, data_dir)
    progress = control.read_progress()
    try:
        con = connect(db_path, read_only=True)
    except duckdb.IOException:
        typer.echo("A run is active (database locked). Last progress:")
        typer.echo(json.dumps(progress or {}, indent=2))
        return
    try:
        create_ok = con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'extract_jobs'"
        ).fetchone()[0]
        if not create_ok:
            typer.echo("No extraction yet. Start with `arxiv-walker extract run`.")
            return
        papers = con.execute(
            "SELECT COUNT(*), COUNT(*) FILTER (WHERE selected), "
            "COUNT(*) FILTER (WHERE duplicate_of IS NOT NULL), "
            "COUNT(*) FILTER (WHERE verified = 'yes') FROM extract_papers"
        ).fetchone()
        typer.echo(f"Candidate papers: {papers[0]}  selected (relevant): {papers[1]}  "
                   f"duplicates skipped: {papers[2]}  verified: {papers[3]}")
        for step in STEPS:
            counts = dict(con.execute(
                "SELECT status, COUNT(*) FROM extract_jobs WHERE step = ? GROUP BY 1", [step]
            ).fetchall())
            waiting = counts.get("waiting", 0)
            typer.echo(
                f"  {step:11} done {counts.get('done', 0):6}  error {counts.get('error', 0):4}"
                + (f"  waiting for Claude {waiting}" if waiting else "")
            )
        n_findings = con.execute("SELECT COUNT(*) FROM extract_findings").fetchone()[0]
        typer.echo(f"Biomarker rows: {n_findings}")
        for pid, msg in con.execute(
            "SELECT paper_id, message FROM extract_jobs WHERE status = 'error' LIMIT 10"
        ).fetchall():
            typer.echo(f"  error {pid}: {msg[:150]}")
    finally:
        con.close()
    if progress and progress.get("paused"):
        typer.echo(f"Last pause ({progress.get('updated_at')}): {progress['paused']}"
                   + (f" (reset {progress['reset']})" if progress.get("reset") else ""))


@extract_app.command("todo-pdfs")
def extract_todo_pdfs(
    out: str = typer.Option("pdfs_todo.csv", "--out", help="CSV file to write"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """List relevant licensed papers without full text, to download by hand."""
    import csv

    settings = load_settings()
    db_path, data, control = _extract_context(settings, data_dir)
    con = _connect_or_explain(db_path, control, read_only=True)
    try:
        rows = con.execute(
            """
            SELECT e.paper_id, p.doi, p.title, e.fulltext_access, e.access_url
            FROM extract_papers e JOIN papers p USING (paper_id)
            WHERE e.selected AND e.fulltext_access LIKE 'licensed%'
              AND coalesce(e.analysis_basis, 'abstract') IN ('abstract', ?)
              AND e.paper_id NOT IN (SELECT paper_id FROM extract_pdfs WHERE paper_id IS NOT NULL)
            ORDER BY e.sample_rank
            """, [NO_FULLTEXT]
        ).fetchall()
    finally:
        con.close()
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["paper_id", "doi", "title", "fulltext_access", "link"])
        w.writerows(rows)
    typer.echo(f"{len(rows)} papers written to {out}. Put the PDFs into {data / 'pdfs'} "
               "and run `arxiv-walker extract run` again.")


@extract_app.command("export")
def extract_export(
    xlsx: str = typer.Option(..., "--xlsx", help="Excel file to write"),
    vocabulary: str | None = typer.Option(
        None, "--vocabulary",
        help="Model for names not mapped yet: claude, ollama or none (default: config)",
    ),
    no_vocabulary: bool = typer.Option(
        False, "--no-vocabulary", help="Same as --vocabulary none: only stored mappings"),
    model: str | None = typer.Option(None, "--model", help="Model name (default: config)"),
    url: str | None = typer.Option(None, "--url", help="Ollama URL, e.g. http://100.x.y.z:11434"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Map new biomarker names and processes, then write Biomarkers, Papers, Vocabulary,
    Process hierarchy and Projects to Excel. Stored mappings are reused without any model."""
    settings = load_settings()
    kind = "none" if no_vocabulary else (vocabulary or settings.extract.vocabulary_model)
    db_path, _, control = _extract_context(settings, data_dir)
    con = _connect_or_explain(db_path, control, read_only=kind == "none")
    try:
        if kind != "none":
            create_extract_schema(con)
            _build_vocabulary(con, settings, control, kind, model, url, exit_on_pause=False)
        counts = export_xlsx(con, Path(xlsx), settings.extract.triage_threshold)
    finally:
        con.close()
    typer.echo(f"Written {xlsx}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


def _vocabulary_model(settings: Settings, control: RunControl, kind: str, model: str | None,
                      url: str | None) -> tuple[ClaudeCLI | OllamaBackend, int]:
    """The model for names and processes, with its batch size."""
    backend = _make_extractor(settings, control, kind, model, url)
    batch = settings.extract.ollama_vocabulary_batch if kind == "ollama" else VOCABULARY_BATCH
    return backend, batch


def _build_vocabulary(con, settings: Settings, control: RunControl, kind: str,
                      model: str | None, url: str | None, exit_on_pause: bool) -> None:
    backend, batch = _vocabulary_model(settings, control, kind, model, url)
    typer.echo(f"Mapping new biomarker names and processes with {backend.version_tag} "
               "(stored mappings are reused) ...")
    start = time.monotonic()

    def warn(message: str) -> None:
        typer.echo(f"Warning: {message}; sent again next time.", err=True)

    try:
        names, processes = build_all(con, backend, batch, warn)
    except ClaudeUnavailableError as e:
        log_usage(con, None, "vocabulary", time.monotonic() - start, backend.pop_calls())
        if exit_on_pause:
            typer.echo(f"Paused: {e}. Run the command again later; finished batches are kept.")
            raise typer.Exit(1)
        typer.echo(f"Warning: vocabulary incomplete ({e}). Exporting what is built so far; "
                   "run the export again later to complete it.", err=True)
        return
    log_usage(con, None, "vocabulary", time.monotonic() - start, backend.pop_calls())
    typer.echo(f"{names} new biomarker names and {processes} new processes sent to the model.")


@extract_app.command("compare")
def extract_compare(
    xlsx: str = typer.Option(..., "--xlsx", help="Excel file with the comparison"),
    extractor: str = typer.Option("ollama", "--extractor", help="Model to compare: ollama"),
    model: str | None = typer.Option(None, "--model", help="Model name (default: config)"),
    url: str | None = typer.Option(None, "--url", help="Ollama URL, e.g. http://100.x.y.z:11434"),
    name: str | None = typer.Option(None, "--name", help="Run name (default: model name)"),
    num_ctx: int | None = typer.Option(
        None, "--num-ctx", help="Ollama context in tokens (default: extract.ollama_num_ctx)"),
    num_gpu: int | None = typer.Option(
        None, "--num-gpu", help="Ollama model layers on the GPU, e.g. 99 = all; 0 = Ollama "
        "decides (default: extract.ollama_num_gpu)"),
    limit: int = typer.Option(0, "--limit", help="Papers to compare (0 = all Claude papers)"),
    export_only: bool = typer.Option(False, "--export-only", help="Only write the Excel file"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Extract the Claude-extracted papers with another model and compare both in Excel."""
    import signal

    settings = load_settings()
    db_path, data, control = _extract_context(settings, data_dir)
    other = _make_extractor(settings, control, extractor, model, url, num_ctx, num_gpu)
    run = name or other.model
    con = _connect_or_explain(db_path, control)
    try:
        if not export_only:
            def on_sigint(signum: int, frame: Any) -> None:
                if control.interrupted:
                    raise KeyboardInterrupt
                control.interrupted = True
                typer.echo("\nStopping after the current paper ...")

            signal.signal(signal.SIGINT, on_sigint)
            control.clear_stop()
            email = os.environ.get("UNPAYWALL_EMAIL") or ""
            pipeline = ExtractionPipeline(
                con, settings, _make_engine(settings, "mock"), other,
                AccessChecker(settings.extract.libraries, unpaywall_email=email),
                control, data, echo=typer.echo,
            )

            def text_for(pid: str) -> tuple[str, str]:
                _, text, basis = pipeline.paper_text(pid)
                return text, basis

            typer.echo(f"Comparing with {other.version_tag} (run '{run}') ...")
            result = run_compare(con, run, other, text_for, control, limit, echo=typer.echo)
            typer.echo(f"Done this run: {result.done}; errors: {len(result.errors)}")
            if result.paused:
                typer.echo(f"Paused: {result.paused}")
        totals = export_compare(con, run, Path(xlsx))
    finally:
        con.close()
    typer.echo(f"Written {xlsx}")
    for t in totals:
        typer.echo(f"  {t['metric']}: {t['value']}")


@extract_app.command("usage")
def extract_usage(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Measured time, Claude tokens, limit utilization and Jev requests, extrapolated."""
    settings = load_settings()
    db_path, _, control = _extract_context(settings, data_dir)
    con = _connect_or_explain(db_path, control, read_only=True)
    try:
        total = len(candidate_papers(con, settings.extract.collections))
        u = usage_summary(con, total)
        vocab = con.execute(
            "SELECT COUNT(*), SUM(claude_calls), SUM(input_tokens + cache_creation_tokens "
            "+ cache_read_tokens), SUM(output_tokens), SUM(cost_usd), SUM(wall_ms) "
            "FROM extract_usage WHERE step = 'vocabulary'").fetchone()
    finally:
        con.close()
    if not u["extracted"]:
        typer.echo("No measured extraction yet; run `extract run --limit 50` first.")
        return
    t = u["tokens_per_paper"]
    pct = lambda v: "n/a" if v is None else f"{v * 100:.2f} %"  # noqa: E731
    typer.echo(
        f"Measured: {u['extracted']} papers extracted; triage kept {u['selected']} of "
        f"{u['triaged']} ({u['pass_rate']:.0%}).\n"
        f"Per paper: {u['sec_per_paper']:.0f} s ("
        + ", ".join(f"{k} {v:.0f} s" for k, v in u["sec_per_step"].items()) + "), "
        f"{u['claude_calls_per_paper']:.2f} Claude calls\n"
        f"Tokens per paper: input {t['input']:,.0f}, cache write {t['cache_creation']:,.0f}, "
        f"cache read {t['cache_read']:,.0f}, output {t['output']:,.0f}; "
        f"API-equivalent cost ${u['cost_usd_per_paper']:.3f}\n"
        f"Jev requests per paper: fields {u['jev_calls_per_paper']['fields']:.2f}, triage "
        f"{u['jev_calls_per_paper']['triage']:.2f}; questions so far {u['jev_questions']}\n"
        f"Limit use per paper: 5-hour window {pct(u['util_per_paper']['five_hour'])}, week "
        f"{pct(u['util_per_paper']['seven_day'])} (now {pct(u['util_now']['five_hour'])} / "
        f"{pct(u['util_now']['seven_day'])})"
    )
    if vocab[0]:
        typer.echo(f"Vocabulary: {vocab[1]} Claude calls, {vocab[2]:,} input / {vocab[3]:,} "
                   f"output tokens, ${vocab[4]:.2f}, {vocab[5] / 1000:.0f} s")
    rem = u["remaining_papers"]
    typer.echo(
        f"\nExtrapolation for {u['total_candidates']} candidates (~{rem:,.0f} papers left to "
        f"extract): {u['hours_without_limits']:.0f} h without limits "
        f"({u['papers_per_hour']:.0f} papers/h)"
    )
    if u["hours_with_limits"]:
        typer.echo(
            f"With the 5-hour and weekly limits (whole plan used for this run): "
            f"{u['papers_per_hour_with_limits']:.1f} papers/h, {u['hours_with_limits']:.0f} h "
            f"= {u['hours_with_limits'] / 24:.1f} days"
        )


@extract_app.command("import")
def extract_import(
    xlsx: str = typer.Option(..., "--xlsx", help="Edited Excel file from `extract export`"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Take over verified, notes, projects and hierarchy corrections from Excel."""
    settings = load_settings()
    db_path, _, control = _extract_context(settings, data_dir)
    con = _connect_or_explain(db_path, control)
    try:
        create_extract_schema(con)
        counts = import_xlsx(con, Path(xlsx))
    finally:
        con.close()
    typer.echo("Imported: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


@extract_app.command("vocabulary")
def extract_vocabulary(
    backend_kind: str | None = typer.Option(
        None, "--backend", help="claude or ollama (default: extract.vocabulary_model)"),
    model: str | None = typer.Option(None, "--model", help="Model name (default: config)"),
    url: str | None = typer.Option(None, "--url", help="Ollama URL, e.g. http://100.x.y.z:11434"),
    check: str | None = typer.Option(
        None, "--check",
        help="Map the stored names again and write stored vs. answer to this CSV; "
             "nothing in the database changes"),
    limit: int = typer.Option(0, "--limit", help="With --check: names per type (0 = all)"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Build canonical biomarker names and the two-level process hierarchy, or check how a
    model maps the stored ones (--check)."""
    import csv

    settings = load_settings()
    kind = backend_kind or settings.extract.vocabulary_model
    if kind == "none":
        kind = "claude"
    db_path, _, control = _extract_context(settings, data_dir)
    con = _connect_or_explain(db_path, control, read_only=bool(check))
    try:
        if not check:
            create_extract_schema(con)
            _build_vocabulary(con, settings, control, kind, model, url, exit_on_pause=True)
            return
        backend, batch = _vocabulary_model(settings, control, kind, model, url)
        typer.echo(f"Mapping the stored names again with {backend.version_tag} ...")
        try:
            rows = check_vocabulary(con, backend, batch, limit,
                                    warn=lambda s: typer.echo(f"Warning: {s}", err=True))
        except ClaudeUnavailableError as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1) from e
    finally:
        con.close()
    with open(check, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["type", "name", "stored", "answer", "same"])
        w.writeheader()
        w.writerows(rows)
    for t in ("biomarker", "cognitive", "physiological"):
        part = [r for r in rows if r["type"] == t]
        if part:
            same = sum(r["same"] == "yes" for r in part)
            missing = sum(not r["answer"] for r in part)
            typer.echo(f"{t}: {same}/{len(part)} as stored ({same / len(part):.0%}), "
                       f"{missing} without answer")
    typer.echo(f"Written {check}")


@extract_app.command("backup")
def extract_backup(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Back up now, as `extract run` does every checkpoint: snapshot, Excel file and paper
    metadata, uploaded to BACKUP_UPLOAD_URL if set. Not while `extract run` runs."""
    settings = load_settings()
    db_path, data, control = _extract_context(settings, data_dir)
    target = _backup_target(settings, data)
    con = _connect_or_explain(db_path, control, read_only=True)
    try:
        files = run_backup(con, target, typer.echo)
    except BackupError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from e
    finally:
        con.close()
    typer.echo(f"Written to {target.out_dir}: " + ", ".join(f.name for f in files))


@extract_app.command("restore")
def extract_restore(
    snapshot: str = typer.Argument(..., help="extract_backup_*.zip"),
    papers: str = typer.Argument(..., help="papers_metadata_*.zip"),
    db: str = typer.Option(..., "--db", help="New database file to create"),
) -> None:
    """Build a new database from a backup, to continue the extraction with
    `extract run --data-dir <folder of the new database>`."""
    try:
        counts = restore([Path(snapshot), Path(papers)], Path(db))
    except BackupError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"Restored {db}: " + ", ".join(f"{t} {n}" for t, n in sorted(counts.items())))
    typer.echo("The search index and other collections are not part of a backup; "
               "`extract run` does not need them.")


@app.command("progress")
def progress(
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Progress of `fulltext fetch` and `extract run`, also while they run (reads only their
    progress files, never the database). E.g. `watch -n 60 arxiv-walker progress`."""
    settings = load_settings()
    data = Path(_db_path(settings, data_dir)).parent
    fetch = RunControl(data / "fulltext_work").read_progress()
    if fetch and "fetched" in fetch:
        failed = f"{fetch.get('failed', 0):,} failed this run"
        lines = progress_lines("Full-text download", fetch, fetch["fetched"], fetch["total"],
                               fetch.get("done_at_start", fetch["fetched"]), extra=failed)
    else:
        lines = progress_lines("Full-text download", None, 0, 0, 0)
    run = RunControl(data / "extract_work").read_progress()
    triage = bool(run and run.get("running") and run.get("stage") == "triage")
    if triage:
        lines += progress_lines(
            "Triage (Jev)", {**run, "started_at": run.get("triage_started_at")},
            run.get("triaged", 0), run.get("candidates", 0),
            run.get("triaged_at_start", run.get("triaged", 0)),
            extra=f"{run.get('selected', 0):,} relevant so far")
    if run:
        steps = run.get("done_per_step") or {}
        done, errors = steps.get("claude", 0), run.get("errors_total", 0)
        waiting = run.get("waiting_total", 0)
        queue = run.get("claude_queue") or {}
        lines += progress_lines(
            "Extraction", run, done + errors, run.get("selected", 0),
            run.get("done_at_start", done),
            extra="starts after the triage; total = relevant papers so far" if triage else (
                f"{errors:,} not analyzed or failed"
                + (f", {waiting:,} waiting for Claude" if waiting else "")
                + (" (" + ", ".join(f"{v:,} {k}" for k, v in queue.items()) + ")"
                   if queue else "")
                + (f"; waiting: {run['waiting_reason']}"
                   if run.get("stage") == "waiting for Claude" else "")
                + (f"; at {run['position']}" if run.get("position") else "")))
    else:
        lines += progress_lines("Extraction", None, 0, 0, 0)
    for line in lines:
        typer.echo(line)


if __name__ == "__main__":
    app()
