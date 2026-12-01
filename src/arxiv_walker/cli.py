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
from arxiv_walker.extract.claude_cli import ClaudeCLI, ClaudeUnavailableError
from arxiv_walker.extract.export import export_xlsx, import_xlsx
from arxiv_walker.extract.jobs import STEPS, RunControl, create_extract_schema
from arxiv_walker.extract.pipeline import ExtractionPipeline, run_pipeline
from arxiv_walker.extract.vocabulary import build_process_hierarchy, build_vocabulary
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
    entries = [e for e in _load_entries(settings) if e.source != "arxiv"]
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


extract_app = typer.Typer(
    no_args_is_help=True,
    help="Extract biomarkers from the collection papers (Jev + Claude Code).",
)
app.add_typer(extract_app, name="extract")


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
            "Error: the database is in use, probably by a running `arxiv-walker extract run` "
            "(DuckDB allows one writer). Use `arxiv-walker extract status` or "
            "`arxiv-walker extract pause`.",
            err=True,
        )
        raise typer.Exit(1)


@extract_app.command("run")
def extract_run(
    limit: int = typer.Option(50, "--limit", help="Relevant papers to extract in total (0 = all)"),
    seed: int = typer.Option(1, "--seed", help="Seed of the random paper order"),
    model: str | None = typer.Option(None, "--model", help="Claude model (opus, sonnet, haiku)"),
    backend: str | None = typer.Option(None, "--backend", help="Jev backend (jev or mock)"),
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
    claude = ClaudeCLI(
        control.work_dir, model=model or cfg.claude_model, claude_bin=cfg.claude_bin,
        timeout_sec=cfg.claude_timeout_sec,
    )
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

    while True:
        con = _connect_or_explain(db_path, control)
        try:
            pipeline = ExtractionPipeline(
                con, settings, engine, claude, access, control, data, echo=typer.echo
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
            typer.echo(
                f"  {step:11} done {counts.get('done', 0):6}  error {counts.get('error', 0):4}"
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
              AND coalesce(e.analysis_basis, 'abstract') = 'abstract'
              AND e.paper_id NOT IN (SELECT paper_id FROM extract_pdfs WHERE paper_id IS NOT NULL)
            ORDER BY e.sample_rank
            """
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
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Write Biomarkers, Papers, Vocabulary, Process hierarchy and Projects to Excel."""
    settings = load_settings()
    db_path, _, control = _extract_context(settings, data_dir)
    con = _connect_or_explain(db_path, control, read_only=True)
    try:
        counts = export_xlsx(con, Path(xlsx))
    finally:
        con.close()
    typer.echo(f"Written {xlsx}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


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
    model: str | None = typer.Option(None, "--model", help="Claude model"),
    data_dir: str | None = typer.Option(None, "--data-dir", help="Data directory"),
) -> None:
    """Build canonical biomarker names and the two-level process hierarchy (Claude)."""
    settings = load_settings()
    db_path, _, control = _extract_context(settings, data_dir)
    cfg = settings.extract
    claude = ClaudeCLI(control.work_dir, model=model or cfg.claude_model,
                       claude_bin=cfg.claude_bin, timeout_sec=cfg.claude_timeout_sec)
    con = _connect_or_explain(db_path, control)
    try:
        create_extract_schema(con)
        try:
            names = build_vocabulary(con, claude)
            processes = build_process_hierarchy(con, claude)
        except ClaudeUnavailableError as e:
            typer.echo(f"Paused: {e}. Run the command again later; finished batches are kept.")
            raise typer.Exit(1)
    finally:
        con.close()
    typer.echo(f"Mapped {names} new biomarker names and {processes} new processes.")


if __name__ == "__main__":
    app()
