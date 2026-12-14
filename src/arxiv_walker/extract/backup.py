"""Backups of the extraction, small enough to keep many, and the restore from them.

A snapshot holds everything needed to continue the extraction in a new database:
the extract_* tables, the access check, the fetch status of the full texts, the Jev
screening and the members of the
extracted collections, as zstd Parquet in one zip. The paper metadata (titles,
abstracts, ids) of these collections changes rarely and goes into a separate zip.
The arXiv snapshot, the other collections and the search index are left out; they
can be fetched and built again.

Uploads go to a Nextcloud "file drop" share link (e.g. bwSync&Share): the link can
only add files, not read or delete them, so every file gets a time stamp.
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlsplit

import duckdb
import httpx

from arxiv_walker.extract.compare import create_compare_schema
from arxiv_walker.extract.jobs import create_extract_schema
from arxiv_walker.screen import create_screen_schema
from arxiv_walker.store.schema import connect, create_schema

FIXED_TABLES = ("paper_access", "paper_fulltext", "screen_results", "collections", "fetch_log")
SNAPSHOT_PREFIX = "extract_backup_"
PAPERS_PREFIX = "papers_metadata_"
EXPORT_PREFIX = "extract_export_"


class BackupError(Exception):
    pass


def _stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _tables(con: duckdb.DuckDBPyConnection) -> list[str]:
    names = {r[0] for r in con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main'"
    ).fetchall()}
    return sorted(t for t in names if t.startswith("extract_") or t in FIXED_TABLES)


def _write_zip(con: duckdb.DuckDBPyConnection, queries: dict[str, tuple[str, list]],
               path: Path, info: dict) -> Path:
    """Each query as `<name>.parquet`, plus manifest.json with the row counts."""
    counts = {}
    with tempfile.TemporaryDirectory() as tmp, \
            zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name, (sql, params) in queries.items():
            part = Path(tmp) / f"{name}.parquet"
            con.execute(f"COPY ({sql}) TO '{part.as_posix()}' (FORMAT parquet, "
                        "COMPRESSION zstd)", params)
            counts[name] = con.execute(f"SELECT COUNT(*) FROM ({sql})", params).fetchone()[0]
            zf.write(part, part.name)
        zf.writestr("manifest.json", json.dumps({**info, "rows": counts}, indent=1))
    return path


def _members_sql(collections: list[str]) -> tuple[str, list]:
    placeholders = ", ".join("?" for _ in collections) or "NULL"
    return (f"SELECT * FROM collection_members WHERE collection_id IN ({placeholders})",
            list(collections))


def write_snapshot(con: duckdb.DuckDBPyConnection, out_dir: Path,
                   collections: list[str]) -> Path:
    """The extraction state as one zip; run it between two papers, never while writing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = {t: (f"SELECT * FROM {t}", []) for t in _tables(con)}
    queries["collection_members"] = _members_sql(collections)
    info = {"kind": "extract snapshot", "created": datetime.now().isoformat(timespec="seconds"),
            "collections": collections}
    return _write_zip(con, queries, out_dir / f"{SNAPSHOT_PREFIX}{_stamp()}.zip", info)


def papers_count(con: duckdb.DuckDBPyConnection, collections: list[str]) -> int:
    sql, params = _members_sql(collections)
    return con.execute(
        f"SELECT COUNT(*) FROM papers WHERE paper_id IN (SELECT paper_id FROM ({sql}))", params
    ).fetchone()[0]


def write_papers(con: duckdb.DuckDBPyConnection, out_dir: Path,
                 collections: list[str]) -> Path:
    """Metadata of the papers in the extracted collections."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sql, params = _members_sql(collections)
    queries = {"papers": (
        f"SELECT * FROM papers WHERE paper_id IN (SELECT paper_id FROM ({sql}))", params)}
    info = {"kind": "paper metadata", "created": datetime.now().isoformat(timespec="seconds"),
            "collections": collections}
    return _write_zip(con, queries, out_dir / f"{PAPERS_PREFIX}{_stamp()}.zip", info)


def prune(out_dir: Path, prefix: str, keep: int) -> None:
    """Keep the `keep` newest local files of one kind (the names sort by time)."""
    if keep > 0:
        for old in sorted(out_dir.glob(f"{prefix}*"))[:-keep]:
            old.unlink()


def upload(path: Path, share_url: str, password: str = "",
           _transport: httpx.BaseTransport | None = None) -> None:
    """Put `path` into a Nextcloud share (file drop) given by its public link."""
    parts = urlsplit(share_url.strip())
    token = parts.path.rstrip("/").rsplit("/", 1)[-1]
    if parts.scheme != "https" or "/s/" not in parts.path or not token:
        raise BackupError("the upload link must look like https://<host>/s/<token>")
    name = quote(path.name)
    # Current Nextcloud (e.g. bwSync&Share); older versions only know the second form.
    targets = [(f"https://{parts.netloc}/public.php/dav/files/{token}/{name}",
                ("anonymous", password)),
               (f"https://{parts.netloc}/public.php/webdav/{name}", (token, password))]
    status = 0
    try:
        with httpx.Client(transport=_transport, timeout=httpx.Timeout(600.0)) as client:
            for url, auth in targets:
                with path.open("rb") as f:
                    response = client.put(url, content=f, auth=auth,
                                          headers={"X-Requested-With": "XMLHttpRequest"})
                status = response.status_code
                if status in (200, 201, 204):
                    return
                if status not in (404, 405, 409):
                    break
    except httpx.HTTPError as e:
        raise BackupError(f"upload of {path.name} failed: {e}") from e
    raise BackupError(f"upload of {path.name} failed: HTTP {status}")


def restore(zips: list[Path], db_path: Path) -> dict[str, int]:
    """Build a new database from a snapshot (and the paper metadata) to continue from."""
    if db_path.exists():
        raise BackupError(f"{db_path} exists; restore only into a new file")
    con = connect(str(db_path))
    counts: dict[str, int] = {}
    try:
        create_schema(con)
        create_extract_schema(con)
        create_screen_schema(con)
        create_compare_schema(con)
        existing = {r[0] for r in con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main'").fetchall()}
        with tempfile.TemporaryDirectory() as tmp:
            for z in zips:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(tmp)
                    names = [n for n in zf.namelist() if n.endswith(".parquet")]
                for name in names:
                    table, part = name.removesuffix(".parquet"), (Path(tmp) / name).as_posix()
                    if table in existing:
                        con.execute(f"INSERT INTO {table} BY NAME "
                                    f"SELECT * FROM read_parquet('{part}')")
                    else:
                        con.execute(f"CREATE TABLE {table} AS "
                                    f"SELECT * FROM read_parquet('{part}')")
                    counts[table] = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        con.close()
    return counts


@dataclass
class BackupTarget:
    out_dir: Path
    collections: list[str]
    share_url: str = ""  # file drop link; empty: local files only
    password: str = ""  # password of the share link, if it has one
    keep: int = 10  # local files kept per kind


def run_backup(con: duckdb.DuckDBPyConnection, target: BackupTarget,
               echo: Callable[[str], None] = print) -> list[Path]:
    """Snapshot and Excel file (and the paper metadata when it changed), uploaded to the
    share. A failed upload is only reported: the next backup contains everything again."""
    from arxiv_walker.extract.export import export_xlsx

    out = target.out_dir
    files = [write_snapshot(con, out, target.collections)]
    xlsx = out / f"{EXPORT_PREFIX}{_stamp()}.xlsx"
    export_xlsx(con, xlsx)
    files.append(xlsx)
    marker = out / "papers_metadata.json"
    count = papers_count(con, target.collections)
    done = json.loads(marker.read_text()) if marker.exists() else {}
    if done.get("count") != count or (target.share_url and not done.get("uploaded")):
        files.append(write_papers(con, out, target.collections))
    for f in list(files) if target.share_url else []:
        try:
            upload(f, target.share_url, target.password)
            echo(f"  uploaded {f.name}")
        except BackupError as e:
            echo(f"  Warning: {e}; kept in {out}")
            if f.name.startswith(PAPERS_PREFIX):
                files.remove(f)  # not marked as uploaded: sent again next time
    if any(f.name.startswith(PAPERS_PREFIX) for f in files):
        marker.write_text(json.dumps({"count": count, "uploaded": bool(target.share_url)}))
    for prefix in (SNAPSHOT_PREFIX, EXPORT_PREFIX, PAPERS_PREFIX):
        prune(out, prefix, target.keep)
    return files
