# arxiv-walker

Jev-guided best-first search over a local paper database. The Kaggle arXiv metadata snapshot and the results of search strings against PubMed and Europe PMC are stored as switchable **collections** in DuckDB. A precomputed tree per collection (arXiv: group/category/year-bucket; other sources: year-bucket) is walked best-first; Jev (via OpenRouter's Decisions API) decides which branches to explore. DuckDB's full-text index supplies BM25 recall; Jev reranks the finalists.

## Architecture

Kaggle snapshot / PubMed / Europe PMC → DuckDB (deduplicated papers + collections) → FTS index + stored tree (`build-index`, `fetch`) → best-first walker over the enabled collections → Jev branch scoring (noul) → BM25 shortlist (one FTS query per search) → Jev rerank (noul + score) → top 25.

Indexes and the tree are computed when data is imported, never per search, and switching a collection on or off in `config/searches.yaml` only changes a filter.

## Prerequisites

- Python 3.11+
- `uv` (recommended) or pip
- An OpenRouter API key (for the `jev` backend) — get one at https://openrouter.ai/keys
- ~10 GB free disk for the Parquet + DuckDB mirror (keep it outside OneDrive/iCloud folders)
- (Optional) Nix with flakes for the dev shell

## Installation

### Option A: uv (recommended)

```bash
git clone <repo> && cd arxiv-walker
uv sync
```

### Option B: Nix dev shell

```bash
git clone <repo> && cd arxiv-walker
nix develop        # provides python313, uv, and libstdc++ for duckdb
uv sync
```

The `flake.nix` sets `LD_LIBRARY_PATH` so the DuckDB and PyArrow wheels find `libstdc++.so.6` on NixOS.

## Setup

1. Obtain the arXiv metadata snapshot (`arxiv-metadata-oai-snapshot.json`) from the Kaggle dataset `Cornell-University/arxiv` and place it in the project root (or any path).

2. Configure `.env` (loaded automatically):
```bash
cp .env.example .env
# OPENROUTER_API_KEY=sk-or-...
# ARXIV_WALKER_DATA_DIR=/path/to/data   (optional, default: ./data)
```

3. Ingest the snapshot (streaming, ~3.2M lines, a few minutes) – this also builds the full-text index and the search tree:
```bash
uv run arxiv-walker ingest --jsonl arxiv-metadata-oai-snapshot.json
```
This writes `<data_dir>/parquet/*.parquet` and `<data_dir>/walker.duckdb`. Re-running it replaces only the arXiv collection; imported collections are kept.

4. (Optional) Rebuild index and tree, e.g. after changing `ingest.year_buckets`:
```bash
uv run arxiv-walker build-index
```

## Usage

### Search

```bash
# with Jev (requires OPENROUTER_API_KEY)
uv run arxiv-walker search "test-time methods for detecting hallucinations without logits"

# offline / testing (no API calls)
uv run arxiv-walker search "graph neural networks for molecular property prediction" --backend mock

# verbose traversal stats and timings
uv run arxiv-walker search "..." --verbose

# only some collections (overrides searches.yaml)
uv run arxiv-walker search "..." --collection eeg_biomarker_pubmed
```

Output: a numbered list of the top 25 papers with paper id (`arxiv:…`, `pmid:…`, …), title, category or journal, date and link. Collections that are enabled but not fetched yet are skipped with a warning.

### Collections from other databases

`config/searches.yaml` lists all collections. Each entry is one search string in the native syntax of its database (`pubmed`, `europepmc`); `enabled: false` leaves it out of searches without any recomputation. The numbers `papers`, `unique` (in no other collection), `duplicates`, `no_abstract` and `fetched_at` are written back automatically; comments are kept.

```bash
uv run arxiv-walker fetch --all --count-only      # check hit counts first
uv run arxiv-walker fetch --name eeg_biomarker_pubmed
uv run arxiv-walker fetch --all                   # (re)fetch every entry
uv run arxiv-walker lists                         # overview of all collections
uv run arxiv-walker prune                         # drop removed entries and orphan papers
```

Duplicates are merged across all collections by PMID, DOI, PMCID, arXiv id and – as a fallback – normalized title (min. 20 characters, publication years at most 1 apart). When a preprint and its published version meet, the published title, abstract and journal are shown. Every fetch is logged in the `fetch_log` table (query, date, hits) for reproducibility.

PubMed allows 3 requests/s, or 10/s with a free `NCBI_API_KEY` in `.env`. Queries with more than 9,999 hits are split by publication date automatically. New databases are added as a module in `src/arxiv_walker/sources/` implementing `SourceAdapter` and registered in `sources/registry.py`.

### Rerank a known set of IDs

```bash
uv run arxiv-walker rerank "scaling laws for language models" --ids 2001.08361 2203.15556 pmid:39247874
```

## Configuration

Defaults live in `config/default.yaml`. Override via env vars prefixed `ARXIV_WALKER_` (nested with `__`, e.g. `ARXIV_WALKER_SEARCH__RERANK_TOP_K=100`), in the shell or in `.env`, or by editing the file. Key settings:

| Key | Default | Description |
|---|---|---|
| `data_dir` | `data` | Location of `walker.duckdb` and Parquet files |
| `searches_file` | `config/searches.yaml` | Collection list (relative to the project root) |
| `decision.backend` | `jev` | `jev` (OpenRouter) or `mock` (offline) |
| `decision.model` | `typesafe/jev-1.13` | Pinned Jev model |
| `search.beam_width` | `3` | Branches expanded per level |
| `search.max_depth` | `5` | Max tree depth |
| `search.branch_threshold` | `0.35` | Min noul score to expand a branch |
| `search.candidate_cutoff` | `200` | Node is a leaf if paper count <= this |
| `search.bm25_top_k` | `100` | BM25 shortlist per leaf |
| `search.rerank_top_k` | `50` | Papers Jev evaluates in rerank |
| `search.final_top_k` | `25` | Final returned papers |
| `search.exploration_branches` | `3` | Top branches always expanded |

## Development

Lint and test from within `nix develop`:

```bash
nix develop
ruff check src tests          # nix-provided ruff (the uv wheel does not run on NixOS)
uv run pytest -q
```

## Project layout

```
src/arxiv_walker/
  store/       DuckDB schema (papers, identifiers, collections, tree_nodes, fetch_log)
  ingest/      Kaggle JSONL -> Parquet + DuckDB, collection import, deduplication
  sources/     SourceAdapter protocol, PubMed, Europe PMC
  index/       stored taxonomy tree, DuckDB full-text search, metadata store
  decision/    DecisionEngine protocol, Jev/OpenRouter, mock
  search/      best-first walker, branch scoring, rerank
  searches.py  config/searches.yaml handling
  cli.py       Typer CLI
config/default.yaml, config/searches.yaml
data/          generated (gitignored)
```

## Notes

- arXiv metadata is CC0; link users back to arXiv for full text.
- The walker never calls external databases at search time; all search is local. Only `fetch` contacts PubMed/Europe PMC.
- Only metadata (title, abstract, authors, ids) is stored, no full texts. Check the terms of a database before sharing an exported database.
- Jev is accessed via OpenRouter's Decisions API (`POST /api/alpha/decisions`); it returns typed probabilities, not generated text.
