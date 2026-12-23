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

Other collection lists can live in their own file, e.g. `config/searches_eeg_biomarker.yaml` (one EEG biomarker search string per database). Select one with `ARXIV_WALKER_SEARCHES_FILE` (shell or `.env`):

```bash
export ARXIV_WALKER_SEARCHES_FILE=config/searches_eeg_biomarker.yaml
uv run arxiv-walker fetch --all --count-only
uv run arxiv-walker fetch --all
uv run arxiv-walker search "..."
```

`search`, `lists` and `prune` always use the active file. `prune` removes every collection that is not listed in it, so keep the `arxiv` entry (with `enabled: false` if unused) in every file.

PubMed allows 3 requests/s, or 10/s with a free `NCBI_API_KEY` in `.env`. Europe PMC is queried via `searchPOST`, so long search strings do not hit the URL length limit. Queries with more than 9,999 hits are split by publication date automatically. New databases are added as a module in `src/arxiv_walker/sources/` implementing `SourceAdapter` and registered in `sources/registry.py`.

### Jev screening (collections selected by Jev)

An entry with `source: jev` is not a database search: Jev screens every paper of its `from` collections and the papers that match its `rule` become a new collection. Unlike `search`, nothing is pruned: there is no tree and no BM25 cutoff, so no paper is skipped. Per paper Jev answers seven yes/no questions (EEG-derived marker, mainly ERPs, mainly sleep EEG, other EEG measures, invasive/animal, neurological patients only, review). All probabilities are stored in `screen_results`, so a changed rule is applied without new Jev calls.

```bash
uv run arxiv-walker screen run --limit 1000     # random sample first (cumulative; 0 = all)
uv run arxiv-walker screen stats --xlsx check.xlsx   # outcomes, extrapolation, papers to check by hand
uv run arxiv-walker screen rebuild              # apply an edited `rule` without Jev calls
uv run arxiv-walker screen run                  # screen the rest; Ctrl+C or `screen pause` stops
```

Inclusion needs only a low probability (`eeg_marker_min`); exclusions apply from `exclude_min` on. ERP or sleep papers that also analyse other EEG measures stay. To extract from the screened collection, set `ARXIV_WALKER_EXTRACT__COLLECTIONS='["eeg_biomarker_jev"]'`.

### Full-text check

`fulltext check` records for every paper of a collection whether its full text can be fetched automatically, and otherwise whether HHN or UB Heidelberg license the journal (EZB). Europe PMC is asked in batches of 200 papers (open-access XML and PDF links); Unpaywall (`UNPAYWALL_EMAIL` in `.env`) and the EZB run per paper, in parallel, only for papers Europe PMC has no full text for. Results are stored in `paper_access` and reused by `extract run`.

```bash
uv run arxiv-walker fulltext check --collection eeg_biomarker_jev --limit 500   # sample
uv run arxiv-walker fulltext check --collection eeg_biomarker_jev               # all (resumable)
uv run arxiv-walker fulltext stats --collection eeg_biomarker_jev
```

`fulltext fetch` downloads these full texts ahead of the extraction: Europe PMC XML (gzip, in `<data_dir>/fulltext_xml/`) and open-access PDFs (`<data_dir>/pdfs/oa/`). File names come from PMCID and paper id, so the folders can be copied to another machine. `extract run` and `extract compare` then read the files instead of waiting for Europe PMC (15–20 s per XML). `fulltext stats` shows the text lengths and how many papers fit into each Ollama context.

```bash
uv run arxiv-walker fulltext fetch --limit 1000                 # random sample (cumulative)
uv run arxiv-walker fulltext fetch --paper-id pmid:123 --paper-id pmid:456
uv run arxiv-walker fulltext fetch --ids-file ids.txt           # one paper id per line
uv run arxiv-walker fulltext fetch                              # all (resumable; --retry-failed)
```

Routes: `pmc_xml` and `oa_pdf` count as full text; `oa_landing_only` (open access without a direct link) and `none` do not. With `require_open_access: true` in the rule of the jev entry, `screen rebuild` keeps only papers with a full text. Licensed papers are never downloaded automatically.

### Biomarker extraction

`arxiv-walker extract` analyzes the papers of the collections in `extract.collections` (default: `eeg_biomarker_pubmed`, `eeg_biomarker_europepmc`) and stores one row per biomarker and paper in DuckDB, exportable to Excel. Jev fills the categorical fields, Claude the content fields. Claude runs through the **Claude Code CLI with your own Claude login** (`claude -p`), so no Anthropic API key is needed; runs use the same quota as your normal Claude usage.

Steps per paper, each saved immediately: **triage** (Jev: relevant EEG biomarker paper? review?) → **access** (open access via Europe PMC/Unpaywall, otherwise licence check of HHN and UB Heidelberg via the EZB) → **claude** (biomarkers, calculation, interpretation, processes, symptoms, evidence quote, covariates) → **jev_fields** (paradigm, covariates checked, signal domain, condition, role, direction). Each paper is analyzed once: papers found by several sources share one id, and remaining duplicates (same DOI or same title and year) are skipped and linked to the analyzed paper.

```bash
uv run arxiv-walker extract run --limit 50        # pilot: 50 relevant papers (cumulative; 0 = all)
uv run arxiv-walker extract pause                 # from a second terminal; or Ctrl+C
uv run arxiv-walker extract status
uv run arxiv-walker extract run                   # continue where it stopped
uv run arxiv-walker extract export --xlsx biomarkers.xlsx   # builds vocabulary + hierarchy first
uv run arxiv-walker extract import --xlsx biomarkers.xlsx   # take over verified, notes, projects
uv run arxiv-walker extract vocabulary            # only canonical names + process hierarchy (Claude)
uv run arxiv-walker extract todo-pdfs --out pdfs_todo.csv
```

- **Pause/resume**: Ctrl+C or `extract pause` stops after the current paper. When Claude reports that the usage limit is reached, the run pauses by itself and prints the reset time; start it again with `extract run`, or use `--wait-for-reset` to let it wait and continue. Failed papers are retried with `--retry-errors`.
- **Full text**: open-access full text is used automatically (Europe PMC XML, open-access PDFs via Unpaywall; set `UNPAYWALL_EMAIL` in `.env` to enable Unpaywall). Licensed papers are not downloaded automatically: `todo-pdfs` lists them, you put the PDFs (any file name) into `<data_dir>/pdfs/`, and the next `extract run` matches them by DOI or title and re-extracts these papers. Earlier results are kept in `extract_findings_history`.
- **Excel**: `export` first builds the canonical biomarker names and the two-level process hierarchy. The mappings are stored in the database (`extract_alias_map`, `extract_process_hierarchy`), so only names not mapped yet go to a model. Instead of the whole vocabulary, a batch gets only the 10 most similar existing canonical names per name (shared words and letter triples, aliases included) and the stored mappings of the most similar names (at most 20) as examples. `--vocabulary claude|ollama|none` picks the model (default `extract.vocabulary_model`); with `none` (or `--no-vocabulary`) the export needs no model at all, e.g. for colleagues without Claude. A batch the model answers badly is skipped and sent again next time. If the model is not reachable or Claude's usage limit is reached, the file is still written with the vocabulary built so far. `extract vocabulary --backend ollama --check out.csv` maps the stored names again with Gemma and writes stored vs. answer, without changing the database. Sheets *Biomarkers*, *Papers*, *Vocabulary*, *Process hierarchy*, *Projects*. In *Biomarkers*, `biomarker` is the name as extracted and `canonical_name` the unified one; `higher_order_*_process` is the extraction model's suggestion and `higher_order_*_process_unified` the unified higher-order process. `verified` starts as `no`; `projects` (your own projects that use a biomarker) lives in *Vocabulary*, with suggestions from the *Projects* sheet. Only `verified`, `notes`, `projects`, the project list and the higher-order processes are read back by `import`.
- **Full text is never cut**: the model gets title, abstract and the whole article (Europe PMC XML: introduction to conclusion with tables and figure captions; PDF: all text before the reference list). A text longer than `extract.max_fulltext_chars` (400,000) is an error, not shortened; `text_chars` in the export shows the length.
- **No analysis on the abstract alone**: a paper whose full text cannot be fetched is not sent to the model. It is listed in the *Papers* sheet with `analysis_basis` = `no full text (not analyzed)` and no biomarkers; `--retry-errors` tries it again, e.g. after its PDF was put into the `pdfs` folder.
- **Local model (Ollama)**: by default (`extract.extractor: ollama`) `extract run` extracts with a model served by Ollama; `--extractor claude` uses Claude instead. Every `extract.checkpoint_every` (100) papers and at the end of the run there is a checkpoint: Claude maps the new biomarker names and processes (cognitive and physiological hierarchy; `extract.vocabulary_model`; a missing login or used-up quota only postpones it to the next time), then the run backs up (see *Backups*). The Ollama model is served at `extract.ollama_url` (e.g. `ARXIV_WALKER_EXTRACT__OLLAMA_URL=http://100.x.y.z:11434` for a PC reachable via Tailscale). Same prompt and JSON schema; 48k context, thinking off, temperature 0 with a fixed seed (reproducible). A text that would not fit into the context is an error instead of being cut silently. `extract compare --xlsx compare.xlsx` extracts the Claude-extracted papers again with the local model (separate tables, Claude results stay) and writes both side by side, with matched and missed biomarkers and whether each evidence quote occurs verbatim in the text. `extract usage` shows time and tokens.
- **Claude as fallback**: with `--fallback claude` (`extract.fallback_model`), Claude extracts the papers the Ollama model fails on: the text does not fit `num_ctx`, the answer is cut at `num_predict` (usually the model repeating one biomarker per electrode or region), invalid output, or no answer within `extract.ollama_timeout_sec` (900 s; three such papers in a row pause the run, then Ollama itself is stuck). Ollama's settings stay the same for all papers. Claude only runs while the last reported usage of the Claude plan is below `extract.claude_max_five_hour_util` (70 %) and `extract.claude_max_seven_day_util` (60 %), also `--claude-max-5h` / `--claude-max-week` for one run (e.g. higher at the weekend). Claude works through a queue, asked again before every paper: first the papers Gemma failed on for other reasons than the context, then all papers needing more than `extract.fallback_local_ctx` (49,152 tokens, also `--claude-local-ctx`), last those between `--num-ctx` and that. Papers whose stored full-text length (`paper_fulltext.text_chars`) does not fit `--num-ctx` are not given to Gemma at all, also when they were not tried yet; a paper Gemma fails on joins the queue. Whenever Claude may run, it takes the queue first; above the limits, or when Claude reports its limit, Gemma goes on with the other papers, and Claude continues in the same run once the window has reset. When only papers for Claude are left, the run waits for the reset (`progress` shows why). With `--retry-errors`, earlier failures go to the queue without asking Gemma again, except papers too long for a context the current `--num-ctx` fits now: those go back to Gemma. Texts longer than `extract.fallback_max_chars` (200,000) are not sent to Claude: they are mostly a whole journal issue or abstract book; add the article's PDF instead. The export shows `extraction_model` and `extraction_route` (primary model, or the reason for the fallback). Typical follow-up of a run with a small context: `extract run --limit 0 --retry-errors --num-ctx 49152 --fallback claude`.
- **Backups**: at every checkpoint the run writes to `<data dir>/backups` (`extract.backup_dir`) a snapshot `extract_backup_<time>.zip` (all `extract_*` tables, access check, Jev screening and the members of the extracted collections as Parquet, a few MB) and the Excel file `extract_export_<time>.xlsx`; the metadata of the extracted papers (`papers_metadata_<time>.zip`) only when it changed. With `BACKUP_UPLOAD_URL` in `.env`, a Nextcloud file drop link such as a bwSync&Share upload-only share (`https://<host>/s/<token>`; `BACKUP_UPLOAD_PASSWORD` if the link has a password), every file is uploaded; a failed upload is only reported. The link can only add files, so nothing on the share can be read or deleted from the server. The newest `extract.backup_keep` (10) local files of each kind are kept. `extract backup` does the same by hand (not while `extract run` runs). After a total loss, `extract restore extract_backup_<time>.zip papers_metadata_<time>.zip --db <new folder>/walker.duckdb` builds a new database, and `extract run --data-dir <new folder>` continues where the backup was made; full texts are fetched again when needed.
- While `extract run` is active, other commands cannot open the database (DuckDB allows one writer); `status` then shows the progress file.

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
