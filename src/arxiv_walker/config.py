from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class DecisionConfig(BaseModel):
    backend: str = "jev"
    model: str = "typesafe/jev-1.13"
    base_url: str = "https://openrouter.ai/api/alpha"
    timeout_sec: int = 60
    max_retries: int = 3


class YearBucketsConfig(BaseModel):
    recent_days: int = 730
    medium_days: int = 1825


class IngestConfig(BaseModel):
    batch_size: int = 50000
    year_buckets: YearBucketsConfig = Field(default_factory=YearBucketsConfig)


class SearchConfig(BaseModel):
    beam_width: int = 3
    max_depth: int = 5
    branch_threshold: float = 0.35
    candidate_cutoff: int = 200
    bm25_top_k: int = 100
    rerank_top_k: int = 50
    final_top_k: int = 25
    exploration_branches: int = 3
    extra_lexical_branch: bool = True


class ExtractConfig(BaseModel):
    # Collections whose papers are analyzed by `arxiv-walker extract`.
    collections: list[str] = Field(
        default_factory=lambda: ["eeg_biomarker_pubmed", "eeg_biomarker_europepmc"]
    )
    # Claude Code CLI, run headless with the user's own Claude login (no API key).
    claude_bin: str = "claude"
    claude_model: str = "sonnet"
    claude_timeout_sec: int = 600
    # Extraction model: "claude" (Claude Code CLI) or "ollama" (local model, e.g. via Tailscale).
    # Gemma extracts; Claude's quota goes only to the biomarker names (see vocabulary_every).
    extractor: str = "ollama"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:26b"
    # Context must hold prompt, schema, full text and answer; a paper that does not fit is
    # an error ("needs num_ctx ..."), to be run again with a larger --num-ctx.
    ollama_num_ctx: int = 49152
    ollama_num_predict: int = 8192
    # Model layers on the GPU; 0 lets Ollama decide. A larger value (e.g. 99 = all) keeps
    # Ollama from moving layers to the CPU, but fails to load if the GPU memory runs out.
    ollama_num_gpu: int = 0
    # A paper without an answer within this time is a Gemma error (to the fallback, if
    # set); a few in a row pause the run, since then Ollama itself is stuck.
    ollama_timeout_sec: float = 900.0
    # When the Ollama model fails on a paper (does not fit the context, answer cut, no
    # answer), Claude extracts it: "claude" or "none" (`extract run --fallback`). Only while
    # the Claude Code plan is below both limits (in percent, as Claude reports them);
    # otherwise the paper waits for Claude and the run goes on with Gemma.
    fallback_model: str = "none"
    claude_max_five_hour_util: float = 70.0
    claude_max_seven_day_util: float = 60.0
    # Longest text the fallback gets: a longer one is mostly a whole journal issue or
    # abstract book, not one article. It stays an error; add the article's PDF instead.
    fallback_max_chars: int = 200_000
    # Claude takes its queue in this order: other failures first, then papers needing more
    # than this context, last those between --num-ctx and it (Gemma could do them locally
    # with this context later).
    fallback_local_ctx: int = 49152
    # Temperature 0 and a fixed seed: the same text gives the same extraction.
    ollama_temperature: float = 0.0
    ollama_seed: int = 42
    ollama_think: bool = False
    # Model for canonical names and the process hierarchy at export: "claude", "ollama" or
    # "none" (only the stored mappings). Gemma gets smaller batches than Claude.
    vocabulary_model: str = "claude"
    ollama_vocabulary_batch: int = 40
    # Checkpoint of `extract run` after this many extracted papers and at the end of the run
    # (0 = none): map new biomarker names and processes (cognitive and physiological
    # hierarchy) with vocabulary_model, then back up (snapshot, Excel file; uploaded to the
    # file drop link in the environment variable BACKUP_UPLOAD_URL, if set).
    checkpoint_every: int = 100
    # Backup folder (default: <data dir>/backups) and local files kept per kind.
    backup_dir: str = ""
    backup_keep: int = 10
    # Jev triage: papers with p(relevant) >= threshold are extracted.
    triage_threshold: float = 0.5
    triage_chunk_size: int = 10
    # Longest full text an extraction model gets (~110k tokens; fits Claude's 200k-token
    # context with prompt and answer). Texts are never cut: a longer one is an error.
    max_fulltext_chars: int = 400_000
    # EZB library ids used for the licence check, with the label shown in the export.
    libraries: dict[str, str] = Field(
        default_factory=lambda: {"FHHN": "licensed HHN", "UBHE": "licensed UB Heidelberg"}
    )


class Settings(BaseSettings):
    model_config = {"env_prefix": "ARXIV_WALKER_", "env_nested_delimiter": "__"}

    data_dir: str = "data"
    searches_file: str = "config/searches.yaml"
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    extract: ExtractConfig = Field(default_factory=ExtractConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Any,
        init_settings: Any,
        env_settings: Any,
        dotenv_settings: Any,
        file_secret_settings: Any,
    ) -> tuple[Any, ...]:
        # ARXIV_WALKER_* env vars override values from config/default.yaml.
        return env_settings, init_settings, dotenv_settings, file_secret_settings


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def project_path(path: str) -> str:
    """Resolve a config path relative to the project root."""
    p = Path(path).expanduser()
    return str(p if p.is_absolute() else PROJECT_ROOT / p)


def load_settings(path: str | None = None) -> Settings:
    if path is None:
        path = str(PROJECT_ROOT / "config" / "default.yaml")
    with open(path) as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    return Settings(**raw)
