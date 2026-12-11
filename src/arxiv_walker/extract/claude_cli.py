"""Claude via the Claude Code CLI in headless mode, using the user's Claude login.

No API key: `claude -p` authenticates with the subscription the CLI is logged
in with. `--bare` is deliberately not used, it only accepts ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)

PROMPT_DIR = Path(__file__).parent / "prompts"

# Messages Claude Code prints when the plan's usage is used up.
LIMIT_PATTERNS = re.compile(
    r"usage limit|limit reached|limit will reset|rate limit|out of (?:extra )?usage|"
    r"quota|credit balance is too low",
    re.IGNORECASE,
)
AUTH_PATTERNS = re.compile(
    r"not logged in|please run /login|invalid api key|authentication|oauth", re.IGNORECASE
)


class ClaudeError(Exception):
    pass


class ClaudeOutputError(ClaudeError):
    """Unusable answer; `raw` keeps it to see why (cut off, repeating, invalid JSON)."""

    def __init__(self, message: str, raw: str = "") -> None:
        super().__init__(message)
        self.raw = raw


class ClaudeUnavailableError(ClaudeError):
    """Claude cannot run right now; the pipeline pauses instead of failing papers."""

    def __init__(self, message: str, reset: str = "") -> None:
        super().__init__(message)
        self.reset = reset


class UsageLimitError(ClaudeUnavailableError):
    pass


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text()


LIST_FIRST_RE = re.compile(r"<!-- list-first -->\n(.*?)<!-- /list-first -->\n", re.S)


def extraction_prompt(list_first: bool) -> str:
    """The extraction prompt, with or without the part on listing the biomarkers first."""
    return LIST_FIRST_RE.sub(r"\1" if list_first else "", load_prompt("extract_prompt_en.md"))


def _reset_hint(text: str) -> str:
    """Reset time from a limit message, e.g. '...|1764003600' or 'resets 6pm'."""
    m = re.search(r"\|(\d{10})\b", text)
    if m:
        return datetime.fromtimestamp(int(m.group(1))).strftime("%Y-%m-%d %H:%M")
    m = re.search(r"reset[s]?(?: at)?\s+([^.\n|]{1,40})", text, re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _reset_epoch(text: str) -> float | None:
    m = re.search(r"\|(\d{10})\b", text)
    return float(m.group(1)) if m else None


def _parse_stream(stdout: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Result message and limit windows from `--output-format stream-json` output."""
    out: dict[str, Any] = {}
    limits: dict[str, Any] = {}
    for line in stdout.splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict):
            continue
        if msg.get("type") == "result":
            out = msg
        elif msg.get("type") == "rate_limit_event":
            limits.update((msg.get("rate_limit_info") or {}).get("unifiedWindows") or {})
    return out, limits


class ClaudeCLI:
    # Claude finds fewer biomarkers when asked to list them first: it keeps the list short.
    list_first = False

    def __init__(
        self,
        work_dir: Path,
        model: str = "sonnet",
        claude_bin: str = "claude",
        timeout_sec: int = 600,
    ) -> None:
        self.work_dir = work_dir
        self.model = model
        self.claude_bin = claude_bin
        self.timeout_sec = timeout_sec
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.last_reset_epoch: float | None = None
        # Tokens, cost and plan utilization of every call, collected by `pop_calls`.
        self.calls: list[dict[str, Any]] = []

    @property
    def version_tag(self) -> str:
        return f"claude-{self.model}"

    def _run(self, system_prompt: str, user_text: str, schema: dict[str, Any]) -> dict[str, Any]:
        cmd = [
            self.claude_bin, "-p",
            # stream-json also reports the utilization of the 5-hour and weekly limits.
            "--output-format", "stream-json", "--verbose",
            "--json-schema", json.dumps(schema),
            "--model", self.model,
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--no-session-persistence",
            "--system-prompt", system_prompt,
        ]
        try:
            proc = subprocess.run(
                cmd, input=user_text, capture_output=True, text=True,
                cwd=self.work_dir, timeout=self.timeout_sec,
                # Own process group: Ctrl+C pauses the run after this paper
                # instead of killing the Claude call in the middle.
                start_new_session=True,
            )
        except FileNotFoundError as e:
            raise ClaudeUnavailableError(f"Claude Code CLI not found ({self.claude_bin})") from e
        except subprocess.TimeoutExpired as e:
            raise ClaudeError(f"claude timed out after {self.timeout_sec}s") from e

        out, limits = _parse_stream(proc.stdout)
        self._record(out, limits)
        message = " ".join(
            str(x) for x in (out.get("result"), out.get("api_error_status"), proc.stderr) if x
        ) or proc.stdout[:500]

        failed = out.get("is_error") or out.get("subtype", "success") != "success"
        if proc.returncode != 0 or failed:
            status = out.get("api_error_status")
            if status == 429 or LIMIT_PATTERNS.search(message):
                self.last_reset_epoch = _reset_epoch(message)
                raise UsageLimitError(message.strip()[:500], _reset_hint(message))
            if status in (401, 403) or AUTH_PATTERNS.search(message):
                raise ClaudeUnavailableError(
                    "Claude Code is not logged in. Run `claude` once and log in. "
                    f"({message.strip()[:200]})"
                )
            raise ClaudeError(f"claude failed (exit {proc.returncode}): {message.strip()[:500]}")

        structured = out.get("structured_output")
        if structured is None:
            # Limit messages can also arrive as a plain, non-error result.
            if LIMIT_PATTERNS.search(str(out.get("result") or "")):
                self.last_reset_epoch = _reset_epoch(message)
                raise UsageLimitError(message.strip()[:500], _reset_hint(message))
            try:
                structured = json.loads(out.get("result") or "")
            except json.JSONDecodeError as e:
                raise ClaudeOutputError("claude returned no structured output") from e
        return structured

    def _record(self, out: dict[str, Any], limits: dict[str, Any]) -> None:
        usage = out.get("usage") or {}
        call = {
            "model": ", ".join(out.get("modelUsage") or {}) or self.model,
            "input_tokens": usage.get("input_tokens", 0),
            "cache_creation_tokens": usage.get("cache_creation_input_tokens", 0),
            "cache_read_tokens": usage.get("cache_read_input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "cost_usd": out.get("total_cost_usd", 0.0),
            "duration_ms": out.get("duration_ms", 0),
        }
        for window in ("five_hour", "seven_day"):
            info = limits.get(window) or {}
            call[f"{window}_util"] = info.get("utilization")
            call[f"{window}_resets"] = info.get("resetsAt")
        self.calls.append(call)

    def pop_calls(self) -> list[dict[str, Any]]:
        calls, self.calls = self.calls, []
        return calls

    def ask(
        self, system_prompt: str, user_text: str, model_cls: type[M], schema: dict[str, Any],
        retries: int = 1,
    ) -> M:
        """Run one prompt; invalid output is retried, quota and login errors propagate."""
        last: Exception | None = None
        for _ in range(retries + 1):
            try:
                return model_cls.model_validate(self._run(system_prompt, user_text, schema))
            except (ValidationError, ClaudeOutputError) as e:
                last = e
        raise ClaudeOutputError(f"invalid output after {retries + 1} attempts: {last}")
