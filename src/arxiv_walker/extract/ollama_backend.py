"""Extraction with a local model served by Ollama, as an alternative to Claude.

Same interface as `ClaudeCLI` (`ask`, `pop_calls`, `version_tag`), so the
pipeline and the comparison run can use either. The JSON schema is enforced by
Ollama (`format`) and also shown to the model, since it only sees the prompt.
"""

from __future__ import annotations

import json
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from arxiv_walker.extract.claude_cli import ClaudeError, ClaudeOutputError, ClaudeUnavailableError

M = TypeVar("M", bound=BaseModel)

# Rough characters per token of English scientific text (measured: 60,000 chars ~ 12,600).
CHARS_PER_TOKEN = 3.5


def system_text(system_prompt: str, schema: dict[str, Any]) -> str:
    """System message: the extraction prompt plus the JSON schema the model must follow."""
    return (f"{system_prompt}\n\nAnswer only with one JSON object that matches this "
            f"JSON schema:\n{json.dumps(schema)}")


def estimated_prompt_tokens(system_chars: int, text_chars: int) -> float:
    return (system_chars + text_chars) / CHARS_PER_TOKEN


class ContextTooSmallError(ClaudeError):
    """The text would not fit into the context; Ollama would cut it silently."""


class OllamaTimeoutError(ClaudeError):
    """No answer within the timeout; Ollama is stuck on this paper (or altogether)."""


class OllamaBackend:
    # Listing the biomarkers first keeps the local model from stopping after one entry.
    list_first = True

    def __init__(
        self,
        url: str = "http://localhost:11434",
        model: str = "gemma4:26b",
        num_ctx: int = 49152,
        num_predict: int = 8192,
        num_gpu: int = 0,
        temperature: float = 0.0,
        seed: int = 42,
        think: bool = False,
        timeout_sec: float = 1800.0,
        _transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.num_gpu = num_gpu
        self.temperature = temperature
        self.seed = seed
        self.think = think
        self.timeout_sec = timeout_sec
        # A short connect timeout: an Ollama that is down pauses the run at once.
        self._client = httpx.Client(transport=_transport,
                                    timeout=httpx.Timeout(timeout_sec, connect=30.0))
        self.calls: list[dict[str, Any]] = []

    @property
    def version_tag(self) -> str:
        return f"ollama-{self.model}"

    def pop_calls(self) -> list[dict[str, Any]]:
        calls, self.calls = self.calls, []
        return calls

    def _chat(self, system_prompt: str, user_text: str, schema: dict[str, Any]) -> str:
        system = system_text(system_prompt, schema)
        estimate = estimated_prompt_tokens(len(system), len(user_text))
        if estimate + self.num_predict > self.num_ctx:
            raise ContextTooSmallError(self._too_small(estimate))
        options = {"num_ctx": self.num_ctx, "num_predict": self.num_predict,
                   "temperature": self.temperature, "seed": self.seed}
        if self.num_gpu:
            options["num_gpu"] = self.num_gpu
        body = {
            "model": self.model,
            # The fixed system prompt comes first, so Ollama reuses it from its cache.
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user_text}],
            "format": schema,
            "stream": False,
            "think": self.think,
            "options": options,
        }
        start = time.monotonic()
        try:
            response = self._client.post(f"{self.url}/api/chat", json=body)
        except httpx.ReadTimeout as e:
            raise OllamaTimeoutError(
                f"no answer from Ollama within {self.timeout_sec:.0f} s") from e
        except httpx.TransportError as e:
            raise ClaudeUnavailableError(f"Ollama not reachable at {self.url}: {e}") from e
        if response.status_code != 200:
            message = response.text[:300]
            if response.status_code == 404 or "not found" in message:
                raise ClaudeUnavailableError(f"Ollama model {self.model}: {message}")
            # The model does not load (e.g. too many layers for the GPU): every paper would
            # fail the same way, so the run pauses instead of marking them as errors.
            if any(s in message.lower() for s in ("out of memory", "failed to load",
                                                  "unable to load", "unable to allocate",
                                                  "runner process has terminated")):
                raise ClaudeUnavailableError(f"Ollama could not load {self.model}: {message}")
            raise ClaudeError(f"Ollama HTTP {response.status_code}: {message}")
        out = response.json()
        prompt_tokens = out.get("prompt_eval_count", 0)
        self.calls.append({
            "model": self.model,
            # Tokens read without the part Ollama took from its cache.
            "input_tokens": prompt_tokens,
            "cache_creation_tokens": 0,
            "cache_read_tokens": 0,
            "output_tokens": out.get("eval_count", 0),
            "cost_usd": 0.0,
            "duration_ms": int((time.monotonic() - start) * 1000),
            "five_hour_util": None, "five_hour_resets": None,
            "seven_day_util": None, "seven_day_resets": None,
        })
        # Ollama cuts a prompt that does not fit without telling; its count reveals it.
        if prompt_tokens + self.num_predict > self.num_ctx:
            raise ContextTooSmallError(self._too_small(prompt_tokens))
        content = (out.get("message") or {}).get("content", "")
        if out.get("done_reason") == "length":
            raise ClaudeOutputError(f"answer cut at num_predict {self.num_predict}", content)
        return content

    def _too_small(self, prompt_tokens: float) -> str:
        needed = prompt_tokens + self.num_predict
        return (f"needs num_ctx >= {needed:,.0f} (prompt ~{prompt_tokens:,.0f} + answer "
                f"{self.num_predict:,} tokens), has {self.num_ctx:,}; run again with a larger "
                f"--num-ctx")

    def ask(
        self, system_prompt: str, user_text: str, model_cls: type[M], schema: dict[str, Any],
        retries: int = 1,
    ) -> M:
        """Run one prompt; invalid output is retried, an unreachable server propagates."""
        last: Exception | None = None
        content = ""
        for _ in range(retries + 1):
            content = self._chat(system_prompt, user_text, schema)
            try:
                return model_cls.model_validate(json.loads(content))
            except (json.JSONDecodeError, ValidationError) as e:
                last = e
        raise ClaudeOutputError(f"invalid output after {retries + 1} attempts: {last}", content)
