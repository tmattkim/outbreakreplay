"""OpenRouter chat client (OpenAI-compatible) with tool calling, retries, cost tracking, and a disk cache.

Configuration (environment, or a .env file in the repository root):
  OPENROUTER_API_KEY   required for live calls
  OPENROUTER_MODEL     optional; defaults to DEFAULT_MODEL

Identical requests are served from `.llm_cache/` so re-running an experiment or the demo is free and
reproducible. Costs reported by OpenRouter (usage.cost) are accumulated in `client.usage`.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
BASE_URL = "https://openrouter.ai/api/v1"
REPO_ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from the repo's .env into os.environ without overriding variables that already have a
    non-empty value. Blank lines, comment lines, and empty values are skipped."""
    path = path or REPO_ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        # Split on the first "=" only (values may contain "="), and drop surrounding quotes from the value.
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        # A variable already set in the shell wins; one set to the empty string is treated as unset.
        if v and not os.environ.get(k):
            os.environ[k] = v


def have_key() -> bool:
    """Return True if an OpenRouter API key is configured."""
    load_env()
    return bool(os.environ.get("OPENROUTER_API_KEY"))


class LLMClient:
    """OpenRouter chat-completions client with a disk cache; needs OPENROUTER_API_KEY even for cached requests."""

    def __init__(self, model: str | None = None, temperature: float = 0.0, max_tokens: int = 3072,
                 cache_dir: str | Path | None = None, timeout: int = 120, seed: int = 0, reasoning_tokens: int | None = 1024):
        """reasoning_tokens: explicit reasoning budget (None = reasoning disabled). max_tokens must leave room
        for the visible answer/tool call after reasoning; empty truncated replies are retried without reasoning.
        temperature and seed are sent with every request, but OpenRouter does not forward them to the Claude models
        used here, so in practice they only change the cache key (a new seed gives an independent repeat run)."""
        load_env()
        self.model = model or os.environ.get("OPENROUTER_MODEL") or DEFAULT_MODEL
        self.key = os.environ.get("OPENROUTER_API_KEY")
        if not self.key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (add it to the .env file in the repository root; see .env.example)")
        self.temperature, self.max_tokens, self.timeout, self.seed = temperature, max_tokens, timeout, seed
        self.reasoning_tokens = reasoning_tokens
        self.cache_dir = Path(cache_dir or REPO_ROOT / ".llm_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Running totals for this client: live calls, cache hits, tokens, dollars, and retry/truncation counts.
        # Callers that want per-episode costs create one client per episode.
        self.usage: Counter = Counter()

    def chat(self, messages: list[dict], tools: list[dict] | None = None, tag: str = "", _no_reasoning: bool = False) -> dict:
        """Send a chat-completions request (optionally with tools) through the disk cache; retry without reasoning if a
        reply is empty because it was truncated. Return the message, finish reason and usage.

        `tag` is a label from the caller (episode, day, step); it is not sent and is not part of the cache key.
        Cache hits add nothing to the token or cost counters, so a fully cached replay reports a cost of zero."""
        # temperature and seed are in the payload, and therefore in the cache key, even though OpenRouter does not
        # forward them to these Claude models. "usage": {"include": True} asks OpenRouter to report the cost.
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": self.max_tokens, "seed": self.seed, "usage": {"include": True}}
        if self.reasoning_tokens and not _no_reasoning:
            payload["reasoning"] = {"max_tokens": self.reasoning_tokens}
        else:
            payload["reasoning"] = {"enabled": False}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        # The cache key is a hash of the full request (model, messages, tools, sampling and reasoning settings), so any
        # change to the prompt, the conversation so far, or a setting is a cache miss. The API key is not in it.
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        cpath = self.cache_dir / f"{key}.json"
        if cpath.exists():
            data = json.loads(cpath.read_text())
            self.usage["cached_calls"] += 1
        else:
            # Only successful responses reach the cache: _post raises on errors after its retries.
            data = self._post(payload)
            # Write to a private temporary file and rename it into place, so that two processes caching the same
            # request at once cannot interleave their writes (os.replace is atomic on one filesystem).
            tmp = cpath.with_name(f"{cpath.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, cpath)
            u = data.get("usage") or {}
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += u.get("prompt_tokens", 0)
            self.usage["completion_tokens"] += u.get("completion_tokens", 0)
            self.usage["cost_usd"] += float(u.get("cost", 0) or 0)
        # A missing or empty "choices" list becomes an empty message rather than an exception.
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        # If reasoning used up max_tokens and nothing visible came back, ask once more with reasoning disabled. That
        # is a different payload, so it has its own cache entry. A reply that was truncated but has some content or a
        # tool call is returned as is and only counted.
        if choice.get("finish_reason") == "length" and not msg.get("content") and not msg.get("tool_calls") and not _no_reasoning:
            self.usage["empty_length_retries"] += 1
            return self.chat(messages, tools, tag, _no_reasoning=True)
        if choice.get("finish_reason") == "length":
            self.usage["length_truncations"] += 1
        return {"message": msg, "finish_reason": choice.get("finish_reason"), "usage": data.get("usage") or {}}

    def _post(self, payload: dict) -> dict:
        """POST the payload to OpenRouter with exponential-backoff retries on transient errors and return the parsed
        JSON."""
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{BASE_URL}/chat/completions", data=body, method="POST",
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                     "X-Title": "OutbreakReplay (CS329Z)"})
        # Up to 6 attempts, sleeping 2, 4, 8, ... seconds after each failed one.
        delay = 2.0
        last = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode())
                # A successful HTTP response whose body has an "error" field is raised here, so it is retried below.
                if "error" in data:
                    raise RuntimeError(f"OpenRouter error: {data['error']}")
                return data
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}"
                # Timeouts, rate limits, and server errors are retried; any other HTTP error (e.g. 401, 400) fails now.
                if e.code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(last) from None
            except (urllib.error.URLError, TimeoutError, RuntimeError) as e:
                # Network errors, socket timeouts, and the error-body case above are retried.
                last = str(e)
            time.sleep(delay)
            delay *= 2
        raise RuntimeError(f"OpenRouter request failed after retries: {last}")


class ScriptedClient:
    """Offline stand-in for LLMClient: replays a function(messages, tools) -> message. It makes no network calls and
    does not use the cache. (Nothing in the current tests or scripts uses it.)"""

    def __init__(self, fn):
        """Wrap a function (messages, tools) -> message as an offline client."""
        self.fn = fn
        self.model = "scripted"
        self.usage: Counter = Counter()

    def chat(self, messages, tools=None, tag=""):
        """Return the scripted message for these messages, in the same shape as LLMClient.chat."""
        self.usage["calls"] += 1
        return {"message": self.fn(messages, tools), "finish_reason": "stop", "usage": {}}
