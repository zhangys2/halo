"""Licensed teacher models and bounded OpenAI-compatible generation."""

import http.client
import json
import math
import os
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import MappingProxyType
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
TEACHERS = MappingProxyType(
    {
        "openai/gpt-oss-120b": "Apache-2.0",
        "qwen/qwen3-32b": "Apache-2.0",
        "deepseek/deepseek-chat-v3-0324": "MIT",
    }
)
_RETRYABLE = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class Completion:
    content: str
    truncated: bool


class TeacherError(RuntimeError):
    """A teacher request failed; its response body is not included."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenAIBackend:
    def __init__(
        self,
        model: str,
        *,
        base_url: str = OPENROUTER_BASE_URL,
        concurrency: int = 8,
        retries: int = 3,
        backoff: float = 1.0,
        timeout: float = 60.0,
        max_tokens: int = 1024,
    ):
        if model not in TEACHERS:
            raise ValueError("Teacher model must be an exact slug in the allowlist")
        if concurrency < 1 or max_tokens < 1 or retries < 0:
            raise ValueError("Concurrency and max tokens must be positive; retries must be nonnegative")
        if not math.isfinite(timeout) or timeout <= 0 or not math.isfinite(backoff) or backoff < 0:
            raise ValueError("Timeout must be finite and positive; backoff must be finite and nonnegative")
        base_url = base_url.rstrip("/")
        url = urlsplit(base_url)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Base URL must be an HTTP(S) API root without credentials, query, or fragment")
        if url.hostname == "openrouter.ai" and base_url != OPENROUTER_BASE_URL:
            raise ValueError("Use https://openrouter.ai/api/v1 for OpenRouter")

        self.model = model
        self._endpoint = f"{base_url}/chat/completions"
        self._concurrency = concurrency
        self._retries = retries
        self._backoff = backoff
        self._timeout = timeout
        self._max_tokens = max_tokens
        self._hosted = base_url == OPENROUTER_BASE_URL
        self._key = os.environ.get("OPENROUTER_API_KEY") if self._hosted else "local"
        if not self._key:
            raise ValueError("Set OPENROUTER_API_KEY to use OpenRouter")

    def generate(self, prompt: str, seeds: Sequence[int]) -> list[Completion]:
        """Request one completion per seed and return results in seed order."""
        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            futures = [pool.submit(self._complete, prompt, seed) for seed in seeds]
            return [future.result() for future in futures]

    def _complete(self, prompt: str, seed: int) -> Completion:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self._max_tokens,
            "temperature": 0.6,
            "seed": seed,
        }
        if self._hosted:
            # GPT-OSS requires reasoning; use its lowest supported effort and omit the trace.
            if self.model == "openai/gpt-oss-120b":
                payload["reasoning"] = {"effort": "low", "exclude": True}
            elif self.model == "qwen/qwen3-32b":
                payload["reasoning"] = {"effort": "none", "exclude": True}
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            if self.model == "openai/gpt-oss-120b":
                payload["reasoning_effort"] = "low"

        request = Request(
            self._endpoint,
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self._key}",
                "Content-Type": "application/json",
            },
        )
        opener = build_opener(_NoRedirect())
        for attempt in range(1, self._retries + 2):
            try:
                with opener.open(request, timeout=self._timeout) as response:
                    choice = json.load(response)["choices"][0]
                    content, finish = choice["message"]["content"], choice["finish_reason"]
                    if (content is not None and not isinstance(content, str)) or not isinstance(finish, str):
                        raise ValueError("Invalid content or finish reason")
                    return Completion(content or "", finish == "length")
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if status not in _RETRYABLE:
                    raise TeacherError(f"Teacher request rejected with HTTP {status}") from None
                reason = f"HTTP {status}"
            except (TimeoutError, URLError, ConnectionError, http.client.IncompleteRead):
                reason = "network I/O failure or timeout"
            except (ValueError, KeyError, IndexError, TypeError):
                raise TeacherError("Teacher response is not a valid chat completion") from None
            if attempt > self._retries:
                raise TeacherError(f"Teacher request failed after {attempt} attempts: {reason}")
            time.sleep(self._backoff * 2 ** min(attempt - 1, 5))
        raise AssertionError("No request attempts were made")
