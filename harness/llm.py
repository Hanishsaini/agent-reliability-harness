"""Thin async wrapper around any OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

import asyncio
import os
import random
import time

from openai import APITimeoutError, AsyncOpenAI, InternalServerError, RateLimitError

RATE_LIMIT_RETRIES = 6
# Error text meaning "retrying in seconds won't help": daily quota gone, no key for this model.
_LONG_OUTAGE = ("hours", "paused", "no provider key", "quota exceeded", "daily limit")


def make_client(base_url: str | None = None, api_key: str | None = None, timeout: float = 120.0) -> AsyncOpenAI:
    base_url = base_url or os.environ.get("OPENAI_BASE_URL")
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    # The SDK retries briefly; ChatModel.complete adds long backoff for rate limits.
    return AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)


class RateLimiter:
    """Spaces calls at least 60/rpm seconds apart. Shared by every trial using the same model.

    Free-tier routers (e.g. FreeLLMAPI) may pause a provider key for ~24h after a
    single upstream 429, so staying under the limit matters more than backing off.
    """

    def __init__(self, rpm: float | None):
        self.interval = 60.0 / rpm if rpm else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        if not self.interval:
            return
        async with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)


_limiters: dict[str, RateLimiter] = {}


def limiter_for(model: str, rpm: float | None) -> RateLimiter:
    if model not in _limiters:
        _limiters[model] = RateLimiter(rpm)
    return _limiters[model]


class ChatModel:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        rpm: float | None = None,
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.limiter = limiter_for(model, rpm)

    async def complete(self, messages: list[dict], tools: list[dict] | None = None):
        """Returns (message, usage) where usage = {prompt, completion, seconds, model}.

        `model` is the name the server says actually answered. With a router that
        pools several backends, it can differ from the name requested.
        """
        kwargs: dict = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            kwargs["tools"] = tools
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens

        last_error: Exception | None = None
        for attempt in range(RATE_LIMIT_RETRIES):
            await self.limiter.wait()
            t0 = time.perf_counter()
            try:
                resp = await self.client.chat.completions.create(**kwargs)
            except (RateLimitError, InternalServerError, APITimeoutError) as e:
                # The SDK's own retries (seconds apart) are not enough for free-tier
                # rate limits, which reset per minute. Back off much longer here,
                # unless the provider says the quota is gone for hours.
                if any(s in str(e).lower() for s in _LONG_OUTAGE):
                    raise
                last_error = e
                await asyncio.sleep(min(90, 10 * 2**attempt) + random.uniform(0, 5))
                continue
            dt = time.perf_counter() - t0
            # Some free routers answer HTTP 200 with no choices when a backend fails.
            if getattr(resp, "choices", None):
                u = resp.usage
                return resp.choices[0].message, {
                    "prompt": (u.prompt_tokens or 0) if u else 0,
                    "completion": (u.completion_tokens or 0) if u else 0,
                    "seconds": dt,
                    "model": getattr(resp, "model", None) or self.model,
                }
            last_error = RuntimeError(f"provider returned no choices: {str(resp)[:300]}")
            await asyncio.sleep(2 * (attempt + 1))
        raise last_error  # type: ignore[misc]
