import asyncio
import os
import re
import time
from dotenv import load_dotenv
from deepeval.models import GeminiModel

load_dotenv()


class RateLimitedGeminiModel(GeminiModel):
    """GeminiModel wrapper that spaces calls under the 15 RPM free-tier limit
    and retries transient 429/503 responses using Google's retryDelay hint."""

    def __init__(self, *args, min_interval: float = 4.5, max_retries: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        self._min_interval = min_interval
        self._max_retries = max_retries
        self._last_call_ts = 0.0

    def _reserve_wait(self) -> float:
        now = time.monotonic()
        scheduled = max(now, self._last_call_ts + self._min_interval)
        self._last_call_ts = scheduled
        return max(0.0, scheduled - now)

    @staticmethod
    def _retry_wait_for(exc: Exception, attempt: int):
        msg = str(exc)
        low = msg.lower()
        is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
        is_unavailable = any(code in msg for code in ("500", "502", "503", "504", "UNAVAILABLE"))
        is_network = (
            isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError))
            or any(tok in low for tok in ("timeout", "timed out", "connection", "disconnect", "reset"))
        )
        if not (is_rate_limit or is_unavailable or is_network):
            return None, None
        match = re.search(r"['\"]retryDelay['\"]:\s*['\"](\d+)s['\"]", msg)
        if match:
            wait = float(match.group(1)) + 2.0
        elif is_rate_limit:
            wait = min(60.0, 20.0 * (attempt + 1))
        else:
            wait = min(40.0, 8.0 * (attempt + 1))
        kind = "429 rate limit" if is_rate_limit else ("503/5xx server error" if is_unavailable else "network/timeout")
        return kind, wait

    def generate(self, *args, **kwargs):
        for attempt in range(self._max_retries + 1):
            wait = self._reserve_wait()
            if wait > 0:
                time.sleep(wait)
            try:
                return super().generate(*args, **kwargs)
            except Exception as exc:
                kind, delay = self._retry_wait_for(exc, attempt)
                if kind is None or attempt >= self._max_retries:
                    raise
                print(f"[{kind}] judge {self.name}; waiting {delay:.0f}s before retry ({attempt + 1}/{self._max_retries})...")
                time.sleep(delay)

    async def a_generate(self, *args, **kwargs):
        for attempt in range(self._max_retries + 1):
            wait = self._reserve_wait()
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                return await super().a_generate(*args, **kwargs)
            except Exception as exc:
                kind, delay = self._retry_wait_for(exc, attempt)
                if kind is None or attempt >= self._max_retries:
                    raise
                print(f"[{kind}] judge {self.name}; waiting {delay:.0f}s before retry ({attempt + 1}/{self._max_retries})...")
                await asyncio.sleep(delay)


eval_model = RateLimitedGeminiModel(
    model="gemini-3.1-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    min_interval=4.5,
    max_retries=4,
)

