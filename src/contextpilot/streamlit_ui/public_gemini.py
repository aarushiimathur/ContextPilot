import time
from collections import deque
from threading import Lock

from contextpilot.api.errors import ApiError


MAX_GENERATION_OUTPUT = 256
MAX_GENERATION_WINDOW = 8192


class PublicGeminiQuota:
    """Reserve provider calls across sessions in this Streamlit process."""

    def __init__(self):
        self.calls = deque()
        self.lock = Lock()
        self.cooldown_until = 0.0

    def reserve(self, session, count):
        with self.lock:
            now = time.monotonic()
            if now < self.cooldown_until:
                raise ApiError(429, "gemini_cooldown", "Gemini's quota is temporarily unavailable. Optimization is still available.")
            for calls, minute_limit, daily_limit in ((session, 2, 6), (self.calls, 4, 24)):
                while calls and now - calls[0] >= 86400:
                    calls.popleft()
                if len(calls) + count > daily_limit:
                    raise ApiError(429, "gemini_daily_limit", "The demo's 24-hour Gemini limit has been reached. Optimization is still available.")
                if sum(now - stamp < 60 for stamp in calls) + count > minute_limit:
                    raise ApiError(429, "gemini_minute_limit", "The demo's Gemini request limit has been reached. Try again shortly or optimize without generation.")
            session.extend([now] * count)
            self.calls.extend([now] * count)

    def pause(self):
        with self.lock:
            self.cooldown_until = time.monotonic() + 60


class PublicGemini:
    """Reserve both calls before comparison and stop after a provider quota error."""

    def __init__(self, provider, quota, session, calls):
        self.provider = provider
        self.quota = quota
        self.session = session
        self.calls = calls
        self.reserved = False
        self.quota_error = None

    def is_available(self):
        return self.provider.is_available()

    def _send(self, fn, *args):
        if self.quota_error is not None:
            raise self.quota_error
        if not self.reserved:
            try:
                self.quota.reserve(self.session, self.calls)
            except ApiError as error:
                self.quota_error = error
                raise
            self.reserved = True
        try:
            return fn(*args)
        except ApiError as error:
            if error.code == "provider_rate_limit":
                self.quota.pause()
                self.quota_error = error
            raise

    def generate(self, *args):
        return self._send(self.provider.generate, *args)

    def generate_optimized(self, *args):
        return self._send(self.provider.generate_optimized, *args)
