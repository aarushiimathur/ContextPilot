import hashlib
import re
import secrets
import time
from collections import deque
from contextvars import ContextVar

from contextpilot.api.errors import ApiError


owner = ContextVar("workspace_owner", default=None)
SESSION = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def workspace_owner(headers):
    token = headers.get("x-contextpilot-session", "")
    if not SESSION.fullmatch(token):
        raise ApiError(401, "workspace_required", "Open a workspace in your browser before using the demo.")
    return hashlib.sha256(token.encode()).digest()


def allow_generation(settings, request, payload):
    if settings.provider != "gemini":
        return
    if not payload.external_llm_consent:
        raise ApiError(403, "consent_required", "Confirm that Gemini may receive your query and evidence.")
    if settings.public_mode:
        expected = settings.demo_code.get_secret_value() if settings.demo_code else ""
        supplied = request.headers.get("x-contextpilot-demo-code", "")
        if len(expected) < 16 or not secrets.compare_digest(expected.encode(), supplied.encode()):
            raise ApiError(403, "demo_code_required", "Enter the demonstration access code to use hosted generation.")


class PublicLimits:
    def __init__(self, settings):
        self.settings = settings
        self.recent = deque()

    def take(self, address, workspace):
        now = time.monotonic()
        while self.recent and self.recent[0][0] <= now - 60:
            self.recent.popleft()
        if len(self.recent) >= self.settings.global_requests_per_minute or sum(
            prior_address == address or prior_workspace == workspace
            for _, prior_address, prior_workspace in self.recent
        ) >= self.settings.client_requests_per_minute:
            raise ApiError(429, "rate_limit", "The demo is busy. Try again in about a minute.")
        self.recent.append((now, address, workspace))
