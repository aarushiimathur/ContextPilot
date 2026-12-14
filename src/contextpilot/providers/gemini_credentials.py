import os
import re
from dataclasses import dataclass, field


GEMINI_KEY = "CP_GEMINI_API_KEY"
AUTH_VARIABLES = ("CONTEXTPILOT_GEMINI_API_KEY", "CONTEXTPILOT_PROVIDER_KEY", "GOOGLE_API_KEY",
                  "GEMINI_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_GENAI_USE_VERTEXAI",
                  "GOOGLE_GENAI_USE_ENTERPRISE", "GOOGLE_GEMINI_BASE_URL", "GOOGLE_VERTEX_BASE_URL",
                  "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")


def key_issue(value):
    if not value:
        return "missing"
    normalized = value.casefold()
    if (normalized.startswith(("<", "[", "replace-", "your_", "your-", "your ", "insert_", "paste_"))
        or normalized in {"redacted", "changeme", "placeholder", "gemini_api_key", "..."}):
        return "placeholder"
    if normalized.startswith(("bearer ", "ya29.", "auth_tokens/")) or re.fullmatch(r"eyJ[\w-]+\.[\w-]+\.[\w-]+", value):
        return "token"
    if not value.isascii() or any(not 33 <= ord(char) <= 126 for char in value):
        return "invalid_format"
    return None


@dataclass(frozen=True)
class Credential:
    value: str = field(repr=False)
    source: str
    present_variables: tuple[str, ...]
    conflicts: tuple[str, ...]


def resolve_gemini_key(secrets=None, *, environ=None):
    environ = os.environ if environ is None else environ
    candidates = {
        name: str(value).strip() for name, value in (
            ("Streamlit Secrets", secrets.get(GEMINI_KEY) if secrets is not None else None),
            (GEMINI_KEY, environ.get(GEMINI_KEY)),
        ) if value is not None and str(value).strip()
    }
    source, value = next(iter(candidates.items()), ("none", ""))
    present = tuple(name for name in AUTH_VARIABLES if environ.get(name))
    conflicts = [name for name, candidate in candidates.items() if value != candidate]
    for name in AUTH_VARIABLES[:4]:
        candidate = environ.get(name, "").strip()
        if candidate and value != candidate:
            conflicts.append(name)
    return Credential(value, source, present, tuple(conflicts))
