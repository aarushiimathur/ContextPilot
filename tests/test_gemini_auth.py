import json

import httpx
import pytest

from contextpilot.api.errors import ApiError
from contextpilot.providers.gemini import HOST, GeminiProvider
from contextpilot.providers.gemini_credentials import GEMINI_KEY, resolve_gemini_key


def test_streamlit_secret_precedes_environment_and_detects_conflicts():
    resolved = resolve_gemini_key({GEMINI_KEY: " explicit-test-key "}, environ={
        GEMINI_KEY: "stale-test-key", "GOOGLE_API_KEY": "other-test-key", "GOOGLE_APPLICATION_CREDENTIALS": "present",
    })
    assert resolved.value == "explicit-test-key"
    assert resolved.source == "Streamlit Secrets"
    assert set(resolved.conflicts) == {GEMINI_KEY, "GOOGLE_API_KEY"}
    assert "GOOGLE_APPLICATION_CREDENTIALS" in resolved.present_variables
    assert "test-key" not in repr(resolved)
    assert resolve_gemini_key({}, environ={GEMINI_KEY: " env-test-key "}).value == "env-test-key"
    assert not resolve_gemini_key({}, environ={"GOOGLE_API_KEY": "other-test-key"}).value


@pytest.mark.parametrize("key", ["", "<YOUR_GEMINI_API_KEY>", "[REDACTED]", "Bearer test-token", "ya29.synthetic",
                                "auth_tokens/synthetic"])
def test_bad_credentials_never_reach_transport(key):
    def request(_):
        pytest.fail("Invalid credentials reached the wire")

    provider = GeminiProvider("gemini-3.1-flash-lite", key, 10, transport=httpx.MockTransport(request))
    assert not provider.is_available()
    with pytest.raises(ApiError, match="Developer API key"):
        provider.generate("Synthetic")


def test_real_sdk_and_rest_send_only_explicit_key(monkeypatch):
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS",
                 "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE",
                 "GOOGLE_GEMINI_BASE_URL", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "true")
    seen = []

    def request(req):
        seen.append(req.method)
        assert req.url.host == HOST and req.url.path.startswith("/v1beta/")
        assert req.headers["x-goog-api-key"] == "explicit-test-key"
        assert "authorization" not in req.headers
        if req.method == "GET":
            return httpx.Response(200, json={"models": [
                {"name": "models/gemini-3.1-flash-lite", "supportedGenerationMethods": ["generateContent"]},
            ]})
        assert req.url.path.endswith("/gemini-3.1-flash-lite:generateContent")
        assert "Synthetic" in json.dumps(json.loads(req.content))
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "ACK"}], "role": "model"}}],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 1, "totalTokenCount": 13},
        })

    provider = GeminiProvider(" models/gemini-3.1-flash-lite ", " explicit-test-key ", 10,
                              transport=httpx.MockTransport(request))
    provider.rest_probe()
    provider.rest_probe(generate=True)
    assert provider.list_generation_models() == ["gemini-3.1-flash-lite"]
    result = provider.generate("Synthetic")
    assert result["answer"] == "ACK" and result["total_tokens"] == 13
    assert seen == ["GET", "POST", "GET", "POST"]


def test_transport_rejects_bearer_header_or_overridden_host():
    provider = GeminiProvider("gemini-3.1-flash-lite", "test-key", 10)
    for url, headers in [
        (f"https://{HOST}/v1beta/models", {"authorization": "Bearer synthetic", "x-goog-api-key": "test-key"}),
        ("https://example.invalid/v1beta/models", {"x-goog-api-key": "test-key"}),
    ]:
        with pytest.raises(ApiError, match="authentication guard"):
            provider._assert_api_key_request(httpx.Request("GET", url, headers=headers))


@pytest.mark.parametrize(("code", "reason", "expected"), [
    (400, "API_KEY_INVALID", "provider_authentication"),
    (401, "ACCESS_TOKEN_TYPE_UNSUPPORTED", "provider_authentication"),
    (403, "API_KEY_SERVICE_BLOCKED", "provider_permission"),
    (404, "NOT_FOUND", "provider_model_unavailable"),
    (429, "QUOTA_EXCEEDED", "provider_rate_limit"),
    (503, "UNAVAILABLE", "provider_service_unavailable"),
])
def test_google_errors_are_classified_and_redacted(code, reason, expected, caplog):
    transport = httpx.MockTransport(lambda _: httpx.Response(code, json={
        "error": {"code": code, "message": "private prompt and explicit-test-key",
                  "details": [{"reason": reason}]},
    }))
    provider = GeminiProvider("gemini-3.1-flash-lite", "explicit-test-key", 10, transport=transport)
    for request in (provider.rest_probe, lambda: provider.generate("private prompt")):
        with pytest.raises(ApiError) as raised:
            request()
        assert raised.value.code == expected
        assert raised.value.__suppress_context__ or request == provider.rest_probe
        assert "explicit-test-key" not in raised.value.message
    assert reason in caplog.text
    assert "explicit-test-key" not in caplog.text and "private prompt" not in caplog.text


def test_transport_timeout_is_sanitized():
    def request(req):
        raise httpx.ReadTimeout("private details", request=req)

    provider = GeminiProvider("gemini-3.1-flash-lite", "test-key", 10, transport=httpx.MockTransport(request))
    with pytest.raises(ApiError, match="timed out") as raised:
        provider.generate("Synthetic")
    assert raised.value.code == "provider_timeout"
