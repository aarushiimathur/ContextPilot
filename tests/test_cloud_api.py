import time
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from contextpilot.api.app import create_app
from contextpilot.api.config import Settings
from test_application import engine_factory, png


def cloud(tmp_path, **overrides):
    return Settings(_env_file=None, public_mode=True, storage_dir=tmp_path,
                    cors_origins=["https://web.example"], allowed_hosts=["testserver"],
                    **({"provider": "none"} | overrides))


def session():
    return {"X-ContextPilot-Session": str(uuid4())}


def test_cloud_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("PORT", "7860")
    assert cloud(tmp_path).port == 7860
    with pytest.raises(ValidationError):
        cloud(tmp_path, provider="ollama")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, provider="none", public_mode=True, cors_origins=["http://web.example"])


def test_cloud_session_owns_uploads_and_jobs(tmp_path):
    app = create_app(cloud(tmp_path), engine_factory=engine_factory)
    first, second = session(), session()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json()["text_model"] == "ready"
        preflight = client.options("/api/v1/upload", headers={
            "Origin": "https://web.example", "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-contextpilot-session",
        })
        assert preflight.headers["access-control-allow-origin"] == "https://web.example"
        upload = {"file": ("sample.png", png())}
        assert client.post("/api/v1/upload", files=upload).status_code == 401
        assert client.post("/api/v1/upload", files=upload, headers=first | {"Origin": "https://elsewhere.example"}).status_code == 403
        stored = client.post("/api/v1/upload", files=upload, headers=first).json()
        path = stored["content_url"]
        assert client.get(path, headers=second).status_code == 404
        assert client.get(path, headers=first).headers["cache-control"] == "no-store"
        assert client.delete(path.removesuffix("/content"), headers=second).status_code == 404
        payload = {"query": "Describe the image.", "uploads": [{"id": stored["id"]}]}
        for action in ["optimize", "compare"]:
            assert client.post(f"/api/v1/{action}", json=payload, headers=second).status_code == 404
        response = client.post("/api/v1/compare", json=payload, headers=first)
        assert response.status_code == 202
        job_path = f"/api/v1/jobs/{response.json()['id']}"
        assert client.get(job_path, headers=second).status_code == 404
        assert client.delete(job_path, headers=second).status_code == 404
        for _ in range(100):
            job = client.get(job_path, headers=first).json()
            if job["state"] not in {"queued", "running"}:
                break
            time.sleep(0.02)
        assert job["state"] == "succeeded", job
        app.state.service.uploads.items[UUID(stored["id"])].expires = time.monotonic() - 1
        assert client.get(path, headers=first).status_code == 404


def test_cloud_limits(tmp_path):
    app = create_app(cloud(tmp_path, client_requests_per_minute=2), engine_factory=engine_factory)
    with TestClient(app) as client:
        headers = session()
        payload = {"query": "Summarize.", "context": "Evidence.", "max_output_tokens": 513}
        assert client.post("/api/v1/optimize", json=payload, headers=headers).json()["error"]["code"] == "demo_limits"
        assert client.post("/api/v1/optimize", json=payload, headers=headers).status_code == 422
        limited = client.post("/api/v1/optimize", json=payload, headers=session())
        assert limited.status_code == 429
        assert limited.headers["retry-after"] == "60"


def test_gemini_missing_key_and_consent(tmp_path):
    code = "a-long-demo-code-for-tests"
    app = create_app(cloud(tmp_path, provider="gemini", demo_code=code), engine_factory=engine_factory)
    with TestClient(app) as client:
        headers = session()
        assert client.get("/api/v1/models").json()[0]["available"] is False
        payload = {"query": "What happened?", "context": "The project was approved."}
        assert client.post("/api/v1/optimize", json=payload, headers=headers).status_code == 200
        assert client.post("/api/v1/generate", json=payload, headers=headers).json()["error"]["code"] == "consent_required"
        payload["external_llm_consent"] = True
        assert client.post("/api/v1/compare", json=payload, headers=headers).json()["error"]["code"] == "demo_code_required"
        headers["X-ContextPilot-Demo-Code"] = code
        result = client.post("/api/v1/generate", json=payload, headers=headers).json()
        assert result["generation"]["error"]["code"] == "provider_unavailable"


def test_gemini_multimodal_and_safe_failure(tmp_path):
    from google.genai import errors
    from contextpilot.api.errors import ApiError
    from contextpilot.providers.gemini import GeminiProvider

    image = tmp_path / "sample.png"
    image.write_bytes(png())

    class Client:
        def __init__(self, **kwargs):
            self.models = self

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def generate_content(self, *, model, contents, config):
            assert model == "configured-model"
            assert "Revenue,USD" in contents[0].parts[0].text
            assert contents[0].parts[1].inline_data.mime_type == "image/png"
            assert config.max_output_tokens == 30
            return SimpleNamespace(text="Revenue is 30 USD.", usage_metadata=SimpleNamespace(
                prompt_token_count=101, candidates_token_count=10, total_token_count=111,
            ))

    provider = GeminiProvider("configured-model", "mock-key", 10, client_factory=Client)
    assert provider.generate("Sum?", "Revenue,USD", [image], 30)["input_tokens"] == 101

    class Limited(Client):
        def generate_content(self, **kwargs):
            raise errors.ClientError(429, {"error": {"message": "private diagnostics"}})

    provider.client_factory = Limited
    with pytest.raises(ApiError, match="rate limit") as failure:
        provider.generate("Sum?")
    assert "private diagnostics" not in failure.value.message


def test_gemini_lists_only_generation_models():
    from contextlib import nullcontext

    from contextpilot.providers.gemini import GeminiProvider

    client = SimpleNamespace(models=SimpleNamespace(list=lambda: iter([
        SimpleNamespace(name="models/gemini-3.1-flash-lite", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/embedding-only", supported_actions=["embedContent"]),
        SimpleNamespace(name="models/unknown", supported_actions=None),
        SimpleNamespace(name="models/another-model", supported_actions=["countTokens", "generateContent"]),
    ])))
    provider = GeminiProvider(" models/gemini-3.1-flash-lite ", "mock", 10,
                             client_factory=lambda **_: nullcontext(client))
    assert provider.model == "gemini-3.1-flash-lite"
    assert provider.list_generation_models() == ["another-model", "gemini-3.1-flash-lite"]


@pytest.mark.parametrize(("status_code", "status", "reason", "expected"), [
    (400, "INVALID_ARGUMENT", "API_KEY_INVALID", "provider_authentication"),
    (401, "UNAUTHENTICATED", None, "provider_authentication"),
    (403, "PERMISSION_DENIED", None, "provider_permission"),
    (403, "PERMISSION_DENIED", "QUOTA_EXCEEDED", "provider_rate_limit"),
    (404, "NOT_FOUND", None, "provider_model_unavailable"),
    (429, "RESOURCE_EXHAUSTED", None, "provider_rate_limit"),
    (503, "UNAVAILABLE", None, "provider_service_unavailable"),
    (400, "FAILED_PRECONDITION", None, "provider_request_invalid"),
])
def test_gemini_error_categories(status_code, status, reason, expected):
    from contextlib import nullcontext

    from google.genai import errors

    from contextpilot.api.errors import ApiError
    from contextpilot.providers.gemini import GeminiProvider

    def fail(*args, **kwargs):
        raise errors.ClientError(status_code, {"error": {
            "status": status, "message": "provider internals", "details": [{"reason": reason}],
        }})

    client = SimpleNamespace(models=SimpleNamespace(list=fail, generate_content=fail))
    provider = GeminiProvider("gemini-3.1-flash-lite", "mock", 10, client_factory=lambda **_: nullcontext(client))
    for check in (provider.list_generation_models, lambda: provider.generate("Test")):
        with pytest.raises(ApiError) as failure:
            check()
        assert failure.value.code == expected
        assert "provider internals" not in failure.value.message
        assert failure.value.__suppress_context__
