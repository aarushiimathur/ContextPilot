import io
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook
from PIL import Image

from contextpilot.api.app import create_app
from contextpilot.api.config import Settings
from contextpilot.core.multimodal_pipeline import MultimodalContextPilot
from contextpilot.core.pipeline import ContextPilot
from contextpilot.multimodal_schemas import MultimodalOptimizationRequest
from contextpilot.providers.openai_compatible import OpenAICompatibleProvider
from contextpilot.sdk import ContextPilotError, HTTPClient, LocalClient
from test_multimodal_pipeline import MockImageEncoder, MockTextEncoder


def engine_factory(options, directory, profile, compressor):
    return MultimodalContextPilot(
        text_engine=ContextPilot(encoder=MockTextEncoder()), image_encoder=MockImageEncoder(),
        output_dir=directory, enable_ocr=False, model_profile=profile,
    )


class Provider:
    online = True

    def is_available(self):
        return self.online

    def generate(self, query, context, image_paths=None, max_output_tokens=256):
        assert query
        return {"answer": "Revenue is 10 USD.", "input_tokens": 120, "output_tokens": 9, "latency_ms": 5}

    def generate_optimized(self, query, result, max_output_tokens=256):
        return self.generate(query, result.build_llm_context(), max_output_tokens=max_output_tokens)


def settings(tmp_path, **overrides):
    return Settings(_env_file=None, storage_dir=tmp_path, allowed_hosts=["testserver"], **overrides)


@pytest.fixture
def application(tmp_path):
    provider = Provider()
    app = create_app(settings(tmp_path), engine_factory=engine_factory, provider_factory=lambda model: provider)
    with TestClient(app) as client:
        yield client, provider


def upload(client, filename, data, kind="application/octet-stream"):
    return client.post("/api/v1/upload", files={"file": (filename, data, kind)})


def png():
    output = io.BytesIO()
    Image.new("RGB", (300, 300), "white").save(output, format="PNG")
    return output.getvalue()


def wait(client, identifier, expected="succeeded"):
    for _ in range(120):
        job = client.get(f"/api/v1/jobs/{identifier}").json()
        if job["state"] not in {"queued", "running"}:
            assert job["state"] == expected, job
            return job
        time.sleep(0.02)
    pytest.fail("Comparison timed out")


def test_health_configuration_benchmark_and_schema(application):
    client, _ = application
    status = client.get("/health")
    assert status.json()["status"] == "ok"
    assert len(status.headers["x-request-id"]) == 32
    assert client.get("/api/v1/models").json()[0]["available"]
    assert "provider_key" not in client.get("/api/v1/config").json()
    assert "/api/v1/generate" in client.get("/openapi.json").json()["paths"]
    assert any(entry["id"] == "adaptive_fast" for entry in client.get("/api/v1/benchmarks").json())
    assert len(client.get("/api/v1/benchmarks/adaptive_fast").json()["rows"]) == 600
    assert len(client.get("/api/v1/benchmarks/adaptive_fast?format=csv").text.splitlines()) >= 601
    assert client.get("/api/v1/benchmarks/private").status_code == 404


def test_multimodal_upload_generate_and_comparison(application):
    client, _ = application
    notes = upload(client, "notes.md", b"The revenue uses cash basis accounting.").json()
    picture = upload(client, "revenue.png", png()).json()
    sheet = upload(client, "ledger.csv", b"date,revenue,currency\n2025-01-01,10.00,USD\n2025-04-01,2.00,USD\n").json()
    assert sheet["preview"]["rows"][0][1] == "10.00"
    assert client.get(picture["content_url"]).headers["content-type"] == "image/png"
    request = {
        "query": "What is the Q1 revenue in the ledger? Include the note and image.",
        "uploads": [{"id": notes["id"]}, {"id": picture["id"], "caption": "Revenue chart"}, {"id": sheet["id"]}],
        "table_queries": {"ledger": {"filters": [{"column": "date", "op": "quarter", "value": "2025 Q1"}],
                                      "aggregation": {"operation": "sum", "column": "revenue"}}},
    }
    optimized = client.post("/api/v1/optimize", json=request)
    assert optimized.status_code == 200, optimized.text
    data = optimized.json()
    assert not data["generation"]
    assert "cash basis" in data["result"]["optimized_context"]
    assert data["result"]["selected_tables"][0]["aggregated"]
    assert data["trace"]["tables"]["ledger"]["filters"][0]["value"] == "2025 Q1"
    assert "path" not in data["result"]["selected_images"][0]
    assert str(client.app.state.service.root) not in optimized.text
    generated = client.post("/api/v1/generate", json=request).json()
    assert generated["generation"]["input_tokens"] == 120
    response = client.post("/api/v1/compare", json=request)
    assert response.status_code == 202
    job = wait(client, response.json()["id"])
    assert job["result"]["baseline"]["generation"]["input_tokens"] == 120
    assert client.delete(f"/api/v1/uploads/{picture['id']}").status_code == 204
    assert client.get(picture["content_url"]).status_code == 404


def test_provider_outage_keeps_optimization_usable(application):
    client, provider = application
    provider.online = False
    request = {"query": "What is revenue?", "context": "Revenue is 10 USD."}
    assert client.post("/api/v1/optimize", json=request).status_code == 200
    generated = client.post("/api/v1/generate", json=request).json()
    assert generated["generation"]["error"]["code"] == "provider_unavailable"
    assert "10 USD" in generated["result"]["optimized_context"]


@pytest.mark.parametrize(("name", "content", "status"), [
    ("payload.svg", b"<svg></svg>", 415), ("broken.png", b"not an image", 422),
    ("records.json", b'{"x":0}', 422), ("wrong.txt", b"\x00", 422),
    ("wrong.jpg", b"\x00", 422), ("empty.csv", b"", 422),
])
def test_invalid_files_are_rejected(application, name, content, status):
    client, _ = application
    assert upload(client, name, content).status_code == status


def test_filename_and_upload_references_are_isolated(application, tmp_path):
    client, _ = application
    response = upload(client, "../../outside.txt", b"Evidence")
    assert response.status_code == 201
    assert response.json()["filename"] == "outside.txt"
    assert not (tmp_path / "outside.txt").exists()
    assert client.post("/api/v1/optimize", json={"query": "Find it", "images": [{"path": "private.txt"}]}).status_code == 422
    assert client.post("/api/v1/optimize", json={"query": "Find it", "uploads": [{"id": "../outside.txt"}]}).status_code == 422
    assert client.get("/api/v1/config", headers={"host": "unknown.invalid"}).status_code == 400
    assert client.post("/api/v1/optimize", json={"query": "Find it", "context": "Evidence"},
                       headers={"origin": "https://unknown.invalid"}).status_code == 403


def test_request_byte_limits(tmp_path):
    app = create_app(settings(tmp_path, body_limit=750, upload_limit=100))
    with TestClient(app) as client:
        assert upload(client, "large.txt", b"a" * 101).status_code == 413
        assert client.post("/api/v1/optimize", content=b"x" * 751).status_code == 413
        assert client.post("/api/v1/optimize", content=iter([b"x" * 500, b"x" * 300])).status_code == 413


def test_tabular_upload_complexity_limits(application):
    client, _ = application
    payload = ",".join(f"field{i}" for i in range(101)).encode()
    assert upload(client, "wide.csv", payload).status_code == 422
    assert upload(client, "long.csv", b"field\n" + b"1\n" * 20_001).status_code == 422


def test_uploads_valid_json_and_excel(application):
    client, _ = application
    workbook = Workbook()
    workbook.active.append(["revenue", "currency"])
    workbook.active.append([10.5, "USD"])
    buffer = io.BytesIO()
    workbook.save(buffer)
    for filename, contents in (
        ("records.json", b'[{"revenue":10.50,"currency":"USD"}]'),
        ("records.xlsx", buffer.getvalue()),
    ):
        response = upload(client, filename, contents)
        assert response.status_code == 201
        assert response.json()["preview"]["row_count"] == 1


def test_expired_upload_is_removed_only_after_lease(application):
    from uuid import UUID

    client, _ = application
    stored = upload(client, "preview.png", png()).json()
    identifier = UUID(stored["id"])
    store = client.app.state.service.uploads
    with store.borrow([identifier]) as items:
        item = items[0]
        item.expires = 0
        store.cleanup()
        assert item.path.exists()
        assert client.delete(f"/api/v1/uploads/{identifier}").status_code == 409
    store.cleanup()
    assert not item.path.exists()
    assert client.get(stored["content_url"]).status_code == 404


def test_inference_concurrency_limit(tmp_path):
    entered = Event()
    release = Event()

    def blocking_factory(*args):
        entered.set()
        assert release.wait(10)
        return engine_factory(*args)

    request = {"query": "What is revenue?", "context": "Revenue is 10 USD."}
    app = create_app(settings(tmp_path), engine_factory=blocking_factory)
    with TestClient(app) as client, ThreadPoolExecutor() as executor:
        first = executor.submit(client.post, "/api/v1/optimize", json=request)
        assert entered.wait(10)
        try:
            concurrent = client.post("/api/v1/optimize", json=request)
            assert concurrent.status_code == 429
        finally:
            release.set()
        assert first.result().status_code == 200


def test_job_cancellation_and_queue_capacity(tmp_path):
    entered = Event()
    release = Event()

    def blocking_factory(*args):
        entered.set()
        assert release.wait(10)
        return engine_factory(*args)

    app = create_app(settings(tmp_path, max_jobs=1), engine_factory=blocking_factory)
    payload = {"query": "What is revenue?", "context": "Revenue is 10 USD."}
    with TestClient(app) as client:
        response = client.post("/api/v1/compare", json=payload)
        assert entered.wait(10)
        try:
            assert client.post("/api/v1/compare", json=payload).status_code == 429
            assert client.delete(f"/api/v1/jobs/{response.json()['id']}").status_code == 200
        finally:
            release.set()
        wait(client, response.json()["id"], expected="cancelled")


def test_sdk_local_and_http(application, tmp_path):
    client, provider = application
    path = tmp_path / "sdk-notes.txt"
    path.write_text("Revenue is 10 USD.", encoding="utf-8")
    with HTTPClient(client=client) as sdk:
        stored = sdk.upload(path)
        payload = {"query": "What is revenue?", "uploads": [{"id": stored["id"]}], "options": {"strategy": "fixed"}}
        assert sdk.optimize(payload)["strategy"] == "fixed"
        assert sdk.generate(payload)["generation"]["output_tokens"] == 9
        assert sdk.compare(payload, poll_interval=.02)["baseline"]["generation"]["input_tokens"] == 120
        sdk.delete_upload(stored["id"])
        with pytest.raises(ContextPilotError, match="missing or expired"):
            sdk.optimize(payload)
    local = LocalClient(engine_factory(None, tmp_path / "output", None, None), provider)
    request = MultimodalOptimizationRequest(query="What is revenue?", context="Revenue is 10 USD.")
    assert "10 USD" in local.optimize(request)[0].optimized_context
    assert local.compare(request)["optimized"]["generation"]["input_tokens"] == 120


def test_internal_errors_are_sanitized(tmp_path, caplog):
    def fail(*args):
        raise RuntimeError("private prompt and path")

    app = create_app(settings(tmp_path), engine_factory=fail)
    with TestClient(app) as client:
        response = client.post("/api/v1/optimize", json={"query": "What is revenue?", "context": "private prompt and path"})
    assert response.status_code == 500
    assert "private prompt and path" not in response.text
    assert "private prompt and path" not in caplog.text
    assert response.json()["request_id"] == response.headers["x-request-id"]


def test_openai_compatible_provider_contract(monkeypatch):
    class Response:
        status_code = 200
        ok = True

        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"id": "local-model"}], "choices": [{"message": {"content": "10 USD"}}],
                    "usage": {"prompt_tokens": 78, "completion_tokens": 5}}

    def post(url, *, headers, json, timeout, allow_redirects):
        assert url == "http://localhost:9000/v1/chat/completions"
        assert headers["Authorization"] == "Bearer example-test-value"
        assert "untrusted data" in json["messages"][0]["content"]
        assert timeout == 4
        assert not allow_redirects
        return Response()

    monkeypatch.setattr("requests.get", lambda *args, **kwargs: Response())
    monkeypatch.setattr("requests.post", post)
    provider = OpenAICompatibleProvider("http://localhost:9000/v1", "local-model", api_key="example-test-value", timeout=4)
    assert provider.is_available()
    assert provider.generate("What total?", "Total 10 USD")["input_tokens"] == 78
