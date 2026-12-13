"""In-process and HTTP clients for ContextPilot."""
import time
from pathlib import Path

from contextpilot.multimodal_schemas import MultimodalOptimizationRequest


class ContextPilotError(RuntimeError):
    def __init__(self, code, message, request_id=None):
        super().__init__(message)
        self.code = code
        self.request_id = request_id


class LocalClient:
    def __init__(self, engine=None, provider=None):
        self.engine = engine
        self.provider = provider

    def _engine(self):
        if self.engine is None:
            from contextpilot.core.multimodal_pipeline import MultimodalContextPilot

            self.engine = MultimodalContextPilot()
        return self.engine

    def optimize(self, request: MultimodalOptimizationRequest):
        return self._engine().optimize_with_trace(request)

    def _model(self):
        if self.provider is None:
            from contextpilot.providers.ollama_provider import OllamaProvider

            self.provider = OllamaProvider()
        if not self.provider.is_available():
            raise ContextPilotError("provider_unavailable", "The local language model is unavailable.")
        return self.provider

    def generate(self, request: MultimodalOptimizationRequest, max_output_tokens=256):
        result, trace = self.optimize(request)
        usage = self._model().generate_optimized(request.query, result, max_output_tokens)
        return {"result": result, "trace": trace, "generation": usage}

    def compare(self, request: MultimodalOptimizationRequest, max_output_tokens=256):
        from contextpilot.api.service import raw_context

        optimized = self.generate(request, max_output_tokens)
        context = raw_context(request)
        baseline = self._model().generate(
            request.query, context, [image.path for image in request.images], max_output_tokens,
        )
        return {
            "baseline": {"context_tokens": self._engine().counter.count(context), "generation": baseline},
            "optimized": optimized,
        }


class HTTPClient:
    def __init__(self, base_url="http://127.0.0.1:8000", *, timeout=300, client=None):
        import httpx

        self._httpx = httpx
        self.client = client if client is not None else httpx.Client(base_url=base_url, timeout=timeout)
        self.owns_client = client is None

    def close(self):
        if self.owns_client:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _call(self, method, path, **kwargs):
        try:
            response = self.client.request(method, path, **kwargs)
        except self._httpx.TimeoutException as error:
            raise ContextPilotError("timeout", "The API request timed out.") from error
        except self._httpx.RequestError as error:
            raise ContextPilotError("connection", "Could not reach the ContextPilot API.") from error
        if not response.is_success:
            try:
                data = response.json().get("error", {})
            except (ValueError, AttributeError):
                data = {}
            raise ContextPilotError(data.get("code", "http_error"),
                                    data.get("message", f"API returned HTTP {response.status_code}."),
                                    response.headers.get("x-request-id"))
        return response.json() if response.content else None

    @staticmethod
    def _body(payload):
        return payload.model_dump(mode="json", exclude_none=True) if hasattr(payload, "model_dump") else payload

    def upload(self, path):
        path = Path(path)
        with path.open("rb") as file:
            return self._call("POST", "/api/v1/upload", files={"file": (path.name, file)})

    def delete_upload(self, identifier):
        from uuid import UUID

        return self._call("DELETE", f"/api/v1/uploads/{UUID(str(identifier))}")

    def optimize(self, payload):
        return self._call("POST", "/api/v1/optimize", json=self._body(payload))

    def generate(self, payload):
        return self._call("POST", "/api/v1/generate", json=self._body(payload))

    def start_comparison(self, payload):
        return self._call("POST", "/api/v1/compare", json=self._body(payload))

    def job(self, identifier):
        from uuid import UUID

        return self._call("GET", f"/api/v1/jobs/{UUID(str(identifier))}")

    def cancel_job(self, identifier):
        from uuid import UUID

        return self._call("DELETE", f"/api/v1/jobs/{UUID(str(identifier))}")

    def compare(self, payload, *, wait_timeout=650, poll_interval=0.5):
        if wait_timeout <= 0 or poll_interval <= 0:
            raise ValueError("Polling and wait durations must be positive")
        job = self.start_comparison(payload)
        deadline = time.monotonic() + wait_timeout
        while time.monotonic() < deadline:
            job = self.job(job["id"])
            if job["state"] == "succeeded":
                return job["result"]
            if job["state"] in {"failed", "cancelled"}:
                error = job.get("error") or {"code": "cancelled", "message": "Comparison cancelled."}
                raise ContextPilotError(error["code"], error["message"])
            time.sleep(min(poll_interval, max(0, deadline - time.monotonic())))
        raise ContextPilotError("job_timeout", f"Comparison is still pending. Job ID {job['id']}.")
