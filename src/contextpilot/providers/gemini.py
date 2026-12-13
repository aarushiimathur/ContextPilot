import mimetypes
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from google import genai
from google.genai import errors, types

from contextpilot.api.errors import ApiError


def provider_error(error):
    payload = error.details if isinstance(error.details, dict) else {}
    body = payload.get("error", payload)
    details = body.get("details") if isinstance(body, dict) else None
    reasons = {item.get("reason") for item in details if isinstance(item, dict)
               and isinstance(item.get("reason"), str)} if isinstance(details, list) else set()
    status = error.status
    if error.code == 401 or status == "UNAUTHENTICATED" or reasons & {
        "API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_NOT_FOUND",
    }:
        return ApiError(401, "provider_authentication", "Google rejected the Gemini API key. Check the server key in Streamlit Secrets.")
    if error.code == 429 or status == "RESOURCE_EXHAUSTED" or reasons & {"QUOTA_EXCEEDED", "RATE_LIMIT_EXCEEDED"}:
        return ApiError(429, "provider_rate_limit", "Gemini has reached a rate limit or project quota. Optimization is still available.")
    if error.code == 403 or status == "PERMISSION_DENIED" or reasons & {
        "SERVICE_DISABLED", "API_KEY_SERVICE_BLOCKED", "API_KEY_HTTP_REFERRER_BLOCKED",
        "API_KEY_IP_ADDRESS_BLOCKED",
    }:
        return ApiError(403, "provider_permission", "The Gemini API denied access. Check the project's API access and key restrictions.")
    if error.code == 404 or status == "NOT_FOUND":
        return ApiError(404, "provider_model_unavailable",
                        "The configured Gemini model was not found for this API. Check CP_GEMINI_MODEL against ListModels and generateContent support.")
    if error.code == 503 or status == "UNAVAILABLE":
        return ApiError(503, "provider_service_unavailable", "Gemini is temporarily unavailable. Try later or optimize without generation.")
    if error.code == 400 or status in {"INVALID_ARGUMENT", "FAILED_PRECONDITION"}:
        return ApiError(400, "provider_request_invalid", "Gemini rejected the request. Check the model, input format and project eligibility.")
    return ApiError(502, "provider_error", "Gemini could not complete the request.")


class GeminiProvider:
    def __init__(self, model, key, timeout, *, client_factory=genai.Client):
        self.model = model.strip().removeprefix("models/")
        self.key = key.strip()
        self.timeout = timeout
        self.client_factory = client_factory

    def is_available(self):
        return bool(self.key)

    @contextmanager
    def _client(self):
        if not self.key:
            raise ApiError(401, "provider_authentication", "Set the Gemini API key in server secrets.")
        try:
            with self.client_factory(
                vertexai=False, api_key=self.key, http_options=types.HttpOptions(
                    timeout=int(self.timeout * 1000), retry_options=types.HttpRetryOptions(attempts=1),
                ),
            ) as client:
                yield client
        except (httpx.TimeoutException, TimeoutError):
            raise ApiError(504, "provider_timeout", "Gemini timed out. Optimization is still available.") from None
        except errors.APIError as error:
            raise provider_error(error) from None
        except httpx.HTTPError:
            raise ApiError(502, "provider_error", "Gemini could not complete the request.") from None

    def list_generation_models(self):
        with self._client() as client:
            return sorted({model.name.removeprefix("models/") for model in client.models.list()
                           if model.name and "generateContent" in (model.supported_actions or [])})

    def generate(self, query, context="", image_paths=None, max_output_tokens=256):
        parts = [types.Part.from_text(text=f"Answer using the evidence below. If it is insufficient, say so.\n"
                                           f"Question: {query}\n\nEvidence:\n{context}")]
        for path in image_paths or ():
            path = Path(path)
            parts.append(types.Part.from_bytes(data=path.read_bytes(), mime_type=mimetypes.guess_type(path.name)[0] or "image/png"))
        start = time.perf_counter()
        with self._client() as client:
            response = client.models.generate_content(
                model=self.model, contents=[types.Content(role="user", parts=parts)],
                config=types.GenerateContentConfig(max_output_tokens=max_output_tokens),
            )
        usage = response.usage_metadata
        if not response.text:
            raise ApiError(502, "provider_empty", "Gemini returned no answer for this request.")
        return {"answer": response.text, "model": self.model,
                "input_tokens": usage.prompt_token_count if usage else None,
                "output_tokens": usage.candidates_token_count if usage else None,
                "total_tokens": usage.total_token_count if usage else None,
                "latency_ms": (time.perf_counter() - start) * 1000}

    def generate_optimized(self, query, result, max_output_tokens=256):
        return self.generate(query, result.build_llm_context(),
                             [image.path for image in result.selected_images], max_output_tokens)
