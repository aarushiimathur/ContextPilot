import logging
import mimetypes
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import httpx
from google import genai
from google.genai import errors, types

from contextpilot.api.errors import ApiError
from contextpilot.providers.gemini_credentials import key_issue


HOST = "generativelanguage.googleapis.com"
ENDPOINT = f"https://{HOST}"
API_VERSION = "v1beta"
logger = logging.getLogger(__name__)
SAFE_STATUSES = {"UNAUTHENTICATED", "RESOURCE_EXHAUSTED", "PERMISSION_DENIED", "NOT_FOUND",
                 "UNAVAILABLE", "INVALID_ARGUMENT", "FAILED_PRECONDITION", "INTERNAL"}
SAFE_REASONS = {"ACCESS_TOKEN_TYPE_UNSUPPORTED", "API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_NOT_FOUND",
                "QUOTA_EXCEEDED", "RATE_LIMIT_EXCEEDED", "SERVICE_DISABLED", "API_KEY_SERVICE_BLOCKED",
                "API_KEY_HTTP_REFERRER_BLOCKED", "API_KEY_IP_ADDRESS_BLOCKED", "NOT_FOUND", "UNAVAILABLE"}


def safe_google_error(code, payload):
    body = payload.get("error", payload) if isinstance(payload, dict) else {}
    body = body if isinstance(body, dict) else {}
    status = body.get("status")
    status = status if isinstance(status, str) and status in SAFE_STATUSES else None
    details = body.get("details")
    reasons = {item.get("reason") for item in details if isinstance(item, dict)
               and isinstance(item.get("reason"), str)
               and item["reason"] in SAFE_REASONS} if isinstance(details, list) else set()
    logger.warning("Gemini Developer API response: HTTP %d status=%s reasons=%s", code, status, sorted(reasons))
    if "ACCESS_TOKEN_TYPE_UNSUPPORTED" in reasons:
        return ApiError(401, "provider_authentication", "Google rejected the credential type. Configure a Gemini Developer API key in server secrets.")
    if code == 401 or status == "UNAUTHENTICATED" or reasons & {"API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_NOT_FOUND"}:
        return ApiError(401, "provider_authentication", "Google rejected the Gemini API key. Check the server key.")
    if code == 429 or status == "RESOURCE_EXHAUSTED" or reasons & {"QUOTA_EXCEEDED", "RATE_LIMIT_EXCEEDED"}:
        return ApiError(429, "provider_rate_limit", "Gemini quota or rate limit exceeded. Try again later.")
    if code == 403 or status == "PERMISSION_DENIED" or reasons & {
        "SERVICE_DISABLED", "API_KEY_SERVICE_BLOCKED", "API_KEY_HTTP_REFERRER_BLOCKED", "API_KEY_IP_ADDRESS_BLOCKED",
    }:
        return ApiError(403, "provider_permission", "Gemini denied access. Check key restrictions and Google project permissions.")
    if code == 404 or status == "NOT_FOUND":
        return ApiError(404, "provider_model_unavailable", "Gemini model was not found for this API. Check the model against ListModels.")
    if code == 503 or status == "UNAVAILABLE":
        return ApiError(503, "provider_service_unavailable", "Gemini is temporarily unavailable. Try again later.")
    if code == 400 or status in {"INVALID_ARGUMENT", "FAILED_PRECONDITION"}:
        return ApiError(400, "provider_invalid_request", "Gemini rejected the request. Check the input, model and project eligibility.")
    return ApiError(502, "provider_error", "Gemini could not complete the request.")


class GeminiProvider:
    def __init__(self, model, key, timeout, *, client_factory=genai.Client, transport=None):
        self.model = model.strip().removeprefix("models/").strip()
        self.key = key.strip() if key else ""
        self.timeout = timeout
        self.client_factory = client_factory
        self.transport = transport

    def is_available(self):
        return key_issue(self.key) is None

    def _assert_api_key_request(self, request):
        if (request.url.scheme != "https" or request.url.host != HOST
            or request.url.port not in (None, 443) or not request.url.path.startswith(f"/{API_VERSION}/")
            or "authorization" in request.headers or request.headers.get("x-goog-api-key") != self.key
            or "key" in request.url.params or "access_token" in request.url.params):
            logger.error("Blocked unexpected Gemini endpoint or authentication headers.")
            raise ApiError(502, "provider_transport_configuration", "Gemini request was blocked by the server authentication guard.")

    @contextmanager
    def _http(self):
        if not self.is_available():
            raise ApiError(401, "provider_authentication", "Configure a Gemini Developer API key in server secrets.")
        try:
            with httpx.Client(trust_env=False, follow_redirects=False, timeout=self.timeout,
                              transport=self.transport, event_hooks={"request": [self._assert_api_key_request]}) as http:
                yield http
        except (httpx.TimeoutException, TimeoutError):
            raise ApiError(504, "provider_timeout", "Gemini timed out. Optimization is still available.") from None
        except errors.APIError as error:
            raise safe_google_error(error.code, error.details) from None
        except httpx.HTTPError:
            raise ApiError(502, "provider_network", "Could not connect to Gemini.") from None

    @contextmanager
    def _client(self):
        with self._http() as http, self.client_factory(
            vertexai=False, api_key=self.key,
            http_options=types.HttpOptions(base_url=ENDPOINT, api_version=API_VERSION,
                                           httpx_client=http, timeout=int(self.timeout * 1000),
                                           retry_options=types.HttpRetryOptions(attempts=1)),
        ) as sdk:
            yield sdk

    def list_generation_models(self):
        with self._client() as client:
            return sorted({model.name.removeprefix("models/") for model in client.models.list()
                           if model.name and "generateContent" in (model.supported_actions or [])})

    def rest_probe(self, *, generate=False):
        with self._http() as http:
            url = f"{ENDPOINT}/{API_VERSION}/models"
            headers = {"x-goog-api-key": self.key}
            if generate:
                response = http.post(f"{url}/{quote(self.model, safe='')}:generateContent", headers=headers, json={
                    "contents": [{"parts": [{"text": "Synthetic connectivity check. Reply with ACK."}]}],
                    "generationConfig": {"maxOutputTokens": 128},
                })
            else:
                response = http.get(url, headers=headers, params={"pageSize": 1})
            if not response.is_success:
                try:
                    payload = response.json()
                except ValueError:
                    payload = {}
                raise safe_google_error(response.status_code, payload)

    def generate(self, query, context="", image_paths=None, max_output_tokens=256):
        if not self.model:
            raise ApiError(400, "provider_invalid_request", "Gemini model is not configured.")
        parts = [types.Part.from_text(text=(
            "Answer using the evidence below. If it is insufficient, say so.\n"
            f"Question: {query}\n\nEvidence:\n{context}"
        ))]
        for path in image_paths or ():
            path = Path(path)
            parts.append(types.Part.from_bytes(data=path.read_bytes(),
                                              mime_type=mimetypes.guess_type(path.name)[0] or "image/png"))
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
