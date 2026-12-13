
import logging
import mimetypes
import time
from pathlib import Path

import httpx
from google import genai
from google.genai import errors, types

from contextpilot.api.errors import ApiError


logger = logging.getLogger(__name__)


class GeminiProvider:

    def __init__(
        self,
        model,
        key,
        timeout,
        *,
        client_factory=genai.Client
    ):
        self.model = model.strip().removeprefix("models/")
        self.key = key.strip() if key else ""
        self.timeout = timeout
        self.client_factory = client_factory

    def is_available(self):
        return bool(self.key)

    def generate(
        self,
        query,
        context="",
        image_paths=None,
        max_output_tokens=256
    ):

        if not self.key:
            raise ApiError(
                401,
                "provider_authentication",
                "Gemini API key is missing."
            )

        if not self.model:
            raise ApiError(
                400,
                "provider_invalid_request",
                "Gemini model is not configured."
            )

        # Build text context
        parts = [
            types.Part.from_text(
                text=(
                    "Answer using the evidence below. "
                    "If it is insufficient, say so.\n"
                    f"Question: {query}\n\n"
                    f"Evidence:\n{context}"
                )
            )
        ]

        # Add selected images for multimodal generation
        for path in image_paths or ():
            path = Path(path)

            parts.append(
                types.Part.from_bytes(
                    data=path.read_bytes(),
                    mime_type=(
                        mimetypes.guess_type(path.name)[0]
                        or "image/png"
                    )
                )
            )

        start = time.perf_counter()

        try:
            logger.info(
                "Gemini request started | model=%s | timeout=%s",
                self.model,
                self.timeout
            )

            with self.client_factory(
                vertexai=False,
                api_key=self.key,
                http_options=types.HttpOptions(
                    api_version="v1beta",
                    timeout=int(self.timeout * 1000),
                    retry_options=types.HttpRetryOptions(
                        attempts=1
                    ),
                ),
            ) as client:

                response = client.models.generate_content(
                    model=self.model,
                    contents=[
                        types.Content(
                            role="user",
                            parts=parts
                        )
                    ],
                    config=types.GenerateContentConfig(
                        max_output_tokens=max_output_tokens
                    ),
                )

        # Timeout errors
        except (httpx.TimeoutException, TimeoutError) as error:

            logger.error(
                "Gemini request timed out | model=%s",
                self.model
            )

            raise ApiError(
                504,
                "provider_timeout",
                "Gemini timed out. Optimization is still available."
            ) from error

        # Google Gemini API errors
        except errors.APIError as error:

            code = error.code
            status = getattr(error, "status", None)

            # Extract structured error reasons
            payload = getattr(error, "details", None)

            if not isinstance(payload, dict):
                payload = {}

            body = payload.get("error", payload)

            details = (
                body.get("details", [])
                if isinstance(body, dict)
                else []
            )

            reasons = {
                item["reason"]
                for item in details
                if isinstance(item, dict)
                and isinstance(item.get("reason"), str)
            } if isinstance(details, list) else set()

            # Safe logging: never log API keys or user context
            logger.error(
                "Gemini request failed | model=%s | "
                "code=%s | status=%s | reasons=%s",
                self.model,
                code,
                status,
                sorted(reasons)
            )

            # Authentication errors
            if (
                code == 401
                or status == "UNAUTHENTICATED"
                or reasons & {
                    "API_KEY_INVALID",
                    "API_KEY_EXPIRED",
                    "API_KEY_NOT_FOUND"
                }
            ):
                raise ApiError(
                    401,
                    "provider_authentication",
                    "Gemini API key authentication failed. "
                    "Check the API key in Streamlit Secrets."
                ) from error

            # Rate limits and quota
            if (
                code == 429
                or status == "RESOURCE_EXHAUSTED"
                or reasons & {
                    "QUOTA_EXCEEDED",
                    "RATE_LIMIT_EXCEEDED"
                }
            ):
                raise ApiError(
                    429,
                    "provider_rate_limit",
                    "Gemini quota or rate limit exceeded. "
                    "Try again later."
                ) from error

            # Permission errors
            if (
                code == 403
                or status == "PERMISSION_DENIED"
                or reasons & {
                    "SERVICE_DISABLED",
                    "API_KEY_SERVICE_BLOCKED",
                    "API_KEY_HTTP_REFERRER_BLOCKED",
                    "API_KEY_IP_ADDRESS_BLOCKED"
                }
            ):
                raise ApiError(
                    403,
                    "provider_permission",
                    "Gemini denied access. Check API key "
                    "restrictions and Google project permissions."
                ) from error

            # Model availability errors
            if code == 404 or status == "NOT_FOUND":

                raise ApiError(
                    404,
                    "provider_model_unavailable",
                    f"Gemini model '{self.model}' was not found. "
                    "Check the configured model and API access."
                ) from error

            # Temporary service errors
            if code == 503 or status == "UNAVAILABLE":

                raise ApiError(
                    503,
                    "provider_service_unavailable",
                    "Gemini service is temporarily unavailable. "
                    "Please try again later."
                ) from error

            # Invalid requests
            if (
                code == 400
                or status in {
                    "INVALID_ARGUMENT",
                    "FAILED_PRECONDITION"
                }
            ):
                raise ApiError(
                    400,
                    "provider_invalid_request",
                    "Gemini rejected the request. Check the "
                    "input format, model and project eligibility."
                ) from error

            # Other API errors
            raise ApiError(
                502,
                "provider_error",
                f"Gemini request failed with status code {code}."
            ) from error

        # Network errors
        except httpx.HTTPError as error:

            logger.error(
                "Gemini network error | model=%s | type=%s",
                self.model,
                type(error).__name__
            )

            raise ApiError(
                502,
                "provider_error",
                "Could not connect to Gemini."
            ) from error

        # Extract token usage
        usage = response.usage_metadata

        if not response.text:

            logger.warning(
                "Gemini returned an empty response | model=%s",
                self.model
            )

            raise ApiError(
                502,
                "provider_empty",
                "Gemini returned no answer for this request."
            )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        logger.info(
            "Gemini request successful | model=%s | latency_ms=%.2f",
            self.model,
            latency_ms
        )

        return {
            "answer": response.text,
            "model": self.model,
            "input_tokens": (
                usage.prompt_token_count if usage else None
            ),
            "output_tokens": (
                usage.candidates_token_count if usage else None
            ),
            "total_tokens": (
                usage.total_token_count if usage else None
            ),
            "latency_ms": latency_ms
        }

    def generate_optimized(
        self,
        query,
        result,
        max_output_tokens=256
    ):
        return self.generate(
            query,
            result.build_llm_context(),
            [
                image.path
                for image in result.selected_images
            ],
            max_output_tokens
        )
