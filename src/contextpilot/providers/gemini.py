import mimetypes
import time
from pathlib import Path

import httpx
from google import genai
from google.genai import errors, types

from contextpilot.api.errors import ApiError


class GeminiProvider:
    def __init__(self, model, key, timeout, *, client_factory=genai.Client):
        self.model = model
        self.key = key
        self.timeout = timeout
        self.client_factory = client_factory

    def is_available(self):
        return bool(self.key)

    def generate(self, query, context="", image_paths=None, max_output_tokens=256):
        parts = [types.Part.from_text(text=f"Answer using the evidence below. If it is insufficient, say so.\n"
                                           f"Question: {query}\n\nEvidence:\n{context}")]
        for path in image_paths or ():
            path = Path(path)
            parts.append(types.Part.from_bytes(data=path.read_bytes(), mime_type=mimetypes.guess_type(path.name)[0] or "image/png"))
        start = time.perf_counter()
        try:
            with self.client_factory(
                api_key=self.key, http_options=types.HttpOptions(
                    timeout=int(self.timeout * 1000), retry_options=types.HttpRetryOptions(attempts=1),
                ),
            ) as client:
                response = client.models.generate_content(
                    model=self.model, contents=[types.Content(role="user", parts=parts)],
                    config=types.GenerateContentConfig(max_output_tokens=max_output_tokens),
                )
        except (httpx.TimeoutException, TimeoutError) as error:
            raise ApiError(504, "provider_timeout", "Gemini timed out. Optimization is still available.") from error
        except errors.APIError as error:
            if error.code == 429:
                raise ApiError(429, "provider_rate_limit", "Gemini has reached its rate limit. Try again later.") from error
            if error.code in {401, 403, 404, 503}:
                raise ApiError(503, "provider_unavailable", "The configured Gemini model is unavailable.") from error
            raise ApiError(502, "provider_error", "Gemini could not complete generation.") from error
        except httpx.HTTPError as error:
            raise ApiError(502, "provider_error", "Gemini could not complete generation.") from error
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
