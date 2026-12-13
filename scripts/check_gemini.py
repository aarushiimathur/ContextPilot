"""List generation models for a server key and optionally send a synthetic test."""

import argparse
import os
from getpass import getpass

from contextpilot.api.config import DEFAULT_GEMINI_MODEL
from contextpilot.api.errors import ApiError
from contextpilot.providers.gemini import GeminiProvider


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--generate", action="store_true", help="Send one small synthetic Gemini request.")
    args = parser.parse_args()
    key = os.environ.get("CP_GEMINI_API_KEY") or getpass("Gemini API key (hidden): ")
    provider = GeminiProvider(args.model, key, timeout=20)
    try:
        models = provider.list_generation_models()
        print("Models supporting generateContent:")
        print("\n".join(models) or "(none)")
        if provider.model not in models:
            print("The selected model isn't listed for this key with generateContent support.")
            return 1
        if args.generate:
            result = provider.generate("Reply with ACK.", "This is a synthetic connectivity check.", max_output_tokens=128)
            print(f"generateContent succeeded for {result['model']}. "
                  f"Reported tokens: {result['input_tokens']} input, {result['output_tokens']} output.")
    except ApiError as error:
        print(f"{error.code}: {error.message}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
