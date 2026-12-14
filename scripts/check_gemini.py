"""List generation models for a server key and optionally send a synthetic test."""

import argparse
import os
import sys
import tomllib
from getpass import getpass
from importlib.metadata import version
from pathlib import Path

from contextpilot.api.config import DEFAULT_GEMINI_MODEL
from contextpilot.api.errors import ApiError
from contextpilot.providers.gemini import API_VERSION, HOST, GeminiProvider
from contextpilot.providers.gemini_credentials import key_issue, resolve_gemini_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--secrets", type=Path, help="Optional local Streamlit TOML file.")
    parser.add_argument("--generate", action="store_true", help="Send one synthetic request per transport.")
    args = parser.parse_args()
    secrets = {}
    if args.secrets:
        try:
            with args.secrets.open("rb") as file:
                secrets = tomllib.load(file)
        except (OSError, ValueError):
            print("Could not read the Streamlit secrets TOML.")
            return 1
    credential = resolve_gemini_key(secrets)
    if not credential.value and not sys.stdin.isatty():
        print("Set CP_GEMINI_API_KEY or run in an interactive terminal for hidden entry.")
        return 1
    key = credential.value if credential.value else getpass("Gemini Developer API key (hidden): ").strip()
    source = credential.source if credential.value else "hidden terminal prompt"
    provider = GeminiProvider(args.model or str(secrets.get("CP_GEMINI_MODEL") or os.environ.get("CP_GEMINI_MODEL")
                                                or DEFAULT_GEMINI_MODEL),
                              key, timeout=20)
    print(f"Credential source: {source}. Validation: {key_issue(key) or 'accepted locally'}.")
    print("Other variables present:", ", ".join(credential.present_variables) or "(none)")
    print("Conflicting key variables ignored:", ", ".join(credential.conflicts) or "(none)")
    print(f"SDK: {version('google-genai')}. Endpoint: {HOST}/{API_VERSION}. Authentication: x-goog-api-key.")
    print(f"Model: {provider.model}")
    if not provider.is_available():
        return 1
    failed = False
    try:
        provider.rest_probe()
        print("REST ListModels probe succeeded.")
    except ApiError as error:
        print(f"REST ListModels: {error.code}: {error.message}")
        failed = True
    if args.generate:
        try:
            provider.rest_probe(generate=True)
            print("REST generateContent returned HTTP success.")
        except ApiError as error:
            print(f"REST generateContent: {error.code}: {error.message}")
            failed = True
    try:
        models = provider.list_generation_models()
        print("SDK ListModels succeeded. Models supporting generateContent:")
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
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
