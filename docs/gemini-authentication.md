# Gemini authentication and verification

The supplied Cloud log reports HTTP 401, `UNAUTHENTICATED`, with Google reason `ACCESS_TOKEN_TYPE_UNSUPPORTED`. This is a credential-type rejection. The log does not contain a wire capture or identify whether the credential entered in Streamlit, the HTTP transport, or Google's project configuration caused it.

The Streamlit loader reads `CP_GEMINI_API_KEY` directly from Streamlit Secrets first and uses the app-specific environment variable only when the secret is absent or blank. A nonblank placeholder or token in Secrets fails validation even when another key is present. The app records the credential source, validation result, and names of conflicting variables in private server logs. FastAPI continues to use `CONTEXTPILOT_PROVIDER_KEY`. The app ignores Google and legacy key aliases. Provider clients are created per operation, while the Streamlit cache holds the model pool and quota state.

The Google SDK's Developer path uses `x-goog-api-key` for an explicit nonempty key. The SDK's Vertex flag and API version select the backend and API version. Neither verifies the final wire headers or isolates HTTPX from environment proxy settings. ContextPilot supplies a certificate-verified HTTPX client with environment proxies and redirects disabled, fixes the endpoint to `https://generativelanguage.googleapis.com/v1beta`, and checks the final request for the selected key header and absence of OAuth authorization. Environments that require an outbound proxy need a direct route to Google for this client.

## Local verification in Anaconda Prompt

```bat
conda activate contextpilot
python -m pip install -e ".[app,cloud,streamlit,ml,tables,dev]"
python scripts/check_gemini.py --model gemini-3.1-flash-lite --generate
python -m pytest -q tests/test_gemini_auth.py tests/test_cloud_api.py tests/test_streamlit_app.py
python -m pytest -q
```

The diagnostic prompts for the key without echo if the app-specific environment variable is absent. You can also point it at a local, ignored Secrets file with `--secrets .streamlit/secrets.toml`. It compares the direct REST ListModels request with the SDK ListModels request and checks the selected model for `generateContent`. With `--generate`, it sends one synthetic prompt per transport. It reports status and available usage metadata without printing keys, headers, provider error bodies, or prompts.

## Streamlit Cloud

Save the following in App settings → Secrets. Use a genuine Gemini Developer API key from the intended free-tier project.

```toml
CP_STREAMLIT_LOCAL = false
CP_STREAMLIT_PUBLIC_OPTIMIZATION = true
CP_STREAMLIT_PUBLIC_GEMINI = true
CP_GEMINI_API_KEY = "<YOUR_GEMINI_DEVELOPER_API_KEY>"
CP_GEMINI_MODEL = "gemini-3.1-flash-lite"
```

After approval, review and publish only the fix files:

```bat
git add -- .env.example .streamlit/secrets.example.toml docs/gemini-authentication.md scripts/check_gemini.py src/contextpilot/api/config.py src/contextpilot/providers/gemini.py src/contextpilot/providers/gemini_credentials.py src/contextpilot/streamlit_ui/app.py tests/test_gemini_auth.py tests/test_streamlit_app.py
git diff --cached --check
git diff --cached --name-only
git commit -m "Isolate Gemini Developer API authentication"
git fetch origin main
git push origin HEAD:main
```

In Community Cloud verify branch `main`, file `streamlit_app.py`, and Python 3.11. After the update loads, open Query Playground, use **Load sample**, consent to the synthetic evidence, and run **Optimize & generate**. Run **Compare baseline** in a fresh browser session or after the rolling minute. Verify that both answers and their usage appear in Analytics Dashboard. Cloud resolution requires a successful live response with the deployed credential.
