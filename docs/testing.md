# Testing

```powershell
conda activate contextpilot
python -m pytest -q
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run build
```

The Python suite preserves the engine regressions and exercises the HTTP API, SDK, input validation, upload storage, bounded inference, jobs, and benchmark retrieval. Routine API tests inject encoder doubles and mocked generation. Engine tests use locally cached model artifacts where applicable.

## Browser integration

Start the backend and frontend, then run:

```powershell
npm.cmd --prefix frontend run test:e2e
$env:CONTEXTPILOT_E2E_LIVE = "1"
npm.cmd --prefix frontend run test:e2e
```

Playwright uses installed Microsoft Edge by default. Set `CONTEXTPILOT_E2E_BROWSER=chrome` to use installed Chrome, or configure another Playwright channel. `CONTEXTPILOT_E2E_URL` selects the frontend origin. The browser workflow attaches the included note, two image files, and CSV ledger, applies a Q1 filter, verifies the exact packed total, views the trace and analytics, and exports results. The live test separately generates an answer and runs a comparison job against Ollama. Browser failures retain screenshots and traces. The desktop browser and mobile viewport tests share the local API. CPU inference can take several minutes for the live test.

The document browser suite uses the active Python environment to generate synthetic PDFs and DOCX fixtures. Set `CONTEXTPILOT_E2E_PYTHON` to the Conda environment's Python executable when it is outside the browser runner's PATH. The suite verifies page references, Word table aggregation, and combined document, image, and CSV optimization. Set `CONTEXTPILOT_E2E_LIVE=1` to include document generation and comparison.

The existing benchmark corpus and measured reports are unchanged. The full held-out LLM benchmark is a separate, deliberately expensive evaluation.
