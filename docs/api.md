# HTTP API

Run the backend from the repository root with `python -m contextpilot.api`. The defaults serve the API at `http://127.0.0.1:8000`. Swagger UI is at `/docs`, and the machine-readable contract is at `/openapi.json`.

| Method and path | Purpose |
| --- | --- |
| GET /health | Process health and whether its text encoder has loaded |
| GET /api/v1/models | Configured models, availability, vision capability and window |
| GET /api/v1/config | Public defaults and limits |
| POST /api/v1/upload | Multipart field `file`, returning an opaque upload ID and a preview |
| GET /api/v1/uploads/{id}/content | Original static image preview |
| GET /api/v1/uploads/{id}/images/{index} | Extracted document image preview by one-based index |
| DELETE /api/v1/uploads/{id} | Delete an idle upload |
| POST /api/v1/optimize | Optimize evidence without generating an answer |
| POST /api/v1/generate | Optimize, then generate with the configured provider |
| POST /api/v1/compare | Queue a raw-versus-optimized comparison |
| GET /api/v1/jobs/{id} | Read a comparison's state, progress, answer, or error |
| DELETE /api/v1/jobs/{id} | Request cancellation |
| GET /api/v1/benchmarks | List the allowlisted saved reports |
| GET /api/v1/benchmarks/{id} | Fetch JSON or use `?format=csv` for available CSV exports |

Upload from PowerShell using the actual cURL executable.

```powershell
curl.exe -F "file=@data/samples/application_ledger.csv" http://127.0.0.1:8000/api/v1/upload
```

Example optimization body with a returned upload ID and a deterministic aggregation plan.

```json
{
  "query": "What was the total Q1 2025 revenue?",
  "uploads": [{"id": "00000000-0000-0000-0000-000000000000", "table_id": "ledger"}],
  "table_queries": {
    "ledger": {
      "filters": [{"column": "date", "op": "quarter", "value": "2025 Q1"}],
      "aggregation": {"operation": "sum", "column": "revenue"}
    }
  },
  "options": {"strategy": "automatic", "token_budget": 128}
}
```

Replace the example UUID with the uploaded file's ID. Use `context` for pasted text, upload image references with optional captions, or supply inline `tables` in the engine's normalized schema. The HTTP API resolves files from its session upload store. Selected image previews refer to the original upload and byte statistics describe the selected output.

The response includes requested or selected strategy, original evidence, optimized evidence, trace, evidence warnings, and estimated context metrics. `generation` contains actual provider usage or a structured provider error. The optimize endpoint remains available if Ollama is offline. General API errors use an `error` object and `request_id`. A 429 response means inference, queue, or storage capacity is unavailable. A comparison's cancellation takes effect at the next stage boundary.

Supported uploads include UTF-8 TXT, Markdown, PNG, JPEG, WebP, CSV, XLSX, JSON arrays of flat records, PDF, and DOCX. Workbook formulas and animated images are rejected. Uploads and jobs expire according to server configuration.

PDF and Word uploads return `kind: "document"` with an extraction status, text preview, counts, PDF page count, warnings, and table previews. Use an extracted table's returned `table_id` as the key in `table_queries`. Include the parent upload ID once in `uploads`. Extracted document images and tables use the same optimization budgets as standalone uploads. Text chunks, image evidence, and table trace entries include original filenames and source locations. Deleting the original upload removes its extracted image previews.

The server verifies document signatures and archive structure. Malformed, encrypted, and empty documents return structured errors. File, page, content, and decompression limits return 413. Extraction timeouts return 422, and a busy document worker returns 429. The document limits and OCR toggle are exposed by `GET /api/v1/config`.
