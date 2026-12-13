# ContextPilot

ContextPilot reduces the text, images, and tables sent to an LLM. It ranks context against the query, preserves source references, and evaluates supported table calculations before packing context.

## ContextPilot application

The local dashboard provides upload previews, optimize-only and generation workflows, raw-versus-optimized comparison jobs, an evidence explorer, analytics, and the saved synthetic benchmark reports. The FastAPI backend and installable Python SDK reuse the same optimization engine.

Attach PDF or DOCX files alongside other evidence. The preview reports extracted text blocks, images, and tables, with page counts for PDFs and warnings for unsupported elements. Open an extracted table to configure an explicit aggregate or filter. The explorer shows where retained and removed evidence came from.

```powershell
conda activate contextpilot
python -m pip install -e ".[app,ml,tables,dev]"
npm.cmd --prefix frontend ci
powershell -NoProfile -File scripts/dev.ps1
```

Open the [dashboard](http://127.0.0.1:5173), [Swagger UI](http://127.0.0.1:8000/docs), or [API health endpoint](http://127.0.0.1:8000/health). Local Ollama with `gemma3:4b` enables answer generation and comparisons. Context optimization remains available without Ollama. Set server defaults in `.env` using `.env.example` as a reference.

Streamlit is the global deployment interface. It runs the same optimizer in one Python process and supports local Ollama, optional consented Gemini, and optimization without an LLM. See [Streamlit startup and deployment](docs/streamlit-deployment.md).

The `app` extra installs PyMuPDF and python-docx. Scanned PDFs use the installed Tesseract executable when available. Document extraction runs locally and honors configurable file, page, image, content, archive, and time limits. PDFs with usable native text bypass OCR. Uncertain tables fall back to available text with a warning.

| Location | Purpose |
| --- | --- |
| `src/contextpilot/core/` | Fixed and adaptive optimization |
| `src/contextpilot/api/` | FastAPI, upload store, model pool, and comparison jobs |
| `src/contextpilot/providers/` | Ollama and optional OpenAI-compatible providers |
| `src/contextpilot/sdk.py` | Local and HTTP developer clients |
| `frontend/` | React dashboard, component tests, and browser tests |
| `data/samples/` | Example text, images, ledger, and synthetic case manifest |
| `benchmarks/` | Benchmark runners and saved reports |
| `tests/` | Python regressions and application tests |
| `scripts/`, `compose.yaml` | Native startup and container deployment |

See the [HTTP API](docs/api.md), [Python SDK](docs/sdk.md), [deployment guide](docs/deployment.md), [testing guide](docs/testing.md), and [benchmark methodology](docs/benchmarks.md). The application is designed for trusted local access. Prompt handling treats evidence as untrusted data, and a language model can still follow misleading content. The benchmark reports describe synthetic data.

## Adaptive optimization

Set `strategy="automatic"` on a `MultimodalOptimizationRequest` to select among conservative, balanced, and aggressive profiles. Choose a profile explicitly to compare it on the same input. The default `fixed` profile reproduces the Phase 3 pipeline. Use `required_modalities` and `required_sources` to identify essential evidence. Source identifiers are text chunk IDs, image IDs, table IDs, or table row references such as `ledger:3`.

```bat
conda activate contextpilot
python demo_adaptive.py
python demo_adaptive.py --llm
python demo_adaptive.py --strategy conservative --table-only
python -m pytest -q
```

The adaptive trace records query intents, threshold choices, modality weights, source selection, evidence validation, estimated model budget, and any conservative retry. Supply a `ModelCapabilities` profile to match the local model. The profile controls the estimated prompt window, output reserve, visual token allowance, and image limits. Ollama reports actual input and output usage when called.

Optional photo resampling requires `AdaptiveOptions(image_max_edge=...)` and a source-declared photo. OCR or an explicit text-free declaration is required before choosing a smaller representation. Charts and documents stay at their original resolution. Local sentence extraction requires `text_compression="local"` and an explicit compressor callback. The default uses non-generative compression.

## Adaptive benchmark

The [case manifest](data/samples/adaptive_cases.json) contains 60 synthetic cases across finance, technology, education, healthcare operations, and environmental science. There are 22 development cases, including live smoke cases, and 38 held-out evaluation cases. The fast run covers five pipeline variants and five adaptive ablations. The full run uses local Ollama and evaluates answers with an explicit answer-group rubric.

```bat
python -m benchmarks.adaptive_benchmark --mode fast
python -m benchmarks.adaptive_benchmark --mode full --case-id finance-three_modalities --case-id environment-aggregation --variant fixed --variant adaptive --output benchmarks/results/adaptive_smoke
python -m benchmarks.adaptive_benchmark --mode full --split evaluation --output benchmarks/results/adaptive_full
```

Use a new output prefix for a fresh run. To continue an interrupted run, repeat the same options and add `--resume`. Add `--retry-failures` to retry failed rows when resuming. Use `--case-count` for a seeded sample, repeat `--case-id` to select exact cases, and repeat `--variant` to select modes or ablations. JSON is the authoritative checkpoint, and CSV updates alongside it. The complete live evaluation can take hours on a CPU. The repository includes the [fast results](benchmarks/results/adaptive_fast.json) and [local smoke results](benchmarks/results/adaptive_smoke.json).

## Run on Windows

From the repository root in an Anaconda Prompt with the existing Python 3.11 environment:

```bat
conda activate contextpilot
python -m pip install -e ".[dev,ml,tables]"
python -m pytest -q
python demo.py
python demo_tables.py
python demo_tables.py --table-only
python -m benchmarks.structured_benchmark
```

The models and tokenizer need a one-time download if they are absent from the local cache. For local answer generation, start Ollama and install `gemma3:4b` with `ollama pull gemma3:4b` if needed. Then run `python demo_tables.py --llm` or `python -m benchmarks.structured_benchmark --llm`. The demo uses image captions and runs with OCR disabled. Existing image optimization supports Tesseract OCR when enabled and installed.

The benchmark writes `benchmarks/results/structured.json`. It compares raw context, text optimization, text-image optimization, and full multimodal optimization on the same supplied evidence. In earlier optimization modes, modalities outside the mode pass through unchanged. The table-only case compares raw and full. Use `--output` to save a separate run. The report includes warmed median preparation time and, with `--llm`, actual Ollama prompt tokens and generation latency.

## Optimize tables

```python
from contextpilot.core.multimodal_pipeline import MultimodalContextPilot
from contextpilot.multimodal_schemas import MultimodalOptimizationRequest
from contextpilot.preprocessing.table_loader import load_table
from contextpilot.table_schemas import TableAggregation, TableFilter, TableQuery

ledger = load_table(
    "ledger.csv",
    identity_columns=("transaction_id",),
    metadata={"revenue": {"unit": "USD"}},
)
request = MultimodalOptimizationRequest(
    query="What was the Q1 2025 total revenue?",
    tables=[ledger],
    table_queries={
        ledger.table_id: TableQuery(
            filters=[TableFilter(column="date", op="quarter", value="2025 Q1")],
            aggregation=TableAggregation(operation="sum", column="revenue"),
        ),
    },
    token_budget=128,
)
result = MultimodalContextPilot(enable_ocr=False).optimize(request)
print(result.build_llm_context())
```

`load_table` reads UTF-8 CSV, JSON arrays of flat records, and XLSX/XLSM sheets. Use `from_records`, `from_dataframe`, `from_rows`, or `from_cursor` for in-memory and DB-API query results. For caller-supplied cursor or DataFrame data, pass `source` and optionally `row_ids` to record provenance. Supply identity columns only when their values identify unique transactions. Declare roles or units through `metadata` when they cannot be inferred from headers.

For simple queries, use forms such as `sum revenue by region where currency = USD`, `count rows in 2025 Q1`, or `percent change of revenue by quarter from Q1 to Q2`. Use explicit `TableQuery` plans when wording, time windows, filters, or grouping could be ambiguous. Explicit filters combine with AND. Comparisons calculate a sum for each named group, followed by an absolute or percentage change.

Use `OllamaProvider().generate_optimized(request.query, result)` to send optimized text, tables, and image paths together. `result.estimated_context_tokens` counts that textual context with the reference tokenizer. Ollama reports actual prompt tokens separately in `input_tokens`.

See [architecture](docs/architecture.md) for numerical, serialization, and budget behavior.
