# ContextPilot

**Adaptive multimodal context optimization for LLM applications**

ContextPilot is a Python-based middleware engine that selects, compresses and organizes query-relevant evidence before passing it to a language model. It supports text, images, structured tables and extracted document content.

## Problem statement

LLM applications often send entire documents, redundant text, images and tables to a model even when only a small portion is relevant. This consumes context-window capacity, increases inference overhead and can obscure useful evidence. Simple truncation can also remove important numerical or cross-modal information.

## Proposed idea

Introduce a query-aware optimization layer between the application and the LLM. Instead of modifying or retraining the LLM, ContextPilot ranks evidence, removes redundancy, compresses content and packs the selected material within configurable budgets. Adaptive strategies protect evidence for complex, ambiguous and numerical queries. The goal is to reduce context consumption while preserving the information needed to answer the query.

## Features

- Text segmentation, semantic relevance scoring and duplicate removal.
- Image relevance through captions, metadata and optional OCR; MobileNetV2 features for visual deduplication.
- Table filtering, projection, compact serialization and deterministic aggregation.
- Query-aware late fusion, adaptive thresholds and evidence validation with conservative fallback.
- Token, image-count and image-byte budgets.
- Local and HTTP Python SDKs, FastAPI service, React dashboard and Streamlit interface.
- Ollama, Gemini and OpenAI-compatible provider integrations; optimization can be evaluated separately from generation.

## Workflow

```mermaid
flowchart LR
    A[Query and multimodal context] --> B[ContextPilot engine]
    B --> C[Relevant compact evidence]
    C --> D[LLM provider]
    D --> E[Answer]
    B --> F[Metrics and decision trace]
```

## Technology stack

| Layer | Technology |
| --- | --- |
| Core | Python 3.11, Pydantic, NumPy |
| Text | Sentence Transformers, multi-qa-distilbert-cos-v1 |
| Vision | PyTorch, torchvision, MobileNetV2, Pillow, optional Tesseract OCR |
| Tables and documents | pandas, openpyxl, PyMuPDF, python-docx |
| Tokenization | tiktoken |
| Application | FastAPI, Uvicorn, React, TypeScript, Vite, Streamlit |
| Generation | Ollama (default gemma3:4b), Gemini, OpenAI-compatible endpoints |
| Testing | pytest, Vitest, Playwright |

## Quick start (Windows)

From the repository root in Anaconda Prompt:

```cmd
conda create -n contextpilot python=3.11 -y
conda activate contextpilot
python -m pip install -e ".[ml,tables,app,cloud,streamlit,dev]"
copy .env.example .env
```

For local generation, install and start Ollama, then run:

```cmd
ollama pull gemma3:4b
```

Start the API in one terminal:

```cmd
python -m contextpilot.api
```

Start the React dashboard in a second terminal (Node.js and npm required):

```cmd
cd frontend
npm ci
npm run dev
```

Open http://127.0.0.1:5173 for the dashboard or http://127.0.0.1:8000/docs for the API reference.

Alternatively, from the repository root:

```cmd
streamlit run streamlit_app.py
```

The first encoder run may download pretrained weights. OCR requires a separately installed Tesseract executable. Configure provider credentials locally if using a hosted model; never commit `.env` or real secrets. Installation commands are provided from the package configuration, not a fresh installation test.

## Repository guide

### Core package (`src/contextpilot/`)

| File | Responsibility |
| --- | --- |
| `sdk.py` | LocalClient and HTTPClient interfaces |
| `schemas.py` | Text optimization schemas |
| `multimodal_schemas.py` | Multimodal request and result schemas |
| `table_schemas.py` | Structured table schemas |
| `core/adaptive.py` | Query intent, strategy selection and adaptive thresholds |
| `core/pipeline.py` | Text-only optimization pipeline |
| `core/multimodal_pipeline.py` | Multimodal optimization, fusion, packing and evidence fallback |
| `encoders/base.py` | Encoder interface |
| `encoders/text_encoder.py` | Normalized DistilBERT sentence embeddings |
| `encoders/image_encoder.py` | Pretrained MobileNetV2 visual embeddings |
| `fusion/late_fusion.py` | Combines and ranks modality-specific scores |
| `optimization/compressor.py` | Text compression |
| `optimization/exact_dedup.py` | Exact text duplicate removal |
| `optimization/semantic_dedup.py` | Semantic text duplicate removal |
| `optimization/image_compressor.py` | Image size compression |
| `optimization/image_exact_dedup.py` | Exact image duplicate removal |
| `optimization/image_semantic_dedup.py` | Visual similarity duplicate removal |
| `optimization/table_compressor.py` | Compact table representations |
| `optimization/table_query.py` | Table query inference and operations |
| `optimization/evidence.py` | Evidence validation |
| `preprocessing/chunk.py` | Text chunk representation |
| `preprocessing/segmenter.py` | Text segmentation |
| `preprocessing/documents.py` | PDF and DOCX extraction |
| `preprocessing/ocr.py` | Optional OCR wrapper |
| `preprocessing/image_processor.py` | Image preprocessing |
| `preprocessing/table_loader.py` | Structured table loading |
| `scoring/relevance.py` | Text relevance scoring |
| `scoring/scored_chunk.py` | Scored text representation |
| `scoring/image_relevance.py` | Image description relevance |
| `scoring/table_relevance.py` | Table evidence selection |
| `tokenization/counter.py` | Token counting |
| `tokenization/budget.py` | Text budget management |
| `tokenization/multimodal_budget.py` | Multimodal evidence packing |
| `providers/base.py` | Provider interface |
| `providers/ollama_provider.py` | Local Ollama generation |
| `providers/gemini.py` | Gemini integration |
| `providers/openai_compatible.py` | Compatible endpoint integration |
| `api/__main__.py` | API server entry point |
| `api/app.py` | FastAPI routes and middleware |
| `api/config.py` | Runtime settings |
| `api/errors.py` | API error handling |
| `api/healthcheck.py` | Service health checks |
| `api/jobs.py` | Comparison job management |
| `api/public.py` | Public-mode safeguards |
| `api/schemas.py` | API request and response models |
| `api/service.py` | Optimization and generation orchestration |
| `api/uploads.py` | Upload handling |
| `streamlit_ui/app.py` | Streamlit application orchestration |
| `streamlit_ui/views.py` | Display views |
| `streamlit_ui/runtime.py` | Runtime setup |
| `streamlit_ui/public_gemini.py` | Public Gemini integration |
| `streamlit_ui/playground.py` | Interactive optimization playground |

Package `__init__.py` files initialize packages and expose public imports where defined.

### Applications, benchmarks and project files

| File or folder | Responsibility |
| --- | --- |
| `frontend/src/App.tsx` | Dashboard shell |
| `frontend/src/api.ts` | Frontend API client |
| `frontend/src/main.tsx` | React entry point |
| `frontend/src/overview.tsx` | Overview page |
| `frontend/src/playground.tsx` | Interactive input and execution |
| `frontend/src/results.tsx` | Optimization and comparison results |
| `frontend/src/benchmarks.tsx` | Benchmark display |
| `frontend/src/settings.tsx` | Configuration view |
| `frontend/src/ui.tsx` | Shared UI components |
| `frontend/src/styles.css` | Dashboard styling |
| `frontend/src/vite-env.d.ts` | Vite type declarations |
| `frontend/src/test-setup.ts` | Frontend test setup |
| `frontend/src/*.test.*` | Frontend automated tests |
| `frontend/tests/` | Browser application and document tests |
| `frontend/package.json / package-lock.json` | Node dependencies and scripts |
| `frontend/vite.config.ts / tsconfig.json / eslint.config.js / playwright.config.ts` | Frontend build, type, lint and browser test configuration |
| `frontend/index.html` | HTML entry point |
| `frontend/nginx.conf / Dockerfile / .dockerignore` | Frontend container and serving configuration |
| `frontend/public/demo/` | Browser demo assets |
| `streamlit_app.py` | Streamlit entry point |
| `demo.py` | Text optimization demo |
| `demo_adaptive.py` | Adaptive optimization demo |
| `demo_llm.py` | Baseline versus optimized LLM demo |
| `demo_multimodal.py` | Multimodal demo |
| `demo_tables.py` | Structured table demo |
| `demo_visual.py` | Visual optimization demo |
| `benchmarks/run_benchmark.py` | Text benchmark runner |
| `benchmarks/evaluation.py` | Evaluation metric helpers |
| `benchmarks/multimodal_benchmark.py` | Multimodal benchmark runner |
| `benchmarks/structured_benchmark.py` | Structured data benchmark |
| `benchmarks/adaptive_benchmark.py` | Adaptive and ablation benchmark runner |
| `benchmarks/adaptive_cases.py` | Adaptive evaluation case definitions |
| `benchmarks/results/` | Saved CSV and JSON measurements |
| `data/samples/` | Sample texts, tables, images, documents and evaluation cases |
| `tests/` | Python unit and integration tests; document_fixtures.py supplies document fixtures |
| `scripts/dev.ps1 / dev.sh` | Local development launchers |
| `scripts/check_gemini.py` | Gemini connectivity check |
| `scripts/profile_streamlit.py` | Streamlit profiling |
| `scripts/verify_public_gemini.mjs / verify_streamlit.mjs` | Application verification scripts |
| `configs/default.toml` | Tokenization defaults; includes reserved configuration section |
| `pyproject.toml` | Python packaging and optional dependency groups |
| `requirements.txt / packages.txt` | Deployment dependency declarations |
| `Dockerfile / compose.yaml / .dockerignore` | Container build and orchestration |
| `.env.example` | Example runtime settings |
| `.streamlit/config.toml / secrets.example.toml` | Streamlit settings and example secrets |
| `.gitignore` | Git exclusions |
| `AGENTS.md` | Repository agent guidance |
| `notebooks/` | Notebook directory placeholder |
| `docs/` | Project documentation |

## Evaluation snapshot

The saved 60-case fast benchmark reports 34.67% mean estimated context reduction and 91.67% evidence recall for the adaptive strategy, with 100% budget compliance. The fixed strategy reduces more context (44.00%) but retains less evidence (87.50% recall). These are optimization measurements, not verified LLM answer accuracy or monetary savings.

## Documentation

- [Architecture](docs/architecture.md)
- [Testing and benchmark results](docs/testing.md)

## Contributors
1. Aarushi Mathur
2. Mahi Jadeja
3. Prisha Jaiswal
4. Tanmay Joshi
