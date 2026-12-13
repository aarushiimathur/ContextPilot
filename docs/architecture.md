# ContextPilot Architecture

ContextPilot is an optimization middleware, not a newly trained LLM. The engine can be used through the Python SDK or application interfaces.

## System design

```mermaid
flowchart TD
    A[React dashboard / Streamlit / SDK] --> B[Request validation and input preparation]
    B --> C[Query analysis and strategy selection]
    C --> T[Text segmentation and relevance]
    C --> I[Image description relevance and visual deduplication]
    C --> S[Table filtering and aggregation]
    T --> F[Weighted late fusion]
    I --> F
    S --> F
    F --> P[Multimodal budget packing]
    P --> V[Evidence validation]
    V -->|Missing evidence: eligible retry| R[Conservative optimization pass]
    R --> O[Selected evidence and trace]
    V -->|Otherwise| O
    O --> L[Optional LLM generation]
```

## Processing stages

| Stage | Implementation |
| --- | --- |
| Input preparation | Pydantic schemas validate requests. Document extraction converts supported PDF/DOCX content into usable text and images; table loaders handle structured input. |
| Query analysis | Rule-based intent detection identifies numerical, temporal, visual, aggregation and cross-modal requirements. Complexity, ambiguity and budget pressure inform strategy selection. |
| Text | Segment context, remove exact and semantic duplicates, score normalized DistilBERT embeddings and compress selected chunks. |
| Images | Score captions, metadata and extracted text against the query using the text encoder. MobileNetV2 provides 1280-dimensional visual features for semantic deduplication. Optional OCR supplements descriptions; missing descriptions may produce unknown relevance. |
| Tables | Infer or accept structured query plans, select rows and columns, compute supported aggregations and choose compact representations. |
| Fusion | Combine modality-specific relevance scores using late fusion; adaptive mode calibrates scores and adjusts modality weights. |
| Packing | Respect token, image count and byte limits; adaptive budgeting also accounts for model context capacity, reserved output and estimated visual token costs. |
| Validation | Check required evidence and retry with a conservative strategy when appropriate. Return decision reasons and fallback status. |
| Generation | Provider adapters send selected evidence to the configured LLM; baseline comparisons are available through the SDK and application. |

## Adaptive strategies

| Strategy | Behavior |
| --- | --- |
| Fixed | Non-adaptive optimization baseline. |
| Conservative | Protect evidence for ambiguous, numerical or complex requests. |
| Balanced | Moderate filtering for ordinary queries or multiple required sources. |
| Aggressive | Stronger filtering when context is large relative to the budget. |
| Automatic | Select a strategy from query analysis and budget pressure. |

Adaptive thresholds are heuristic, not learned policies. The implementation uses late fusion rather than a shared text-image embedding space or early fusion.

## Application and API

The React dashboard calls FastAPI; Streamlit provides a separate interface. `LocalClient` runs the engine locally, while `HTTPClient` calls the service. API comparison jobs can be polled or cancelled.

| Endpoint | Purpose |
| --- | --- |
| `GET /health`, `GET /ready` | Service status |
| `POST /api/v1/upload` | Upload input assets |
| `POST /api/v1/optimize` | Optimize without generation |
| `POST /api/v1/generate` | Optimize and generate |
| `POST /api/v1/compare` | Start baseline comparison |
| `GET /api/v1/jobs/{id}` | Poll comparison job |
| `GET /api/v1/benchmarks` | Discover saved benchmark results |

## Design trade-offs

- Local Ollama avoids sending generation prompts to a hosted provider; hosted adapters require appropriate data-handling decisions.
- Embedding inference and compression add preprocessing latency; reduced context does not guarantee lower end-to-end latency.
- Visual token counts are estimates unless provider usage is available. Image relevance depends on descriptive evidence, not direct cross-modal embedding similarity.
- Evidence checks and fallback reduce risk of information loss but cannot guarantee answer correctness.

[Back to README](../README.md)
