# Architecture

## Application boundary

```mermaid
flowchart LR
    UI[React dashboard] --> API[FastAPI v1]
    HTTP[HTTP SDK] --> API
    API --> Store[Session upload store]
    API --> Jobs[Bounded comparison queue]
    Jobs --> Service[Optimization service]
    API --> Service
    Service --> Pool[Per-process model pool]
    Pool --> Engine[Existing multimodal engine]
    Local[Local Python SDK] --> Engine
    Service --> Provider[Ollama or compatible provider]
    API --> Reports[Allowlisted benchmark reports]
```

The service translates upload IDs into leased internal files and normalizes inline and uploaded evidence into engine requests. A lazy model pool shares pretrained encoders across request-specific optimizer instances. Bounded inference and provider slots control heavy work, and synchronous routes run in the framework's worker threads. A separate executor advances queued comparisons through processing stages. Image derivatives live in per-inference temporary directories. API responses carry public upload IDs, original previews, trace details, and actual or estimated usage with separate labels.

The upload catalog and job registry are process-local. A single API worker owns its session state. The request middleware bounds body size, records request IDs, and restricts browser origins. The server exposes only supported static image previews and allowlisted benchmark files. Files and job results expire without requiring a database. See the [deployment guide](deployment.md) for operational limits.

## Document preprocessing

The upload store hands PDFs and Word files to a bounded parser process with a wall-clock timeout. PyMuPDF extracts PDF text blocks, embedded images, and isolated vector figures. Ruled tables require a rectangular grid and distinct populated headers. Native table text is removed from the text stream only when that table is accepted. Pages without usable native text or tables can use the existing Tesseract adapter. If OCR produces no text, the page can enter the image pipeline and the upload reports a warning. Hybrid pages with usable native text bypass OCR.

The Word adapter validates the ZIP archive and walks body paragraphs, inline images, and tables using python-docx. It preserves source block order and empty table cells. Merged or uncertain tables fall back to available text. Pagination, native Word charts, and complex layouts are outside the reliable extraction path. PDF and Word table cells stay as strings or null until the existing deterministic aggregation engine interprets them.

The service combines extracted parts with standalone uploads and passes them through the same text, image, table, fusion, and budget stages. Document pages, blocks, and table locations stay attached to public evidence identifiers. Preview endpoints serve only approved extracted images. Originals and extracted assets share the upload lease and expiry lifecycle.

## Optimization engine

```mermaid
flowchart LR
    Q[Query and modalities] --> T[Text segmentation, relevance and compression]
    Q --> I[Image relevance, deduplication and lossless compression]
    Q --> S[Table query planning and trusted identity deduplication]
    S --> A[Filter complete applicable rows]
    A --> G[Deterministic aggregation]
    A --> R[Column and row relevance]
    G --> F[Weighted late fusion]
    R --> F
    T --> F
    I --> F
    F --> B[Shared context and image budgets]
    B --> O[Optimized context and provenance]
    O --> L[Local Ollama generation]
```

## Structured data

- `table_schemas.py` defines normalized tables, column roles and units, source and row identifiers, filters, and aggregate plans.
- `preprocessing/table_loader.py` validates the rectangular shape, preserves CSV lexemes such as leading-zero IDs, and reads JSON noninteger numbers as Decimal. Blank CSV cells, missing record keys, Excel blanks, SQL NULL, and Pandas missing scalars enter the table as null. Strings such as "NA" survive. Excel adapters support XLSX/XLSM and reject formulas or error cells. Values already rounded by Excel, a database driver, or a floating-point DataFrame have source-level precision limits.
- Exact duplicates can collapse only when the caller declares identity columns and the identity is present. Conflicting records with the same identity remain visible. Every adapter supplies positional source IDs by default, and accepts caller-supplied IDs when available.
- `optimization/table_query.py` evaluates typed predicates and bounded natural query forms. Date comparisons operate at calendar-day resolution. Quarter predicates accept ISO dates and quarter labels such as `2025 Q1`. Conditions combine conjunctively. Use explicit plans for compound or domain-specific interpretations. Recognized but unresolved aggregate requests get full evidence with an uncertainty note if the budget allows it.
- Arithmetic runs after safe deduplication and deterministic filters, ahead of semantic reduction and budget packing. Row counts include missing measurements. Column counts and numeric statistics use present values. Empty numeric aggregates, missing comparison periods, and zero percentage baselines produce null. Numerical calculations use exact rational arithmetic with terminating results rendered as decimals and repeating results rendered as exact fractions. Unit columns partition numeric aggregates automatically. Missing units or nonnumeric present measurements leave the aggregation unresolved.
- Each calculation operates on one table. For totals spanning sources, combine the applicable records upstream and supply their row identifiers.
- `scoring/table_relevance.py` reuses DistilBERT and cosine similarity for table descriptions, column metadata, and row descriptions. It processes batches, prioritizes exact column and value mentions, and retains identifier, date, quarter, unit, grouping, and filter columns.
- `optimization/table_compressor.py` measures complete CSV, JSON, and Markdown candidates with the existing token counter. CSV cells are JSON scalars inside CSV fields, so missing values, empty strings and numeric-looking strings remain distinguishable. JSON uses a header array and positional rows. Markdown escapes its cell separators.

## Adaptive planning and validation

An adaptive request goes through query analysis, profile selection, the existing modality pipelines, calibrated fusion, model-aware packing, and evidence validation. Fixed requests enter the existing modality pipelines directly. The analysis in `core/adaptive.py` combines lexical intent patterns with confirmed structured plans. Its confidence scores are heuristic. Automatic selection favors a conservative profile for ambiguity, numerical sensitivity, and complex questions. Context size and budget pressure influence selection for simpler queries.

- Thresholds are bounded and depend on the score distribution, query complexity, and budget pressure. Explicit source IDs bypass relevance rejection. Required modalities receive a representative during packing when feasible. The trace identifies evidence that could not fit.
- Adaptive text deduplication treats normalized identical wording as an equivalence check. Distinct facts and required source IDs survive it. Image near-duplicate elimination additionally requires a common source identifier, matching verified facts, caption and OCR text, and visual similarity. Numerical or conservative passes skip image near-duplicate elimination.
- Text compression supports rules, query-aware source sentence selection, repeated sentence removal, and optional local model extraction. Model output must match source sentences in order and pass a protected-fact check. Photo resampling is opt-in and uses original-resolution lossless output if quality checks fail.
- Detail tables can adapt column thresholds and row relevance while retaining structural columns and requested row IDs. Aggregate validation recomputes source IDs and serialized values on the complete applicable rows. Aggregate results remain atomic. Context packing chooses among measured serializations, with query-dependent preference when formats tie.
- Adaptive fusion combines intent weights with a bounded blend of cosine score and within-modality rank. The packer accounts for separate text and table token conversions, estimated visual tokens, question overhead and output reservation while preserving the request text budget. Hard image limits still apply.
- Evidence validation records missing requirements, changed protected text facts, aggregate consistency, and budget compliance. Failed checks trigger a conservative retry where available. A retry can also fail when evidence exceeds the hard limits. These checks validate selected evidence and deterministic aggregates. LLM answer correctness is evaluated separately.

## Fusion and provider

Late fusion ranks evidence by modality weight times relevance. The budget manager checks the exact assembled text-and-table string under the reference tokenizer, with independent bounds on image count and optimized image file bytes. Detail tables can fit a prefix of ranked rows. Aggregate tables and unresolved aggregate evidence are atomic. An oversized atomic table is omitted and remains visible in the trace as a candidate. This is a greedy packer. Images carry their source paths and metadata, text source chunk IDs live in the trace, and tables carry source IDs and selected or contributing row IDs.

The Ollama integration assembles the provider prompt from the packed text and tables and attaches the optimized images. Context estimates exclude question, instructions, model formatting and image embeddings. Ollama's prompt count measures the actual request. The image-byte budget covers files on disk. Ollama's PNG and Base64 transport can have a different byte footprint.

Adaptive requests carry the model budget estimate to the provider. Ollama uses the configured context window and output reserve and returns its actual prompt count, the estimate error, measured budget status, and the Base64 image payload size. The configurable visual allowance is an estimate per selected image. Resizing changes disk and transport bytes, and visual token savings require provider measurement.

## Evaluation

`benchmarks.structured_benchmark` checks evidence retention across modalities, deterministic aggregate correctness, context and image budget compliance, and preparation latency. Local generation adds the Ollama answer and usage counts, and checks for expected values in the response. The saved results describe a synthetic ledger and bundled chart. Broader model and workload comparisons require additional cases.

`benchmarks.adaptive_benchmark` rotates variant order across a seeded case order after warming the models. It compares raw, text optimization with other modalities passed through, text-image optimization with raw tables, full fixed optimization, and full adaptive optimization. The five one-at-a-time ablations disable adaptive relevance filtering, deduplication, compression, fusion, or model-aware budgeting. Deterministic filters and aggregation remain in the structured pipeline. Incremental JSON checkpoints are the source for a resumed run. CSV and summaries are rebuilt from those rows. Answer scoring checks reference groups and exact numeric mentions. Evidence scoring uses retained source identifiers. The corpus is synthetic, and the live smoke sample is small.
