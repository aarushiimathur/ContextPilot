# Testing and Evaluation

## Automated tests

From the repository root, with the dependencies installed:

```cmd
python -m pytest -q
```

| Test area | Test files |
| --- | --- |
| Text processing | `test_segmenter.py`, `test_exact_dedup.py`, `test_semantic_dedup.py`, `test_compressor.py`, `test_relevance.py` |
| Encoders and images | `test_text_encoder.py`, `test_image_encoder.py`, `test_image_processor.py` |
| Schemas and budgets | `test_schemas.py`, `test_multimodal_schemas.py`, `test_counter.py`, `test_budget.py` |
| Engine | `test_pipeline.py`, `test_multimodal_pipeline.py`, `test_adaptive.py`, `test_tables.py`, `test_evaluation.py` |
| Application | `test_application.py`, `test_cloud_api.py`, `test_document_uploads.py`, `test_streamlit_app.py` |

Frontend checks (from `frontend/`):

```cmd
npm ci
npm test
npm run typecheck
npm run lint
npm run build
npx playwright install chromium
npm run test:e2e
```

Browser tests may require local services and model dependencies according to their configuration.

## Benchmarks

Run from the repository root:

```cmd
python -m benchmarks.run_benchmark
python -m benchmarks.multimodal_benchmark
python -m benchmarks.structured_benchmark
python -m benchmarks.adaptive_benchmark --mode fast
```

For a small generation-enabled adaptive run (requires a working local model):

```cmd
python -m benchmarks.adaptive_benchmark --mode full --case-count 2 --variant adaptive --variant fixed --output benchmarks/results/local_smoke.json
```

The adaptive benchmark supports development/evaluation splits, seeded case selection, variant selection and ablations of relevance, deduplication, compression, fusion and budgeting.

## Evaluation metrics

| Metric | Meaning |
| --- | --- |
| Context reduction | Percentage reduction in estimated context tokens relative to baseline. |
| Evidence precision | Relevant retained evidence divided by all retained evidence. |
| Evidence recall | Relevant retained evidence divided by expected relevant evidence. |
| Evidence F1 | Harmonic mean of evidence precision and recall. |
| Budget compliance | Fraction of runs satisfying the configured budget. |
| Answer correctness | Benchmark-specific answer evaluation when generation is enabled. |
| Latency | Optimization, generation and end-to-end timings where available. |

## Saved results

### Text benchmark (5 cases)

Source: `benchmarks/results/summary.json`.

| Metric | Result |
| --- | ---: |
| Original tokens | 165 |
| Optimized tokens | 102 |
| Overall token reduction | 38.18% |
| Mean evidence precision / recall / F1 | 100% / 100% / 100% |
| Budget compliance | 100% |
| Mean latency | 67.45 ms |

### Adaptive fast benchmark (60 cases per variant)

Source: `benchmarks/results/adaptive_fast.json`, all-case summary.

| Variant | Mean context reduction | Evidence precision | Evidence recall | Budget compliance |
| --- | ---: | ---: | ---: | ---: |
| Raw | 0.00% | 57.78% | 100.00% | 91.67% |
| Text only | 13.57% | 64.53% | 95.83% | 91.67% |
| Text + image | 13.57% | 70.11% | 95.83% | 91.67% |
| Fixed | 44.00% | 68.73% | 87.50% | 100.00% |
| Adaptive | 34.67% | 63.97% | 91.67% | 100.00% |

Adaptive optimization trades some compression and precision for higher recall than fixed optimization. Several ablations have identical aggregate results to adaptive mode; this benchmark does not establish independent benefits for every component.

### Generation smoke benchmark

Source: `benchmarks/results/adaptive_smoke.json`. Both fixed and adaptive variants report correct answers on two development cases. Adaptive mean actual prompt usage is 324 tokens versus 320.5 for fixed. This tiny sample is a smoke check, not a general accuracy estimate.

## Limitations and reproducibility

- Results above are existing repository artifacts, not newly executed tests.
- Fast mode does not report actual LLM prompt usage or answer correctness.
- Small sample results should not be generalized to enterprise-scale workloads.
- Latency varies with hardware, model downloads, provider and cache state.
- No claim of a fresh automated test pass, production readiness or measured monetary savings is made here.

[Back to README](../README.md)
