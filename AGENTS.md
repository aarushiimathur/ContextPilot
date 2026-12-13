# ContextPilot agent guide

Use [the cloud guide](docs/cloud-deployment.md) for hosted React and FastAPI. Preserve the loopback defaults, private resource ownership, bounded workers, and explicit Gemini consent. Use `tests/test_cloud_api.py` for the ownership and policy checks and `scripts/verify_cloud.mjs` for the hosted-mode browser smoke test. Keep cloud accounts and credentials out of local code and fixtures.

Use the existing Windows Conda environment `contextpilot` with Python 3.11. Run from the repository root.

```bat
conda activate contextpilot
python -m pip install -e ".[dev,ml,tables]"
python -m pytest -q
python -m pytest -q tests/test_tables.py
python demo_tables.py --llm
python -m benchmarks.structured_benchmark --llm
python demo_adaptive.py
python -m benchmarks.adaptive_benchmark --mode fast
```

Use the repository's layered layout under `src/contextpilot`. Keep source adapters in preprocessing, query-independent encoders in encoders, ranking in scoring, data reduction in optimization, and modality fusion and budget accounting in their own packages. The multimodal pipeline coordinates these layers. Providers handle model prompt assembly and transport.

Preserve normalized source values, caller provenance, and the public text and image entry points. Calculate aggregates on complete applicable rows before semantic selection or packing. Keep aggregate groups atomic in the shared text budget. Make numeric tests deterministic with decimal inputs and use encoder doubles for focused tests. Run the real-model demo and benchmark separately when cached models are available. Report `cl100k_base` context counts separately from Ollama's prompt counts.

Phase 4 adds opt-in adaptive planning, protected optimization, model-aware packing, and evidence checks to the existing multimodal pipeline. Fixed mode remains the default, and the Phase 3 baseline was 147 tests. Keep development and held-out benchmark cases separate. Use a new results prefix for a different configuration and `--resume` for interrupted runs. Run the complete fast suite and a small local smoke run before considering the full Ollama evaluation. See `docs/architecture.md` and the benchmark reports for measured results.

Phases 5 and 6 add the local application. Use `python -m pip install -e ".[app,ml,tables,dev]"` and `npm.cmd --prefix frontend ci`, then run `powershell -NoProfile -File scripts/dev.ps1`. Keep public HTTP inputs separate from engine inputs that carry local paths. Share pretrained models through `api.service.ModelPool` and leave file paths inside the service. Routine tests use mocked generation. Use `docs/testing.md` to verify the real local workflow without running the full held-out LLM benchmark.

PDF and Word support lives in `preprocessing/documents.py`. Preserve the extraction process timeout and keep all extracted assets inside the parent upload's lease and cleanup lifecycle. The service attaches document provenance while using the original optimizer. Run `python -m pytest -q tests/test_document_uploads.py` for targeted tests. Browser document fixtures are generated locally with the Python environment selected by `CONTEXTPILOT_E2E_PYTHON`.

Streamlit starts at `streamlit_app.py`. Share the model pool and rate counters via `st.cache_resource` and keep user evidence and results in the current session. Preserve offline optimization and explicit external-provider consent. See [Streamlit deployment](docs/streamlit-deployment.md) and run `python -m pytest -q tests/test_streamlit_app.py` for focused checks.
