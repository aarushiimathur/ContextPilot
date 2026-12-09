# ContextPilot

A query-aware context optimization engine for LLM applications. Phase 0 establishes the package, request/result schemas and initial token counter. Automated optimization is not implemented yet.

## Setup (Windows Anaconda Prompt)

```bat
conda create -n contextpilot python=3.11 -y
conda activate contextpilot
python -m pip install -e ".[dev]"
python demo.py
python -m pytest -q
```

Run commands from the repository root. The tokenizer may download vocabulary files on first use. `cl100k_base` is an initial reference tokenizer, not a universal LLM token count. The demo uses manually shortened text, not an optimization algorithm. The budget covers context only.

## Next steps

Segmentation, DistilBERT-based sentence embeddings, relevance scoring, exact and semantic deduplication, compression, budget packing, evaluation, and later multimodal extensions.
