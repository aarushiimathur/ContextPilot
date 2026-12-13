import argparse
import json
import re
import statistics
import time
from decimal import Decimal
from pathlib import Path

from contextpilot.core.multimodal_pipeline import MultimodalContextPilot
from contextpilot.optimization.table_compressor import render_table, table_headers
from contextpilot.providers.ollama_provider import OllamaProvider
from demo_tables import build_request


EXPECTED = Decimal("1234.57")


def has_number(text, expected):
    numbers = re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w])", text)
    return any(Decimal(value.replace(",", "")) == expected for value in numbers)


def measure(engine, request, mode, repetitions, provider):
    table = request.tables[0]
    latency = []
    for _ in range(repetitions):
        start = time.perf_counter()
        if mode == "full":
            result = engine.optimize(request)
            context = result.build_llm_context()
            text = result.optimized_context
            images = result.selected_images
            retained = set(result.selected_tables[0].row_ids) if result.selected_tables else set()
            correct = bool(result.selected_tables and result.selected_tables[0].aggregated
                           and has_number(result.selected_tables[0].content, EXPECTED))
        else:
            raw_table = render_table(table_headers(table.columns), table.rows, "csv")
            text, images = request.context, request.images
            if mode == "text_only":
                result = engine.optimize(request.model_copy(update={
                    "tables": [], "table_queries": {}, "images": [],
                }))
                text = result.optimized_context
            if mode == "text_image":
                result = engine.optimize(request.model_copy(update={"tables": [], "table_queries": {}}))
                text, images = result.optimized_context, result.selected_images
            context = "\n\n".join(part for part in (text, f'Table "{table.table_id}" [csv]\n{raw_table}') if part)
            retained = set(table.row_ids)
            correct = None
        tokens = engine.counter.count(context)
        image_bytes = sum(image.path.stat().st_size for image in images)
        latency.append((time.perf_counter() - start) * 1000)

    table_recall = len(retained & {"1", "2", "3", "4"}) / 4
    checks = {"applicable_table_rows": table_recall}
    if request.images:
        checks["accounting_basis"] = float("cash basis" in text.casefold())
        checks["revenue_chart"] = float(any(image.image_id in {"chart", "chart_copy"} for image in images))
    answer = None
    if provider:
        if mode == "full":
            answer = provider.generate_optimized(request.query, result)
        else:
            answer = provider.generate(request.query, context, [image.path for image in images])
    return {
        "mode": mode,
        "estimated_context_tokens": tokens,
        "image_count": len(images),
        "image_bytes": image_bytes,
        "evidence_retention": checks,
        "mean_evidence_retention": statistics.mean(checks.values()),
        "deterministic_total_correct": correct,
        "median_preparation_ms": round(statistics.median(latency), 3),
        "budgets_met": {
            "context": tokens <= request.token_budget,
            "image_count": len(images) <= request.max_images,
            "image_bytes": image_bytes <= request.max_image_bytes,
        },
        "llm": answer,
        "llm_total_correct": has_number(answer["answer"], EXPECTED) if answer else None,
        "llm_chart_value_present": has_number(answer["answer"], Decimal(100)) if answer and request.images else None,
        "llm_accounting_basis_present": "cash basis" in answer["answer"].casefold() if answer and request.images else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/structured.json"))
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    provider = OllamaProvider() if args.llm else None
    if provider and not provider.is_available():
        parser.error("The local Ollama service or gemma3:4b model is unavailable")
    engine = MultimodalContextPilot(enable_ocr=False)
    engine.optimize(build_request())
    report = {
        "tokenizer": engine.counter.encoding_name,
        "repetitions": args.repetitions,
        "expected_ledger_total_usd": str(EXPECTED),
        "llm_model": provider.model if provider else None,
        "full_mode_prompt": "Optimized provider with source guidance for supplied tables" if provider else None,
        "cases": [],
    }
    for name, modes in (
        ("three_modalities", ("raw", "text_only", "text_image", "full")),
        ("table_only", ("raw", "full")),
    ):
        request = build_request(table_only=name == "table_only")
        measurements = [measure(engine, request, mode, args.repetitions, provider) for mode in modes]
        raw_tokens = measurements[0]["estimated_context_tokens"]
        raw_prompt_tokens = measurements[0]["llm"]["input_tokens"] if provider else None
        for row in measurements:
            row["context_token_reduction_percent"] = round(
                100 * (raw_tokens - row["estimated_context_tokens"]) / raw_tokens, 2
            )
            prompt_tokens = row["llm"]["input_tokens"] if provider else None
            row["llm_prompt_token_reduction_percent"] = (
                round(100 * (raw_prompt_tokens - prompt_tokens) / raw_prompt_tokens, 2)
                if raw_prompt_tokens and prompt_tokens is not None else None
            )
        report["cases"].append({"name": name, "measurements": measurements})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
