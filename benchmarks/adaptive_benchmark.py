import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import tempfile
import time
from pathlib import Path

from benchmarks.adaptive_cases import build_cases, export_cases
from contextpilot.core.adaptive import AdaptiveOptions
from contextpilot.core.multimodal_pipeline import MultimodalContextPilot
from contextpilot.optimization.table_compressor import render_table, table_headers
from contextpilot.providers.ollama_provider import OllamaProvider


BASELINES = ("raw", "text_only", "text_image", "fixed", "adaptive")
ABLATIONS = tuple(f"without_{name}" for name in ("relevance", "deduplication", "compression", "fusion", "budgeting"))
VARIANTS = BASELINES + ABLATIONS


def raw_tables(tables):
    return "\n\n".join(
        f'Table "{table.table_id}" [csv]\n{render_table(table_headers(table.columns), table.rows, "csv")}'
        for table in tables
    )


def evidence_sets(case, request, selected, trace, optimize_images, optimize_tables):
    source_ids = {"text": set(), "image": set(), "table": set()}
    if request.context:
        if selected is None:
            source_ids["text"] = {str(index) for index in range(1, len(case.text.split(". ")) + 1)}
        else:
            source_ids["text"] = set(trace["retained_text_chunk_ids"])
    if optimize_images:
        source_ids["image"] = set(trace.get("retained_image_ids", ()))
    else:
        source_ids["image"] = {image.image_id for image in request.images}
    tables = selected.selected_tables if optimize_tables else request.tables
    source_ids["table"] = {f"{table.table_id}:{row_id}" for table in tables for row_id in table.row_ids}
    expected = {(modality, item) for modality, items in case.required_evidence.items() for item in items}
    retained = {(modality, item) for modality, items in source_ids.items() for item in items}
    return len(expected & retained), len(expected), len(retained)


def contains(text, expected):
    text = " ".join(text.casefold().split())
    expected = expected.casefold()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", expected):
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
        return re.search(rf"(?<![\w.]){re.escape(expected)}(?!\w|\.\d)", text) is not None
    return re.search(rf"(?<!\w){re.escape(expected)}(?!\w)", text) is not None


def measure(engine, case, request, variant, provider):
    start = time.perf_counter()
    selected = None
    trace = {}
    text, images, tables = request.context, request.images, raw_tables(request.tables)
    optimize_images = variant not in {"raw", "text_only"}
    optimize_tables = variant not in {"raw", "text_only", "text_image"}
    if variant != "raw":
        adaptive = variant == "adaptive" or variant in ABLATIONS
        used = request.model_copy(update={
            "strategy": "automatic" if adaptive else "fixed",
            "images": request.images if optimize_images else [],
            "tables": request.tables if optimize_tables else [],
            "table_queries": request.table_queries if optimize_tables else {},
        })
        if used.context or used.images or used.tables:
            selected, trace = engine.optimize_with_trace(used)
            text = selected.optimized_context
            if optimize_images:
                images = selected.selected_images
            if optimize_tables:
                tables = "\n\n".join(table.content for table in selected.selected_tables)
    context = "\n\n".join(part for part in (text, tables) if part)
    estimated = engine.counter.count(context)
    image_bytes = sum(image.path.stat().st_size for image in images)
    matches, expected, retained = evidence_sets(
        case, request, selected, trace, optimize_images, optimize_tables,
    )
    aggregate_values = [value for key, value in case.numerical_ground_truth.items() if key.endswith("_total")]
    aggregate_correct = None
    if optimize_tables and aggregate_values:
        aggregate_text = "\n".join(table.content for table in selected.selected_tables if table.aggregated)
        aggregate_correct = all(contains(aggregate_text, value) for value in aggregate_values)
    preparation_ms = (time.perf_counter() - start) * 1000
    llm = None
    if provider:
        if optimize_tables and selected is not None:
            llm = provider.generate_optimized(request.query, selected)
        else:
            llm = provider.generate(request.query, context, [image.path for image in images])
    answer = llm["answer"] if llm else None
    return {
        "case_id": case.id, "domain": case.domain, "split": case.split, "family": case.family,
        "variant": variant, "status": "ok", "strategy": trace.get("strategy", "fixed") if variant != "raw" else "raw",
        "estimated_context_tokens": estimated,
        "estimated_model_prompt_tokens": trace.get("model_budget", {}).get("estimated_prompt_tokens"),
        "actual_prompt_tokens": llm.get("input_tokens") if llm else None,
        "output_tokens": llm.get("output_tokens") if llm else None,
        "evidence_precision": matches / retained if retained else 0.0,
        "evidence_recall": matches / expected,
        "evidence_matches": matches, "evidence_required": expected,
        "answer_correct": (
            all(any(contains(answer, value) for value in group) for group in case.expected_answer_groups)
            if answer is not None else None
        ),
        "numerical_answer_correct": (
            all(contains(answer, value) for value in case.numerical_ground_truth.values())
            if answer is not None and case.numerical_ground_truth else None
        ),
        "deterministic_aggregate_correct": aggregate_correct,
        "images_retained": len(images), "images_available": len(request.images),
        "image_bytes": image_bytes,
        "image_transport_base64_bytes": llm.get("image_transport_base64_bytes") if llm else None,
        "raw_table_tokens": engine.counter.count(raw_tables(request.tables)),
        "table_tokens": engine.counter.count(tables),
        "budget_compliant": (
            estimated <= request.token_budget and len(images) <= request.max_images
            and image_bytes <= request.max_image_bytes and trace.get("model_budget_satisfied", True)
            and (llm is None or llm.get("measured_model_budget_satisfied") is not False)
        ),
        "measured_model_budget_satisfied": llm.get("measured_model_budget_satisfied") if llm else None,
        "optimization_ms": round(preparation_ms, 3),
        "llm_ms": round(llm["latency_ms"], 3) if llm else None,
        "end_to_end_ms": round((time.perf_counter() - start) * 1000, 3),
        "fallback_attempted": trace.get("fallback_attempted", False),
        "fallback_used": trace.get("fallback_used", False),
        "missing_evidence": trace.get("evidence_validation", {}).get("missing", []),
        "answer": answer,
    }


def _atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                     prefix=f".{path.stem}-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        write(stream)
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            # Windows readers and antivirus can hold the destination briefly.
            time.sleep(min(0.5, 0.025 * 2**attempt))


def _add_reductions(rows):
    baselines = {row["case_id"]: row for row in rows if row["variant"] == "raw" and row["status"] == "ok"}
    for row in rows:
        raw = baselines.get(row["case_id"], {})
        for column, reference, output in (
            ("estimated_context_tokens", raw.get("estimated_context_tokens"), "context_reduction_pct"),
            ("actual_prompt_tokens", raw.get("actual_prompt_tokens"), "prompt_reduction_pct"),
            ("table_tokens", row.get("raw_table_tokens"), "table_reduction_pct"),
        ):
            current = row.get(column)
            row[output] = round(100 * (reference - current) / reference, 2) if reference and current is not None else None


def summarize(rows):
    summary = {}
    for split in ("development", "evaluation", "all"):
        for name in sorted({row["variant"] for row in rows}):
            group = [row for row in rows if row["variant"] == name and (split == "all" or row["split"] == split)]
            if not group:
                continue
            ok = [row for row in group if row["status"] == "ok"]
            metrics = {"runs": len(group), "failure_rate": (len(group) - len(ok)) / len(group)}
            for key in (
                "estimated_context_tokens", "actual_prompt_tokens", "output_tokens", "context_reduction_pct",
                "prompt_reduction_pct", "evidence_precision", "evidence_recall", "numerical_answer_correct",
                "answer_correct", "deterministic_aggregate_correct", "images_retained", "table_reduction_pct",
                "budget_compliant", "fallback_attempted", "fallback_used",
            ):
                values = [row[key] for row in ok if row.get(key) is not None]
                metrics[f"mean_{key}"] = statistics.mean(values) if values else None
            for key in ("optimization_ms", "llm_ms", "end_to_end_ms"):
                values = sorted(row[key] for row in ok if row.get(key) is not None)
                metrics[f"median_{key}"] = statistics.median(values) if values else None
                metrics[f"p95_{key}"] = statistics.quantiles(values, n=20, method="inclusive")[18] if len(values) >= 20 else None
            summary.setdefault(split, {})[name] = metrics
    return summary


def checkpoint(prefix, config, rows, *, final=False):
    _add_reductions(rows)
    document = {"config": config, "rows": rows}
    if final:
        document["summary"] = summarize(rows)
    _atomic(prefix.with_suffix(".json"), lambda stream: json.dump(document, stream, indent=2))
    headers = list(dict.fromkeys(key for row in rows for key in row))

    def write_csv(stream):
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    _atomic(prefix.with_suffix(".csv"), write_csv)


def main():
    parser = argparse.ArgumentParser(description="Evaluate ContextPilot strategies on synthetic cases")
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--case-count", type=int)
    parser.add_argument("--split", choices=("development", "evaluation", "all"), default="all")
    parser.add_argument("--variant", action="append", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failures", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--export-cases", type=Path)
    args = parser.parse_args()
    if args.export_cases:
        export_cases(args.export_cases)
        return
    all_cases = build_cases()
    cases = [case for case in all_cases
             if (args.split == "all" or args.split == case.split) and (not args.case_id or case.id in args.case_id)]
    if set(args.case_id) - {case.id for case in cases}:
        parser.error("Unknown case ID or case outside selected split")
    if args.case_count is not None and args.case_count < 1:
        parser.error("--case-count must be positive")
    order = random.Random(args.seed)
    order.shuffle(cases)
    cases = cases[:args.case_count]
    if not cases:
        parser.error("No cases selected")
    variants = list(dict.fromkeys(args.variant or (VARIANTS if args.mode == "fast" else BASELINES)))
    prefix = args.output or Path(f"benchmarks/results/adaptive_{args.mode}")
    dataset_digest = hashlib.sha256(repr(cases).encode()).hexdigest()
    config = {
        "mode": args.mode, "case_ids": [case.id for case in cases], "variants": variants, "seed": args.seed,
        "model": "gemma3:4b" if args.mode == "full" else None, "dataset_digest": dataset_digest,
        "generation": {"temperature": 0, "seed": 42, "max_output_tokens": 256, "context_window": 8192}
        if args.mode == "full" else None,
    }
    checkpoint_file = prefix.with_suffix(".json")
    rows = []
    if args.resume:
        if not checkpoint_file.exists():
            parser.error("No checkpoint found to resume")
        previous = json.loads(checkpoint_file.read_text(encoding="utf-8"))
        if previous["config"] != config:
            parser.error("Checkpoint configuration differs from this run")
        rows = [row for row in previous["rows"] if not args.retry_failures or row["status"] == "ok"]
    elif checkpoint_file.exists():
        parser.error("Output already exists. Choose a new output or use --resume.")
    completed = {(row["case_id"], row["variant"]) for row in rows}
    if len(completed) == len(cases) * len(variants):
        checkpoint(prefix, config, rows, final=True)
        print(f"{len(rows)} recorded runs at {checkpoint_file}", flush=True)
        return
    engine = MultimodalContextPilot(enable_ocr=False)
    provider = OllamaProvider() if args.mode == "full" else None
    if provider:
        if not provider.is_available():
            parser.error("Local Ollama and gemma3:4b must be available for full mode")
        provider.generate("Reply with one word: ready.", max_output_tokens=8)
    assets = Path("data/optimized_images/adaptive_benchmark")
    warm = next(case for case in all_cases if case.family == "three_modalities").request(assets)
    engine.optimize(warm)
    engine.optimize(warm.model_copy(update={"strategy": "automatic"}))
    for index, case in enumerate(cases):
        request = case.request(assets)
        rotation = index % len(variants)
        for variant in variants[rotation:] + variants[:rotation]:
            if (case.id, variant) in completed:
                continue
            engine.adaptive_options = AdaptiveOptions.ablate(variant[8:]) if variant in ABLATIONS else AdaptiveOptions()
            try:
                row = measure(engine, case, request, variant, provider)
            except Exception as error:
                row = {"case_id": case.id, "domain": case.domain, "split": case.split, "family": case.family,
                       "variant": variant, "status": "error", "error": f"{type(error).__name__}: {error}"}
            rows.append(row)
            checkpoint(prefix, config, rows)
        print(f"{index + 1}/{len(cases)} {case.id}", flush=True)
    checkpoint(prefix, config, rows, final=True)
    print(f"{len(rows)} recorded runs at {checkpoint_file}", flush=True)
    if any(row["status"] != "ok" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
