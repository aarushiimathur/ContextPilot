import csv
import json
import re
import time

from pathlib import Path
from statistics import mean

from demo_multimodal import build_request

from contextpilot.schemas import OptimizationRequest

from contextpilot.core.multimodal_pipeline import (
    MultimodalContextPilot
)

from contextpilot.providers.ollama_provider import (
    OllamaProvider
)


OUTPUT_DIR = Path("benchmarks/results")


def build_cases():

    base = build_request()

    return [
        {
            "id": "MM001",

            "request": base.model_copy(
                update={
                    "query": (
                        "What were the Q1 and Q4 "
                        "revenue values?"
                    )
                }
            ),

            "required_values": ["50", "100"],

            "required_image_ids": [
                ["IMG001", "IMG002", "IMG003"]
            ]
        },

        {
            "id": "MM002",

            "request": base.model_copy(
                update={
                    "query": "What was the Q4 profit?"
                }
            ),

            "required_values": ["40"],

            "required_image_ids": [
                ["IMG004"]
            ]
        },

        {
            "id": "MM003",

            "request": base.model_copy(
                update={
                    "query": (
                        "By what percentage did revenue "
                        "increase from Q1 to Q4?"
                    )
                }
            ),

            "required_values": ["100%"],

            "required_image_ids": [
                ["IMG001", "IMG002", "IMG003"]
            ]
        },

        {
            "id": "MM004",

            "request": base.model_copy(
                update={
                    "query": "What was the Q2 revenue?"
                }
            ),

            "required_values": ["65"],

            "required_image_ids": [
                ["IMG001", "IMG002", "IMG003"]
            ]
        },

        {
            "id": "MM005",

            "request": base.model_copy(
                update={
                    "query": "What was the Q3 profit?"
                }
            ),

            "required_values": ["25"],

            "required_image_ids": [
                ["IMG004"]
            ]
        }
    ]


def answer_evidence_recall(answer, required_values):

    if not required_values:
        return 0.0

    normalized = re.sub(
        r"\s+%",
        "%",
        answer.casefold()
    )

    matched = 0

    for value in required_values:

        pattern = (
            r"(?<![\w.])"
            + re.escape(value.casefold())
            + r"(?!\w|\.\d)"
        )

        if re.search(pattern, normalized):
            matched += 1

    return matched / len(required_values)


def image_evidence_recall(
    retained_ids,
    required_groups
):

    if not required_groups:
        return 0.0

    retained_ids = set(retained_ids)

    matched = sum(
        bool(retained_ids.intersection(group))
        for group in required_groups
    )

    return matched / len(required_groups)


def reduction(before, after):

    if before is None or after is None or before == 0:
        return None

    return 100 * (before - after) / before


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    engine = MultimodalContextPilot()

    provider = OllamaProvider()

    if not provider.is_available():

        raise RuntimeError(
            "Start Ollama and install gemma3:4b"
        )

    cases = build_cases()

    # Warm up the LLM.

    provider.generate(
        query="Reply with OK.",
        max_output_tokens=8
    )

    rows = []

    for case_index, case in enumerate(cases):

        request = case["request"]

        result, trace = engine.optimize_with_trace(
            request
        )

        text_start = time.perf_counter()

        text_result = engine.text_engine.optimize(
            OptimizationRequest(
                query=request.query,
                context=request.context,
                token_budget=request.token_budget
            )
        )

        text_latency = (
            time.perf_counter() - text_start
        ) * 1000

        original_paths = [
            image.path
            for image in request.images
        ]

        original_ids = [
            image.image_id
            for image in request.images
        ]

        configurations = [
            {
                "name": "baseline",
                "context": request.context,
                "paths": original_paths,
                "ids": original_ids,
                "optimization_ms": 0.0
            },

            {
                "name": "text_only",
                "context": text_result.optimized_context,
                "paths": original_paths,
                "ids": original_ids,
                "optimization_ms": text_latency
            },

            {
                "name": "multimodal",
                "context": result.optimized_context,

                "paths": [
                    image.path
                    for image in result.selected_images
                ],

                "ids": trace["retained_image_ids"],

                "optimization_ms": result.latency_ms
            }
        ]

        # Rotate execution order to reduce systematic
        # warm-cache advantages for one configuration.

        shift = case_index % len(configurations)

        configurations = (
            configurations[shift:]
            + configurations[:shift]
        )

        case_rows = []

        for config in configurations:

            response = provider.generate(
                query=request.query,
                context=config["context"],
                image_paths=config["paths"]
            )

            answer_recall = answer_evidence_recall(
                response["answer"],
                case["required_values"]
            )

            image_recall = image_evidence_recall(
                config["ids"],
                case["required_image_ids"]
            )

            row = {
                "case_id": case["id"],

                "configuration": config["name"],

                "text_tokens": engine.counter.count(
                    config["context"]
                ),

                "image_count": len(config["paths"]),

                "image_file_bytes": sum(
                    Path(path).stat().st_size
                    for path in config["paths"]
                ),

                "llm_input_tokens": response["input_tokens"],

                "llm_output_tokens": response["output_tokens"],

                "answer_evidence_recall": answer_recall,

                "image_evidence_recall": image_recall,

                "optimization_ms": config["optimization_ms"],

                "llm_latency_ms": response["latency_ms"],

                "total_latency_ms": (
                    config["optimization_ms"]
                    + response["latency_ms"]
                ),

                "answer": response["answer"],

                "done_reason": response["done_reason"],

                "text_budget_satisfied": (
                    engine.counter.count(config["context"])
                    <= request.token_budget
                ),

                "image_budget_satisfied": (
                    len(config["paths"])
                    <= request.max_images
                ),

                "byte_budget_satisfied": (
                    sum(
                        Path(path).stat().st_size
                        for path in config["paths"]
                    )
                    <= engine.max_image_bytes
                )
            }

            case_rows.append(row)

            print(
                case["id"],
                config["name"],
                "Recall:", answer_recall,
                "Prompt tokens:", response["input_tokens"]
            )

        baseline = next(
            row for row in case_rows
            if row["configuration"] == "baseline"
        )

        for row in case_rows:

            row["prompt_token_reduction_percent"] = reduction(
                baseline["llm_input_tokens"],
                row["llm_input_tokens"]
            )

            row["text_token_reduction_percent"] = reduction(
                baseline["text_tokens"],
                row["text_tokens"]
            )

            row["image_reduction_percent"] = reduction(
                baseline["image_count"],
                row["image_count"]
            )

            row["image_byte_reduction_percent"] = reduction(
                baseline["image_file_bytes"],
                row["image_file_bytes"]
            )

            rows.append(row)

    summary = {}

    metrics = [
        "prompt_token_reduction_percent",
        "text_token_reduction_percent",
        "image_reduction_percent",
        "image_byte_reduction_percent",
        "answer_evidence_recall",
        "image_evidence_recall",
        "optimization_ms",
        "llm_latency_ms",
        "total_latency_ms",
        "text_budget_satisfied",
        "image_budget_satisfied",
        "byte_budget_satisfied"
    ]

    for name in [
        "baseline",
        "text_only",
        "multimodal"
    ]:

        subset = [
            row for row in rows
            if row["configuration"] == name
        ]

        summary[name] = {}

        for metric in metrics:

            values = [
                row[metric]
                for row in subset
                if row[metric] is not None
            ]

            summary[name][metric] = (
                mean(values)
                if values else None
            )

    with open(
        OUTPUT_DIR / "multimodal_metrics.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    with open(
        OUTPUT_DIR / "multimodal_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== BENCHMARK SUMMARY ==========")

    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
