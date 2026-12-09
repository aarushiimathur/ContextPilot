import csv
import json
from pathlib import Path
from statistics import mean

from contextpilot.core.pipeline import ContextPilot
from contextpilot.schemas import OptimizationRequest

from benchmarks.evaluation import evaluate_case


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "samples" / "evaluation_cases.json"
)

OUTPUT_PATH = ROOT / "benchmarks" / "results"


def main():

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(DATA_PATH, encoding="utf-8") as file:
        cases = json.load(file)

    if not cases:
        raise ValueError("Evaluation dataset is empty")

    engine = ContextPilot()

    # Warm up model before measuring latency

    engine.encoder.encode("Model warm-up")

    results = []

    for case in cases:

        request = OptimizationRequest(
            query=case["query"],
            context=case["context"],
            token_budget=case["token_budget"]
        )

        result, trace = engine.optimize_with_trace(
            request
        )

        retained_ids = set(
            trace["retained_chunk_ids"]
        )

        retained_chunks = [
            engine.compressor.compress_text(item["text"])
            for item in trace["relevance_scores"]
            if item["chunk_id"] in retained_ids
        ]

        metrics = evaluate_case(
            result,
            trace,
            case,
            retained_chunks
        )

        results.append(metrics)

        print(
            f"{case['id']} | "
            f"Reduction: {metrics['token_reduction_percent']:.2f}% | "
            f"Recall: {metrics['evidence_recall']:.2f} | "
            f"F1: {metrics['evidence_f1']:.2f}"
        )

    total_original = sum(
        item["original_tokens"] for item in results
    )

    total_optimized = sum(
        item["optimized_tokens"] for item in results
    )

    summary = {
        "total_cases": len(results),

        "total_original_tokens": total_original,

        "total_optimized_tokens": total_optimized,

        "overall_token_reduction_percent": (
            100 * (total_original - total_optimized)
            / total_original
            if total_original else 0.0
        ),

        "average_token_reduction_percent": mean(
            item["token_reduction_percent"]
            for item in results
        ),

        "average_evidence_precision": mean(
            item["evidence_precision"]
            for item in results
        ),

        "average_evidence_recall": mean(
            item["evidence_recall"]
            for item in results
        ),

        "average_evidence_f1": mean(
            item["evidence_f1"]
            for item in results
        ),

        "budget_compliance_percent": 100 * mean(
            item["budget_satisfied"]
            for item in results
        ),

        "average_latency_ms": mean(
            item["latency_ms"]
            for item in results
        )
    }

    with open(
        OUTPUT_PATH / "metrics.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    with open(
        OUTPUT_PATH / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n========== BENCHMARK SUMMARY ==========")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
