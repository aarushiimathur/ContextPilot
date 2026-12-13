import argparse
import json
from decimal import Decimal
from pathlib import Path

from contextpilot.core.multimodal_pipeline import MultimodalContextPilot
from contextpilot.multimodal_schemas import ImageInput, MultimodalOptimizationRequest
from contextpilot.preprocessing.table_loader import from_records
from contextpilot.providers.ollama_provider import OllamaProvider
from contextpilot.table_schemas import TableAggregation, TableFilter, TableQuery


def build_request(*, table_only=False):
    table = from_records(
        "east_ledger",
        [
            {"id": f"T{index:03}", "date": f"2025-{month:02}-15", "revenue": amount}
            for index, (month, amount) in enumerate([
                (2, Decimal("111.23")), (2, Decimal("222.34")),
                (3, Decimal("333.45")), (3, Decimal("567.55")),
                *((4 + index % 9, Decimal("12.34")) for index in range(48)),
            ], start=1)
        ],
        source="synthetic East ledger",
        description="East region revenue transactions in USD",
        identity_columns=("id",),
        metadata={"revenue": {"unit": "USD"}},
    )
    image_dir = Path(__file__).resolve().parent / "data" / "samples" / "images"
    query = "What is the total Q1 2025 East ledger revenue in USD?"
    context = ""
    images = []
    if not table_only:
        query += " Also report the ledger accounting basis and the separate quarterly revenue chart's Q4 value."
        context = (
            "The East revenue ledger uses cash basis accounting. "
            "The East revenue ledger uses cash basis accounting. "
            "The office has blue walls. Java supports object-oriented programming."
        )
        images = [
            ImageInput(image_id="chart", path=image_dir / "revenue.png", caption="Quarterly revenue chart"),
            ImageInput(image_id="chart_copy", path=image_dir / "revenue_duplicate.png",
                       caption="Quarterly revenue chart"),
            ImageInput(image_id="unrelated", path=image_dir / "unrelated.png",
                       caption="Orange circle on a blue background"),
        ]
    return MultimodalOptimizationRequest(
        query=query, context=context, images=images, tables=[table],
        table_queries={"east_ledger": TableQuery(
            filters=[TableFilter(column="date", op="quarter", value="2025 Q1")],
            aggregation=TableAggregation(operation="sum", column="revenue"),
        )},
        token_budget=128, max_images=1, max_image_bytes=100_000,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="Generate a local Ollama answer")
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args()
    request = build_request(table_only=args.table_only)
    engine = MultimodalContextPilot(enable_ocr=False)
    result, trace = engine.optimize_with_trace(request)
    print(result.build_llm_context())
    print(json.dumps({
        "selected_images": trace["retained_image_ids"],
        "estimated_context_tokens": result.estimated_context_tokens,
        "context_budget": request.token_budget,
        "table_trace": trace["tables"],
    }, indent=2))
    if args.llm:
        provider = OllamaProvider()
        if not provider.is_available():
            parser.exit(1, "The local Ollama service or gemma3:4b model is unavailable.\n")
        print(json.dumps(provider.generate_optimized(request.query, result), indent=2))


if __name__ == "__main__":
    main()
