import argparse
import json

from contextpilot.core.adaptive import AdaptiveOptions, ModelCapabilities
from contextpilot.core.multimodal_pipeline import MultimodalContextPilot
from contextpilot.providers.ollama_provider import OllamaProvider
from demo_tables import build_request


def main():
    parser = argparse.ArgumentParser(description="Run the adaptive optimizer on the synthetic ledger and chart")
    parser.add_argument("--strategy", default="automatic",
                        choices=("fixed", "conservative", "balanced", "aggressive", "automatic"))
    parser.add_argument("--table-only", action="store_true")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--token-budget", type=int, default=128)
    parser.add_argument("--context-window", type=int, default=8192)
    parser.add_argument("--output-reserve", type=int, default=256)
    parser.add_argument("--text-compression", choices=("auto", "rules", "extractive", "redundant", "local"),
                        default="auto")
    args = parser.parse_args()
    if args.token_budget <= 0 or args.context_window <= 0 or args.output_reserve < 0:
        parser.error("Budgets must be nonnegative with a positive token budget and context window")
    provider = OllamaProvider(num_ctx=args.context_window)
    if (args.llm or args.text_compression == "local") and not provider.is_available():
        parser.error("Local Ollama with gemma3:4b is required")
    request = build_request(table_only=args.table_only).model_copy(
        update={"strategy": args.strategy, "token_budget": args.token_budget}
    )
    engine = MultimodalContextPilot(
        enable_ocr=False,
        adaptive_options=AdaptiveOptions(
            text_compression=args.text_compression,
            local_compressor=provider.compress_extractively if args.text_compression == "local" else None,
        ),
        model_profile=ModelCapabilities(
            context_window=args.context_window, reserved_output_tokens=args.output_reserve,
        ),
    )
    result, trace = engine.optimize_with_trace(request)
    print(result.build_llm_context())
    print(json.dumps(trace, indent=2))
    if args.llm:
        print(json.dumps(provider.generate_optimized(request.query, result), indent=2))


if __name__ == "__main__":
    main()
