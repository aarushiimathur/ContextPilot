import json

from demo_multimodal import build_request

from contextpilot.core.multimodal_pipeline import (
    MultimodalContextPilot
)

from contextpilot.providers.ollama_provider import (
    OllamaProvider
)


def main():

    provider = OllamaProvider()

    if not provider.is_available():

        print("Ollama or Gemma 3 is unavailable.")

        print("Run: ollama pull gemma3:4b")

        return

    engine = MultimodalContextPilot()

    request = build_request()

    result, trace = engine.optimize_with_trace(
        request
    )

    print("\n========== BASELINE LLM ==========")

    baseline = provider.generate(
        query=request.query,

        context=request.context,

        image_paths=[
            image.path
            for image in request.images
        ]
    )

    print(json.dumps(baseline, indent=4))

    print("\n========== CONTEXTPILOT LLM ==========")

    optimized = provider.generate(
        query=request.query,

        context=result.optimized_context,

        image_paths=[
            image.path
            for image in result.selected_images
        ]
    )

    print(json.dumps(optimized, indent=4))

    print("\n========== COMPARISON ==========")

    before = baseline["input_tokens"]

    after = optimized["input_tokens"]

    if before is not None and after is not None and before:

        reduction = 100 * (before - after) / before

        print("Baseline prompt tokens:", before)

        print("Optimized prompt tokens:", after)

        print(f"Prompt token reduction: {reduction:.2f}%")

    print("Optimization latency:", result.latency_ms)

    print("Baseline LLM latency:", baseline["latency_ms"])

    print("Optimized LLM latency:", optimized["latency_ms"])

    print(
        "Total optimized latency:",
        result.latency_ms + optimized["latency_ms"]
    )


if __name__ == "__main__":
    main()
