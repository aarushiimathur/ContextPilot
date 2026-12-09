import json

from contextpilot.core.pipeline import ContextPilot
from contextpilot.schemas import OptimizationRequest


def main():

    print("Initializing ContextPilot...")

    engine = ContextPilot(
        relevance_threshold=0.35,
        semantic_threshold=0.90,
        max_chunk_tokens=128
    )

    request = OptimizationRequest(
        query="What are the advantages of renewable energy?",

        context=(
            "It is important to note that renewable energy "
            "reduces greenhouse gas emissions. "
            "Solar energy reduces dependence on fossil fuels. "
            "Java supports object-oriented programming. "
            "Renewable energy reduces greenhouse gas emissions. "
            "Renewable energy helps lower greenhouse gas emissions. "
            "Renewable energy improves energy security. "
            "Wind energy creates employment opportunities. "
            "Python is a popular programming language."
        ),

        token_budget=40
    )

    result, trace = engine.optimize_with_trace(
        request
    )

    print("\n========== USER QUERY ==========")
    print(request.query)

    print("\n========== ORIGINAL CONTEXT ==========")
    print(request.context)

    print("\n========== RELEVANCE SCORES ==========")

    for item in trace["relevance_scores"]:

        print(
            f"Chunk {item['chunk_id']} | "
            f"{item['score']:.4f} | "
            f"{item['text']}"
        )

    print("\n========== PIPELINE STATISTICS ==========")

    for key, value in trace.items():

        if key != "relevance_scores":
            print(f"{key}: {value}")

    print("\n========== OPTIMIZED CONTEXT ==========")
    print(result.optimized_context)

    print("\n========== FINAL RESULT ==========")

    print(
        json.dumps(
            result.model_dump(),
            indent=4
        )
    )


if __name__ == "__main__":
    main()
