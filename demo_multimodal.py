import json

from demo_visual import generate_sample_images

from contextpilot.core.multimodal_pipeline import (
    MultimodalContextPilot
)

from contextpilot.multimodal_schemas import (
    ImageInput,
    MultimodalOptimizationRequest
)


def build_request():

    paths = generate_sample_images()

    revenue_facts = {
        "facts_verified": True,
        "facts": {
            "metric": "Revenue",
            "periods": ["Q1", "Q2", "Q3", "Q4"],
            "values": [50, 65, 80, 100]
        }
    }

    profit_facts = {
        "facts_verified": True,
        "facts": {
            "metric": "Profit",
            "periods": ["Q1", "Q2", "Q3", "Q4"],
            "values": [20, 35, 25, 40]
        }
    }

    images = [
        ImageInput(
            image_id="IMG001",
            path=paths[0],
            caption="Quarterly revenue chart",
            metadata=revenue_facts
        ),

        ImageInput(
            image_id="IMG002",
            path=paths[1],
            caption="Quarterly revenue chart",
            metadata=revenue_facts
        ),

        ImageInput(
            image_id="IMG003",
            path=paths[2],
            caption="Quarterly revenue chart",
            metadata=revenue_facts
        ),

        ImageInput(
            image_id="IMG004",
            path=paths[3],
            caption="Quarterly profit chart",
            metadata=profit_facts
        ),

        ImageInput(
            image_id="IMG005",
            path=paths[4],
            caption="Orange circle on blue background"
        )
    ]

    return MultimodalOptimizationRequest(
        query="How did quarterly revenue change?",

        context=(
            "It is important to note that revenue increased "
            "from Q1 to Q4. "
            "The company reported consistent revenue growth. "
            "Revenue increased from Q1 to Q4. "
            "Java is an object-oriented programming language. "
            "The office has blue walls."
        ),

        images=images,

        token_budget=64,

        max_images=2
    )


def main():

    print("Initializing multimodal ContextPilot...")

    engine = MultimodalContextPilot()

    request = build_request()

    result, trace = engine.optimize_with_trace(
        request
    )

    print("\n========== QUERY ==========")

    print(request.query)

    print("\n========== OPTIMIZED TEXT ==========")

    print(result.optimized_context)

    print("\n========== SELECTED IMAGES ==========")

    for image in result.selected_images:

        print(
            image.image_id,
            image.path,
            image.relevance_score
        )

    print("\n========== PIPELINE TRACE ==========")

    print(json.dumps(trace, indent=4))

    print("\n========== FINAL RESULT ==========")

    print(
        json.dumps(
            result.model_dump(mode="json"),
            indent=4
        )
    )


if __name__ == "__main__":
    main()
