import json
from pathlib import Path

import pytest
from PIL import Image

from benchmarks.adaptive_benchmark import checkpoint, evidence_sets, measure, summarize
from benchmarks.adaptive_cases import build_cases
from contextpilot.core.adaptive import AdaptiveOptions, ModelCapabilities, adaptive_threshold, analyze_query
from contextpilot.multimodal_schemas import ImageInput, MultimodalOptimizationRequest
from contextpilot.optimization.evidence import validate_evidence
from contextpilot.optimization.image_compressor import ImageCompressor
from contextpilot.providers.ollama_provider import OllamaProvider
from test_multimodal_pipeline import engine, image_path, make_image
from test_tables import ledger


def test_query_analysis_detects_intents_and_explicit_sources(ledger, image_path):
    request = MultimodalOptimizationRequest(
        query="Compare total revenue in the ledger in Q1 and explain the chart and memo.",
        context="A memo.", images=[make_image(image_path)], tables=[ledger], strategy="automatic",
    )
    analysis = analyze_query(request)
    assert set(analysis.required) == {"text", "image", "table"}
    assert set(analysis.intents) >= {"comparison", "temporal", "visual", "cross_modal", "aggregation"}
    assert analysis.numerical and analysis.complexity >= 4
    assert all(0 <= score <= 1 for score in analysis.confidence.values())


def test_threshold_reserves_required_evidence():
    analysis = analyze_query(MultimodalOptimizationRequest(query="What happened?", context="Evidence"))
    threshold = adaptive_threshold([-0.8, 0.1, 0.2], 0.9, "aggressive", analysis, 20, True)
    assert -1 <= threshold <= 0.1


def test_underspecified_metric_uses_conservative_strategy(engine):
    request = MultimodalOptimizationRequest(
        query="What should we use for the regional figure?", strategy="automatic",
        context="The ledger contains a target and a measured value.",
    )
    _, trace = engine.optimize_with_trace(request)
    assert trace["query_analysis"]["ambiguous"]
    assert trace["strategy"] == "conservative"


@pytest.mark.parametrize("profile", ["fixed", "conservative", "balanced", "aggressive", "automatic"])
def test_all_profiles_are_usable(engine, profile):
    request = MultimodalOptimizationRequest(query="What is revenue?", context="Revenue is 75 USD.", strategy=profile)
    result, trace = engine.optimize_with_trace(request)
    assert "75 USD" in result.optimized_context
    assert trace["strategy"] in {"fixed", "conservative", "balanced", "aggressive"}


def test_conflicting_facts_and_required_source_ids_survive(engine):
    request = MultimodalOptimizationRequest(
        query="Compare revenue in the report.", strategy="automatic",
        context="Acme revenue rose to 75 USD. Acme revenue did not rise to 75 USD. Acme revenue rose to 76 USD.",
        required_sources={"text": {"1", "2", "3"}},
    )
    result, trace = engine.optimize_with_trace(request)
    assert "did not rise" in result.optimized_context
    assert "76 USD" in result.optimized_context
    assert trace["evidence_validation"]["passed"]
    assert trace["strategy"] == "conservative"


def test_dynamic_budget_reports_an_impossible_requirement(engine, image_path):
    engine.model_profile = ModelCapabilities(context_window=96, reserved_output_tokens=24,
                                             prompt_overhead_tokens=20, visual_tokens_per_image=128)
    request = MultimodalOptimizationRequest(
        query="Describe the image.", images=[make_image(image_path)],
        strategy="aggressive", required_sources={"image": {"IMG001"}},
    )
    result, trace = engine.optimize_with_trace(request)
    assert not result.selected_images
    assert trace["model_budget_satisfied"]
    assert trace["fallback_attempted"]
    assert "required source image:IMG001" in trace["evidence_validation"]["missing"]


def test_table_arithmetic_uses_complete_source_and_checks_serialization(engine, ledger):
    request = MultimodalOptimizationRequest(query="sum revenue", tables=[ledger], strategy="automatic", token_budget=90)
    result, trace = engine.optimize_with_trace(request)
    assert trace["evidence_validation"]["aggregate_source_coverage"] == {"ledger": True}
    assert result.selected_tables[0].row_ids == ledger.row_ids
    result.selected_tables[0].content = result.selected_tables[0].content.replace("1.25", "100")
    evidence = validate_evidence(request, analyze_query(request), result, trace)
    assert not evidence["passed"]


def test_three_modalities_keep_required_evidence(engine, image_path, ledger):
    request = MultimodalOptimizationRequest(
        query="Sum revenue in the table and describe the revenue image and memo.",
        context="Revenue is audited.", images=[make_image(image_path)],
        tables=[ledger], strategy="automatic", required_modalities={"text", "image", "table"},
        required_sources={"text": {"1"}, "image": {"IMG001"}, "table": {"ledger"}},
    )
    result, trace = engine.optimize_with_trace(request)
    assert trace["evidence_validation"]["passed"]
    assert result.estimated_context_tokens <= request.token_budget
    assert trace["model_budget"]["estimated_prompt_tokens"] > result.estimated_context_tokens
    assert trace["packing_actions"]


def test_local_compression_rejects_invented_sentences(engine):
    engine.text_engine.segmentation_strategy = "paragraph"
    engine.adaptive_options = AdaptiveOptions(
        text_compression="local", local_compressor=lambda query, text: "Revenue was 8 USD.",
    )
    request = MultimodalOptimizationRequest(query="What happened?", context="Revenue stayed unchanged.", strategy="aggressive")
    result = engine.optimize(request)
    assert result.optimized_context == "Revenue stayed unchanged."


def test_resizes_only_explicit_safe_photos(tmp_path):
    path = tmp_path / "photo.png"
    Image.effect_noise((700, 500), 65).convert("RGB").save(path)
    compressor = ImageCompressor(tmp_path / "optimized")
    photo = ImageInput(image_id="p", path=path, metadata={"kind": "photo", "text_free": True})
    optimized = compressor.compress_adaptive(photo, protect=False, max_edge=350)
    assert optimized["method"] == "resized_jpeg"
    assert max(optimized["dimensions"]) == 350
    assert optimized["optimized_size_bytes"] < optimized["original_size_bytes"]
    document = photo.model_copy(update={"metadata": {"kind": "chart"}})
    safe = compressor.compress_adaptive(document, protect=False, max_edge=350)
    assert safe["method"] != "resized_jpeg"
    assert "fallback" in safe


def test_visual_near_duplicate_needs_matching_verified_facts(tmp_path, engine):
    images = []
    for index, value in enumerate((4, 4, 5)):
        path = tmp_path / f"image-{index}.png"
        Image.new("RGB", (280, 280), (200, 100 + index, 50)).save(path)
        images.append(ImageInput(
            image_id=f"image-{index}", path=path, caption="Scene",
            metadata={"source_id": "same scene", "facts_verified": True, "facts": {"count": value}},
        ))
    _, trace = engine.optimize_with_trace(MultimodalOptimizationRequest(
        query="Show the image.", images=images, strategy="balanced",
    ))
    assert trace["retained_image_ids"] == ["image-0", "image-2"]


def test_required_table_row_precedes_relevance(engine, ledger):
    request = MultimodalOptimizationRequest(
        query="What is East revenue in the table?", tables=[ledger], strategy="aggressive",
        required_sources={"table": {"ledger:5"}},
    )
    result, trace = engine.optimize_with_trace(request)
    assert result.selected_tables[0].row_ids[0] == "5"
    assert trace["evidence_validation"]["passed"]


def test_measured_provider_usage_is_distinct_from_budget(engine, monkeypatch):
    request = MultimodalOptimizationRequest(query="What happened?", context="Revenue was published.", strategy="balanced")
    result = engine.optimize(request)

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "Published", "prompt_eval_count": 87, "eval_count": 7}

    def post(url, *, json, timeout):
        assert json["options"]["num_ctx"] == engine.model_profile.context_window
        return Response()

    monkeypatch.setattr("requests.post", post)
    response = OllamaProvider().generate_optimized(request.query, result)
    assert response["input_tokens"] == 87
    assert response["image_transport_base64_bytes"] == 0
    assert response["prompt_estimate_error"] == 87 - result.model_budget["estimated_prompt_tokens"]
    assert response["measured_model_budget_satisfied"]


def test_manifest_has_validated_splits_and_complete_modalities(tmp_path, engine):
    cases = build_cases()
    assert len(cases) == 60
    assert {case.split for case in cases} == {"development", "evaluation"}
    assert {case.domain for case in cases} == {"finance", "technology", "education", "healthcare", "environment"}
    assert {len(case.modalities) for case in cases} == {1, 2, 3}
    table_cases = [case for case in cases if case.tables and case.family != "strict_budget"]
    for case in table_cases:
        request = case.request(tmp_path)
        measured = measure(engine, case, request, "adaptive", None)
        assert measured["deterministic_aggregate_correct"], case.id


def test_benchmark_table_passthrough_and_incremental_results(tmp_path, engine):
    case = next(case for case in build_cases() if case.id == "finance-aggregation")
    request = case.request(tmp_path)
    raw = measure(engine, case, request, "raw", None)
    without_text = measure(engine, case, request, "text_image", None)
    assert without_text["estimated_context_tokens"] == raw["estimated_context_tokens"]
    assert without_text["evidence_recall"] == 1
    assert evidence_sets(case, request, None, {}, False, False)[1] == 3
    prefix = tmp_path / "checkpoint"
    checkpoint(prefix, {"config": "demo"}, [raw, without_text], final=True)
    report = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    assert len(report["rows"]) == 2
    assert report["rows"][1]["context_reduction_pct"] == 0
    assert Path(prefix.with_suffix(".csv")).exists()
    assert summarize([raw])["all"]["raw"]["p95_optimization_ms"] is None
