import numpy as np
import pytest

from PIL import Image

from contextpilot.multimodal_schemas import (
    ImageInput,
    MultimodalOptimizationRequest
)

from contextpilot.scoring.image_relevance import (
    ImageRelevanceScorer,
    ScoredImage
)

from contextpilot.optimization.image_exact_dedup import (
    ExactImageDeduplicator
)

from contextpilot.optimization.image_semantic_dedup import (
    SemanticImageDeduplicator
)

from contextpilot.optimization.image_compressor import (
    ImageCompressor
)

from contextpilot.fusion.late_fusion import LateFusion

from contextpilot.tokenization.multimodal_budget import (
    MultimodalBudgetManager
)

from contextpilot.core.pipeline import ContextPilot

from contextpilot.core.multimodal_pipeline import (
    MultimodalContextPilot
)

from contextpilot.providers.ollama_provider import (
    OllamaProvider
)

from benchmarks.multimodal_benchmark import (
    answer_evidence_recall,
    image_evidence_recall
)


class MockTextEncoder:

    def encode(self, text):

        if "revenue" in text.lower():

            return np.array(
                [1.0, 0.0],
                dtype=np.float32
            )

        return np.array(
            [0.0, 1.0],
            dtype=np.float32
        )

    def encode_batch(self, texts):

        if not texts:
            return np.empty((0, 2))

        return np.array([
            self.encode(text)
            for text in texts
        ])


class MockImageEncoder:

    def encode_batch(self, paths):

        return np.array([
            [1.0, 0.0]
            for _ in paths
        ])


@pytest.fixture
def image_path(tmp_path):

    path = tmp_path / "chart.png"

    Image.new(
        "RGB",
        (640, 480),
        "white"
    ).save(path)

    return path


def make_image(
    path,
    image_id="IMG001",
    value=100,
    verified=True
):

    return ImageInput(
        image_id=image_id,
        path=path,
        caption="Quarterly revenue",

        metadata={
            "facts_verified": verified,
            "facts": {
                "metric": "Revenue",
                "value": value
            }
        }
    )


def make_scored(image, score=0.9):

    return ScoredImage(
        image=image,
        relevance_score=score,
        embedding=np.array([1.0, 0.0])
    )


# IMAGE RELEVANCE TESTS

def test_image_relevance(image_path):

    scorer = ImageRelevanceScorer(
        MockTextEncoder()
    )

    results = scorer.score(
        "Revenue",
        [make_image(image_path)]
    )

    assert results[0].relevance_score == pytest.approx(1)


def test_irrelevant_image(image_path):

    scorer = ImageRelevanceScorer(
        MockTextEncoder()
    )

    image = ImageInput(
        image_id="IMG001",
        path=image_path,
        caption="Basketball"
    )

    results = scorer.score("Revenue", [image])

    assert scorer.filter(results) == []


def test_unknown_relevance(image_path):

    scorer = ImageRelevanceScorer(
        MockTextEncoder()
    )

    image = ImageInput(
        image_id="IMG001",
        path=image_path
    )

    results = scorer.score("Revenue", [image])

    assert results[0].relevance_score is None

    assert len(scorer.filter(results)) == 1


# EXACT DEDUPLICATION TESTS

def test_exact_duplicate(image_path):

    dedup = ExactImageDeduplicator()

    items = [
        make_scored(
            make_image(image_path, "IMG001")
        ),

        make_scored(
            make_image(image_path, "IMG002")
        )
    ]

    assert len(dedup.deduplicate(items)) == 1


def test_exact_preserve_metadata(image_path):

    dedup = ExactImageDeduplicator()

    items = [
        make_scored(
            make_image(image_path, "IMG001", 100)
        ),

        make_scored(
            make_image(image_path, "IMG002", 200)
        )
    ]

    assert len(dedup.deduplicate(items)) == 2


# SEMANTIC DEDUPLICATION TESTS

def test_semantic_duplicate(image_path):

    dedup = SemanticImageDeduplicator()

    items = [
        make_scored(
            make_image(image_path, "IMG001")
        ),

        make_scored(
            make_image(image_path, "IMG002")
        )
    ]

    assert len(dedup.deduplicate(items)) == 1


def test_semantic_preserve_numbers(image_path):

    dedup = SemanticImageDeduplicator()

    items = [
        make_scored(
            make_image(image_path, "IMG001", 100)
        ),

        make_scored(
            make_image(image_path, "IMG002", 200)
        )
    ]

    assert len(dedup.deduplicate(items)) == 2


def test_unverified_facts(image_path):

    dedup = SemanticImageDeduplicator()

    items = [
        make_scored(
            make_image(
                image_path,
                "IMG001",
                verified=False
            )
        ),

        make_scored(
            make_image(
                image_path,
                "IMG002",
                verified=False
            )
        )
    ]

    assert len(dedup.deduplicate(items)) == 2


def test_low_visual_similarity(image_path):

    dedup = SemanticImageDeduplicator()

    first = make_scored(
        make_image(image_path, "IMG001")
    )

    second = make_scored(
        make_image(image_path, "IMG002")
    )

    second.embedding = np.array([0.0, 1.0])

    assert len(
        dedup.deduplicate([first, second])
    ) == 2


# COMPRESSION TESTS

def test_compression_size(image_path, tmp_path):

    compressor = ImageCompressor(
        output_dir=tmp_path / "optimized"
    )

    result = compressor.compress(image_path)

    assert (
        result["optimized_size_bytes"]
        <= result["original_size_bytes"]
    )


def test_compression_preserves_pixels(
    image_path,
    tmp_path
):

    compressor = ImageCompressor(
        output_dir=tmp_path / "optimized"
    )

    result = compressor.compress(image_path)

    with Image.open(image_path) as original:

        with Image.open(result["path"]) as optimized:

            assert np.array_equal(
                np.array(original.convert("RGB")),
                np.array(optimized.convert("RGB"))
            )


# FUSION TESTS

def test_fusion_ranking(image_path):

    fusion = LateFusion()

    images = [
        make_scored(
            make_image(image_path, "IMG001"),
            0.5
        ),

        make_scored(
            make_image(image_path, "IMG002"),
            0.9
        )
    ]

    ranked = fusion.fuse([], images)

    assert ranked[0].item_id == "IMG002"


def test_invalid_fusion_weights():

    with pytest.raises(ValueError):

        LateFusion(0, 0)


# BUDGET TESTS

def test_image_count_budget(image_path):

    fusion = LateFusion()

    images = [
        make_scored(
            make_image(image_path, "IMG001")
        ),

        make_scored(
            make_image(image_path, "IMG002")
        )
    ]

    fused = fusion.fuse([], images)

    manager = MultimodalBudgetManager()

    result = manager.pack(
        fused_items=fused,
        token_budget=100,
        max_images=1,
        max_image_bytes=1000,

        compressed_images={
            "IMG001": {
                "optimized_size_bytes": 100
            },

            "IMG002": {
                "optimized_size_bytes": 100
            }
        }
    )

    assert len(result["image_items"]) == 1


def test_image_byte_budget(image_path):

    fusion = LateFusion()

    fused = fusion.fuse(
        [],
        [make_scored(make_image(image_path))]
    )

    manager = MultimodalBudgetManager()

    result = manager.pack(
        fused_items=fused,
        token_budget=100,
        max_images=5,
        max_image_bytes=50,

        compressed_images={
            "IMG001": {
                "optimized_size_bytes": 100
            }
        }
    )

    assert result["image_items"] == []


# INTEGRATION TESTS

@pytest.fixture
def engine(tmp_path):

    return MultimodalContextPilot(
        text_engine=ContextPilot(
            encoder=MockTextEncoder()
        ),

        image_encoder=MockImageEncoder(),

        output_dir=tmp_path / "optimized",

        enable_ocr=False
    )


def test_multimodal_pipeline(engine, image_path):

    request = MultimodalOptimizationRequest(
        query="Revenue",

        context=(
            "Revenue increased. "
            "Java supports OOP."
        ),

        images=[make_image(image_path)],

        token_budget=20,
        max_images=1
    )

    result, trace = engine.optimize_with_trace(
        request
    )

    assert "Revenue" in result.optimized_context

    assert "Java" not in result.optimized_context

    assert result.optimized_image_count == 1

    assert trace["text_budget_satisfied"]

    assert trace["image_budget_satisfied"]

    assert trace["byte_budget_satisfied"]


def test_image_only_pipeline(engine, image_path):

    request = MultimodalOptimizationRequest(
        query="Revenue",
        images=[make_image(image_path)]
    )

    result = engine.optimize(request)

    assert result.optimized_context == ""

    assert result.optimized_image_count == 1


def test_text_only_pipeline(engine):

    request = MultimodalOptimizationRequest(
        query="Revenue",
        context="Revenue increased."
    )

    result = engine.optimize(request)

    assert result.optimized_context

    assert result.selected_images == []


# LLM PROVIDER TESTS

def test_llm_provider(monkeypatch):

    class MockResponse:

        def raise_for_status(self):
            pass

        def json(self):

            return {
                "response": "Revenue increased.",
                "prompt_eval_count": 100,
                "eval_count": 10
            }

    monkeypatch.setattr(
        "requests.post",
        lambda *args, **kwargs: MockResponse()
    )

    provider = OllamaProvider()

    result = provider.generate("Revenue?")

    assert result["total_tokens"] == 110

    assert result["answer"] == "Revenue increased."


# EVALUATION TESTS

def test_answer_evidence():

    assert answer_evidence_recall(
        "Revenue increased from 50 to 100.",
        ["50", "100"]
    ) == 1.0


def test_answer_evidence_partial():

    assert answer_evidence_recall(
        "Revenue was 50.",
        ["50", "100"]
    ) == 0.5


def test_image_evidence():

    assert image_evidence_recall(
        ["IMG002"],
        [["IMG001", "IMG002", "IMG003"]]
    ) == 1.0
