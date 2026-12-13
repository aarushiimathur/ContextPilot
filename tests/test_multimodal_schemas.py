import pytest

from pydantic import ValidationError

from contextpilot.multimodal_schemas import (
    ImageInput,
    MultimodalOptimizationRequest
)


def make_image():

    return ImageInput(
        image_id="IMG001",
        path="sample.png"
    )


def test_text_only():

    request = MultimodalOptimizationRequest(
        query="Revenue",
        context="Revenue increased."
    )

    assert request.context
    assert request.images == []


def test_image_only():

    request = MultimodalOptimizationRequest(
        query="Revenue",
        images=[make_image()]
    )

    assert len(request.images) == 1


def test_multimodal_input():

    request = MultimodalOptimizationRequest(
        query="Revenue",
        context="Revenue increased.",
        images=[make_image()]
    )

    assert request.context
    assert len(request.images) == 1


def test_empty_query():

    with pytest.raises(ValidationError):

        MultimodalOptimizationRequest(
            query=" ",
            context="Revenue increased."
        )


def test_no_context():

    with pytest.raises(ValidationError):

        MultimodalOptimizationRequest(
            query="Revenue"
        )


def test_invalid_budget():

    with pytest.raises(ValidationError):

        MultimodalOptimizationRequest(
            query="Revenue",
            context="Revenue increased.",
            token_budget=0
        )


def test_duplicate_image_ids():

    with pytest.raises(ValidationError):

        MultimodalOptimizationRequest(
            query="Revenue",
            images=[
                make_image(),
                make_image()
            ]
        )


def test_invalid_max_images():

    with pytest.raises(ValidationError):

        MultimodalOptimizationRequest(
            query="Revenue",
            images=[make_image()],
            max_images=-1
        )
