import pytest

from benchmarks.evaluation import (
    evidence_recall,
    evidence_precision,
    f1_score,
    compression_ratio
)


def test_full_recall():

    context = "Solar energy reduces emissions."

    evidence = [
        ["reduces emissions"]
    ]

    assert evidence_recall(context, evidence) == 1.0


def test_partial_recall():

    context = "Solar energy reduces emissions."

    evidence = [
        ["reduces emissions"],
        ["creates jobs"]
    ]

    assert evidence_recall(context, evidence) == 0.5


def test_alternative_evidence():

    context = "Solar energy lowers emissions."

    evidence = [
        ["reduces emissions", "lowers emissions"]
    ]

    assert evidence_recall(context, evidence) == 1.0


def test_precision():

    chunks = [
        "Solar energy reduces emissions.",
        "Java supports OOP."
    ]

    evidence = [
        ["reduces emissions"]
    ]

    assert evidence_precision(chunks, evidence) == 0.5


def test_f1():

    assert f1_score(1.0, 0.5) == pytest.approx(
        2 / 3
    )


def test_compression_ratio():

    assert compression_ratio(100, 40) == 0.4
