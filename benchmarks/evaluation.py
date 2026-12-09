import re


def normalize(text):

    return re.sub(
        r"\s+",
        " ",
        text.casefold()
    ).strip()


def contains_evidence(text, alternatives):

    normalized_text = normalize(text)

    return any(
        normalize(phrase) in normalized_text
        for phrase in alternatives
        if phrase.strip()
    )


def evidence_recall(
    optimized_context,
    required_evidence
):

    if not required_evidence:
        return 0.0

    matched = sum(
        contains_evidence(
            optimized_context,
            alternatives
        )
        for alternatives in required_evidence
    )

    return matched / len(required_evidence)


def evidence_precision(
    retained_chunks,
    required_evidence
):

    if not retained_chunks:
        return 0.0

    relevant_chunks = sum(
        any(
            contains_evidence(chunk, alternatives)
            for alternatives in required_evidence
        )
        for chunk in retained_chunks
    )

    return relevant_chunks / len(retained_chunks)


def f1_score(precision, recall):

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def compression_ratio(
    original_tokens,
    optimized_tokens
):

    if original_tokens == 0:
        return 0.0

    return optimized_tokens / original_tokens


def evaluate_case(
    result,
    trace,
    case,
    retained_chunks
):

    recall = evidence_recall(
        result.optimized_context,
        case["required_evidence"]
    )

    precision = evidence_precision(
        retained_chunks,
        case["required_evidence"]
    )

    return {
        "id": case["id"],
        "domain": case["domain"],

        "original_tokens": result.original_tokens,

        "optimized_tokens": result.optimized_tokens,

        "token_reduction_percent": (
            result.token_reduction_percent
        ),

        "evidence_precision": precision,

        "evidence_recall": recall,

        "evidence_f1": f1_score(
            precision,
            recall
        ),

        "compression_ratio": compression_ratio(
            result.original_tokens,
            result.optimized_tokens
        ),

        "budget_satisfied": trace["budget_satisfied"],

        "latency_ms": trace["latency_ms"]
    }
