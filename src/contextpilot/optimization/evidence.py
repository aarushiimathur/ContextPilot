import re
from dataclasses import replace

from contextpilot.optimization.table_compressor import render_table
from contextpilot.optimization.table_query import aggregate, filter_rows, infer_query
from contextpilot.preprocessing.table_loader import deduplicate


def facts(text):
    return re.findall(
        r"[$€£]?[-+]?\d[\d,.]*(?:%|[a-zA-Z]+)?|\b(?:no|not|never|without|except|"
        r"higher|lower|more|less|increase[ds]?|decrease[ds]?)\b|\b[A-Z][\w-]*",
        text,
    )


def safe_deduplicate(items, required):
    # Exact wording after whitespace and terminal punctuation normalization is the
    # only textual equivalence accepted without a verified source-specific assertion.
    seen = set()
    kept = []
    for item in items:
        text = " ".join(item.chunk.text.split())
        if text in seen and str(item.chunk.chunk_id) not in required:
            continue
        seen.add(text)
        kept.append(item)
    return kept


def compress_text(items, query, engine, method, local_compressor=None, protected=()):
    if method == "rules":
        candidates = engine.compressor.compress(items)
        return [
            simpler if str(original.chunk.chunk_id) not in protected
            and set(facts(original.chunk.text)).issubset(facts(simpler.chunk.text)) else original
            for original, simpler in zip(items, candidates, strict=True)
        ]
    keywords = set(re.findall(r"\b\w{3,}\b", query.casefold()))
    compressed = []
    for item in items:
        original = item.chunk.text
        sentences = engine.segmenter.split_sentences(original)
        if str(item.chunk.chunk_id) in protected:
            compressed.append(item)
            continue
        unique = list(dict.fromkeys(sentences))
        candidate = " ".join(unique)
        if method == "extractive":
            selected = [sentence for sentence in unique if facts(sentence) or
                        keywords.intersection(re.findall(r"\b\w+\b", sentence.casefold()))]
            candidate = " ".join(selected) if selected else original
        if method == "local" and local_compressor is not None:
            try:
                proposed = local_compressor(query, original)
                # Accept whole source sentences in source order only.
                requested = engine.segmenter.split_sentences(proposed)
                if requested == [sentence for sentence in unique if sentence in requested]:
                    candidate = " ".join(requested)
            except (TypeError, AttributeError, RuntimeError, OSError):
                candidate = original
        if not candidate or not set(facts(original)).issubset(facts(candidate)):
            candidate = original
        count = engine.counter.count(candidate)
        if count >= item.chunk.token_count:
            compressed.append(item)
        else:
            compressed.append(replace(item, chunk=replace(item.chunk, text=candidate, token_count=count)))
    return compressed


def validate_evidence(request, analysis, result, trace):
    selected_ids = {
        "text": set(trace["retained_text_chunk_ids"]),
        "image": set(trace["retained_image_ids"]),
        "table": set(trace["retained_table_ids"]),
    }
    selected_ids["table"].update(
        f"{table.table_id}:{row_id}" for table in result.selected_tables for row_id in table.row_ids
    )
    missing = [f"required modality {name}" for name in analysis.required if not selected_ids[name]]
    missing.extend(
        f"required source {name}:{source}"
        for name, identifiers in sorted(request.required_sources.items())
        for source in sorted(identifiers - selected_ids[name])
    )
    numerical = trace.get("changed_numeric_text", [])
    missing.extend(f"changed protected facts in text:{identifier}" for identifier in numerical)
    missing.extend(f"missing text evidence:{identifier}" for identifier in trace.get("missing_numeric_text", []))
    aggregate_checks = {}
    tables = {table.table_id: table for table in result.selected_tables}
    for source in request.tables:
        plan = request.table_queries.get(source.table_id)
        inferred, _ = infer_query(request.query, source) if plan is None or plan.aggregation is None else (None, False)
        if plan is None:
            plan = inferred
        elif inferred is not None:
            plan = plan.model_copy(update={"aggregation": inferred.aggregation})
        if plan is None or plan.aggregation is None:
            continue
        retained = tables.get(source.table_id)
        try:
            rows = filter_rows(source, deduplicate(source), plan.filters)
            headers, values, expected_ids = aggregate(source, rows, plan.aggregation)
            valid = bool(
                retained and retained.aggregated and retained.row_ids == expected_ids
                and retained.content.partition("\n")[2] == render_table(headers, values, retained.format)
            )
        except ValueError:
            valid = False
        aggregate_checks[source.table_id] = valid
        if not valid:
            missing.append(f"unavailable or incomplete aggregate {source.table_id}")
    budget_ok = all(trace[key] for key in ("text_budget_satisfied", "image_budget_satisfied",
                                            "byte_budget_satisfied", "model_budget_satisfied"))
    return {
        "missing": missing, "aggregate_source_coverage": aggregate_checks,
        "budget_compliant": budget_ok, "passed": not missing and budget_ok,
    }
