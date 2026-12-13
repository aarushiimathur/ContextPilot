import base64
import json
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from contextpilot.streamlit_ui.runtime import BENCHMARKS, csv_bytes, json_bytes, source_label


def read_report(directory, name):
    path = Path(directory) / (name + ".json")
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, digits=0):
    return "—" if value is None else f"{value:,.{digits}f}"


def percent(value):
    return "—" if value is None else f"{value:.1f}%"


def private_image(data, caption):
    # Do not register session evidence in Streamlit's shared media endpoint.
    encoded = base64.b64encode(data).decode("ascii")
    label = escape(caption or "Evidence image", quote=True)
    st.html(f'<figure><img src="data:image/jpeg;base64,{encoded}" alt="{label}" '
            f'style="max-width:100%;height:auto"><figcaption>{label}</figcaption></figure>')


def private_download(label, data, name, mime):
    # All dynamic content is escaped or base64. The iframe receives the data
    # over this session's WebSocket, with no shared media download URL.
    encoded = base64.b64encode(data).decode("ascii")
    components.html(
        f'<a download="{escape(name, quote=True)}" href="data:{mime};base64,{encoded}" '
        'style="display:inline-flex;background:#fff;color:#142d40;border:1px solid #bacbd5;'
        'padding:.55rem .85rem;border-radius:.55rem;font:600 14px system-ui;text-decoration:none">'
        f'{escape(label)}</a>',
        height=48,
    )


def overview(directory, mode, pool):
    st.title("ContextPilot")
    st.write("Optimize text, images, tables and documents before sending evidence to a language model.")
    with st.container(border=True):
        st.subheader("How evidence moves")
        for cell, description in zip(st.columns(4), (
            "**Ingest**  \nExtract and validate evidence",
            "**Rank**  \nFixed or adaptive relevance",
            "**Pack**  \nContext and image budgets",
            "**Generate**  \nOptional model",
        )):
            cell.markdown(description)
    st.subheader("Measured synthetic benchmarks")
    try:
        report = read_report(directory, "adaptive_fast")
        adaptive = report["summary"]["evaluation"]["adaptive"]
        a, b, c = st.columns(3)
        a.metric("Fast benchmark runs", len(report["rows"]))
        b.metric("Held-out adaptive recall", percent(adaptive["mean_evidence_recall"] * 100))
        c.metric("Held-out budget compliance", percent(adaptive["mean_budget_compliant"] * 100))
    except (FileNotFoundError, ValueError, KeyError):
        st.info("Saved benchmark highlights are unavailable.")
    st.subheader("Workspace status")
    st.write(f"Text encoder: {'loaded' if pool.text is not None else 'loads on first run'}  ·  "
             f"Image encoder: {'loaded' if pool.image is not None else 'loads when needed'}")
    st.caption(f"Generation selection: {mode}. Synthetic evidence metrics describe the saved benchmark cases.")


def preview_files(previews, thumbnails):
    for file in previews:
        with st.expander(file["filename"]):
            body = file["preview"]
            st.caption(f"{file['kind'].title()} · {file['size']:,} bytes")
            if file["kind"] == "document":
                pages = f"{body['page_count']} pages · " if body.get("page_count") is not None else ""
                st.write(f"Extracted · {pages}{body['text_count']} text blocks · {body['image_count']} images · {body['table_count']} tables")
            for warning in body.get("warnings", []):
                st.warning(warning)
            if body.get("text"):
                st.text(body["text"])
            for table in body.get("tables", [body] if file["kind"] == "table" else []):
                label = source_label(table.get("location", {}))
                st.caption(f"{label + ' · ' if label else ''}{table['row_count']:,} source rows")
                st.dataframe(pd.DataFrame(table["rows"], columns=table["columns"]), hide_index=True)
            for image_id in file.get("images", []):
                data, caption = thumbnails[image_id]
                private_image(data, caption)


def active_result(data):
    return data.get("optimized", data)


def explorer(data, thumbnails):
    st.title("Optimization Explorer")
    if not data:
        st.info("Run an optimization in Query Playground.")
        return
    run = active_result(data)
    evidence, trace = run["result"], run["trace"]
    st.subheader(f"Strategy: {run['strategy'].title()}")
    for reason in trace.get("decision_reasons", []):
        st.write(reason)
    if trace.get("fallback_attempted"):
        st.caption("Conservative fallback selected." if trace.get("fallback_used") else "Conservative fallback evaluated.")
    for warning in run["warnings"]:
        st.warning(warning)
    original, selected, sources = st.tabs(["Original context", "Optimized context", "Evidence"])
    original.code(run["original_context"], language=None)
    selected.code(evidence["optimized_context"], language=None)
    for table in evidence["selected_tables"]:
        selected.code(table["content"], language=None)
    with sources:
        for chunk in run["text_chunks"]:
            label = "Retained" if chunk["retained"] else "Removed"
            with st.expander(f"{label} text · Chunk {chunk['id']}"):
                st.text(chunk["text"])
                if chunk.get("action"):
                    st.caption(chunk["action"])
                for source in chunk.get("sources", []):
                    st.caption(source_label(source))
        retained = {image["image_id"]: image for image in evidence["selected_images"]}
        relevance = {row["image_id"]: row["score"] for row in trace.get("image_relevance_scores", [])}
        for image in run["original_images"]:
            selected_image = retained.get(image["id"])
            with st.expander(("Retained" if selected_image else "Removed") + " image · " + image["filename"]):
                if image["id"] in thumbnails:
                    private_image(thumbnails[image["id"]][0], image.get("caption"))
                if image.get("source"):
                    st.caption(source_label(image["source"]))
                st.write(f"Relevance: {number(relevance.get(image['id']), 3)}")
                if selected_image:
                    st.write(f"Image bytes: {selected_image['original_size_bytes']:,} → {selected_image['optimized_size_bytes']:,}")
                action = trace.get("image_actions", {}).get(image["id"])
                if action:
                    st.json(action, expanded=False)
        retained_tables = {table["table_id"]: table for table in evidence["selected_tables"]}
        for original_table in run["original_tables"]:
            table_id = original_table["table_id"]
            table = retained_tables.get(table_id)
            with st.expander(("Retained" if table else "Removed") + " table · " + table_id):
                if original_table.get("source"):
                    st.caption(source_label(original_table["source"]))
                details = trace.get("tables", {}).get(table_id, {})
                if details.get("filters"):
                    st.write("Applied filters")
                    st.json(details["filters"], expanded=False)
                if table:
                    st.write("Columns: " + ", ".join(column["name"] for column in table["columns"]))
                    st.write("Source row IDs: " + ", ".join(table["row_ids"][:100]))
                    if table["aggregated"]:
                        st.caption("Deterministic aggregate")
                    st.code(table["content"], language=None)
        if trace.get("fusion_ranking"):
            st.dataframe(trace["fusion_ranking"], hide_index=True)
    checks = {name.replace("_", " "): value for name, value in trace.items() if name.endswith("_budget_satisfied")}
    if checks:
        st.subheader("Budget checks")
        st.dataframe([{"Limit": name, "Within budget": value} for name, value in checks.items()], hide_index=True)


def analytics_rows(data):
    run = active_result(data)
    measured = run.get("generation") or {}
    result, metrics = run["result"], run["metrics"]

    def reduction(before, after):
        return 100 * (1 - after / before) if before else None

    rows = [
        {"Metric": "Context tokens (estimate)", "Original": metrics["original_context_tokens"], "Optimized": metrics["optimized_context_tokens"]},
        {"Metric": "Context reduction (%)", "Optimized": metrics["context_reduction_percent"]},
        {"Metric": "Prompt tokens (provider)", "Original": (data.get("baseline") or {}).get("generation", {}).get("input_tokens"),
         "Optimized": measured.get("input_tokens")},
        {"Metric": "Output tokens (provider)", "Original": (data.get("baseline") or {}).get("generation", {}).get("output_tokens"),
         "Optimized": measured.get("output_tokens")},
        {"Metric": "Image count", "Original": result["original_image_count"], "Optimized": result["optimized_image_count"]},
        {"Metric": "Image count reduction (%)", "Optimized": result["image_reduction_percent"]},
        {"Metric": "Image disk bytes", "Original": result["original_image_bytes"], "Optimized": result["optimized_image_bytes"]},
        {"Metric": "Image disk byte reduction (%)",
         "Optimized": reduction(result["original_image_bytes"], result["optimized_image_bytes"])},
        {"Metric": "Table tokens (estimate)", "Original": result["original_table_tokens"], "Optimized": result["optimized_table_tokens"]},
        {"Metric": "Table token reduction (%)",
         "Optimized": reduction(result["original_table_tokens"], result["optimized_table_tokens"])},
        {"Metric": "Optimization latency (ms)", "Optimized": metrics["optimization_ms"]},
        {"Metric": "Model latency (ms)", "Original": (data.get("baseline") or {}).get("generation", {}).get("latency_ms"),
         "Optimized": measured.get("latency_ms")},
        {"Metric": "End-to-end latency (ms)", "Optimized": metrics["end_to_end_ms"]},
        {"Metric": "Budget compliance", "Optimized": "Within budget" if metrics["budget_compliant"] else "Exceeded"},
    ]
    return rows


def analytics(data):
    st.title("Analytics Dashboard")
    if not data:
        st.info("Run an optimization in Query Playground.")
        return
    run = active_result(data)
    rows = analytics_rows(data)
    metrics = run["metrics"]
    a, b, c = st.columns(3)
    a.metric("Original context tokens", number(metrics["original_context_tokens"]))
    b.metric("Optimized context tokens", number(metrics["optimized_context_tokens"]))
    c.metric("Estimated reduction", percent(metrics["context_reduction_percent"]))
    st.bar_chart(pd.DataFrame({"Context tokens (estimate)": [metrics["original_context_tokens"],
                                                            metrics["optimized_context_tokens"]]},
                              index=["Original", "Optimized"]))
    st.dataframe([{key: str(value) if value is not None else "—" for key, value in row.items()} for row in rows],
                 hide_index=True)
    if "baseline" in data:
        for label, usage in (("Raw answer", data["baseline"]["generation"]), ("Optimized answer", run["generation"])):
            st.subheader(label)
            if usage.get("error"):
                st.warning(usage["error"]["message"])
            elif usage.get("answer"):
                st.text(usage["answer"])
    a, b = st.columns(2)
    with a:
        private_download("Export result JSON", json_bytes(data), "contextpilot-result.json", "application/json")
    with b:
        private_download("Export analytics CSV", csv_bytes(rows), "contextpilot-analytics.csv", "text/csv")


def benchmarks(directory):
    st.title("Benchmark Dashboard")
    st.caption("Saved synthetic benchmark results. Evidence precision and recall use case-level ground truth.")
    selected = st.selectbox("Saved report", list(BENCHMARKS))
    identifier = BENCHMARKS[selected]
    try:
        report = read_report(directory, identifier)
    except (ValueError, OSError):
        st.info("This saved report is unavailable.")
        return
    if report.get("summary"):
        splits = report["summary"]
        default = list(splits).index("evaluation") if "evaluation" in splits else 0
        split = st.selectbox("Case split", list(splits), index=default)
        rows = [
            {"Variant": name, "Runs": row.get("runs"), "Estimated context": row.get("mean_estimated_context_tokens"),
             "Measured prompt": row.get("mean_actual_prompt_tokens"), "Evidence precision": row.get("mean_evidence_precision"),
             "Evidence recall": row.get("mean_evidence_recall"),
             "Numeric correct": row.get("mean_numerical_answer_correct") if identifier == "adaptive_smoke"
             else row.get("mean_deterministic_aggregate_correct"),
             "Median prep ms": row.get("median_optimization_ms"), "Median model ms": row.get("median_llm_ms")}
            for name, row in splits[split].items()
        ]
        base = [row for row in rows if not row["Variant"].startswith("without_")]
        st.bar_chart(pd.DataFrame(base).set_index("Variant")[["Estimated context", "Measured prompt"]].dropna(axis=1, how="all"))
        st.dataframe(base, hide_index=True)
        ablations = [row for row in rows if row["Variant"].startswith("without_")]
        if ablations:
            st.subheader("Adaptive ablations")
            st.dataframe(ablations, hide_index=True)
    else:
        for case in report.get("cases", []):
            st.subheader(case["name"].replace("_", " ").title())
            st.dataframe([{
                "Variant": row["mode"], "Estimated context": row.get("estimated_context_tokens"),
                "Measured prompt": (row.get("llm") or {}).get("input_tokens"),
                "LLM latency (ms)": (row.get("llm") or {}).get("latency_ms"),
                "Evidence recall": row.get("mean_evidence_retention"),
                "Numeric correct": row.get("llm_total_correct"),
            } for row in case["measurements"]], hide_index=True)
    a, b = st.columns(2)
    a.download_button("Export benchmark JSON", json_bytes(report), identifier + ".json", "application/json")
    csv_path = Path(directory) / (identifier + ".csv")
    if csv_path.is_file():
        b.download_button("Export benchmark CSV", csv_path.read_bytes(), identifier + ".csv", "text/csv")
