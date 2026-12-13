import time
from collections import deque
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from contextpilot.api.errors import ApiError
from contextpilot.streamlit_ui.public_gemini import MAX_GENERATION_OUTPUT
from contextpilot.streamlit_ui.runtime import (
    FORMATS, MAX_BYTES, MAX_FILES, MAX_IMAGES, MAX_OUTPUT, MAX_TOKENS, RateWindow, evidence_key, source_label,
)
from contextpilot.streamlit_ui.views import active_result, preview_files


EXAMPLES = {
    "Text question": ("Who approved the purchase?", "Lee approved the purchase. The draft was archived.", ()),
    "Chart question": ("What is the Q4 value in the quarterly revenue chart?", "", ("images/revenue.png",)),
    "Ledger total": ("sum revenue", "", ("application_ledger.csv",)),
    "Text, image and ledger": ("What does the East memo say about accounting, and what is the chart's Q4 value?",
                               "", ("application_notes.txt", "images/revenue.png", "application_ledger.csv")),
    "Report, memo, chart and ledger": (
        "What codename does the PDF record, and which accounting basis does the Word memo confirm?", "",
        ("documents/meridian_report.pdf", "documents/meridian_memo.docx", "images/revenue.png", "application_ledger.csv"),
    ),
}


def clear_evidence():
    for key in ("files", "query", "context", "preview", "result", "result_thumbnails", "last_evidence", "upload_error"):
        st.session_state.pop(key, None)
    st.session_state["revision"] = st.session_state.get("revision", 0) + 1


def load_example(root, label):
    query, text, paths = EXAMPLES[label]
    clear_evidence()
    st.session_state.update(query=query, context=text, files=[
        (Path(path).name, (root / "data/samples" / path).read_bytes()) for path in paths
    ], last_evidence=time.monotonic())


def uploads_changed(key):
    files = st.session_state.get(key) or []
    st.session_state.pop("preview", None)
    st.session_state["last_evidence"] = time.monotonic()
    if len(files) > MAX_FILES or sum(file.size for file in files) > MAX_BYTES:
        st.session_state["files"] = []
        st.session_state["upload_error"] = "Use at most eight files and 12 MiB of uploads."
        return
    st.session_state.pop("upload_error", None)
    st.session_state["files"] = [(file.name, file.getvalue()) for file in files]


def remember(field, key):
    st.session_state[field] = st.session_state[key]
    st.session_state["last_evidence"] = time.monotonic()


def inspect_controls(files):
    preview = st.session_state.get("preview")
    if not preview or preview[0] != evidence_key(files):
        if files:
            st.caption("Inspect uploads to view extracted material and configure table filters or aggregates.")
        return {}
    _, previews, thumbnails = preview
    plans = {}
    with st.container(border=True):
        st.subheader("Upload previews")
        preview_files(previews, thumbnails)
        for index, file in enumerate(previews):
            body = file["preview"]
            tables = body.get("tables", [body] if file["kind"] == "table" else [])
            for table_index, table in enumerate(tables):
                label = source_label(table.get("location", {}))
                with st.expander(f"Table plan · {file['filename']}" + (f" · {label}" if label else "")):
                    prefix = f"{st.session_state.get('revision', 0)}_{preview[0]}_{index}_{table_index}"
                    columns = table["columns"]
                    operation = st.radio("Aggregate", ["Infer from query", "sum", "count", "mean", "min", "max",
                                                        "compare", "percent_change"], key=f"operation_{prefix}", horizontal=True)
                    measure = None
                    group_by = []
                    aggregate = None
                    if operation != "Infer from query":
                        if operation != "count":
                            suggested = next((i for i, column in enumerate(columns)
                                              if column.casefold() == "revenue"), 0)
                            measure = st.selectbox("Measure column", columns, index=suggested, key=f"measure_{prefix}")
                        if operation in {"compare", "percent_change"}:
                            group_by = [st.selectbox("Compare within column", columns, key=f"compare_group_{prefix}")]
                            before = st.text_input("Baseline value", key=f"before_{prefix}")
                            after = st.text_input("Target value", key=f"after_{prefix}")
                            aggregate = {"baseline": before, "target": after} if before and after else None
                        else:
                            group_by = st.multiselect("Group by", columns, key=f"group_{prefix}")
                            aggregate = {}
                        if aggregate is not None:
                            aggregate.update(operation=operation, column=measure, group_by=group_by)
                    filter_column = st.selectbox("Filter column", ["No filter", *columns], key=f"filter_{prefix}")
                    filters = []
                    if filter_column != "No filter":
                        op = st.selectbox("Filter operator", ["=", "!=", ">", ">=", "<", "<=", "quarter"], key=f"op_{prefix}")
                        value = st.text_input("Filter value", key=f"value_{prefix}", placeholder="2025 Q1")
                        if value.strip():
                            filters.append({"column": filter_column, "op": op, "value": value.strip()})
                    if aggregate is not None or filters:
                        plans[index, table_index] = {"aggregation": aggregate, "filters": filters}
    return plans


def playground(runtime, root, mode, model, key, url, *, public_gemini=False):
    st.title("Query Playground")
    st.caption("Upload evidence, review the extracted sources and choose how to use the context budget.")
    left, right = st.columns([3, 2], gap="large")
    revision = st.session_state.get("revision", 0)
    with left:
        example = st.selectbox("Predefined example", list(EXAMPLES))
        st.button("Load sample", on_click=load_example, args=(root, example))
        query_key, context_key = f"query_{revision}", f"context_{revision}"
        query = st.text_area("Query", value=st.session_state.get("query", ""), max_chars=4000,
                             height=95, key=query_key, on_change=remember, args=("query", query_key))
        text = st.text_area("Raw text", value=st.session_state.get("context", ""), max_chars=24000,
                            height=125, key=context_key, on_change=remember, args=("context", context_key))
        uploader = f"upload_{revision}"
        st.file_uploader("Evidence files", type=FORMATS, accept_multiple_files=True,
                         key=uploader, on_change=uploads_changed, args=(uploader,))
        if st.session_state.get("upload_error"):
            st.warning(st.session_state["upload_error"])
        files = st.session_state.get("files", [])
        if files:
            st.text("Attached: " + ", ".join(name for name, _ in files))
        st.caption("Up to eight files and 12 MiB combined. The file picker accepts PDF, DOCX, images, text, and spreadsheets.")
    captions = {}
    if files:
        with left:
            with st.expander("Image captions"):
                for index, (name, _) in enumerate(files):
                    if Path(name).suffix.lower() in {".png", ".jpeg", ".jpg", ".webp"}:
                        st.text(name)
                        captions[index] = st.text_input(f"Image caption {index + 1}", max_chars=500, key=f"caption_{revision}_{index}")
    settings = st.session_state.get("preferences", {})
    with right:
        with st.container(border=True):
            st.subheader("Run settings")
            strategies = ["automatic", "fixed", "conservative", "balanced", "aggressive"]
            strategy = st.radio("Optimization profile", strategies, index=strategies.index(settings.get("strategy", "automatic")),
                                horizontal=True)
            tokens = st.number_input("Context token budget", 1, MAX_TOKENS, int(settings.get("token_budget", 512)))
            images = st.number_input("Maximum images", 0, MAX_IMAGES, int(settings.get("max_images", 4)))
            image_bytes = st.number_input("Image byte limit", 0, 8 * 1024**2, int(settings.get("max_image_bytes", 8 * 1024**2)))
            output_limit = MAX_GENERATION_OUTPUT if public_gemini and mode == "gemini" else MAX_OUTPUT
            output = st.number_input("Maximum model output tokens", 1, output_limit,
                                     min(int(settings.get("output", 256)), output_limit))
            st.caption(f"Generation: {model if mode != 'disabled' else 'Optimization only'}.")
    options = {name: settings[name] for name in (
        "text_threshold", "image_threshold", "table_threshold", "text_weight", "image_weight", "table_weight",
        "dynamic_fusion", "text_compression",
    ) if name in settings}
    options.update(strategy=strategy, token_budget=tokens, max_images=images, max_image_bytes=image_bytes)
    actions = st.columns(4)
    inspect = actions[0].button("Inspect uploads", disabled=not files, width="stretch")
    optimize = actions[1].button("Optimize context", type="primary", width="stretch")
    consent = False
    if mode == "gemini":
        scope = (revision, evidence_key(files, text, query))
        if st.session_state.get("gemini_consent_scope") != scope:
            st.session_state["gemini_consent_scope"] = scope
            st.session_state["gemini_consent"] = False
        st.caption("Check the consent box before sending evidence to Gemini. "
                   "Google may use free-tier inputs to improve its products.")
        consent = st.checkbox(
            "Allow Google Gemini to receive this evidence and query, including raw evidence if I choose comparison.",
            key="gemini_consent",
        )
    locked = mode == "disabled"
    generate = actions[2].button("Optimize & generate", disabled=locked, width="stretch")
    compare = actions[3].button("Compare baseline", disabled=locked, width="stretch")
    try:
        if inspect:
            session_rate().take()
            with st.spinner("Validating and extracting uploads…"):
                previews, thumbnails = runtime.inspect(files)
            st.session_state["preview"] = (evidence_key(files), previews, thumbnails)
            st.session_state["last_evidence"] = time.monotonic()
        plans = inspect_controls(files)
        action = "optimize" if optimize else "generate" if generate else "compare" if compare else None
        if action:
            if mode == "gemini" and action != "optimize" and not consent:
                raise ApiError(403, "consent_required", "Check the consent box before sending evidence to Gemini.")
            session_rate().take()
            provider_session = st.session_state.setdefault("public_gemini_calls", deque()) if public_gemini else None
            with st.status("Preparing evidence…") as progress:
                data, previews, thumbnails = runtime.run(
                    files, query, text, options, captions, plans, action=action, mode=mode, model=model,
                    key=key, url=url, consent=consent, output=output, public_gemini_session=provider_session,
                    progress=lambda label: progress.update(label=label),
                )
                label = {"optimize": "Optimization complete", "generate": "Generation complete",
                         "compare": "Comparison complete"}[action]
                progress.update(label=label, state="complete")
            st.session_state.update(result=data, result_thumbnails=thumbnails, last_evidence=time.monotonic(),
                                    preview=(evidence_key(files), previews, thumbnails))
    except ApiError as error:
        st.error(error.message)
    except ValidationError:
        st.error("Check the optimization settings and table plan.")
    except Exception:
        st.error("The workspace could not finish this run. Model startup or file processing may be unavailable.")
    if data := st.session_state.get("result"):
        run = active_result(data)
        st.success(f"Optimized context has {run['metrics']['optimized_context_tokens']:,} estimated tokens.")
        if run.get("generation"):
            if run["generation"].get("error"):
                st.warning(run["generation"]["error"]["message"])
            else:
                st.subheader("Model answer")
                st.text(run["generation"]["answer"])


def session_rate():
    if "rate" not in st.session_state:
        st.session_state["rate"] = RateWindow(8)
    return st.session_state["rate"]
