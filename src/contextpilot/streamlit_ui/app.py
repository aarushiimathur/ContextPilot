import logging
import os
import secrets
import time
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from contextpilot.api.config import DEFAULT_GEMINI_MODEL
from contextpilot.api.errors import ApiError
from contextpilot.providers.gemini_credentials import GEMINI_KEY, key_issue, resolve_gemini_key
from contextpilot.streamlit_ui.playground import clear_evidence, playground
from contextpilot.streamlit_ui.runtime import (
    MAX_IMAGES, MAX_OUTPUT, MAX_TOKENS, PROFILES, RETENTION_SECONDS, RateWindow, Runtime,
)
from contextpilot.streamlit_ui.views import analytics, benchmarks, explorer, overview


PAGES = ("Overview", "Query Playground", "Optimization Explorer", "Analytics Dashboard",
         "Benchmark Dashboard", "Developer Documentation", "Settings")
LABELS = {"disabled": "Optimization only", "ollama": "Local Ollama", "gemini": "Hosted Gemini"}
logger = logging.getLogger(__name__)


def config_value(name, default=""):
    if name in os.environ:
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except StreamlitSecretNotFoundError:
        return default


@st.cache_resource
def get_runtime():
    import torch

    torch.set_num_threads(2)
    return Runtime()


def authenticate(runtime, access_code):
    if st.session_state.get("authenticated"):
        return
    st.title("ContextPilot")
    if len(access_code) < 16 or access_code.startswith("replace-with"):
        st.info("Restricted workspace. Configure a server access code before using this hosted workspace.")
        st.stop()
    with st.form("workspace_access", clear_on_submit=True):
        candidate = st.text_input("Workspace access code", type="password", max_chars=256)
        submitted = st.form_submit_button("Open workspace")
    if submitted:
        try:
            runtime.access_attempts.take()
            if "login_rate" not in st.session_state:
                st.session_state["login_rate"] = RateWindow(5)
            st.session_state["login_rate"].take()
            if secrets.compare_digest(candidate.encode(), access_code.encode()):
                st.session_state["authenticated"] = True
                st.rerun()
            st.error("The access code did not match.")
        except ApiError as error:
            st.error(error.message)
    st.stop()


@st.fragment(run_every=30)
def expiry_clock():
    last = st.session_state.get("last_evidence")
    if last is not None and time.monotonic() - last >= RETENTION_SECONDS:
        clear_evidence()
        st.rerun()


def settings(modes, models, mode):
    st.title("Settings")
    st.caption("Changes apply to the next run in this browser session.")
    prefs = st.session_state.get("preferences", {})
    with st.form("workspace_settings"):
        mode = st.radio("Language model provider", modes, index=modes.index(mode), format_func=LABELS.get, horizontal=True)
        if mode != "disabled":
            st.caption("Available model IDs are configured on the server.")
        profile = st.selectbox("Default optimization profile", PROFILES, index=PROFILES.index(prefs.get("strategy", "automatic")))
        a, b = st.columns(2)
        tokens = a.number_input("Default context token budget", 1, MAX_TOKENS, int(prefs.get("token_budget", 512)))
        images = b.number_input("Default maximum images", 0, MAX_IMAGES, int(prefs.get("max_images", 4)))
        image_bytes = a.number_input("Default image byte limit", 0, 8 * 1024**2, int(prefs.get("max_image_bytes", 8 * 1024**2)))
        output = b.number_input("Default output tokens", 1, MAX_OUTPUT, int(prefs.get("output", 256)))
        with st.expander("Relevance, fusion and compression"):
            columns = st.columns(3)
            values = {}
            for cell, modality in zip(columns, ("text", "image", "table"), strict=True):
                threshold = modality + "_threshold"
                weight = modality + "_weight"
                values[threshold] = cell.number_input(modality.title() + " threshold", -1., 1., prefs.get(threshold, .35))
                values[weight] = cell.number_input(modality.title() + " weight", 0., 10., prefs.get(weight, .5))
            values["dynamic_fusion"] = st.checkbox("Use query-dependent fusion for adaptive profiles", prefs.get("dynamic_fusion", True))
            methods = ("auto", "rules", "extractive", "redundant")
            values["text_compression"] = st.selectbox("Text compression", methods,
                                                      index=methods.index(prefs.get("text_compression", "auto")))
        if st.form_submit_button("Save settings"):
            if not values["text_weight"] and not values["image_weight"]:
                st.error("At least one of the text and image weights must be positive.")
            else:
                st.session_state.update(provider=mode, preferences={
                    **values, "strategy": profile, "token_budget": tokens, "max_images": images,
                    "max_image_bytes": image_bytes, "output": output,
                })
                st.success("Settings saved.")
    st.write("Ollama model: " + models["ollama"] if "ollama" in modes else "Local Ollama is unavailable in this deployment.")
    if "gemini" in modes:
        st.write("Hosted model: " + models["gemini"])
        st.caption("Model access and free quota depend on the operator's Google project.")


def developer():
    st.title("Developer Documentation")
    st.write("The Streamlit workspace calls the existing SDK and optimizer in process. The React and FastAPI app can run independently.")
    st.subheader("Local Python SDK")
    st.code("""from contextpilot.sdk import LocalClient
from contextpilot.multimodal_schemas import MultimodalOptimizationRequest

request = MultimodalOptimizationRequest(query="Who approved it?", context="Lee approved it.")
result, trace = LocalClient().optimize(request)""", language="python")
    st.subheader("Optional local FastAPI")
    st.code("""curl.exe -F "file=@report.pdf" http://127.0.0.1:8000/api/v1/upload""", language="powershell")
    st.markdown("[Swagger UI on your local API](http://127.0.0.1:8000/docs)")
    st.caption("See docs/streamlit-deployment.md for deployment, operating limits and secret configuration.")


def main(root: Path):
    st.set_page_config(page_title="ContextPilot", page_icon="◈", layout="wide")
    local = config_value("CP_STREAMLIT_LOCAL").casefold() in {"1", "true"}
    open_demo = not local and config_value("CP_STREAMLIT_PUBLIC_OPTIMIZATION").casefold() in {"1", "true"}
    access_code = config_value("CP_STREAMLIT_ACCESS_CODE")
    runtime = get_runtime()
    if not local and not open_demo:
        authenticate(runtime, access_code)
    expiry_clock()
    try:
        hosted_key = st.secrets.get(GEMINI_KEY)
    except StreamlitSecretNotFoundError:
        hosted_key = None
    credential = resolve_gemini_key({GEMINI_KEY: hosted_key})
    issue = key_issue(credential.value)
    key = credential.value if issue is None else ""
    gemini_opt_in = config_value("CP_STREAMLIT_PUBLIC_GEMINI").strip().casefold() in {"1", "true"}
    if gemini_opt_in or credential.value:
        diagnostic = (credential.source, issue, credential.conflicts, credential.present_variables)
        if st.session_state.get("gemini_auth_diagnostic") != diagnostic:
            st.session_state["gemini_auth_diagnostic"] = diagnostic
            logger.info("Gemini credential source=%s validation=%s conflicts=%s other_variables_present=%s",
                        *diagnostic)
    public_gemini = open_demo and gemini_opt_in and bool(key)
    models = {"ollama": config_value("CP_OLLAMA_MODEL", "gemma3:4b"),
              "gemini": config_value("CP_GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL}
    modes = ["gemini"] if public_gemini else ["disabled", *(["ollama"] if local else []),
                                              *(["gemini"] if key and not open_demo else [])]
    mode = "gemini" if public_gemini else st.session_state.get("provider", "disabled")
    if mode not in modes:
        mode = "disabled"
        st.session_state["provider"] = mode
    with st.sidebar:
        st.title("◈ ContextPilot")
        page = st.radio("Workspace", PAGES)
        st.caption("Running the ContextPilot optimizer")
        st.divider()
        st.caption("Uploaded evidence and results are session-scoped and expire after 15 minutes of evidence inactivity. Each run removes its temporary files.")
        st.caption("Only a consented Gemini generation or comparison can send your evidence to Google. Use non-sensitive data on hosted demos.")
        st.button("Clear session evidence", on_click=clear_evidence)
        if not local and not open_demo and st.button("Lock workspace"):
            clear_evidence()
            st.session_state.pop("authenticated", None)
            st.rerun()
    directory = root / "benchmarks/results"
    data = st.session_state.get("result")
    if page == "Overview":
        overview(directory, LABELS[mode], runtime.pool)
    elif page == "Query Playground":
        if open_demo and not public_gemini:
            if gemini_opt_in:
                st.info("Generation is unavailable. This deployment needs a Gemini server API key."
                        if issue == "missing" else
                        "Generation is unavailable. Configure a valid Gemini Developer API key in server secrets.")
            else:
                st.info("Public Gemini generation is turned off for this deployment.")
        playground(runtime, root, mode, models.get(mode, ""), key,
                   config_value("CP_OLLAMA_URL", "http://127.0.0.1:11434"), public_gemini=public_gemini)
    elif page == "Optimization Explorer":
        explorer(data, st.session_state.get("result_thumbnails", {}))
    elif page == "Analytics Dashboard":
        analytics(data)
    elif page == "Benchmark Dashboard":
        benchmarks(directory)
    elif page == "Settings":
        settings(modes, models, mode)
    else:
        developer()
