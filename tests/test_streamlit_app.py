import io
import json
from collections import deque
from pathlib import Path

import pytest
from openpyxl import Workbook
from PIL import Image
from streamlit.testing.v1 import AppTest

from contextpilot.api.errors import ApiError
from contextpilot.streamlit_ui.runtime import Runtime, csv_bytes, json_bytes
from contextpilot.streamlit_ui.views import analytics_rows
from document_fixtures import docx, pdf
from test_application import Provider, engine_factory


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runtime():
    return Runtime(engine_factory=engine_factory)


@pytest.fixture
def mixed(tmp_path):
    report, memo = tmp_path / "report.pdf", tmp_path / "memo.docx"
    pdf(report, features=False)
    docx(memo)
    return [(path.name, path.read_bytes()) for path in (
        report, memo, ROOT / "data/samples/images/revenue.png", ROOT / "data/samples/application_ledger.csv",
    )]


def test_app_initialization_and_independent_sessions(monkeypatch, runtime):
    from contextpilot.streamlit_ui import app

    monkeypatch.setenv("CP_STREAMLIT_LOCAL", "true")
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    first, second = [AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run() for _ in range(2)]
    assert not first.exception
    first.sidebar.radio[0].set_value("Query Playground").run()
    first.text_area[0].input("Who approved the plan?")
    first.text_area[1].input("Lee approved the plan.")
    next(button for button in first.button if button.label == "Optimize context").click().run()
    first.sidebar.radio[0].set_value("Analytics Dashboard").run()
    second.sidebar.radio[0].set_value("Analytics Dashboard").run()
    assert any(item.label == "Optimized context tokens" for item in first.metric)
    assert any("Run an optimization" in item.value for item in second.info)


def test_default_hosted_workspace_is_locked(monkeypatch, runtime):
    from contextpilot.streamlit_ui import app

    monkeypatch.setenv("CP_STREAMLIT_LOCAL", "false")
    monkeypatch.setenv("CP_STREAMLIT_ACCESS_CODE", "replace-with-a-long-random-code")
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    page = AppTest.from_file(str(ROOT / "streamlit_app.py")).run()
    assert not page.sidebar.radio
    assert "Restricted workspace" in page.info[0].value


def test_open_hosted_workspace_excludes_gemini(monkeypatch, runtime):
    from contextpilot.streamlit_ui import app

    monkeypatch.setenv("CP_STREAMLIT_LOCAL", "false")
    monkeypatch.setenv("CP_STREAMLIT_PUBLIC_OPTIMIZATION", "true")
    monkeypatch.delenv("CP_STREAMLIT_PUBLIC_GEMINI", raising=False)
    monkeypatch.setenv("CP_GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    page = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    page.sidebar.radio[0].set_value("Settings").run()
    provider = next(widget for widget in page.radio if widget.label == "Language model provider")
    assert provider.options == ["Optimization only"]


@pytest.mark.parametrize("action", ["Optimize & generate", "Compare baseline"])
def test_public_gemini_buttons_require_consent(monkeypatch, runtime, action):
    from contextpilot.streamlit_ui import app

    monkeypatch.setenv("CP_STREAMLIT_LOCAL", "false")
    monkeypatch.setenv("CP_STREAMLIT_PUBLIC_OPTIMIZATION", "true")
    monkeypatch.setenv("CP_STREAMLIT_PUBLIC_GEMINI", "true")
    monkeypatch.setenv("CP_GEMINI_API_KEY", "mock-key")
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    runtime.provider_factory = lambda *_: Provider()
    app_test = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    app_test.session_state["provider"] = "disabled"
    app_test.sidebar.radio[0].set_value("Settings").run()
    provider = next(widget for widget in app_test.radio if widget.label == "Language model provider")
    assert provider.options == ["Hosted Gemini"]
    app_test.sidebar.radio[0].set_value("Query Playground").run()
    app_test.text_area[0].input("Who approved it?")
    app_test.text_area[1].input("Lee approved it.").run()

    def button(label):
        return next(widget for widget in app_test.button if widget.label == label)

    assert not button("Optimize & generate").disabled and not button("Compare baseline").disabled
    assert not button("Optimize context").disabled
    button(action).click().run()
    assert any("Check the consent box" in error.value for error in app_test.error)
    assert not runtime.public_gemini.calls
    app_test.checkbox[0].check().run()
    assert not button("Optimize & generate").disabled and not button("Compare baseline").disabled
    button(action).click().run()
    assert not app_test.error and not app_test.exception
    result = app_test.session_state["result"]
    if action == "Compare baseline":
        assert result["baseline"]["generation"]["input_tokens"] == 120
        assert result["optimized"]["generation"]["output_tokens"] == 9
        assert len(runtime.public_gemini.calls) == 2
    else:
        assert result["generation"]["output_tokens"] == 9
        assert len(runtime.public_gemini.calls) == 1
    app_test.text_area[1].input("Alex approved it.").run()
    assert not app_test.checkbox[0].value
    button("Optimize & generate").click().run()
    assert any("Check the consent box" in error.value for error in app_test.error)


def test_public_gemini_missing_key_explains_disabled_buttons(monkeypatch, runtime):
    from contextpilot.streamlit_ui import app

    monkeypatch.setenv("CP_STREAMLIT_LOCAL", "false")
    monkeypatch.setenv("CP_STREAMLIT_PUBLIC_OPTIMIZATION", "true")
    monkeypatch.setenv("CP_STREAMLIT_PUBLIC_GEMINI", "true")
    monkeypatch.setenv("CP_GEMINI_API_KEY", " ")
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    page = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    page.sidebar.radio[0].set_value("Query Playground").run()
    assert any("needs a Gemini server API key" in item.value for item in page.info)
    assert all(button.disabled for button in page.button
               if button.label in {"Optimize & generate", "Compare baseline"})


def test_public_gemini_uses_streamlit_secret_over_environment(monkeypatch, runtime, caplog):
    from contextpilot.streamlit_ui import app

    monkeypatch.setenv("CP_STREAMLIT_LOCAL", "false")
    monkeypatch.setenv("CP_STREAMLIT_PUBLIC_OPTIMIZATION", "true")
    monkeypatch.setenv("CP_STREAMLIT_PUBLIC_GEMINI", "true")
    monkeypatch.setenv("CP_GEMINI_API_KEY", "stale-environment-value")
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    selected = []

    def provider(mode, model, key, url):
        selected.append(key)
        return Provider()

    runtime.provider_factory = provider
    page = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    page.secrets["CP_GEMINI_API_KEY"] = " current-server-value "
    page.run()
    page.sidebar.radio[0].set_value("Query Playground").run()
    page.text_area[0].input("Who approved the plan?")
    page.text_area[1].input("Lee approved the plan.").run()
    page.checkbox[0].check().run()
    with caplog.at_level("INFO", logger=app.__name__):
        next(button for button in page.button if button.label == "Optimize & generate").click().run()
    assert selected == ["current-server-value"]
    assert "current-server-value" not in caplog.text and "stale-environment-value" not in caplog.text


def test_public_gemini_quota_and_optimization_fallback(runtime):
    sent = []

    class LimitedProvider(Provider):
        def generate(self, query, context, image_paths=None, max_output_tokens=256):
            sent.append(max_output_tokens)
            raise ApiError(429, "provider_rate_limit", "Gemini quota exhausted.")

    runtime.provider_factory = lambda *_: LimitedProvider()
    args = ([], "Who approved it?", "Lee approved it.", {}, {}, {})
    kwargs = {"mode": "gemini", "key": "mock", "consent": True, "output": 512}
    comparison, _, _ = runtime.run(*args, action="compare", public_gemini_session=deque(), **kwargs)
    assert sent == [256]
    assert comparison["baseline"]["generation"]["error"]["code"] == "provider_rate_limit"
    assert comparison["optimized"]["generation"]["error"]["code"] == "provider_rate_limit"
    result, _, _ = runtime.run(*args, action="generate", public_gemini_session=deque(), **kwargs)
    assert result["generation"]["error"]["code"] == "gemini_cooldown"
    result, _, _ = runtime.run(*args, action="optimize", public_gemini_session=deque(), **kwargs)
    assert result["generation"] is None and result["result"]["optimized_context"]
    assert sent == [256]


def test_public_rate_limits_reserve_comparisons_atomically(monkeypatch, runtime):
    from contextpilot.streamlit_ui import public_gemini

    quota = runtime.public_gemini
    visitor = deque()
    now = 100.0
    monkeypatch.setattr(public_gemini.time, "monotonic", lambda: now)
    quota.reserve(visitor, 1)
    with pytest.raises(ApiError) as blocked:
        quota.reserve(visitor, 2)
    assert blocked.value.code == "gemini_minute_limit"
    assert len(quota.calls) == len(visitor) == 1
    quota.reserve(deque(), 2)
    with pytest.raises(ApiError, match="Try again"):
        quota.reserve(deque(), 2)
    for _ in range(10):
        now += 61
        quota.reserve(deque(), 2)
    with pytest.raises(ApiError, match="24-hour"):
        quota.reserve(deque(), 2)
    assert len(quota.calls) == 23
    now += 86400
    quota.reserve(visitor, 2)
    assert len(quota.calls) == len(visitor) == 2


def test_hosted_access_code_is_session_scoped(monkeypatch, runtime):
    from contextpilot.streamlit_ui import app

    monkeypatch.setenv("CP_STREAMLIT_LOCAL", "false")
    monkeypatch.setenv("CP_STREAMLIT_PUBLIC_OPTIMIZATION", "false")
    monkeypatch.setenv("CP_STREAMLIT_ACCESS_CODE", "test-workspace-access-code")
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    def new_session():
        return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()

    page = new_session()
    page.text_input[0].input("incorrect")
    page.button[0].click().run()
    assert "did not match" in page.error[0].value
    page.text_input[0].input("test-workspace-access-code")
    page.button[0].click().run()
    assert page.sidebar.radio[0].value == "Overview"
    assert not new_session().sidebar.radio


def test_supported_formats(runtime, mixed):
    for suffix, format_name in (("png", "PNG"), ("jpg", "JPEG"), ("jpeg", "JPEG"), ("webp", "WEBP")):
        data = io.BytesIO()
        Image.new("RGB", (32, 32), "white").save(data, format=format_name)
        previews, images = runtime.inspect([(f"preview.{suffix}", data.getvalue())])
        assert previews[0]["kind"] == "image" and images
    sheet = Workbook()
    sheet.active.append(["Revenue"])
    sheet.active.append([10])
    data = io.BytesIO()
    sheet.save(data)
    previews, _ = runtime.inspect(mixed[:2] + [
        ("notes.txt", b"Approved."), ("notes.md", b"# Approved"), mixed[-1],
        ("data.xlsx", data.getvalue()), ("data.json", b'[{"Revenue":10}]'),
    ])
    assert [entry["kind"] for entry in previews] == ["document", "document", "text", "text", "table", "table", "table"]
    assert all(entry["preview"]["text_count"] for entry in previews[:2])


@pytest.mark.parametrize("strategy", ["fixed", "automatic"])
def test_mixed_optimization_and_exports(runtime, mixed, strategy):
    result, _, _ = runtime.run(
        mixed, "What does the report record and what is total revenue in the memo?", "",
        {"strategy": strategy}, {}, {(1, 0): {"aggregation": {"operation": "sum", "column": "Revenue"}, "filters": []}},
        action="optimize",
    )
    assert any(table["aggregated"] and "30.6" in table["content"] for table in result["result"]["selected_tables"])
    assert result["original_images"] and result["original_tables"]
    assert "Meridian" in result["original_context"]
    assert result["generation"] is None
    assert json.loads(json_bytes(result))["metrics"]["budget_compliant"]
    assert b"Context tokens (estimate)" in csv_bytes(analytics_rows(result))


def test_gemini_consent_and_comparison(runtime, mixed):
    calls = []
    provider = Provider()

    def selected(*args):
        calls.append(args)
        return provider

    runtime.provider_factory = selected
    args = (mixed[:1], "What does the report record?", "", {}, {}, {})
    with pytest.raises(ApiError, match="Confirm external processing"):
        runtime.run(*args, action="compare", mode="gemini", key="mock")
    assert calls == []
    result, _, _ = runtime.run(*args, action="compare", mode="gemini", key="mock", consent=True)
    assert len(calls) == 1
    assert result["baseline"]["generation"]["input_tokens"] == 120
    assert result["optimized"]["generation"]["output_tokens"] == 9
    provider.online = False
    result, _, _ = runtime.run(*args, action="generate", mode="gemini", key="mock", consent=True)
    assert result["generation"]["error"]["code"] == "provider_unavailable"
    assert "Meridian" in result["original_context"]
