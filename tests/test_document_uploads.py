import subprocess

import pymupdf
import pytest
from fastapi.testclient import TestClient

from contextpilot.api.app import create_app
from contextpilot.preprocessing.documents import extract_document
from contextpilot.sdk import HTTPClient
from document_fixtures import docx, pdf
from test_application import application, png, settings, upload


@pytest.fixture
def limits():
    return {"pdf_pages": 30, "images": 8, "content_bytes": 2_000_000, "docx_expanded_bytes": 2_000_000, "ocr": True}


def test_pdf_native_text_image_and_reliable_table(tmp_path, limits):
    source = tmp_path / "report.pdf"
    pdf(source)
    extracted = extract_document(source, tmp_path, limits)
    assert extracted["pages"] == 1
    assert any(part["location"]["kind"] == "heading" for part in extracted["texts"])
    assert any("Meridian" in part["text"] for part in extracted["texts"])
    assert not any("10.25" in part["text"] for part in extracted["texts"])
    assert extracted["images"][0]["location"]["page"] == 1
    assert extracted["tables"][0]["rows"] == [["10.25", "USD"], ["20.35", "USD"], [None, "USD"]]


def test_ocr_runs_only_for_raster_page(tmp_path, limits):
    source = tmp_path / "scan.pdf"
    pdf(source, scanned=True)

    class OCR:
        def is_available(self):
            return True

        def extract(self, path):
            assert path.is_file()
            return "Project scan identifier is ALDER 482."

    scan = extract_document(source, tmp_path, limits, OCR)
    assert scan["texts"][0]["location"]["method"] == "ocr"
    assert not scan["images"]
    assert not (tmp_path / "scan.png").exists()
    native = tmp_path / "native.pdf"
    pdf(native, features=False)
    extract_document(native, tmp_path, limits, lambda: pytest.fail("Native text must bypass OCR"))
    raster = extract_document(source, tmp_path, {**limits, "ocr": False})
    assert raster["images"][0]["location"]["kind"] == "scan"
    assert raster["warnings"]


def test_pdf_image_cap_exposes_loss(tmp_path, limits):
    source = tmp_path / "report.pdf"
    pdf(source)
    extracted = extract_document(source, tmp_path, {**limits, "images": 0})
    assert not extracted["images"]
    assert extracted["tables"]
    assert any("image" in warning and "limit" in warning for warning in extracted["warnings"])


def test_uncertain_pdf_table_retains_native_values(tmp_path, limits):
    source = tmp_path / "uncertain.pdf"
    pdf(source, uncertain=True)
    extracted = extract_document(source, tmp_path, limits)
    assert not extracted["tables"]
    assert any("10.25" in part["text"] for part in extracted["texts"])
    assert any("uncertain grid" in warning for warning in extracted["warnings"])


def test_pdf_vector_figure_preserves_page_reference(tmp_path, limits):
    source = tmp_path / "chart.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((50, 50), "Quarterly chart")
        for x, height in ((70, 38), (91, 49), (112, 64), (133, 72)):
            page.draw_rect(pymupdf.Rect(x, 190 - height, x + 19, 190), color=None, fill=(0, .4, .6))
        document.save(source)
    extracted = extract_document(source, tmp_path, limits)
    assert any(image["location"]["kind"] == "vector figure" and image["location"]["page"] == 1
               for image in extracted["images"])


def test_word_heading_images_table_precision_and_order(tmp_path, limits):
    source = tmp_path / "memo.docx"
    docx(source)
    extracted = extract_document(source, tmp_path, limits)
    heading, body, approval = extracted["texts"]
    assert heading["location"]["kind"] == "heading"
    assert "cash basis" in body["text"]
    assert body["location"]["block"] < extracted["tables"][0]["location"]["block"] < approval["location"]["block"]
    assert extracted["images"][0]["location"]["block"] == 3
    assert extracted["tables"][0]["rows"][-1] == [None, "USD"]


@pytest.mark.parametrize("strategy", ["fixed", "automatic"])
def test_document_only_sdk_generation_and_image_lifecycle(application, tmp_path, strategy):
    client, _ = application
    source = tmp_path / "memo.docx"
    docx(source)
    with HTTPClient(client=client) as sdk:
        attachment = sdk.upload(source)
        assert attachment["kind"] == "document"
        assert attachment["preview"]["image_count"] == 1
        table = attachment["preview"]["tables"][0]["table_id"]
        payload = {
            "query": "sum Revenue", "uploads": [{"id": attachment["id"]}],
            "options": {"strategy": strategy, "token_budget": 200},
            "table_queries": {table: {"aggregation": {"operation": "sum", "column": "Revenue"}}},
        }
        result = sdk.optimize(payload)
        assert "30.6" in result["result"]["selected_tables"][0]["content"]
        assert result["trace"]["tables"][table]["source"]["filename"] == "memo.docx"
        assert result["text_chunks"][0]["sources"][0]["block"] == 1
        preview = result["original_images"][0]["content_url"]
        assert client.get(preview).status_code == 200
        assert client.get(preview.rsplit("/", 1)[0] + "/999").status_code == 404
        assert sdk.generate(payload)["generation"]["input_tokens"] == 120
        root = client.app.state.service.root
        assets = tuple(root.glob("document-*"))
        assert len(assets) == 1 and list(assets[0].glob("*.png"))
        sdk.delete_upload(attachment["id"])
        assert not assets[0].exists()
        assert client.get(preview).status_code == 404


def test_pdf_and_word_combined_with_image_csv(application, tmp_path):
    client, _ = application
    report, memo = tmp_path / "report.pdf", tmp_path / "memo.docx"
    pdf(report)
    docx(memo)
    uploaded = upload(client, report.name, report.read_bytes()).json()
    table_id = uploaded["preview"]["tables"][0]["table_id"]
    identifiers = [
        uploaded["id"],
        upload(client, memo.name, memo.read_bytes()).json()["id"],
        upload(client, "chart.png", png()).json()["id"],
        upload(client, "ledger.csv", b"date,value\n2025-01-01,100\n").json()["id"],
    ]
    response = client.post("/api/v1/optimize", json={
        "query": "What is the PDF project codename?", "uploads": [{"id": item} for item in identifiers],
        "options": {"strategy": "automatic", "max_images": 1, "token_budget": 180},
        "table_queries": {table_id: {"aggregation": {"operation": "sum", "column": "Revenue"}}},
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert len(result["original_images"]) == 3
    assert len(result["original_tables"]) == 3
    aggregate = next(table for table in result["result"]["selected_tables"] if table["table_id"] == table_id)
    assert "30.6" in aggregate["content"]
    assert result["trace"]["tables"][table_id]["source"]["page"] == 1
    assert result["result"]["optimized_image_count"] <= 1
    assert result["text_chunks"][0]["sources"][0]["page"] == 1
    assert "Meridian" in result["original_context"]
    assert str(client.app.state.service.root) not in response.text


@pytest.mark.parametrize(("extension", "fixture", "error"), [
    ("pdf", "blank", "empty_document"), ("docx", "blank", "empty_document"),
    ("pdf", "locked", "encrypted_pdf"), ("pdf", "invalid", "invalid_document"),
    ("docx", "invalid", "invalid_document"),
])
def test_invalid_or_empty_documents(application, tmp_path, extension, fixture, error):
    client, _ = application
    source = tmp_path / f"invalid.{extension}"
    if fixture == "invalid":
        source.write_bytes(b"not a supported document")
    elif extension == "pdf":
        pdf(source, **{fixture: True})
    else:
        docx(source, blank=True)
    response = upload(client, source.name, source.read_bytes())
    assert response.status_code == 422
    assert response.json()["error"]["code"] == error
    assert not tuple(client.app.state.service.root.iterdir())


def test_limits_and_timeout(tmp_path, monkeypatch):
    report, memo = tmp_path / "report.pdf", tmp_path / "memo.docx"
    with pymupdf.open() as document:
        document.new_page().insert_text((40, 50), "Evidence")
        document.new_page().insert_text((40, 50), "Second page")
        document.save(report)
    docx(memo)
    options = settings(tmp_path / "store", document_pdf_pages=1, document_docx_expanded_bytes=64)
    with TestClient(create_app(options)) as client:
        assert upload(client, report.name, report.read_bytes()).json()["error"]["code"] == "pdf_page_limit"
        assert upload(client, memo.name, memo.read_bytes()).json()["error"]["code"] == "docx_expanded_limit"
    options = settings(tmp_path / "store", document_file_limit=10)
    with TestClient(create_app(options)) as client:
        assert upload(client, report.name, report.read_bytes()).status_code == 413
    options = settings(tmp_path / "store", document_content_bytes=1)
    with TestClient(create_app(options)) as client:
        assert upload(client, report.name, report.read_bytes()).json()["error"]["code"] == "document_content_limit"

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("fixture", 1)

    monkeypatch.setattr("contextpilot.api.uploads.subprocess.run", timeout)
    with TestClient(create_app(settings(tmp_path / "store"))) as client:
        response = upload(client, report.name, report.read_bytes())
        assert response.json()["error"]["code"] == "document_timeout"
        assert not tuple(client.app.state.service.root.iterdir())
