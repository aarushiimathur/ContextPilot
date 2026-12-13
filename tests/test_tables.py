import csv
import io
import json
import sqlite3
from datetime import date
from decimal import Decimal

import pandas as pd
import pytest
from openpyxl import Workbook

from contextpilot.multimodal_schemas import MultimodalOptimizationRequest
from contextpilot.optimization.table_compressor import render_table
from contextpilot.optimization.table_query import aggregate, filter_rows, infer_query
from contextpilot.preprocessing.table_loader import (
    deduplicate, from_cursor, from_dataframe, from_records, load_table,
)
from contextpilot.providers.ollama_provider import OllamaProvider
from contextpilot.table_schemas import TableAggregation, TableFilter, TableQuery
from test_multimodal_pipeline import engine, image_path, make_image


def test_file_adapters(tmp_path):
    csv_path = tmp_path / "ledger.csv"
    csv_path.write_text("id,amount\n0007,9007199254740993.1234\n0008,\n", encoding="utf8")
    assert load_table(csv_path).rows == [("0007", "9007199254740993.1234"), ("0008", None)]
    json_path = tmp_path / "ledger.json"
    json_path.write_text('[{"id":7,"amount":9007199254740993.1234},{"id":8}]', encoding="utf8")
    assert load_table(json_path).rows == [(7, Decimal("9007199254740993.1234")), (8, None)]
    xlsx_path = tmp_path / "ledger.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.append(["date", "amount"])
    sheet.append([date(2025, 1, 2), 17.75])
    sheet.append([date(2025, 1, 3), None])
    book.save(xlsx_path)
    table = load_table(xlsx_path)
    assert table.rows[0][0].date() == date(2025, 1, 2)
    assert table.rows[0][1] == 17.75
    assert table.rows[1][1] is None
    assert table.source.endswith("#Sheet")


def test_dataframe_and_query_result_preserve_types():
    frame = pd.DataFrame({"id": pd.array([9, None], dtype="Int64"), "value": ["NA", ""]})
    assert from_dataframe("df", frame).rows == [(9, "NA"), (None, "")]
    with sqlite3.connect(":memory:") as connection:
        cursor = connection.execute("select 42 as id, NULL as amount")
        assert from_cursor("sql", cursor).rows == [(42, None)]


def test_invalid_headers_and_width(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,a\n1,2\n", encoding="utf8")
    with pytest.raises(ValueError, match="unique"):
        load_table(path)
    path.write_text("a,b\n1\n", encoding="utf8")
    with pytest.raises(ValueError, match="column count"):
        load_table(path)


def test_duplicates_require_identity():
    copies = [{"id": "7", "amount": 25}, {"id": "7", "amount": 25},
              {"id": "7", "amount": 30}, {"id": None, "amount": 25},
              {"id": None, "amount": 25}]
    assert len(deduplicate(from_records("ledger", copies))) == 5
    table = from_records("ledger", copies, identity_columns=("id",))
    assert [row_id for row_id, _ in deduplicate(table)] == ["1", "3", "4", "5"]


@pytest.fixture
def ledger():
    return from_records("ledger", [
        {"id": "0007", "date": "2025-01-01", "currency": "USD", "region": "East", "revenue": Decimal("0.1")},
        {"id": "0008", "date": "2025-03-31", "currency": "USD", "region": "East", "revenue": Decimal("0.2")},
        {"id": "0009", "date": "2025-04-01", "currency": "USD", "region": "West", "revenue": Decimal("0.6")},
        {"id": "0010", "date": "2025-06-01", "currency": "USD", "region": "West", "revenue": None},
        {"id": "0011", "date": "2025-01-02", "currency": "EUR", "region": "East", "revenue": Decimal("1.25")},
    ], source="ledger.csv")


@pytest.mark.parametrize(("operation", "expected"), [
    ("sum", Decimal("0.9")), ("count", 3), ("mean", Decimal("0.3")),
    ("min", Decimal("0.1")), ("max", Decimal("0.6")),
])
def test_aggregates_preserve_precision_and_units(ledger, operation, expected):
    headers, rows, row_ids = aggregate(
        ledger, deduplicate(ledger), TableAggregation(operation=operation, column="revenue"),
    )
    if operation == "count":
        assert rows == [(4,)]
    else:
        assert headers[0] == "currency"
        assert dict(rows) == {"USD": expected, "EUR": Decimal("1.25")}
    assert len(row_ids) == 5


def test_exact_large_integer_and_missing():
    table = from_records("ledger", [{"amount": Decimal("9007199254740993.123456789012345678901234")},
                                    {"amount": Decimal("0.000000000000000000000001")}])
    plan = TableAggregation(operation="sum", column="amount")
    assert aggregate(table, deduplicate(table), plan)[1][0][0] == Decimal("9007199254740993.123456789012345678901235")
    assert aggregate(table, [], plan)[1] == [(None,)]


def test_filters_apply_conjunctively(ledger):
    conditions = [
        TableFilter(column="date", op="quarter", value="2025 Q1"),
        TableFilter(column="date", op=">=", value=date(2025, 3, 1)),
        TableFilter(column="region", value="east"),
        TableFilter(column="revenue", op=">", value=Decimal("0.1")),
        TableFilter(column="id", value="0008"),
    ]
    assert [row_id for row_id, _ in filter_rows(ledger, deduplicate(ledger), conditions)] == ["2"]


@pytest.mark.parametrize(("operation", "expected"), [("compare", Decimal("0.3")), ("percent_change", 100)])
def test_comparison(ledger, operation, expected):
    plan = TableAggregation(operation=operation, column="revenue", group_by=("region",),
                            baseline="East", target="West")
    _, rows, ids = aggregate(ledger, deduplicate(ledger), plan)
    assert rows[0] == ("USD", Decimal("0.3"), Decimal("0.6"), expected)
    assert rows[1][-1] is None
    assert ids == ledger.row_ids


def test_natural_query_is_bounded(ledger):
    plan, unresolved = infer_query("sum revenue by region where currency = USD", ledger)
    assert not unresolved
    assert plan.aggregation.group_by == ("region",)
    assert plan.filters[0].value == "USD"
    plan, unresolved = infer_query("sum revenue in Q1 2025 WHERE id = 0008", ledger)
    assert not unresolved
    assert [row_id for row_id, _ in filter_rows(ledger, deduplicate(ledger), plan.filters)] == ["2"]
    assert infer_query("sum revenue where region = East or West", ledger) == (None, True)
    assert infer_query("What was the percentage change last spring?", ledger) == (None, True)


def test_serializers_preserve_values():
    headers = ["id", "amount [USD]", "notes"]
    rows = [("0007", Decimal("9007199254740993.1234"), "null|\n"), ("0008", None, "")]
    result = json.loads(render_table(headers, rows, "json"), parse_float=Decimal)
    assert result["columns"] == headers
    assert result["rows"] == [list(row) for row in rows]
    csv_rows = list(csv.reader(io.StringIO(render_table(headers, rows, "csv"))))
    assert csv_rows[0] == headers
    assert [[json.loads(cell, parse_float=Decimal) for cell in row] for row in csv_rows[1:]] == result["rows"]
    assert "9007199254740993.1234" in render_table(headers, rows, "markdown")


def test_table_only_ranks_rows_and_preserves_structural_columns(engine, ledger):
    ledger = from_records("ledger", [
        {**dict(zip([column.name for column in ledger.columns], row)), "sports notes": "basketball"}
        for row in ledger.rows
    ])
    result = engine.optimize(MultimodalOptimizationRequest(query="East revenue", tables=[ledger]))
    table = result.selected_tables[0]
    assert table.row_ids[:3] == ["1", "2", "5"]
    assert [column.name for column in table.columns] == ["id", "date", "currency", "region", "revenue"]
    assert result.optimized_context == ""


def test_aggregate_uses_complete_data_and_is_atomic(engine):
    table = from_records("ledger", [{"revenue": Decimal("0.01")}] * 500)
    request = MultimodalOptimizationRequest(query="sum revenue", tables=[table], token_budget=60)
    result = engine.optimize(request)
    assert result.selected_tables[0].aggregated
    assert len(result.selected_tables[0].row_ids) == 500
    assert "\n5" in result.build_llm_context()
    tiny_result = engine.optimize(request.model_copy(update={"token_budget": 1}))
    assert tiny_result.selected_tables == []


def test_unresolved_aggregate_never_uses_partial_rows(engine, ledger):
    request = MultimodalOptimizationRequest(
        query="sum revenue where date > spring", tables=[ledger], token_budget=40,
    )
    result, trace = engine.optimize_with_trace(request)
    assert trace["tables"]["ledger"]["aggregation"] == "unresolved"
    assert result.selected_tables == []


def test_explicit_filters_do_not_disable_inferred_aggregation(engine, ledger):
    request = MultimodalOptimizationRequest(
        query="sum revenue", tables=[ledger], table_queries={"ledger": TableQuery(
            filters=[TableFilter(column="region", value="West")],
        )},
    )
    result = engine.optimize(request)
    assert result.selected_tables[0].aggregated
    assert result.selected_tables[0].row_ids == ["3", "4"]


def test_detail_table_packs_complete_rows(engine):
    table = from_records("ledger", [
        {"id": f"T{index:03}", "revenue": Decimal("0.125")}
        for index in range(100)
    ])
    result = engine.optimize(MultimodalOptimizationRequest(
        query="revenue T050", context="Revenue is audited.", tables=[table], token_budget=70,
    ))
    assert result.estimated_context_tokens <= 70
    selected = result.selected_tables[0]
    assert selected.row_ids[0] == "51"
    assert 0 < len(selected.row_ids) < 100
    assert "0.125" in selected.content


def test_three_modalities_and_ollama_payload(engine, image_path, ledger, monkeypatch):
    request = MultimodalOptimizationRequest(
        query="sum revenue", context="Revenue figures are audited.", images=[make_image(image_path)],
        tables=[ledger], token_budget=100, max_images=1,
    )
    result, trace = engine.optimize_with_trace(request)
    assert result.selected_tables[0].source == "ledger.csv"
    assert result.selected_images[0].source_path == image_path
    assert result.estimated_context_tokens == engine.counter.count(result.build_llm_context()) <= 100
    assert all(trace[key] for key in ("text_budget_satisfied", "image_budget_satisfied", "byte_budget_satisfied"))

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "USD 0.90 and EUR 1.25", "prompt_eval_count": 320, "eval_count": 11}

    def post(url, *, json, timeout):
        assert json["images"]
        assert "aggregate verbatim" in json["prompt"]
        assert json["prompt"].index("Context:") < json["prompt"].index("Question:")
        assert "Revenue figures are audited" in json["prompt"]
        assert "sum revenue" in json["prompt"] and "1.25" in json["prompt"]
        return Response()

    monkeypatch.setattr("requests.post", post)
    answer = OllamaProvider().generate_optimized(request.query, result)
    assert answer["answer"] == "USD 0.90 and EUR 1.25"
    assert answer["input_tokens"] == 320
