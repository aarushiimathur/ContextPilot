import csv
import io
import json
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal

from contextpilot.table_schemas import ColumnMetadata, OptimizedTable


def join_context(text, tables):
    return "\n\n".join(part for part in (text, *(table.content for table in tables)) if part)


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _cell(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (date, datetime, time)):
        return _json(value.isoformat())
    return _json(value)


def table_headers(columns):
    return [f"{column.name} [{column.unit}]" if column.unit else column.name for column in columns]


def render_table(headers, rows, format_name):
    if format_name == "json":
        encoded_rows = ("[" + ",".join(map(_cell, row)) + "]" for row in rows)
        return '{"columns":' + _json(headers) + ',"rows":[' + ",".join(encoded_rows) + "]}"
    if format_name == "csv":
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\r\n")
        writer.writerow(headers)
        writer.writerows(map(_cell, row) for row in rows)
        return stream.getvalue()[:-2]

    def markdown_line(values):
        escaped = (value.replace("\\", "\\\\").replace("|", "\\|") for value in values)
        return "|" + "|".join(escaped) + "|"

    return "\n".join([
        markdown_line(map(_json, headers)),
        markdown_line(["---"] * len(headers)),
        *(markdown_line(map(_cell, row)) for row in rows),
    ])


@dataclass
class TableCandidate:
    table_id: str
    source: str
    columns: list[ColumnMetadata]
    rows: list[tuple]
    row_ids: list[str]
    relevance_score: float
    aggregated: bool = False
    atomic: bool = False
    note: str = ""
    formats: tuple[str, ...] = ("csv", "json", "markdown")

    def serialize(self, counter, *, limit=None, formats=None):
        headers = table_headers(self.columns)
        rows = self.rows[:limit]
        row_ids = self.row_ids if self.aggregated else self.row_ids[:limit]
        coverage = (
            f"aggregate across {len(row_ids)} source rows" if self.aggregated
            else f"{len(rows)} of {len(self.rows)} applicable rows"
        )
        heading = f"Table {_json(self.table_id)} ({coverage})"
        if self.note:
            heading += f". {self.note}"
        texts = [
            (format_name, f"{heading} [{format_name}]\n{render_table(headers, rows, format_name)}")
            for format_name in (formats or self.formats)
        ]
        count, index = min((counter.count(content), index) for index, (_, content) in enumerate(texts))
        format_name, content = texts[index]
        return OptimizedTable(
            table_id=self.table_id, source=self.source, row_ids=row_ids,
            columns=self.columns, content=content, token_count=count,
            format=format_name, aggregated=self.aggregated,
        )

    def fit(self, counter, accepts):
        table = self.serialize(counter)
        if accepts(table):
            return table
        if self.atomic:
            return None
        best = None
        low, high = 1, len(self.rows) - 1
        while low <= high:
            size = (low + high) // 2
            table = self.serialize(counter, limit=size)
            if accepts(table):
                best = table
                low = size + 1
            else:
                high = size - 1
        return best
