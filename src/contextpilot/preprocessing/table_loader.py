import csv
import json
import re
from decimal import Decimal
from pathlib import Path

from contextpilot.table_schemas import ColumnMetadata, TableInput


def column_role(name):
    words = set(re.findall(r"[a-z0-9]+", name.lower()))
    for role, markers in (
        ("identifier", {"id", "key", "identifier"}),
        ("date", {"date", "timestamp", "year", "month"}),
        ("quarter", {"quarter"}),
        ("unit", {"unit", "units", "currency"}),
        ("group", {"group", "category", "region", "department", "segment"}),
    ):
        if words & markers:
            return role
    return "value"


def from_rows(table_id, headers, rows, *, metadata=None, **kwargs):
    headers = list(headers)
    rows = [tuple(row) for row in rows]
    if any(not isinstance(name, str) for name in headers):
        raise ValueError("Column names must be strings")
    if any(len(row) != len(headers) for row in rows):
        raise ValueError("Every row must match the column count")
    metadata = metadata or {}
    if set(metadata) - set(headers):
        raise ValueError("Column metadata identifies an unknown column")
    columns = []
    for index, name in enumerate(headers):
        types = {type(row[index]).__name__ for row in rows if row[index] is not None}
        options = {"role": column_role(name), "data_type": "|".join(sorted(types)) or "unknown"}
        options.update(metadata.get(name, {}))
        columns.append(ColumnMetadata(name=name, **options))
    return TableInput(table_id=table_id, columns=columns, rows=rows, **kwargs)


def from_records(table_id, records, *, headers=None, **kwargs):
    records = list(records)
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Expected a sequence of record objects")
    keys = dict.fromkeys(key for record in records for key in record)
    names = list(keys if headers is None else headers)
    if set(keys) - set(names):
        raise ValueError("A record contains an undeclared column")
    return from_rows(
        table_id, names, ([record.get(name) for name in names] for record in records), **kwargs
    )


def from_dataframe(table_id, frame, **kwargs):
    import pandas as pd

    def scalar(value):
        if pd.api.types.is_scalar(value) and pd.isna(value):
            return None
        # NumPy scalars expose the corresponding Python scalar through item().
        return value.item() if type(value).__module__ == "numpy" else value

    rows = (tuple(map(scalar, row)) for row in frame.itertuples(index=False, name=None))
    return from_rows(table_id, frame.columns, rows, **kwargs)


def from_cursor(table_id, cursor, **kwargs):
    if cursor.description is None:
        raise ValueError("The cursor has no query results")
    return from_rows(table_id, [column[0] for column in cursor.description], cursor.fetchall(), **kwargs)


def _json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON number: {value}")


def load_table(path, *, table_id=None, sheet=None, max_rows=None, max_columns=None, **kwargs):
    path = Path(path)
    table_id = table_id or path.stem
    kwargs.setdefault("source", str(path))
    extension = path.suffix.lower()
    if extension == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            headers = next(reader, [])
            if max_columns is not None and len(headers) > max_columns:
                raise ValueError("Table column limit exceeded")
            rows = []
            for index, row in enumerate(reader):
                if max_rows is not None and index >= max_rows:
                    raise ValueError("Table row limit exceeded")
                if max_columns is not None and len(row) > max_columns:
                    raise ValueError("Table column limit exceeded")
                rows.append([value if value != "" else None for value in row])
        return from_rows(table_id, headers, rows, **kwargs)
    if extension == ".json":
        records = json.loads(
            path.read_text(encoding="utf-8-sig"), parse_float=Decimal,
            object_pairs_hook=_json_object, parse_constant=_invalid_constant,
        )
        if not isinstance(records, list):
            raise ValueError("Expected a JSON array of records")
        if max_rows is not None and len(records) > max_rows:
            raise ValueError("Table row limit exceeded")
        if max_columns is not None and len({key for record in records if isinstance(record, dict) for key in record}) > max_columns:
            raise ValueError("Table column limit exceeded")
        return from_records(table_id, records, **kwargs)
    if extension in {".xlsx", ".xlsm"}:
        return _load_excel(path, table_id, sheet, kwargs, max_rows, max_columns)
    raise ValueError(f"Unsupported table format: {extension}")


def _load_excel(path, table_id, sheet, kwargs, max_rows, max_columns):
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, keep_links=False)
    try:
        worksheet = workbook[sheet] if sheet is not None else workbook.active
        if max_rows is not None and worksheet.max_row and worksheet.max_row > max_rows + 1:
            raise ValueError("Table row limit exceeded")
        if max_columns is not None and worksheet.max_column and worksheet.max_column > max_columns:
            raise ValueError("Table column limit exceeded")
        rows = []
        for index, row in enumerate(worksheet.iter_rows()):
            if max_rows is not None and index > max_rows:
                raise ValueError("Table row limit exceeded")
            if max_columns is not None and len(row) > max_columns:
                raise ValueError("Table column limit exceeded")
            if any(cell.data_type in {"f", "e"} for cell in row):
                raise ValueError("Export Excel formulas and error cells to validated values first")
            rows.append(tuple(cell.value for cell in row))
        while rows and all(value is None for value in rows[-1]):
            rows.pop()
        kwargs["source"] += f"#{worksheet.title}"
        if not rows:
            raise ValueError("Excel worksheet has no header")
        return from_rows(table_id, rows[0], rows[1:], **kwargs)
    finally:
        workbook.close()


def deduplicate(table):
    """Only collapse identical rows with a caller-declared, nonmissing key."""
    names = [column.name for column in table.columns]
    keys = [names.index(name) for name in table.identity_columns]
    seen = set()
    kept = []
    for row_id, row in zip(table.row_ids, table.rows, strict=True):
        fingerprint = tuple((type(value), value) for value in row)
        established = bool(keys) and all(row[index] not in (None, "") for index in keys)
        if established:
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
        kept.append((row_id, row))
    return kept
