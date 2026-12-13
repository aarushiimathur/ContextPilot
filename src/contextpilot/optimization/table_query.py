import operator
import re
from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction

from contextpilot.table_schemas import TableAggregation, TableFilter, TableQuery


OPERATIONS = {
    "sum": "sum", "total": "sum", "count": "count", "how many": "count",
    "mean": "mean", "average": "mean", "min": "min", "minimum": "min",
    "max": "max", "maximum": "max", "compare": "compare",
    "percentage change": "percent_change", "percent change": "percent_change",
}
COMPARATORS = {
    "=": operator.eq, "!=": operator.ne, ">": operator.gt,
    ">=": operator.ge, "<": operator.lt, "<=": operator.le,
}
AGGREGATE_SIGNAL = re.compile(
    r"\b(?:" + "|".join(OPERATIONS) + r"|change|difference|highest|lowest|net|combined|vs|versus)\b",
    re.IGNORECASE,
)


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and not re.fullmatch(
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?", value.strip()
    ):
        return None
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    return Fraction(parsed) if parsed.is_finite() else None


def _date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).date()
        except ValueError:
            pass
    return None


def _quarter(value):
    parsed = _date(value)
    if parsed:
        return f"{parsed.year} Q{(parsed.month - 1) // 3 + 1}"
    if isinstance(value, str):
        match = re.fullmatch(r"(?:(\d{4})[- ]?)?Q([1-4])(?:\s+(\d{4}))?", value.strip(), re.IGNORECASE)
        if match:
            prefix, quarter, suffix = match.groups()
            if prefix and suffix:
                return None
            year = prefix or suffix
            return f"{year} Q{quarter}" if year else f"Q{quarter}"
    return None


def _matches(column, value, condition):
    expected = condition.value
    if condition.op == "quarter":
        actual, expected = _quarter(value), _quarter(expected)
        return bool(actual and expected and (actual == expected or actual.endswith(" " + expected)))
    if expected is None:
        return condition.op in {"=", "!="} and COMPARATORS[condition.op](value, expected)
    if value is None:
        return False
    if column.role == "date" and _date(expected) is not None:
        value, expected = _date(value), _date(expected)
    elif (condition.op not in {"=", "!="} or isinstance(expected, (int, float, Decimal))) and (
        column.role == "value" and _number(expected) is not None
    ):
        value, expected = _number(value), _number(expected)
    elif column.role == "identifier":
        value, expected = str(value), str(expected)
    elif isinstance(value, str) or isinstance(expected, str):
        value, expected = str(value).casefold(), str(expected).casefold()
    elif isinstance(value, bool) != isinstance(expected, bool):
        return False
    try:
        return value is not None and COMPARATORS[condition.op](value, expected)
    except TypeError:
        return False


def filter_rows(table, rows, filters):
    indices = {column.name: index for index, column in enumerate(table.columns)}
    conditions = [(indices[condition.column], condition) for condition in filters]
    for index, condition in conditions:
        column = table.columns[index]
        if condition.op == "quarter" and _quarter(condition.value) is None:
            raise ValueError(f"Invalid quarter for {column.name!r}")
        if condition.op in {">", ">=", "<", "<="}:
            value = _date(condition.value) if column.role == "date" else _number(condition.value)
            if value is None or column.role not in {"date", "value"}:
                raise ValueError(f"Ordered filter requires a date or numeric value for {column.name!r}")
    return [
        (row_id, row) for row_id, row in rows
        if all(_matches(table.columns[index], row[index], condition) for index, condition in conditions)
    ]


def _literal(value, *, preserve_string=False):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    if not preserve_string and _number(value) is not None:
        return Decimal(value)
    return value


def infer_query(query, table):
    """Parse a bounded query grammar and flag unresolved aggregation intent."""
    columns = {column.name.casefold(): column for column in table.columns}
    names = {key: column.name for key, column in columns.items()}
    if len(names) != len(table.columns):
        return None, True
    stem, *where = re.split(r"\s+where\s+", query.strip().removesuffix("?"), maxsplit=1, flags=re.IGNORECASE)
    filters = []
    if where:
        for clause in re.split(r"\s+and\s+", where[0], flags=re.IGNORECASE):
            match = re.fullmatch(
                r"""(.+?)\s*(>=|<=|!=|=|>|<|\bquarter\b)\s*("[^"]*"|'[^']*'|[\w.+:-]+|\d{4}\s+Q[1-4]|Q[1-4]\s+\d{4})""",
                clause, flags=re.IGNORECASE,
            )
            if match is None or match[1].strip().casefold() not in columns:
                return None, True
            column = columns[match[1].strip().casefold()]
            filters.append(TableFilter(
                column=column.name, op=match[2].lower(),
                value=_literal(match[3], preserve_string=column.role != "value"),
            ))
    quarter = re.fullmatch(
        r"(.+?)\s+in\s+(\d{4}[- ]?Q[1-4]|Q[1-4](?:\s+\d{4})?)",
        stem, re.IGNORECASE,
    )
    if quarter:
        temporal = [column.name for column in table.columns if column.role in {"date", "quarter"}]
        if len(temporal) != 1:
            return None, True
        stem = quarter[1]
        filters.append(TableFilter(column=temporal[0], op="quarter", value=quarter[2]))

    match = re.fullmatch(
        r"(?:what is (?:the )?)?(sum|total|count|how many|mean|average|min|minimum|max|maximum)"
        r"(?:\s+(?:of\s+)?(.+?))?(?:\s+by\s+(.+))?", stem, re.IGNORECASE,
    )
    if match is not None:
        operation = OPERATIONS[match[1].lower()]
        measure = (match[2] or "").casefold()
        groups = [part.strip().casefold() for part in match[3].split(",")] if match[3] else []
        count_rows = operation == "count" and measure in {"", "rows", "records", "transactions"}
        if (count_rows or measure in names) and all(group in names for group in groups):
            return TableQuery(filters=filters, aggregation=TableAggregation(
                operation=operation, column=None if count_rows else names[measure],
                group_by=tuple(names[group] for group in groups),
            )), False

    match = re.fullmatch(
        r"(compare|percentage change|percent change)(?:\s+of)?\s+(.+?)\s+by\s+(.+?)"
        r"\s+from\s+(.+?)\s+to\s+(.+)", stem, re.IGNORECASE,
    )
    if match and match[2].casefold() in names and match[3].casefold() in names:
        baseline, target = _literal(match[4]), _literal(match[5])
        if baseline != target:
            return TableQuery(filters=filters, aggregation=TableAggregation(
                operation=OPERATIONS[match[1].lower()], column=names[match[2].casefold()],
                group_by=(names[match[3].casefold()],), baseline=baseline, target=target,
            )), False
    if AGGREGATE_SIGNAL.search(stem):
        return None, True
    return TableQuery(filters=filters), False


def _display_number(value):
    """Emit exact terminating decimals and exact fractions for repeating results."""
    if value is None or isinstance(value, int):
        return value
    denominator = value.denominator
    for divisor in (2, 5):
        while denominator % divisor == 0:
            denominator //= divisor
    if denominator != 1:
        return str(value)
    with localcontext() as context:
        context.prec = len(str(abs(value.numerator))) + len(str(value.denominator)) + 2
        return Decimal(value.numerator) / Decimal(value.denominator)


def _reduce(operation, values):
    if operation == "count":
        return len(values)
    if not values:
        return None
    if operation == "mean":
        return sum(values) / len(values)
    return {"sum": sum, "min": min, "max": max}[operation](values)


def aggregate(table, rows, plan):
    """Return output headers, rows and the source identifiers used for the calculation."""
    names = {column.name: index for index, column in enumerate(table.columns)}
    groups = list(plan.group_by)
    comparison = plan.operation in {"compare", "percent_change"}
    measure = names[plan.column] if plan.column is not None else None
    units = [column.name for column in table.columns if column.role == "unit"]
    if plan.operation != "count":
        groups.extend(name for name in units if name not in groups)
    indices = [names[name] for name in groups]
    buckets = defaultdict(list)
    row_ids = []
    for row_id, row in rows:
        key = tuple(row[index] for index in indices)
        if comparison:
            group_column = table.columns[indices[0]]
            period = next((label for label in ("baseline", "target") if _matches(
                group_column, key[0], TableFilter(column=groups[0], value=getattr(plan, label))
            )), None)
            if period is None:
                continue
            key = (period, *key[1:])
        value = row[measure] if measure is not None else row_id
        if value is not None:
            if plan.operation != "count":
                value = _number(value)
                if value is None:
                    raise ValueError(f"Non-numeric value in {plan.column!r}, source row {row_id}")
                if any(row[names[name]] in (None, "") for name in units):
                    raise ValueError(f"Unknown unit in source row {row_id}")
            buckets[key].append(value)
        else:
            buckets.setdefault(key, [])
        row_ids.append(row_id)
    if not groups and not buckets:
        buckets[()] = []
    unit = table.columns[measure].unit if measure is not None and plan.operation != "count" else None
    suffix = f" [{unit}]" if unit else ""
    if comparison:
        pairs = defaultdict(dict)
        for (period, *unit_key), values in buckets.items():
            pairs[tuple(unit_key)][period] = _reduce("sum", values)
        headers = [
            *groups[1:], f"{plan.column} {plan.baseline}{suffix}", f"{plan.column} {plan.target}{suffix}",
            "percentage change [%]" if plan.operation == "percent_change" else f"difference{suffix}",
        ]
        output = []
        for key, pair in pairs.items():
            before, after = pair.get("baseline"), pair.get("target")
            change = after - before if before is not None and after is not None else None
            if change is not None and plan.operation == "percent_change":
                change = change * 100 / before if before else None
            output.append((*key, *map(_display_number, (before, after, change))))
        return headers, output, row_ids
    label = f"{plan.operation} {plan.column or 'rows'}{suffix}"
    output = [
        (*key, _display_number(_reduce(plan.operation, values))) for key, values in buckets.items()
    ]
    return [*groups, label], output, row_ids
