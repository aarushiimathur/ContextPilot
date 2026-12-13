from datetime import date, datetime, time
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator


Cell = StrictStr | StrictBool | StrictInt | Annotated[StrictFloat, Field(allow_inf_nan=False)] | Decimal | datetime | date | time | None


class ColumnMetadata(BaseModel):
    name: str = Field(min_length=1)
    role: Literal["value", "identifier", "date", "quarter", "unit", "group"] = "value"
    unit: str | None = None
    description: str = ""
    data_type: str = "mixed"


class TableInput(BaseModel):
    table_id: str = Field(min_length=1)
    columns: list[ColumnMetadata] = Field(min_length=1)
    rows: list[tuple[Cell, ...]]
    source: str = "inline"
    description: str = ""
    identity_columns: tuple[str, ...] = ()
    row_ids: list[str] | None = None

    @model_validator(mode="after")
    def validate_table(self):
        names = [column.name for column in self.columns]
        if any(not name.strip() for name in names) or len(set(names)) != len(names):
            raise ValueError("Column names must be nonblank and unique")
        if not set(self.identity_columns).issubset(names):
            raise ValueError("Unknown identity column")
        if any(len(row) != len(names) for row in self.rows):
            raise ValueError("Every row must match the column count")
        if self.row_ids is None:
            self.row_ids = [str(index) for index in range(1, len(self.rows) + 1)]
        if len(self.row_ids) != len(self.rows) or len(set(self.row_ids)) != len(self.rows):
            raise ValueError("Row identifiers must be unique and match the row count")
        return self


class TableFilter(BaseModel):
    column: str
    op: Literal["=", "!=", ">", ">=", "<", "<=", "quarter"] = "="
    value: Cell


class TableAggregation(BaseModel):
    operation: Literal["sum", "count", "mean", "min", "max", "compare", "percent_change"]
    column: str | None = None
    group_by: tuple[str, ...] = ()
    baseline: Cell = None
    target: Cell = None

    @model_validator(mode="after")
    def validate_operation(self):
        if self.operation != "count" and self.column is None:
            raise ValueError("This operation requires a measure column")
        if len(set(self.group_by)) != len(self.group_by):
            raise ValueError("Grouping columns must be unique")
        if self.operation in {"compare", "percent_change"} and (
            len(self.group_by) != 1 or self.baseline is None or self.target is None
            or self.baseline == self.target
        ):
            raise ValueError("Comparison requires one grouping column and distinct baseline and target values")
        return self


class TableQuery(BaseModel):
    filters: list[TableFilter] = Field(default_factory=list)
    aggregation: TableAggregation | None = None


class OptimizedTable(BaseModel):
    table_id: str
    source: str
    row_ids: list[str]
    columns: list[ColumnMetadata]
    format: Literal["csv", "json", "markdown"]
    content: str
    token_count: int
    aggregated: bool = False
