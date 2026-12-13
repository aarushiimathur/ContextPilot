import re

import numpy as np

from contextpilot.optimization.table_compressor import TableCandidate
from contextpilot.optimization.table_query import aggregate, filter_rows, infer_query
from contextpilot.preprocessing.table_loader import deduplicate
from contextpilot.table_schemas import ColumnMetadata


def _words(text):
    return " ".join(re.findall(r"\w+", text.casefold().replace("_", " ")))


def _mentions(query, value):
    term = _words(value)
    return bool(term and f" {term} " in f" {query} ")


class TableRelevanceScorer:
    def __init__(self, encoder, threshold=0.35, batch_size=64):
        self.encoder = encoder
        self.threshold = threshold
        self.batch_size = batch_size

    def _scores(self, query_vector, texts):
        scores = []
        for start in range(0, len(texts), self.batch_size):
            vectors = np.asarray(self.encoder.encode_batch(texts[start:start + self.batch_size]))
            norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector)
            similarity = np.divide(
                vectors @ query_vector, norms,
                out=np.zeros(len(vectors), dtype=float), where=norms > 0,
            )
            scores.extend(np.clip(similarity, -1, 1).tolist())
        return scores

    def prepare(self, query, table, plan=None, *, adaptive=None):
        inferred = plan is None
        if inferred:
            plan, unresolved = infer_query(query, table)
        elif plan.aggregation is None:
            inferred_plan, unresolved = infer_query(query, table)
            if inferred_plan is not None and inferred_plan.aggregation is not None:
                plan = plan.model_copy(update={"aggregation": inferred_plan.aggregation})
        else:
            unresolved = False
        normalized_query = _words(query)
        rows = (
            list(zip(table.row_ids, table.rows))
            if adaptive and not adaptive.options.deduplication and not (plan and plan.aggregation)
            else deduplicate(table)
        )
        trace = {"source_rows": len(table.rows), "unique_rows": len(rows)}
        columns = table.columns
        exact = [_mentions(normalized_query, column.name) for column in columns]
        query_vector = np.asarray(self.encoder.encode(query))
        descriptors = [" ".join(filter(None, (table.table_id, table.description)))]
        descriptors.extend(" ".join(filter(None, (column.name, column.description, column.unit))) for column in columns)
        table_score, *column_scores = self._scores(query_vector, descriptors)
        table_score = max([table_score, *column_scores, float(any(exact))])
        note = ""

        if plan is not None:
            names = {column.name for column in columns}
            required = {condition.column for condition in plan.filters}
            if plan.aggregation is not None:
                required.update(plan.aggregation.group_by)
                if plan.aggregation.column is not None:
                    required.add(plan.aggregation.column)
            if required - names:
                raise ValueError(f"Unknown columns in table {table.table_id!r}: {sorted(required - names)}")
            try:
                rows = filter_rows(table, rows, plan.filters)
            except ValueError as error:
                if not inferred:
                    raise
                unresolved = True
                note = str(error)
            trace["applicable_rows"] = len(rows)
            if plan.aggregation is not None and not unresolved:
                try:
                    headers, values, row_ids = aggregate(table, rows, plan.aggregation)
                except ValueError as error:
                    unresolved = True
                    note = str(error)
                else:
                    scope = ", ".join(
                        f"{condition.column} {condition.op} {condition.value}"
                        for condition in plan.filters
                    )
                    return TableCandidate(
                        table.table_id, table.source, [ColumnMetadata(name=header) for header in headers],
                        values, row_ids, 1.0, aggregated=True, atomic=True,
                        note=f"Filters applied: {scope}" if scope else "",
                    ), {**trace, "aggregation": plan.aggregation.operation}
        else:
            required = set()

        if unresolved:
            trace["aggregation"] = "unresolved"
            return TableCandidate(
                table.table_id, table.source, columns, [row for _, row in rows],
                [row_id for row_id, _ in rows], table_score, atomic=True,
                note=note or "Query could not be evaluated deterministically",
            ), trace

        required.update(table.identity_columns)
        threshold = self.threshold
        if adaptive:
            threshold = adaptive.threshold(column_scores, self.threshold, "table")
            trace["column_threshold"] = threshold
            if adaptive.analysis.ambiguous or adaptive.strategy == "conservative" or not adaptive.options.relevance:
                threshold = -1
        selected = [
            index for index, column in enumerate(columns)
            if column.role != "value" or column.name in required or exact[index]
            or column_scores[index] >= threshold
        ]
        if not selected or not any(columns[index].role == "value" for index in selected):
            selected = sorted(set(selected) | {
                index for index, column in enumerate(columns) if column.role == "value"
            })
        row_texts = [
            "; ".join(f"{column.name}: {value}" for column, value in zip(columns, row) if value is not None)
            or "(missing row)" for _, row in rows
        ]
        scores = self._scores(query_vector, row_texts)
        required_rows = adaptive.required_rows(table.table_id) if adaptive else set()
        ranked = sorted(zip(rows, scores), key=lambda item: (
            item[0][0] in required_rows,
            sum(_mentions(normalized_query, str(value)) for value in item[0][1] if value is not None),
            item[1],
        ), reverse=True)
        if adaptive and not adaptive.options.relevance:
            ranked = sorted(zip(rows, scores), key=lambda item: item[0][0] not in required_rows)
        elif adaptive and adaptive.strategy == "aggressive" and not adaptive.analysis.numerical:
            row_threshold = adaptive.threshold(scores, self.threshold, "table")
            trace["row_threshold"] = row_threshold
            ranked = [
                item for item in ranked if item[1] >= row_threshold or item[0][0] in required_rows
                or any(_mentions(normalized_query, str(value)) for value in item[0][1] if value is not None)
            ]
        return TableCandidate(
            table.table_id, table.source, [columns[index] for index in selected],
            [tuple(row[index] for index in selected) for (_, row), _ in ranked],
            [row_id for (row_id, _), _ in ranked], max([table_score, *scores]),
            formats=("json", "csv", "markdown") if adaptive and adaptive.analysis.complexity > 2
            else ("csv", "json", "markdown"),
        ), {**trace, "applicable_rows": len(rows)}
