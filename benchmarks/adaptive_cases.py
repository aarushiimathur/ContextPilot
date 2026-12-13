"""Deterministic synthetic cases. No case describes real people or organizations."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from contextpilot.multimodal_schemas import ImageInput, MultimodalOptimizationRequest
from contextpilot.preprocessing.table_loader import from_records
from contextpilot.table_schemas import TableQuery


DOMAINS = {
    "finance": ("invoice", "credits", "Granite"),
    "technology": ("batch", "jobs", "Quartz"),
    "education": ("workshop", "seats", "Maple"),
    "healthcare": ("scheduling", "slots", "Cedar"),
    "environment": ("sampling", "samples", "Alder"),
}
FAMILIES = (
    "factual", "summary", "visual", "aggregation", "temporal", "text_table",
    "text_image", "three_modalities", "conflict", "near_duplicate", "ambiguous", "strict_budget",
)
DEVELOPMENT = {"summary", "visual", "text_table", "near_duplicate"}
SMOKE_DEVELOPMENT = {"finance-three_modalities", "environment-aggregation"}


@dataclass
class Case:
    id: str
    domain: str
    split: str
    family: str
    query: str
    text: str
    images: list[dict]
    tables: list[dict]
    table_queries: dict
    required_evidence: dict[str, list[str]]
    expected_answer_groups: list[list[str]]
    numerical_ground_truth: dict[str, str]
    token_budget: int
    synthetic: bool = True

    @property
    def modalities(self):
        return [name for name, value in (("text", self.text), ("image", self.images), ("table", self.tables)) if value]

    def request(self, directory):
        images = [
            ImageInput(
                image_id=spec["id"], path=render_image(directory, spec), caption=spec["caption"],
                extracted_text=spec["extracted_text"], metadata={"kind": "chart", "source": self.id},
            ) for spec in self.images
        ]
        tables = [
            from_records(
                spec["id"], spec["records"], source=f"synthetic:{self.id}/{spec['id']}",
                identity_columns=("record_id",),
                metadata={"quantity": {"unit": spec["unit"]}},
            ) for spec in self.tables
        ]
        return MultimodalOptimizationRequest(
            query=self.query, context=self.text, images=images, tables=tables,
            table_queries={name: TableQuery.model_validate(plan) for name, plan in self.table_queries.items()},
            token_budget=self.token_budget, max_images=2, max_image_bytes=180_000,
        )


def render_image(directory, spec):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{spec['id']}.png"
    if path.is_file():
        return path
    image = Image.new("RGB", (530, 290), "#f7fafc")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=26)
    draw.text((24, 20), spec["title"], font=font, fill="#162c3b")
    cap = max(spec["values"])
    for index, value in enumerate(spec["values"]):
        y = 78 + index * 65
        width = round(300 * value / cap)
        draw.text((25, y), f"Q{index + 1}", font=font, fill="#162c3b")
        draw.rectangle((90, y, 90 + width, y + 32), fill="#287898")
        draw.text((100 + width, y), str(value), font=font, fill="#162c3b")
    image.save(path)
    return path


def _case(domain, family, index):
    topic, unit, site = DOMAINS[domain]
    case_id = f"{domain}-{family}"
    early, second, chart = 21 + index * 7, 38 + index * 5, 73 + index * 11
    total = early + second
    prior = 14 + index
    name = f"{site} {topic}"
    text = [
        f"The {name} coordinator is the {site} operations team.",
        f"The draft {name} operations memo was replaced by the signed memo.",
        f"The signed {name} memo uses the {site} ledger protocol.",
        "The storage closet contains spare furniture.",
    ]
    images = [
        {"id": f"{case_id}-primary", "title": f"{site} quarterly {topic}", "values": [prior, chart],
         "caption": f"{site} {topic} quarterly chart", "extracted_text": ""},
        {"id": f"{case_id}-secondary", "title": "Unrelated training chart", "values": [43, 12],
         "caption": "Unrelated training exercise", "extracted_text": ""},
    ]
    records = [
        {"record_id": "a", "date": "2025-01-09", "quantity": str(early), "region": site},
        {"record_id": "b", "date": "2025-02-11", "quantity": str(second), "region": site},
        {"record_id": "c", "date": "2025-03-14", "quantity": None, "region": site},
        {"record_id": "d", "date": "2025-05-03", "quantity": str(prior), "region": site},
    ]
    tables = [{"id": f"{site.lower()}_ledger", "records": records, "unit": unit}]
    table_id = tables[0]["id"]
    plan = {table_id: {"filters": [{"column": "date", "op": "quarter", "value": "2025 Q1"}],
                       "aggregation": {"operation": "sum", "column": "quantity"}}}
    evidence = {}
    answers = []
    numbers = {}
    aggregate_query = f"What is the Q1 2025 total quantity in the {site} ledger, in {unit}?"
    chart_query = f"What Q2 value does the {site} {topic} chart show?"
    memo_query = f"What protocol does the signed {name} memo use?"
    budget = 160

    if family == "factual":
        query = f"Who coordinates {name}, according to the memo?"
        evidence, answers, images, tables = {"text": ["1"]}, [[f"{site} operations team"]], [], []
    elif family == "summary":
        query = f"Summarize the {name} memo, including the coordinator and signed protocol."
        evidence, answers, images, tables = (
            {"text": ["1", "3"]}, [[f"{site} operations team"], [f"{site} ledger protocol"]], [], [],
        )
    elif family == "visual":
        query = chart_query
        evidence, answers, numbers, text, tables = (
            {"image": [images[0]["id"]]}, [[str(chart)]], {"chart_q2": str(chart)}, [], [],
        )
    elif family in {"aggregation", "temporal", "text_table", "three_modalities", "strict_budget"}:
        query = aggregate_query
        evidence, answers, numbers = {"table": [f"{table_id}:{row_id}" for row_id in (1, 2, 3)]}, [[str(total)]], {"q1_total": str(total)}
        if family == "aggregation":
            records.append(dict(records[0]))
        if family == "temporal":
            query = f"Compare total {name} ledger quantity between Q1 2025 and Q2 2025. Report both totals."
            for record in records:
                record["quarter"] = "Q2" if record["date"].startswith("2025-05") else "Q1"
            plan = {table_id: {"aggregation": {
                "operation": "compare", "column": "quantity", "group_by": ["quarter"],
                "baseline": "Q1", "target": "Q2",
            }}}
            evidence = {"table": [f"{table_id}:{row_id}" for row_id in (1, 2, 3, 4)]}
            answers, numbers = [[str(total)], [str(prior)]], {"q1_total": str(total), "q2_total": str(prior)}
        if family in {"text_table", "three_modalities"}:
            query += f" {memo_query}"
            evidence["text"] = ["3"]
            answers.append([f"{site} ledger protocol"])
        else:
            text = []
        if family == "three_modalities":
            query += f" {chart_query}"
            evidence["image"] = [images[0]["id"]]
            answers.append([str(chart)])
            numbers["chart_q2"] = str(chart)
        else:
            images = []
        if family == "strict_budget":
            budget = 16
    elif family == "text_image":
        query = f"{memo_query} {chart_query}"
        evidence, answers, numbers, tables = (
            {"text": ["3"], "image": [images[0]["id"]]}, [[f"{site} ledger protocol"], [str(chart)]],
            {"chart_q2": str(chart)}, [],
        )
    elif family in {"conflict", "near_duplicate"}:
        text = [
            f"The draft {name} memo records {early} {unit} in April.",
            f"The signed {name} memo records {second} {unit} in April.",
            f"The signed {name} memo records {early} {unit} in March.",
            "September filing is unrelated.",
        ]
        if family == "conflict":
            query = f"According to the signed {name} memo, what April quantity supersedes the draft?"
            evidence, answers, numbers = {"text": ["1", "2"]}, [[str(second)]], {"signed_april": str(second)}
        else:
            query = f"Compare March and April quantities in the signed {name} memo."
            evidence, answers = {"text": ["2", "3"]}, [[str(early)], [str(second)]]
            numbers = {"signed_march": str(early), "signed_april": str(second)}
        images, tables = [], []
    else:
        query = f"What should we use for the {name} figure?"
        text = [f"The {name} draft lists a target and actual quantity.",
                "The query must specify target or actual before choosing a figure."]
        images, tables, evidence = [], [], {"text": ["1", "2"]}
        answers = [["target"], ["actual"], ["specify", "clarify", "ambiguous", "which"]]
    return Case(
        case_id, domain, "development" if family in DEVELOPMENT or case_id in SMOKE_DEVELOPMENT else "evaluation",
        family, query, " ".join(text), images, tables, plan if tables else {},
        evidence, answers, numbers, budget,
    )


def build_cases():
    cases = [_case(domain, family, index)
             for index, domain in enumerate(DOMAINS) for family in FAMILIES]
    validate_cases(cases)
    return cases


def validate_cases(cases):
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Repeated benchmark case ID")
    for case in cases:
        sources = {
            "text": {str(index) for index in range(1, len(case.text.split(". ")) + 1)} if case.text else set(),
            "image": {image["id"] for image in case.images},
            "table": {f"{table['id']}:{index}" for table in case.tables
                      for index in range(1, len(table["records"]) + 1)},
        }
        if not case.expected_answer_groups or not all(case.expected_answer_groups):
            raise ValueError(f"No expected answer for {case.id}")
        for modality, identifiers in case.required_evidence.items():
            if not identifiers or set(identifiers) - sources[modality]:
                raise ValueError(f"Unknown evidence in {case.id}")
        if not set(case.numerical_ground_truth.values()).issubset(
            value for group in case.expected_answer_groups for value in group
        ):
            raise ValueError(f"Ground truth has no expected answer group for {case.id}")


def export_cases(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(case) for case in build_cases()], indent=2) + "\n", encoding="utf-8")
