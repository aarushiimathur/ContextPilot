import re
from dataclasses import dataclass, fields, replace
from typing import Literal

from pydantic import BaseModel, Field

from contextpilot.optimization.table_query import infer_query


Strategy = Literal["fixed", "conservative", "balanced", "aggressive", "automatic"]
Modality = Literal["text", "image", "table"]
MODALITIES = ("text", "image", "table")
INTENTS = {
    "summarization": r"\b(summarize|summary|overview|main points)\b",
    "aggregation": r"\b(sum|total|average|mean|count|how many|minimum|maximum|percentage change)\b",
    "comparison": r"\b(compare|versus|difference|relative to|higher|lower|change)\b",
    "temporal": r"\b(quarter|annual|monthly|year|timeline|trend|q[1-4]|20\d{2})\b",
    "visual": r"\b(chart|image|photo|diagram|visual|figure\s+\d+)\b",
}
REFERENCES = {
    "text": r"\b(prose|text|passage|report|document|memo|notes|paragraph)\b",
    "image": INTENTS["visual"],
    "table": r"\b(table|ledger|spreadsheet|dataset|records|database)\b",
}


class ModelCapabilities(BaseModel):
    context_window: int = Field(default=8192, gt=0)
    reserved_output_tokens: int = Field(default=256, ge=0)
    prompt_overhead_tokens: int = Field(default=150, ge=0)
    visual_tokens_per_image: int = Field(default=320, ge=0)
    text_token_multiplier: float = Field(default=1.15, gt=0, allow_inf_nan=False)
    table_token_multiplier: float = Field(default=1.15, gt=0, allow_inf_nan=False)
    max_images: int = Field(default=5, ge=0)
    max_image_bytes: int = Field(default=10 * 1024 * 1024, ge=0)


@dataclass(frozen=True)
class AdaptiveOptions:
    relevance: bool = True
    deduplication: bool = True
    compression: bool = True
    fusion: bool = True
    budgeting: bool = True
    image_max_edge: int | None = None
    image_quality: int = 88
    text_compression: Literal["auto", "rules", "extractive", "redundant", "local"] = "auto"
    local_compressor: object = None

    @classmethod
    def ablate(cls, name):
        if name not in {field.name for field in fields(cls)[:5]}:
            raise ValueError(f"Unknown ablation: {name}")
        return replace(cls(), **{name: False})


@dataclass(frozen=True)
class QueryAnalysis:
    intents: tuple[str, ...]
    confidence: dict[str, float]
    required: tuple[str, ...]
    complexity: int
    numerical: bool
    ambiguous: bool


def analyze_query(request):
    query = request.query.casefold()
    detected = {name: 0.8 for name, pattern in INTENTS.items() if re.search(pattern, query)}
    available = {
        "text": bool(request.context.strip()), "image": bool(request.images), "table": bool(request.tables),
    }
    explicit_aggregate = any(plan.aggregation for plan in request.table_queries.values())
    inferred = [infer_query(request.query, table) for table in request.tables
                if table.table_id not in request.table_queries]
    if explicit_aggregate or any(plan and plan.aggregation for plan, _ in inferred):
        detected["aggregation"] = 1.0
    required = set(request.required_modalities) | set(request.required_sources)
    required.update(modality for modality, pattern in REFERENCES.items() if re.search(pattern, query))
    if detected.get("aggregation") == 1.0:
        required.add("table")
    if "summarization" in detected and not required and available["text"]:
        required.add("text")
    if not required and sum(available.values()) == 1:
        required.update(modality for modality, present in available.items() if present)
    if len(required) > 1:
        detected["cross_modal"] = 0.9
    if not detected:
        detected["factual"] = 0.75 if re.match(r"^(what|who|where|which|when)\b", query) else 0.5
    numerical = bool({"aggregation", "comparison", "temporal"} & detected.keys()
                     or re.search(r"\d|\b(price|revenue|amount|rate|cost|dose)\b", query))
    complexity = min(5, 1 + len(detected) - 1 + query.count("?") // 2
                     + int(len(query.split()) > 22))
    ambiguous = (
        any(unresolved for _, unresolved in inferred) and not explicit_aggregate
        or max(detected.values()) < 0.6
        or any(not available[modality] for modality in required)
        or bool(re.match(r"^(what|which)\s+should\s+(we|i)\s+use\b", query))
    )
    return QueryAnalysis(tuple(detected), detected, tuple(sorted(required)), complexity, numerical, ambiguous)


def select_strategy(requested, analysis, context_size, budget):
    pressure = context_size / max(budget, 1)
    if requested != "automatic":
        return requested, ["explicit profile"]
    reasons = [
        reason for condition, reason in (
            (analysis.ambiguous, "query or source requirements are ambiguous"),
            (analysis.numerical, "numerical or temporal evidence requires protection"),
            (analysis.complexity >= 4, "the query contains multiple or complex requirements"),
        ) if condition
    ]
    if reasons:
        return "conservative", reasons
    if len(analysis.required) > 1 or "summarization" in analysis.intents:
        return "balanced", ["multiple required sources or broad coverage"]
    if pressure >= 4 and context_size >= 256:
        return "aggressive", ["large context relative to the budget"]
    return "balanced", ["moderate budget pressure"]


def adaptive_threshold(scores, base, strategy, analysis, pressure, required):
    scores = sorted(score for score in scores if score is not None)
    if not scores:
        return base
    median = scores[(len(scores) - 1) // 2]
    shift = {"conservative": -0.24, "balanced": -0.08, "aggressive": 0.07}[strategy]
    shift += min(0.10, max(0, pressure - 1) * 0.015)
    shift -= 0.025 * (analysis.complexity - 1) + (0.08 if required else 0)
    minimum = min(len(scores), 2 if required or analysis.complexity > 1 else 1)
    bound = min(0.9, max(-1, base + shift + 0.18 * (median - base)))
    return min(bound, max(-1, scores[-minimum]))


def modality_weights(analysis):
    weights = dict.fromkeys(MODALITIES, 1.0)
    for modality in analysis.required:
        weights[modality] = 1.5
    for intent, modality in (("visual", "image"), ("aggregation", "table"), ("summarization", "text")):
        if intent in analysis.intents:
            weights[modality] += 1.0
    return weights


@dataclass(frozen=True)
class AdaptivePass:
    strategy: str
    analysis: QueryAnalysis
    options: AdaptiveOptions
    request: object
    pressure: float

    def threshold(self, scores, base, modality):
        if not self.options.relevance:
            return -1.0
        threshold = adaptive_threshold(scores, base, self.strategy, self.analysis,
                                       self.pressure, modality in self.analysis.required)
        ranked = sorted((score for score in scores if score is not None), reverse=True)
        if (modality == "image" and not self.analysis.ambiguous and "comparison" not in self.analysis.intents
                and len(ranked) > 1 and ranked[0] >= base and ranked[0] - ranked[1] >= 0.16):
            threshold = max(threshold, (ranked[0] + ranked[1]) / 2)
        return threshold

    def required(self, modality):
        required = self.request.required_sources.get(modality, set())
        if modality == "table":
            return required | {table.table_id for table in self.request.tables if self.required_rows(table.table_id)}
        return required

    def required_rows(self, table_id):
        prefix = table_id + ":"
        return {identifier[len(prefix):] for identifier in self.request.required_sources.get("table", ())
                if identifier.startswith(prefix)}

    def compression_method(self):
        method = self.options.text_compression
        if self.strategy == "conservative" or self.analysis.numerical:
            return "redundant"
        if method != "auto":
            return method
        return "extractive" if self.strategy == "aggressive" else "redundant"
