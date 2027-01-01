"""Material documents, queries, evidence and immutable search snapshots."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from time import monotonic
from typing import Any

from .config import EmbeddingSettings


CATEGORY_DIRECTORIES = {
    "Products": "Products",
    "ServiceSupport": "ServiceSupport",
    "SocialMedia": "SocialMedia",
    "SalesNetwork": "SalesNetwork",
    "AboutVASTARMOR": "AboutVASTARMOR",
}


@dataclass(frozen=True, slots=True)
class _ProductTarget:
    text: str
    tokens: frozenset[str]
    skus: frozenset[str]
    gpus: frozenset[str]
    capacities: frozenset[str]
    colors: frozenset[str]
    variants: frozenset[str]


class _SemanticBudget:
    """One search worker owns this budget across scopes, hints and revision retries."""

    def __init__(self, seconds: float = 0.250, *, outer: float = float("inf")):
        self.seconds = seconds
        self.outer = outer
        self.model: EmbeddingSettings | None = None
        self.probe_start_ns: int | None = None
        self.probe_end_ns: int | None = None
        self.pressure: tuple[int, int] | None = None

    @cached_property
    def start(self) -> float:
        # Start the clock after lexical retrieval, only when expansion is attempted.
        return monotonic()

    def _after_ns(self, seconds: float) -> int:
        # Add the interval as an integer. At long uptimes, converting both ends
        # independently can make a 450 ms window appear one nanosecond too long.
        if self.outer < self.start + seconds:
            return round(self.outer * 1_000_000_000)
        return round(self.start * 1_000_000_000) + round(seconds * 1_000_000_000)

    @property
    def original_deadline_ns(self) -> int:
        return self._after_ns(self.seconds)

    @property
    def deadline_ns(self) -> int:
        return self._after_ns(2.0) if self.pressure and any(self.pressure) else self.original_deadline_ns

    @property
    def deadline(self) -> float:
        return self.deadline_ns / 1_000_000_000


@dataclass(frozen=True, slots=True)
class _Query:
    text: str
    tokens: frozenset[str]
    segments: tuple[str, ...]
    skus: frozenset[str]
    gpus: frozenset[str]
    capacities: frozenset[str]
    colors: frozenset[str]
    intents: tuple[str, ...]
    targets: tuple[_ProductTarget, ...]
    video_requested: bool
    catalog_requested: bool
    workload_memory: bool
    support_scopes: tuple[_Query, ...] = ()
    _budget: _SemanticBudget = field(default_factory=_SemanticBudget, compare=False, repr=False)

    @property
    def semantic_deadline(self) -> float:
        return self._budget.deadline


@dataclass(frozen=True, slots=True)
class ReviewedField:
    """A complete, scoped original citation. Withdrawals retain only their labels."""

    skus: frozenset[str]
    label: str
    line: str = ""
    value: str = ""
    condition: str = ""


@dataclass(frozen=True, slots=True)
class MaterialDocument:
    title: str
    source_url: str
    category: str
    relative_path: str
    metadata: dict[str, Any]
    body: str
    model_fields: tuple[str, ...]
    specification_fields: tuple[str, ...]
    searchable: str
    normalised_title: str
    normalised_body: str
    normalised_models: tuple[str, ...]
    normalised_specifications: str
    skus: frozenset[str]
    gpus: frozenset[str]
    capacities: frozenset[str]
    colors: frozenset[str]
    video_details: dict[str, str | int] | None
    variants: frozenset[str] = frozenset()
    published_date: str | None = None
    identity_source_urls: tuple[str, ...] = ()
    # Returned content for product leaves. Scoring and identity use body.
    content_body: str = ""
    omitted_sections: tuple[str, ...] = ()
    # Only legacy collections use directory names to infer page roles.
    legacy_sections: tuple[str, ...] = ()
    managed: bool = False
    reviews: tuple[ReviewedField, ...] = ()
    # Retrieval hints are never part of the public body, title, or source metadata.
    interpretation: str = field(default="", repr=False)


@dataclass(frozen=True, slots=True)
class OfficialMeasurement:
    record: dict
    locator: str
    index: int
    date: str


@dataclass(frozen=True, slots=True)
class SearchHit:
    document: MaterialDocument
    score: float
    measurements: tuple[OfficialMeasurement, ...] = ()


@dataclass(frozen=True, slots=True)
class _Evidence:
    query: _Query
    hit: SearchHit | None
    candidate_skus: tuple[str, ...] = ()
    topic: str = ""
    fields: tuple[frozenset[str], ...] | None = None


@dataclass(frozen=True, slots=True)
class MaterialDiagnostic:
    relative_path: str
    error_type: str
    line: int | None = None
    column: int | None = None
    stage: str = "parse_document"
    error_code: str = "invalid_material"
    error_message: str = ""
    traceback_text: str = ""

    def as_log_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "relativePath": self.relative_path,
            "errorType": self.error_type,
            "stage": self.stage,
            "errorCode": self.error_code,
            "errorMessage": self.error_message,
            "traceback": self.traceback_text,
        }
        if self.line is not None:
            record["line"] = self.line
        if self.column is not None:
            record["column"] = self.column
        return record

    def summary(self) -> str:
        location = f" at line {self.line}" if self.line is not None else ""
        if self.column is not None:
            location += f", column {self.column}"
        return f"{self.relative_path}: {self.error_type}{location} [{self.error_code}]"


_FileFingerprint = tuple[str, int, int, int, int]


@dataclass(frozen=True, slots=True)
class _MaterialSnapshot:
    fingerprint: tuple[_FileFingerprint, ...] | None = ()
    documents: tuple[MaterialDocument, ...] = ()
    diagnostics: tuple[MaterialDiagnostic, ...] = ()
    errors: tuple[str, ...] = ()
    version: int | None = None
    epoch: int = 0
    warnings: dict[str, str] = field(default_factory=dict)
    restricted_paths: dict[str, str] = field(default_factory=dict)
    knowledge: dict[str, dict] = field(default_factory=dict)
    official: dict[str, dict] = field(default_factory=dict)
    official_sources: dict[str, dict] = field(default_factory=dict, repr=False)
    measurements: dict[str, tuple[OfficialMeasurement, ...]] = field(default_factory=dict, repr=False)
