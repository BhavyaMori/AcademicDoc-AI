"""Shared data contracts for AcademicDoc AI.

These dataclasses represent structured data passed between modules.
Business logic belongs in the respective processing modules, not here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class DocumentPage:
    """Extracted text and metadata for a single page of an academic PDF."""

    doc_name: str
    doc_hash: str
    page_number: int
    text: str
    char_count: int
    is_low_text: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class TextChunk:
    """A chunk of academic document text prepared for embedding and indexing."""

    chunk_id: str
    doc_name: str
    doc_hash: str
    page_number: int
    text: str
    chunk_index: int
    char_count: int
    section_hint: str | None = None


@dataclass
class RetrievalResult:
    """Outcome of retrieving and filtering relevant chunks for a user query."""

    query: str
    scored_chunks: list[tuple[TextChunk, float]] = field(default_factory=list)
    has_sufficient_context: bool = False
    top_score: float = 0.0
    mean_score: float = 0.0
    threshold_used: float = 0.0
    context_text: str = ""
    abstain_reason: str | None = None


@dataclass
class AnswerResponse:
    """Structured response produced by the LLM generation layer."""

    query: str
    answer: str
    is_abstained: bool
    cited_chunk_ids: list[str] = field(default_factory=list)
    model_name: str = ""
    abstention_reason: str | None = None
    error: str | None = None
    latency_ms: float | None = None


@dataclass
class SentenceSupport:
    """Grounding check result for a single sentence inside a generated answer."""

    sentence: str
    max_similarity: float
    is_supported: bool = False
    best_chunk_id: str | None = None
    best_doc_name: str | None = None
    best_page_number: int | None = None
    has_unverified_numbers: bool = False
    unverified_numbers: list[str] = field(default_factory=list)


@dataclass
class EvaluationReport:
    """Reliability and hallucination risk metrics for a single QA response."""

    query: str
    is_abstained: bool
    retrieval_confidence: float
    mean_retrieval_score: float
    groundedness_score: float
    unsupported_claim_rate: float
    citation_validity_rate: float
    numeric_consistency_rate: float
    risk_level: Literal["Low", "Medium", "High"] = "Medium"
    invalid_citations: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    sentence_evaluations: list[SentenceSupport] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass
class BenchmarkResult:
    """Aggregate evaluation metrics across an academic Q&A benchmark dataset."""

    total_questions: int
    answerable_count: int
    unanswerable_count: int
    mean_top_similarity: float
    mean_groundedness: float
    mean_unsupported_claim_rate: float
    mean_citation_validity: float
    mean_numeric_consistency: float
    retrieval_hit_rate: float | None = None
    abstention_accuracy: float | None = None
    false_abstention_rate: float | None = None
    per_question_reports: list[EvaluationReport] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
