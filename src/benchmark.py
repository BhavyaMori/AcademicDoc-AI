"""Reproducible benchmark evaluation runner and persistence for AcademicDoc AI."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import AppConfig
from src.schemas import BenchmarkResult, EvaluationReport, RetrievalResult

logger = logging.getLogger(__name__)

DEFAULT_BENCHMARK_PATH = Path("data") / "evaluation" / "benchmark_questions.json"
_REQUIRED_QUESTION_FIELDS = (
    "id",
    "question",
    "expected_answer",
    "answerable",
    "expected_sources",
    "category",
)
_SOURCE_MARKER_RE = re.compile(r"\[SOURCE\s+\d+\]", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+%?")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
        "it", "must", "of", "on", "or", "that", "the", "to", "with", "will", "this",
    }
)


class BenchmarkDataError(ValueError):
    """Raised when a benchmark dataset file is missing or malformed."""


@dataclass(frozen=True)
class ExpectedSource:
    """Expected document name and 1-indexed page number for a benchmark question."""

    document: str
    page: int


@dataclass(frozen=True)
class BenchmarkQuestion:
    """Validated benchmark evaluation question loaded from JSON."""

    id: str
    question: str
    expected_answer: str
    answerable: bool
    expected_sources: list[ExpectedSource]
    category: str
    notes: str = ""


@dataclass
class QuestionBenchmarkDetail:
    """Per-question benchmark observation and evaluation outcome."""

    question_id: str
    question: str
    category: str
    answerable: bool
    expected_answer: str
    generated_answer: str
    is_abstained: bool
    abstention_reason: str | None
    retrieval_hit: bool | None
    expected_sources: list[dict[str, Any]]
    retrieved_sources: list[dict[str, Any]]
    top_similarity: float
    groundedness_score: float
    citation_validity_rate: float
    unsupported_claim_rate: float
    numeric_consistency_rate: float
    risk_level: str
    keyword_overlap_score: float | None
    passed: bool
    failure_reason: str | None = None
    error: str | None = None


@dataclass
class BenchmarkRunArtifact:
    """Full benchmark output pairing aggregate BenchmarkResult with per-question details."""

    result: BenchmarkResult
    details: list[QuestionBenchmarkDetail] = field(default_factory=list)
    dataset_name: str = ""
    timestamp: str = ""
    model_name: str = ""
    config_snapshot: dict[str, Any] = field(default_factory=dict)


def _validate_expected_source(payload: Any, question_id: str, idx: int) -> ExpectedSource:
    if not isinstance(payload, dict):
        raise BenchmarkDataError(
            f"Question '{question_id}' expected_sources[{idx}] must be a JSON object."
        )
    document = payload.get("document")
    page = payload.get("page")

    if not isinstance(document, str) or not document.strip():
        raise BenchmarkDataError(
            f"Question '{question_id}' expected_sources[{idx}].document must be a non-empty string."
        )
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise BenchmarkDataError(
            f"Question '{question_id}' expected_sources[{idx}].page must be a positive integer."
        )
    return ExpectedSource(document=document.strip(), page=page)


def load_benchmark_metadata(dataset_path: str | Path) -> dict[str, Any]:
    """Read optional top-level metadata flags (e.g., ``is_template``) from a benchmark file."""
    path = Path(dataset_path)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        "dataset_name": raw.get("dataset_name", path.name),
        "is_template": bool(raw.get("is_template", False)),
        "template_notice": raw.get("template_notice", ""),
        "required_documents": raw.get("required_documents", []),
    }


def load_benchmark_dataset(dataset_path: str | Path) -> list[BenchmarkQuestion]:
    """Load and strictly validate a benchmark JSON dataset.

    Accepts either a top-level JSON list of question objects or a JSON object with a
    ``"questions"`` list. Never silently skips malformed entries.
    """
    path = Path(dataset_path)
    if not path.is_file():
        raise BenchmarkDataError(f"Benchmark dataset file not found: '{path}'.")

    try:
        raw_payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkDataError(
            f"Failed to parse benchmark dataset '{path.name}': {exc}"
        ) from exc

    if isinstance(raw_payload, list):
        raw_questions = raw_payload
    elif isinstance(raw_payload, dict) and isinstance(raw_payload.get("questions"), list):
        raw_questions = raw_payload["questions"]
    else:
        raise BenchmarkDataError(
            "Benchmark dataset must be a JSON list or an object containing a 'questions' list."
        )

    questions: list[BenchmarkQuestion] = []
    seen_ids: set[str] = set()

    for idx, entry in enumerate(raw_questions):
        if not isinstance(entry, dict):
            raise BenchmarkDataError(
                f"Benchmark entry at index {idx} must be a JSON object."
            )

        missing = [field_name for field_name in _REQUIRED_QUESTION_FIELDS if field_name not in entry]
        if missing:
            raise BenchmarkDataError(
                f"Benchmark entry at index {idx} is missing required fields: {missing}."
            )

        question_id = entry["id"]
        if not isinstance(question_id, str) or not question_id.strip():
            raise BenchmarkDataError(
                f"Benchmark entry at index {idx} must have a non-empty string 'id'."
            )
        question_id = question_id.strip()
        if question_id in seen_ids:
            raise BenchmarkDataError(f"Duplicate benchmark question id detected: '{question_id}'.")
        seen_ids.add(question_id)

        question_text = entry["question"]
        if not isinstance(question_text, str) or not question_text.strip():
            raise BenchmarkDataError(
                f"Question '{question_id}' must have a non-empty string 'question'."
            )

        expected_answer = entry["expected_answer"]
        if not isinstance(expected_answer, str):
            raise BenchmarkDataError(
                f"Question '{question_id}' field 'expected_answer' must be a string."
            )

        answerable = entry["answerable"]
        if not isinstance(answerable, bool):
            raise BenchmarkDataError(
                f"Question '{question_id}' field 'answerable' must be a boolean."
            )

        category = entry["category"]
        if not isinstance(category, str) or not category.strip():
            raise BenchmarkDataError(
                f"Question '{question_id}' must have a non-empty string 'category'."
            )

        raw_sources = entry["expected_sources"]
        if not isinstance(raw_sources, list):
            raise BenchmarkDataError(
                f"Question '{question_id}' field 'expected_sources' must be a list."
            )
        expected_sources = [
            _validate_expected_source(src, question_id, src_idx)
            for src_idx, src in enumerate(raw_sources)
        ]

        notes = entry.get("notes", "")
        if not isinstance(notes, str):
            raise BenchmarkDataError(
                f"Question '{question_id}' field 'notes' must be a string."
            )

        questions.append(
            BenchmarkQuestion(
                id=question_id,
                question=question_text.strip(),
                expected_answer=expected_answer.strip(),
                answerable=answerable,
                expected_sources=expected_sources,
                category=category.strip(),
                notes=notes.strip(),
            )
        )

    return questions


def _check_retrieval_hit(
    expected_sources: Sequence[ExpectedSource],
    retrieval_result: RetrievalResult,
) -> bool | None:
    """Return True if at least one expected (document, page) pair was retrieved."""
    if not expected_sources:
        return None
    expected_pairs = {(src.document.lower(), src.page) for src in expected_sources}
    retrieved_pairs = {
        (chunk.doc_name.lower(), chunk.page_number)
        for chunk, _ in retrieval_result.scored_chunks
    }
    return bool(expected_pairs & retrieved_pairs)


def _compute_keyword_overlap(expected_answer: str, generated_answer: str) -> float | None:
    """Compute conservative content-token overlap heuristic (not semantic proof)."""
    if not expected_answer or "REPLACE_WITH_" in expected_answer.upper():
        return None

    expected_tokens = {
        tok
        for tok in _TOKEN_RE.findall(expected_answer.lower())
        if tok not in _STOPWORDS and len(tok) > 1
    }
    if not expected_tokens:
        return None

    cleaned_generated = _SOURCE_MARKER_RE.sub(" ", generated_answer.lower())
    generated_tokens = set(_TOKEN_RE.findall(cleaned_generated))
    return len(expected_tokens & generated_tokens) / len(expected_tokens)


def _build_safe_config_snapshot(config: AppConfig | None) -> dict[str, Any]:
    """Export only non-sensitive configuration values for benchmark provenance."""
    if config is None:
        return {}
    return {
        "gemini_model": config.gemini_model,
        "embedding_model": config.embedding_model,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "top_k": config.top_k,
        "min_similarity_threshold": config.min_similarity_threshold,
        "grounding_sentence_threshold": config.grounding_sentence_threshold,
        "low_risk_threshold": config.low_risk_threshold,
        "medium_risk_threshold": config.medium_risk_threshold,
    }


def _safe_mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


class BenchmarkRunner:
    """Executes benchmark questions against AcademicDocPipeline and computes metrics."""

    def __init__(
        self,
        pipeline: Any,
        *,
        evaluation_dir: Path | str | None = None,
    ) -> None:
        self._pipeline = pipeline
        config: AppConfig | None = getattr(pipeline, "config", None)
        self._evaluation_dir = (
            Path(evaluation_dir)
            if evaluation_dir is not None
            else (config.evaluation_dir if config is not None else Path("data") / "evaluation")
        )

    @property
    def evaluation_dir(self) -> Path:
        """Return directory where benchmark result artifacts are persisted."""
        return self._evaluation_dir

    def run_benchmark(
        self,
        questions: Sequence[BenchmarkQuestion],
        *,
        dataset_name: str = "benchmark_questions.json",
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> BenchmarkRunArtifact:
        """Run all benchmark questions through ``pipeline.ask_question()``."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        config: AppConfig | None = getattr(self._pipeline, "config", None)
        model_name = config.gemini_model if config is not None else ""

        details: list[QuestionBenchmarkDetail] = []
        reports: list[EvaluationReport] = []

        answerable_count = 0
        unanswerable_count = 0
        retrieval_hits = 0
        retrieval_eval_count = 0
        false_abstentions = 0
        correct_abstentions = 0
        error_count = 0

        top_similarities: list[float] = []
        groundedness_values: list[float] = []
        unsupported_rates: list[float] = []
        citation_rates: list[float] = []
        numeric_rates: list[float] = []

        total = len(questions)
        for idx, item in enumerate(questions, start=1):
            if progress_callback is not None:
                progress_callback(idx, total, f"Evaluating {item.id} ({idx}/{total})...")

            if item.answerable:
                answerable_count += 1
            else:
                unanswerable_count += 1

            try:
                query_result = self._pipeline.ask_question(item.question)
            except Exception as exc:
                logger.exception("Benchmark execution error on question %s.", item.id)
                error_count += 1
                fallback_report = EvaluationReport(
                    query=item.question,
                    is_abstained=True,
                    retrieval_confidence=0.0,
                    mean_retrieval_score=0.0,
                    groundedness_score=0.0,
                    unsupported_claim_rate=0.0,
                    citation_validity_rate=0.0,
                    numeric_consistency_rate=0.0,
                    risk_level="High",
                    flags=[f"Benchmark execution error: {exc}"],
                )
                reports.append(fallback_report)
                details.append(
                    QuestionBenchmarkDetail(
                        question_id=item.id,
                        question=item.question,
                        category=item.category,
                        answerable=item.answerable,
                        expected_answer=item.expected_answer,
                        generated_answer="",
                        is_abstained=True,
                        abstention_reason="Execution error during benchmark run.",
                        retrieval_hit=False if item.expected_sources else None,
                        expected_sources=[asdict(s) for s in item.expected_sources],
                        retrieved_sources=[],
                        top_similarity=0.0,
                        groundedness_score=0.0,
                        citation_validity_rate=0.0,
                        unsupported_claim_rate=0.0,
                        numeric_consistency_rate=0.0,
                        risk_level="High",
                        keyword_overlap_score=None,
                        passed=False,
                        failure_reason="Execution error during benchmark run.",
                        error=str(exc),
                    )
                )
                continue

            retrieval = query_result.retrieval
            answer = query_result.answer
            report = query_result.evaluation
            reports.append(report)

            top_similarities.append(float(retrieval.top_score))
            retrieved_sources = [
                {
                    "document": chunk.doc_name,
                    "page": chunk.page_number,
                    "chunk_id": chunk.chunk_id,
                    "similarity": round(float(score), 4),
                }
                for chunk, score in retrieval.scored_chunks
            ]
            retrieval_hit = _check_retrieval_hit(item.expected_sources, retrieval)
            keyword_overlap: float | None = None
            passed = False
            failure_reason: str | None = None

            if answer.error and answer.is_abstained:
                error_count += 1
                failure_reason = f"Generation/retrieval error: {answer.error}"
            elif item.answerable:
                if item.expected_sources:
                    retrieval_eval_count += 1
                    if retrieval_hit:
                        retrieval_hits += 1

                if answer.is_abstained:
                    false_abstentions += 1
                    failure_reason = "Unexpected abstention on answerable question."
                else:
                    groundedness_values.append(float(report.groundedness_score))
                    unsupported_rates.append(float(report.unsupported_claim_rate))
                    citation_rates.append(float(report.citation_validity_rate))
                    numeric_rates.append(float(report.numeric_consistency_rate))
                    keyword_overlap = _compute_keyword_overlap(item.expected_answer, answer.answer)

                    if retrieval_hit is False:
                        failure_reason = "Expected source document/page was not retrieved."
                    elif report.risk_level == "High":
                        failure_reason = "Generated answer was classified as High risk."
                    else:
                        passed = True
            else:
                if answer.is_abstained:
                    correct_abstentions += 1
                    passed = True
                else:
                    failure_reason = "False answer generated for an unanswerable question."

            details.append(
                QuestionBenchmarkDetail(
                    question_id=item.id,
                    question=item.question,
                    category=item.category,
                    answerable=item.answerable,
                    expected_answer=item.expected_answer,
                    generated_answer=answer.answer,
                    is_abstained=answer.is_abstained,
                    abstention_reason=answer.abstention_reason,
                    retrieval_hit=retrieval_hit,
                    expected_sources=[asdict(s) for s in item.expected_sources],
                    retrieved_sources=retrieved_sources,
                    top_similarity=float(retrieval.top_score),
                    groundedness_score=float(report.groundedness_score),
                    citation_validity_rate=float(report.citation_validity_rate),
                    unsupported_claim_rate=float(report.unsupported_claim_rate),
                    numeric_consistency_rate=float(report.numeric_consistency_rate),
                    risk_level=report.risk_level,
                    keyword_overlap_score=keyword_overlap,
                    passed=passed,
                    failure_reason=failure_reason,
                    error=answer.error,
                )
            )

        retrieval_hit_rate = (
            retrieval_hits / retrieval_eval_count if retrieval_eval_count > 0 else None
        )
        abstention_accuracy = (
            correct_abstentions / unanswerable_count if unanswerable_count > 0 else None
        )
        false_abstention_rate = (
            false_abstentions / answerable_count if answerable_count > 0 else None
        )
        pass_count = sum(1 for detail in details if detail.passed)

        benchmark_result = BenchmarkResult(
            total_questions=total,
            answerable_count=answerable_count,
            unanswerable_count=unanswerable_count,
            mean_top_similarity=_safe_mean(top_similarities),
            mean_groundedness=_safe_mean(groundedness_values),
            mean_unsupported_claim_rate=_safe_mean(unsupported_rates),
            mean_citation_validity=_safe_mean(citation_rates),
            mean_numeric_consistency=_safe_mean(numeric_rates),
            retrieval_hit_rate=retrieval_hit_rate,
            abstention_accuracy=abstention_accuracy,
            false_abstention_rate=false_abstention_rate,
            per_question_reports=reports,
            metadata={
                "dataset_name": dataset_name,
                "timestamp": timestamp,
                "non_abstained_answerable_count": len(groundedness_values),
                "pass_count": pass_count,
                "fail_count": total - pass_count,
                "error_count": error_count,
                "metric_scope": (
                    "Groundedness, unsupported claim rate, citation validity, and numeric "
                    "consistency are averaged across non-abstained answerable responses only; "
                    "abstained responses are evaluated via abstention accuracy and false abstention rate."
                ),
            },
        )

        return BenchmarkRunArtifact(
            result=benchmark_result,
            details=details,
            dataset_name=dataset_name,
            timestamp=timestamp,
            model_name=model_name,
            config_snapshot=_build_safe_config_snapshot(config),
        )


def save_benchmark_results(
    artifact: BenchmarkRunArtifact,
    *,
    evaluation_dir: Path | str | None = None,
) -> Path:
    """Persist benchmark results as a timestamped JSON file without overwriting prior runs."""
    target_dir = Path(evaluation_dir) if evaluation_dir is not None else Path("data") / "evaluation"
    target_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = target_dir / f"benchmark_results_{stamp}.json"
    counter = 2
    while output_path.exists():
        output_path = target_dir / f"benchmark_results_{stamp}_{counter}.json"
        counter += 1

    result = artifact.result
    payload = {
        "timestamp": artifact.timestamp,
        "dataset_name": artifact.dataset_name,
        "model_name": artifact.model_name,
        "config": artifact.config_snapshot,
        "summary": {
            "total_questions": result.total_questions,
            "answerable_count": result.answerable_count,
            "unanswerable_count": result.unanswerable_count,
            "mean_top_similarity": result.mean_top_similarity,
            "mean_groundedness": result.mean_groundedness,
            "mean_unsupported_claim_rate": result.mean_unsupported_claim_rate,
            "mean_citation_validity": result.mean_citation_validity,
            "mean_numeric_consistency": result.mean_numeric_consistency,
            "retrieval_hit_rate": result.retrieval_hit_rate,
            "abstention_accuracy": result.abstention_accuracy,
            "false_abstention_rate": result.false_abstention_rate,
            "metadata": result.metadata,
        },
        "per_question_results": [asdict(detail) for detail in artifact.details],
    }

    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path
