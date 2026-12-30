"""Reliability evaluation and hallucination risk detection for AcademicDoc AI.

Note:
    Embedding similarity and numeric-token overlap are transparent heuristics designed
    to flag potentially unsupported claims and citations. They do NOT constitute formal
    proof of factual correctness.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal, Protocol

import numpy as np

from src.config import (
    AppConfig,
    DEFAULT_GROUNDING_SENTENCE_THRESHOLD,
    DEFAULT_LOW_RISK_THRESHOLD,
    DEFAULT_MEDIUM_RISK_THRESHOLD,
)
from src.schemas import AnswerResponse, EvaluationReport, RetrievalResult, SentenceSupport
from src.text_chunker import split_sentences

RiskLevel = Literal["Low", "Medium", "High"]

# Composite risk weights (sum to 1.0)
WEIGHT_GROUNDEDNESS = 0.40
WEIGHT_CITATION_VALIDITY = 0.25
WEIGHT_NUMERIC_CONSISTENCY = 0.20
WEIGHT_RETRIEVAL_CONFIDENCE = 0.15

# Retrieval confidence weights (sum to 1.0)
WEIGHT_TOP_RETRIEVAL = 0.70
WEIGHT_MEAN_RETRIEVAL = 0.30

_SOURCE_MARKER_RE = re.compile(r"\[SOURCE\s+\d+\]", re.IGNORECASE)
_SOURCES_HEADER_RE = re.compile(r"^\s*SOURCES:\s*.*$", re.IGNORECASE)
_ANSWER_HEADER_RE = re.compile(r"^\s*ANSWER:\s*", re.IGNORECASE)
_CITATION_ONLY_LINE_RE = re.compile(r"^(?:\s*\[SOURCE\s+\d+\]\s*[,;]?)+\s*$", re.IGNORECASE)
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

# Numeric extraction patterns (ordered from most specific to most general).
_PERCENT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)
_DATE_SLASH_RE = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b")
_YEAR_RANGE_RE = re.compile(r"\b(\d{4}-\d{2,4})\b")
_GENERAL_NUMBER_RE = re.compile(r"(?<![A-Za-z\d])(\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z\d])")

_NORMALIZATION_EPSILON = 1e-12


class BatchEmbeddingProvider(Protocol):
    """Minimal protocol for batch embedding generation."""

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Return a 2D L2-normalized float32 array for an ordered sequence of texts."""


def extract_factual_sentences(answer_text: str) -> list[str]:
    """Extract factual claim sentences from an answer, excluding metadata/citation lines.

    Inline ``[SOURCE N]`` markers are stripped before sentence evaluation so citation
    tokens never inflate semantic similarity or trigger false numeric checks.
    """
    if not answer_text or not answer_text.strip():
        return []

    content_lines: list[str] = []
    for raw_line in answer_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _SOURCES_HEADER_RE.match(line):
            # Stop at a trailing SOURCES: section header.
            break
        line = _ANSWER_HEADER_RE.sub("", line).strip()
        if not line or line.upper() == "NONE":
            continue
        if _CITATION_ONLY_LINE_RE.match(line):
            continue

        cleaned_line = _SOURCE_MARKER_RE.sub("", line)
        cleaned_line = re.sub(r"[ \t]{2,}", " ", cleaned_line)
        cleaned_line = re.sub(r"\s+([.,;:])", r"\1", cleaned_line).strip()
        if cleaned_line and _HAS_ALNUM_RE.search(cleaned_line):
            content_lines.append(cleaned_line)

    sentences: list[str] = []
    for line in content_lines:
        for sentence in split_sentences(line):
            stripped = sentence.strip()
            if stripped and _HAS_ALNUM_RE.search(stripped):
                sentences.append(stripped)

    return sentences


def _normalize_numeric_str(value: str) -> str:
    """Normalize numeric strings by stripping commas and redundant decimal zeros."""
    cleaned = value.replace(",", "").strip()
    if "." in cleaned:
        try:
            as_float = float(cleaned)
            if as_float.is_integer():
                return str(int(as_float))
            return f"{as_float:g}"
        except ValueError:
            return cleaned
    return cleaned


def extract_numeric_tokens(text: str) -> list[str]:
    """Extract normalized numeric claims (percentages, dates, year ranges, quantities).

    Citation markers such as ``[SOURCE 1]`` are removed prior to extraction so source
    numbering is never mistaken for a factual numeric claim.
    """
    if not text:
        return []

    sanitized = _SOURCE_MARKER_RE.sub(" ", text)
    tokens: list[str] = []
    consumed_spans: list[tuple[int, int]] = []

    def _is_overlapping(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in consumed_spans)

    for match in _PERCENT_RE.finditer(sanitized):
        tokens.append(f"{_normalize_numeric_str(match.group(1))}%")
        consumed_spans.append(match.span())

    for match in _DATE_SLASH_RE.finditer(sanitized):
        if not _is_overlapping(*match.span()):
            tokens.append(match.group(1))
            consumed_spans.append(match.span())

    for match in _YEAR_RANGE_RE.finditer(sanitized):
        if not _is_overlapping(*match.span()):
            tokens.append(match.group(1))
            consumed_spans.append(match.span())

    for match in _GENERAL_NUMBER_RE.finditer(sanitized):
        if not _is_overlapping(*match.span()):
            tokens.append(_normalize_numeric_str(match.group(1)))
            consumed_spans.append(match.span())

    return tokens


def _token_present_in_evidence(token: str, evidence_text: str) -> bool:
    """Check whether a normalized numeric claim appears in retrieved evidence text."""
    if not evidence_text:
        return False

    if token.endswith("%"):
        number_part = token[:-1]
        # Accept exact percent symbol, spaced percent symbol, or 'percent' wording.
        percent_pattern = re.compile(
            rf"(?<!\d){re.escape(number_part)}(?:\.0+)?\s*(?:%|percent\b)",
            re.IGNORECASE,
        )
        return bool(percent_pattern.search(evidence_text))

    if "/" in token or "-" in token:
        date_pattern = re.compile(rf"(?<!\d){re.escape(token)}(?!\d)")
        return bool(date_pattern.search(evidence_text))

    evidence_no_commas = evidence_text.replace(",", "")
    num_pattern = re.compile(rf"(?<!\d){re.escape(token)}(?:\.0+)?(?!\d)")
    return bool(num_pattern.search(evidence_no_commas))


def _ensure_normalized_matrix(vectors: np.ndarray) -> np.ndarray:
    """Return a L2-normalized float32 2D matrix safe for cosine similarity dot products."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms <= _NORMALIZATION_EPSILON, 1.0, norms)
    normalized = arr / safe_norms
    normalized[norms.squeeze(axis=1) <= _NORMALIZATION_EPSILON] = 0.0
    return normalized


class ReliabilityEvaluator:
    """Evaluates answer groundedness, citation validity, numeric consistency, and risk."""

    def __init__(
        self,
        embedding_generator: BatchEmbeddingProvider,
        *,
        config: AppConfig | None = None,
        grounding_sentence_threshold: float | None = None,
        low_risk_threshold: float | None = None,
        medium_risk_threshold: float | None = None,
    ) -> None:
        self._embedding_generator = embedding_generator

        base_config = config or AppConfig()
        self._grounding_threshold = (
            grounding_sentence_threshold
            if grounding_sentence_threshold is not None
            else (
                base_config.grounding_sentence_threshold
                if config is not None
                else DEFAULT_GROUNDING_SENTENCE_THRESHOLD
            )
        )
        self._low_risk_threshold = (
            low_risk_threshold
            if low_risk_threshold is not None
            else (
                base_config.low_risk_threshold
                if config is not None
                else DEFAULT_LOW_RISK_THRESHOLD
            )
        )
        self._medium_risk_threshold = (
            medium_risk_threshold
            if medium_risk_threshold is not None
            else (
                base_config.medium_risk_threshold
                if config is not None
                else DEFAULT_MEDIUM_RISK_THRESHOLD
            )
        )

        self._validate_thresholds()

    def _validate_thresholds(self) -> None:
        for name, value in (
            ("grounding_sentence_threshold", self._grounding_threshold),
            ("low_risk_threshold", self._low_risk_threshold),
            ("medium_risk_threshold", self._medium_risk_threshold),
        ):
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be between 0.0 and 1.0 (got {value}).")
        if self._medium_risk_threshold > self._low_risk_threshold:
            raise ValueError(
                "medium_risk_threshold must be less than or equal to low_risk_threshold."
            )

    @staticmethod
    def _compute_retrieval_metrics(retrieval_result: RetrievalResult) -> tuple[float, float]:
        """Compute (retrieval_confidence, mean_retrieval_score) clipped to [0.0, 1.0]."""
        if not retrieval_result.scored_chunks:
            fallback_top = float(np.clip(retrieval_result.top_score, 0.0, 1.0))
            return fallback_top, 0.0

        scores = [float(np.clip(score, 0.0, 1.0)) for _, score in retrieval_result.scored_chunks]
        top_score = max(scores)
        mean_score = sum(scores) / len(scores)
        confidence = WEIGHT_TOP_RETRIEVAL * top_score + WEIGHT_MEAN_RETRIEVAL * mean_score
        return float(np.clip(confidence, 0.0, 1.0)), float(mean_score)

    @staticmethod
    def _evaluate_citations(
        cited_chunk_ids: Sequence[str],
        retrieval_result: RetrievalResult,
    ) -> tuple[float, list[str]]:
        """Validate cited chunk IDs against retrieved chunks."""
        valid_ids = {chunk.chunk_id for chunk, _ in retrieval_result.scored_chunks}

        seen: set[str] = set()
        unique_citations: list[str] = []
        for cid in cited_chunk_ids:
            if cid not in seen:
                seen.add(cid)
                unique_citations.append(cid)

        if not unique_citations:
            return 0.0, []

        invalid = [cid for cid in unique_citations if cid not in valid_ids]
        valid_count = len(unique_citations) - len(invalid)
        return valid_count / len(unique_citations), invalid

    def _classify_non_abstained_risk(
        self,
        *,
        groundedness_score: float,
        unsupported_claim_rate: float,
        citation_validity_rate: float,
        numeric_consistency_rate: float,
        retrieval_confidence: float,
        has_citations: bool,
        invalid_citations: list[str],
        unverified_numbers: list[str],
    ) -> RiskLevel:
        """Assign Low / Medium / High risk using composite score and safety escalations."""
        composite = (
            WEIGHT_GROUNDEDNESS * groundedness_score
            + WEIGHT_CITATION_VALIDITY * citation_validity_rate
            + WEIGHT_NUMERIC_CONSISTENCY * numeric_consistency_rate
            + WEIGHT_RETRIEVAL_CONFIDENCE * retrieval_confidence
        )

        if composite >= self._low_risk_threshold:
            risk: RiskLevel = "Low"
        elif composite >= self._medium_risk_threshold:
            risk = "Medium"
        else:
            risk = "High"

        # Escalate risk when concrete reliability defects are detected.
        if unsupported_claim_rate >= 0.5 or (invalid_citations and citation_validity_rate < 0.5):
            return "High"

        if (
            unsupported_claim_rate > 0.0
            or invalid_citations
            or unverified_numbers
            or not has_citations
        ) and risk == "Low":
            return "Medium"

        return risk

    def _evaluate_abstained(
        self,
        *,
        query: str,
        answer_response: AnswerResponse,
        retrieval_result: RetrievalResult,
        retrieval_confidence: float,
        mean_retrieval_score: float,
    ) -> EvaluationReport:
        """Produce a non-misleading report for abstained responses."""
        flags: list[str] = ["Answer abstained; no factual claims were evaluated for grounding."]

        if answer_response.error:
            risk: RiskLevel = "High"
            flags.append(f"Abstention accompanied by error: {answer_response.error}")
        elif not retrieval_result.has_sufficient_context:
            risk = "Medium"
            flags.append("Retrieval did not supply sufficient context above threshold.")
        else:
            risk = "Medium"
            flags.append(
                "Retrieval supplied candidate context, but the generator abstained "
                "due to insufficient support."
            )

        return EvaluationReport(
            query=query,
            is_abstained=True,
            retrieval_confidence=retrieval_confidence,
            mean_retrieval_score=mean_retrieval_score,
            groundedness_score=0.0,
            unsupported_claim_rate=0.0,
            citation_validity_rate=0.0,
            numeric_consistency_rate=0.0,
            risk_level=risk,
            invalid_citations=[],
            unverified_numbers=[],
            sentence_evaluations=[],
            flags=flags,
        )

    def _evaluate_sentences(
        self,
        sentences: list[str],
        retrieval_result: RetrievalResult,
    ) -> tuple[list[SentenceSupport], list[str], float]:
        """Score sentence-level semantic support and heuristic numeric consistency."""
        retrieved_chunks = [chunk for chunk, _ in retrieval_result.scored_chunks]
        combined_evidence = "\n".join(chunk.text for chunk in retrieved_chunks)

        if retrieved_chunks:
            sentence_vectors = _ensure_normalized_matrix(
                self._embedding_generator.embed_texts(sentences)
            )
            chunk_vectors = _ensure_normalized_matrix(
                self._embedding_generator.embed_texts([chunk.text for chunk in retrieved_chunks])
            )
            similarity_matrix = np.clip(sentence_vectors @ chunk_vectors.T, 0.0, 1.0)
        else:
            similarity_matrix = None

        sentence_evaluations: list[SentenceSupport] = []
        all_unverified_numbers: list[str] = []
        seen_unverified: set[str] = set()
        total_numeric_claims = 0
        verified_numeric_claims = 0

        for idx, sentence in enumerate(sentences):
            if similarity_matrix is not None:
                best_idx = int(np.argmax(similarity_matrix[idx]))
                max_similarity = float(similarity_matrix[idx, best_idx])
                best_chunk = retrieved_chunks[best_idx]
                best_chunk_id: str | None = best_chunk.chunk_id
                best_doc_name: str | None = best_chunk.doc_name
                best_page_number: int | None = best_chunk.page_number
            else:
                max_similarity = 0.0
                best_chunk_id = None
                best_doc_name = None
                best_page_number = None

            is_supported = max_similarity >= self._grounding_threshold

            numeric_tokens = extract_numeric_tokens(sentence)
            unverified_for_sentence: list[str] = []
            for token in numeric_tokens:
                total_numeric_claims += 1
                if _token_present_in_evidence(token, combined_evidence):
                    verified_numeric_claims += 1
                else:
                    unverified_for_sentence.append(token)
                    if token not in seen_unverified:
                        seen_unverified.add(token)
                        all_unverified_numbers.append(token)

            sentence_evaluations.append(
                SentenceSupport(
                    sentence=sentence,
                    max_similarity=max_similarity,
                    is_supported=is_supported,
                    best_chunk_id=best_chunk_id,
                    best_doc_name=best_doc_name,
                    best_page_number=best_page_number,
                    has_unverified_numbers=bool(unverified_for_sentence),
                    unverified_numbers=unverified_for_sentence,
                )
            )

        numeric_consistency_rate = (
            verified_numeric_claims / total_numeric_claims
            if total_numeric_claims > 0
            else 1.0
        )
        return sentence_evaluations, all_unverified_numbers, numeric_consistency_rate

    def evaluate(
        self,
        query: str,
        answer_response: AnswerResponse,
        retrieval_result: RetrievalResult,
    ) -> EvaluationReport:
        """Evaluate an AnswerResponse against its RetrievalResult evidence."""
        cleaned_query = (query or "").strip()
        retrieval_confidence, mean_retrieval_score = self._compute_retrieval_metrics(
            retrieval_result
        )

        if answer_response.is_abstained:
            return self._evaluate_abstained(
                query=cleaned_query,
                answer_response=answer_response,
                retrieval_result=retrieval_result,
                retrieval_confidence=retrieval_confidence,
                mean_retrieval_score=mean_retrieval_score,
            )

        flags: list[str] = []
        if answer_response.error:
            flags.append(answer_response.error)

        citation_validity_rate, invalid_citations = self._evaluate_citations(
            answer_response.cited_chunk_ids,
            retrieval_result,
        )
        if not answer_response.cited_chunk_ids:
            flags.append("Answer contains no citations to retrieved source chunks.")
        if invalid_citations:
            flags.append(
                f"Invalid citation chunk ID(s) detected: {', '.join(invalid_citations)}."
            )

        sentences = extract_factual_sentences(answer_response.answer)
        if not sentences:
            flags.append("Non-abstained answer contains no evaluable factual sentences.")
            return EvaluationReport(
                query=cleaned_query,
                is_abstained=False,
                retrieval_confidence=retrieval_confidence,
                mean_retrieval_score=mean_retrieval_score,
                groundedness_score=0.0,
                unsupported_claim_rate=1.0,
                citation_validity_rate=citation_validity_rate,
                numeric_consistency_rate=0.0,
                risk_level="High",
                invalid_citations=invalid_citations,
                unverified_numbers=[],
                sentence_evaluations=[],
                flags=flags,
            )

        if not retrieval_result.scored_chunks:
            flags.append("Answer was generated without any retrieved supporting passages.")

        sentence_evaluations, unverified_numbers, numeric_consistency_rate = (
            self._evaluate_sentences(sentences, retrieval_result)
        )

        groundedness_score = sum(s.max_similarity for s in sentence_evaluations) / len(
            sentence_evaluations
        )
        unsupported_count = sum(1 for s in sentence_evaluations if not s.is_supported)
        unsupported_claim_rate = unsupported_count / len(sentence_evaluations)

        if unsupported_count > 0:
            flags.append(
                f"{unsupported_count} of {len(sentence_evaluations)} sentence(s) fell below "
                f"the grounding similarity threshold ({self._grounding_threshold:.2f})."
            )
        if unverified_numbers:
            flags.append(
                "Potentially unverified numeric value(s) found: "
                f"{', '.join(unverified_numbers)}."
            )

        risk_level = self._classify_non_abstained_risk(
            groundedness_score=groundedness_score,
            unsupported_claim_rate=unsupported_claim_rate,
            citation_validity_rate=citation_validity_rate,
            numeric_consistency_rate=numeric_consistency_rate,
            retrieval_confidence=retrieval_confidence,
            has_citations=bool(answer_response.cited_chunk_ids),
            invalid_citations=invalid_citations,
            unverified_numbers=unverified_numbers,
        )

        return EvaluationReport(
            query=cleaned_query,
            is_abstained=False,
            retrieval_confidence=retrieval_confidence,
            mean_retrieval_score=mean_retrieval_score,
            groundedness_score=groundedness_score,
            unsupported_claim_rate=unsupported_claim_rate,
            citation_validity_rate=citation_validity_rate,
            numeric_consistency_rate=numeric_consistency_rate,
            risk_level=risk_level,
            invalid_citations=invalid_citations,
            unverified_numbers=unverified_numbers,
            sentence_evaluations=sentence_evaluations,
            flags=flags,
        )
