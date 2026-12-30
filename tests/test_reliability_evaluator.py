"""Unit tests for src.reliability_evaluator using deterministic mock embeddings."""

from collections.abc import Sequence

import numpy as np
import pytest

from src.config import AppConfig
from src.reliability_evaluator import (
    ReliabilityEvaluator,
    extract_factual_sentences,
    extract_numeric_tokens,
)
from src.schemas import AnswerResponse, RetrievalResult, TextChunk


class _DeterministicEmbedder:
    """Maps known academic sentences/chunks to fixed vectors for exact cosine tests."""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for text in texts:
            vector = None
            for key, vec in self._mapping.items():
                if key.lower() in text.lower():
                    vector = vec
                    break
            rows.append(vector if vector is not None else [0.0, 0.0, 0.0, 1.0])
        return np.array(rows, dtype=np.float32)


def _sample_chunks() -> tuple[TextChunk, TextChunk]:
    chunk_att = TextChunk(
        chunk_id="chunk_att_1",
        doc_name="attendance_policy.pdf",
        doc_hash="hash_att",
        page_number=4,
        text="Students must maintain 75% attendance in lectures during the 2024-25 session.",
        chunk_index=0,
        char_count=77,
        section_hint="2.1 Attendance",
    )
    chunk_exam = TextChunk(
        chunk_id="chunk_exam_2",
        doc_name="exam_policy.pdf",
        doc_hash="hash_exam",
        page_number=9,
        text="Re-evaluation requests must be submitted within 10 working days.",
        chunk_index=1,
        char_count=64,
        section_hint="4.3 Appeals",
    )
    return chunk_att, chunk_exam


def _make_evaluator(
    *,
    grounding_threshold: float = 0.50,
    low_risk: float = 0.75,
    medium_risk: float = 0.50,
) -> ReliabilityEvaluator:
    mapping = {
        "75%": [1.0, 0.0, 0.0, 0.0],
        "90%": [1.0, 0.0, 0.0, 0.0],  # Semantic match but wrong number!
        "re-evaluation": [0.0, 1.0, 0.0, 0.0],
        "10 working days": [0.0, 1.0, 0.0, 0.0],
        "unrelated cafeteria": [0.0, 0.0, 1.0, 0.0],
    }
    config = AppConfig(
        grounding_sentence_threshold=grounding_threshold,
        low_risk_threshold=low_risk,
        medium_risk_threshold=medium_risk,
    )
    return ReliabilityEvaluator(_DeterministicEmbedder(mapping), config=config)


def test_fully_supported_answer_is_low_risk_with_metadata() -> None:
    chunk_att, chunk_exam = _sample_chunks()
    retrieval = RetrievalResult(
        query="What are the attendance and re-evaluation rules?",
        scored_chunks=[(chunk_att, 0.90), (chunk_exam, 0.85)],
        has_sufficient_context=True,
        top_score=0.90,
        mean_score=0.875,
        threshold_used=0.35,
        context_text="...",
    )
    answer = AnswerResponse(
        query=retrieval.query,
        answer=(
            "Students must maintain 75% attendance during the 2024-25 session [SOURCE 1]. "
            "Re-evaluation requests are due within 10 working days [SOURCE 2].\n\n"
            "SOURCES:\n[SOURCE 1], [SOURCE 2]"
        ),
        is_abstained=False,
        cited_chunk_ids=["chunk_att_1", "chunk_exam_2"],
        model_name="gemini-3.5-flash-lite",
    )

    report = _make_evaluator().evaluate(retrieval.query, answer, retrieval)

    assert report.is_abstained is False
    assert report.risk_level == "Low"
    assert report.groundedness_score == pytest.approx(1.0, abs=1e-5)
    assert report.unsupported_claim_rate == 0.0
    assert report.citation_validity_rate == 1.0
    assert report.numeric_consistency_rate == 1.0
    assert report.invalid_citations == []
    assert report.unverified_numbers == []
    assert len(report.sentence_evaluations) == 2

    first_eval = report.sentence_evaluations[0]
    assert first_eval.is_supported is True
    assert first_eval.best_chunk_id == "chunk_att_1"
    assert first_eval.best_doc_name == "attendance_policy.pdf"
    assert first_eval.best_page_number == 4

    second_eval = report.sentence_evaluations[1]
    assert second_eval.best_chunk_id == "chunk_exam_2"
    assert second_eval.best_doc_name == "exam_policy.pdf"
    assert second_eval.best_page_number == 9


def test_partially_supported_answer_flags_unsupported_claim() -> None:
    chunk_att, chunk_exam = _sample_chunks()
    retrieval = RetrievalResult(
        query="Attendance and cafeteria hours?",
        scored_chunks=[(chunk_att, 0.85), (chunk_exam, 0.60)],
        has_sufficient_context=True,
        top_score=0.85,
        mean_score=0.725,
        threshold_used=0.35,
        context_text="...",
    )
    answer = AnswerResponse(
        query=retrieval.query,
        answer=(
            "Students must maintain 75% attendance [SOURCE 1]. "
            "Unrelated cafeteria hours are open late."
        ),
        is_abstained=False,
        cited_chunk_ids=["chunk_att_1"],
    )

    report = _make_evaluator().evaluate(retrieval.query, answer, retrieval)

    assert report.unsupported_claim_rate == pytest.approx(0.5)
    assert report.groundedness_score == pytest.approx(0.5, abs=1e-5)
    assert report.risk_level == "High"
    assert report.sentence_evaluations[0].is_supported is True
    assert report.sentence_evaluations[1].is_supported is False
    assert any("below the grounding similarity threshold" in f for f in report.flags)


def test_invalid_citation_and_no_citation_increase_risk() -> None:
    chunk_att, _ = _sample_chunks()
    retrieval = RetrievalResult(
        query="What is the minimum attendance?",
        scored_chunks=[(chunk_att, 0.90)],
        has_sufficient_context=True,
        top_score=0.90,
        mean_score=0.90,
        threshold_used=0.35,
        context_text="...",
    )

    invalid_cit_answer = AnswerResponse(
        query=retrieval.query,
        answer="Students must maintain 75% attendance [SOURCE 1].",
        is_abstained=False,
        cited_chunk_ids=["chunk_att_1", "fabricated_id_99"],
    )
    invalid_report = _make_evaluator().evaluate(retrieval.query, invalid_cit_answer, retrieval)
    assert invalid_report.citation_validity_rate == pytest.approx(0.5)
    assert invalid_report.invalid_citations == ["fabricated_id_99"]
    assert invalid_report.risk_level != "Low"

    no_cit_answer = AnswerResponse(
        query=retrieval.query,
        answer="Students must maintain 75% attendance.",
        is_abstained=False,
        cited_chunk_ids=[],
    )
    no_cit_report = _make_evaluator().evaluate(retrieval.query, no_cit_answer, retrieval)
    assert no_cit_report.citation_validity_rate == 0.0
    assert no_cit_report.risk_level != "Low"
    assert any("no citations" in f.lower() for f in no_cit_report.flags)


def test_unsupported_numeric_value_is_detected_without_flagging_source_ids() -> None:
    chunk_att, _ = _sample_chunks()
    retrieval = RetrievalResult(
        query="What is the attendance requirement?",
        scored_chunks=[(chunk_att, 0.92)],
        has_sufficient_context=True,
        top_score=0.92,
        mean_score=0.92,
        threshold_used=0.35,
        context_text="...",
    )
    wrong_num_answer = AnswerResponse(
        query=retrieval.query,
        answer="Students must maintain 90% attendance [SOURCE 1].",
        is_abstained=False,
        cited_chunk_ids=["chunk_att_1"],
    )

    report = _make_evaluator().evaluate(retrieval.query, wrong_num_answer, retrieval)

    assert report.numeric_consistency_rate == 0.0
    assert report.unverified_numbers == ["90%"]
    assert report.sentence_evaluations[0].has_unverified_numbers is True
    assert report.sentence_evaluations[0].unverified_numbers == ["90%"]
    assert report.risk_level != "Low"

    # Confirm citation markers do not leak into extracted numeric tokens.
    assert extract_numeric_tokens("Attendance is 75% [SOURCE 1] for 2024-25.") == [
        "75%",
        "2024-25",
    ]


def test_empty_answer_and_empty_retrieval_are_high_risk() -> None:
    chunk_att, _ = _sample_chunks()
    retrieval = RetrievalResult(
        query="Attendance?",
        scored_chunks=[(chunk_att, 0.90)],
        has_sufficient_context=True,
        top_score=0.90,
        mean_score=0.90,
        threshold_used=0.35,
        context_text="...",
    )
    empty_answer = AnswerResponse(
        query=retrieval.query,
        answer="   \nSOURCES:\n[SOURCE 1]",
        is_abstained=False,
        cited_chunk_ids=["chunk_att_1"],
    )
    empty_report = _make_evaluator().evaluate(retrieval.query, empty_answer, retrieval)
    assert empty_report.groundedness_score == 0.0
    assert empty_report.unsupported_claim_rate == 1.0
    assert empty_report.risk_level == "High"

    empty_retrieval = RetrievalResult(
        query="Attendance?",
        scored_chunks=[],
        has_sufficient_context=False,
        top_score=0.0,
        mean_score=0.0,
        threshold_used=0.35,
        context_text="",
    )
    ungrounded_answer = AnswerResponse(
        query="Attendance?",
        answer="Students must maintain 75% attendance.",
        is_abstained=False,
        cited_chunk_ids=[],
    )
    no_ret_report = _make_evaluator().evaluate("Attendance?", ungrounded_answer, empty_retrieval)
    assert no_ret_report.retrieval_confidence == 0.0
    assert no_ret_report.groundedness_score == 0.0
    assert no_ret_report.unsupported_claim_rate == 1.0
    assert no_ret_report.risk_level == "High"


def test_abstained_answer_is_not_marked_low_risk_or_perfectly_grounded() -> None:
    empty_retrieval = RetrievalResult(
        query="Hostel Wi-Fi password?",
        scored_chunks=[],
        has_sufficient_context=False,
        top_score=0.15,
        mean_score=0.0,
        threshold_used=0.35,
        context_text="",
        abstain_reason="Top similarity below threshold.",
    )
    abstained = AnswerResponse(
        query=empty_retrieval.query,
        answer="Insufficient supporting information is available.",
        is_abstained=True,
        cited_chunk_ids=[],
    )
    report = _make_evaluator().evaluate(empty_retrieval.query, abstained, empty_retrieval)
    assert report.is_abstained is True
    assert report.groundedness_score == 0.0
    assert report.risk_level == "Medium"
    assert report.retrieval_confidence == pytest.approx(0.15)
    assert any("abstained" in f.lower() for f in report.flags)

    errored = AnswerResponse(
        query=empty_retrieval.query,
        answer="Insufficient supporting information is available.",
        is_abstained=True,
        cited_chunk_ids=[],
        error="API timeout",
    )
    err_report = _make_evaluator().evaluate(empty_retrieval.query, errored, empty_retrieval)
    assert err_report.risk_level == "High"


def test_extract_factual_sentences_excludes_source_lists_and_citation_only_lines() -> None:
    text = (
        "ANSWER:\n"
        "Students must maintain 75% attendance [SOURCE 1].\n"
        "[SOURCE 1], [SOURCE 2]\n"
        "SOURCES:\n"
        "[SOURCE 1]"
    )
    sentences = extract_factual_sentences(text)
    assert sentences == ["Students must maintain 75% attendance."]
