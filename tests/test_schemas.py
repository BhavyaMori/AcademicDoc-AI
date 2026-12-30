"""Unit tests for src.schemas."""

from src.schemas import (
    AnswerResponse,
    BenchmarkResult,
    DocumentPage,
    EvaluationReport,
    RetrievalResult,
    SentenceSupport,
    TextChunk,
)


def test_document_page_creation() -> None:
    page = DocumentPage(
        doc_name="student_handbook.pdf",
        doc_hash="abc123",
        page_number=1,
        text="Minimum attendance requirement is 75%.",
        char_count=38,
    )

    assert page.page_number == 1
    assert page.is_low_text is False
    assert page.warnings == []


def test_text_chunk_and_retrieval_result_creation() -> None:
    chunk = TextChunk(
        chunk_id="chunk_001",
        doc_name="student_handbook.pdf",
        doc_hash="abc123",
        page_number=2,
        text="Students must maintain 75% attendance to sit for examinations.",
        chunk_index=0,
        char_count=62,
        section_hint="Section 3.1 Attendance",
    )
    result = RetrievalResult(
        query="What is the minimum attendance?",
        scored_chunks=[(chunk, 0.87)],
        has_sufficient_context=True,
        top_score=0.87,
        mean_score=0.87,
        threshold_used=0.35,
        context_text=chunk.text,
    )

    assert result.has_sufficient_context is True
    assert result.scored_chunks[0][0].chunk_id == "chunk_001"
    assert result.scored_chunks[0][1] == 0.87


def test_answer_sentence_evaluation_and_benchmark_creation() -> None:
    answer = AnswerResponse(
        query="What is the minimum attendance?",
        answer="Minimum attendance is 75% [chunk_001].",
        is_abstained=False,
        cited_chunk_ids=["chunk_001"],
        model_name="gemini-3.5-flash-lite",
    )
    sentence_eval = SentenceSupport(
        sentence="Minimum attendance is 75%.",
        max_similarity=0.91,
        is_supported=True,
        best_chunk_id="chunk_001",
        best_doc_name="student_handbook.pdf",
        best_page_number=2,
    )
    report = EvaluationReport(
        query=answer.query,
        is_abstained=False,
        retrieval_confidence=0.87,
        mean_retrieval_score=0.87,
        groundedness_score=0.91,
        unsupported_claim_rate=0.0,
        citation_validity_rate=1.0,
        numeric_consistency_rate=1.0,
        risk_level="Low",
        sentence_evaluations=[sentence_eval],
    )
    benchmark = BenchmarkResult(
        total_questions=1,
        answerable_count=1,
        unanswerable_count=0,
        mean_top_similarity=0.87,
        mean_groundedness=0.91,
        mean_unsupported_claim_rate=0.0,
        mean_citation_validity=1.0,
        mean_numeric_consistency=1.0,
        retrieval_hit_rate=1.0,
        per_question_reports=[report],
    )

    assert report.risk_level == "Low"
    assert report.sentence_evaluations[0].best_page_number == 2
    assert benchmark.per_question_reports[0].citation_validity_rate == 1.0
    assert benchmark.abstention_accuracy is None


def test_default_mutable_fields_are_isolated() -> None:
    page_a = DocumentPage("a.pdf", "h1", 1, "text", 4)
    page_b = DocumentPage("b.pdf", "h2", 1, "text", 4)
    page_a.warnings.append("Low text")

    assert page_b.warnings == []
