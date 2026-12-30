"""Unit tests for src.llm_generator using mocked Gemini API clients."""

from types import SimpleNamespace
from typing import Any

import pytest

from src.llm_generator import GeminiAnswerGenerator, LLMConfigurationError
from src.schemas import RetrievalResult, TextChunk


class _FakeModelsAPI:
    def __init__(self, response_text: str | None = None, exc: Exception | None = None) -> None:
        self._response_text = response_text
        self._exc = exc
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(text=self._response_text)


class _FakeGenAIClient:
    def __init__(self, response_text: str | None = None, exc: Exception | None = None) -> None:
        self.models = _FakeModelsAPI(response_text=response_text, exc=exc)


def _sufficient_retrieval() -> RetrievalResult:
    chunk_1 = TextChunk(
        chunk_id="chunk_att_12",
        doc_name="Academic_Regulations.pdf",
        doc_hash="hash_a",
        page_number=12,
        text="Students must maintain 75% minimum attendance.",
        chunk_index=0,
        char_count=47,
        section_hint="2.1 Attendance",
    )
    chunk_2 = TextChunk(
        chunk_id="chunk_exam_8",
        doc_name="Examination_Policy.pdf",
        doc_hash="hash_b",
        page_number=8,
        text="Outstanding library dues must be cleared before final exams.",
        chunk_index=1,
        char_count=60,
        section_hint="3.4 Dues",
    )
    context = (
        "[SOURCE 1]\nDocument: Academic_Regulations.pdf\nPage: 12\nChunk ID: chunk_att_12\n"
        f"Content:\n{chunk_1.text}\n\n"
        "[SOURCE 2]\nDocument: Examination_Policy.pdf\nPage: 8\nChunk ID: chunk_exam_8\n"
        f"Content:\n{chunk_2.text}"
    )
    return RetrievalResult(
        query="What is the minimum attendance and exam dues policy?",
        scored_chunks=[(chunk_1, 0.88), (chunk_2, 0.72)],
        has_sufficient_context=True,
        top_score=0.88,
        mean_score=0.80,
        threshold_used=0.35,
        context_text=context,
    )


def test_successful_grounded_answer_and_citation_mapping() -> None:
    fake_client = _FakeGenAIClient(
        response_text=(
            "ANSWER:\n"
            "Students must maintain 75% minimum attendance [SOURCE 1] and clear "
            "outstanding library dues before final exams [SOURCE 2].\n\n"
            "SOURCES:\n"
            "[SOURCE 1], [SOURCE 2]"
        )
    )
    generator = GeminiAnswerGenerator(client=fake_client, model_name="gemini-3.5-flash-lite")

    response = generator.generate_answer(_sufficient_retrieval())

    assert response.is_abstained is False
    assert response.error is None
    assert response.model_name == "gemini-3.5-flash-lite"
    assert response.latency_ms is not None and response.latency_ms >= 0.0
    assert response.cited_chunk_ids == ["chunk_att_12", "chunk_exam_8"]
    assert "75% minimum attendance" in response.answer

    assert len(fake_client.models.calls) == 1
    sent_call = fake_client.models.calls[0]
    assert sent_call["model"] == "gemini-3.5-flash-lite"
    assert "<untrusted_sources>" in sent_call["contents"]
    assert "untrusted evidence" in sent_call["config"].system_instruction.lower()
    assert sent_call["config"].temperature == 0.0


def test_retrieval_abstention_skips_gemini_api_call() -> None:
    fake_client = _FakeGenAIClient(response_text="Should never be called.")
    generator = GeminiAnswerGenerator(client=fake_client, model_name="gemini-3.5-flash-lite")
    abstained_retrieval = RetrievalResult(
        query="What is the hostel Wi-Fi password?",
        scored_chunks=[],
        has_sufficient_context=False,
        top_score=0.12,
        mean_score=0.0,
        threshold_used=0.35,
        context_text="",
        abstain_reason="Top similarity below threshold.",
    )

    response = generator.generate_answer(abstained_retrieval)

    assert fake_client.models.calls == []
    assert response.is_abstained is True
    assert response.cited_chunk_ids == []
    assert response.model_name == "gemini-3.5-flash-lite"
    assert response.latency_ms is None
    assert response.abstention_reason == "Top similarity below threshold."


def test_invalid_source_identifiers_are_filtered_out() -> None:
    fake_client = _FakeGenAIClient(
        response_text=(
            "ANSWER:\n"
            "Minimum attendance is 75% [SOURCE 1]. Extra rule [SOURCE 9].\n\n"
            "SOURCES:\n"
            "[SOURCE 1], [SOURCE 9], [SOURCE 0]"
        )
    )
    generator = GeminiAnswerGenerator(client=fake_client)

    response = generator.generate_answer(_sufficient_retrieval())

    assert response.is_abstained is False
    assert response.cited_chunk_ids == ["chunk_att_12"]
    assert "[SOURCE 9]" not in response.answer
    assert "[SOURCE 1]" in response.answer
    assert response.error is not None
    assert "[SOURCE 9]" in response.error
    assert "[SOURCE 0]" in response.error


def test_empty_gemini_response_is_handled_cleanly() -> None:
    fake_client = _FakeGenAIClient(response_text="   ")
    generator = GeminiAnswerGenerator(client=fake_client)

    response = generator.generate_answer(_sufficient_retrieval())

    assert response.is_abstained is True
    assert response.cited_chunk_ids == []
    assert response.error == "Empty response from Gemini API."
    assert response.latency_ms is not None


def test_model_abstention_response_sets_abstained_flag() -> None:
    fake_client = _FakeGenAIClient(
        response_text=(
            "ANSWER:\n"
            "Insufficient supporting information is available in the uploaded academic documents.\n\n"
            "SOURCES:\n"
            "NONE"
        )
    )
    generator = GeminiAnswerGenerator(client=fake_client)

    response = generator.generate_answer(_sufficient_retrieval())

    assert response.is_abstained is True
    assert response.cited_chunk_ids == []
    assert response.error is None


def test_api_exception_is_handled_and_api_key_is_redacted() -> None:
    secret_key = "test-secret-api-key-999"
    fake_client = _FakeGenAIClient(
        exc=RuntimeError(f"403 Forbidden for key {secret_key}")
    )
    generator = GeminiAnswerGenerator(client=fake_client, api_key=secret_key)

    response = generator.generate_answer(_sufficient_retrieval())

    assert response.is_abstained is True
    assert response.cited_chunk_ids == []
    assert response.model_name == "gemini-3.5-flash-lite"
    assert response.latency_ms is not None
    assert response.error is not None
    assert secret_key not in response.error
    assert "[REDACTED]" in response.error


def test_missing_api_key_raises_when_api_call_needed() -> None:
    generator = GeminiAnswerGenerator(api_key="", model_name="gemini-3.5-flash-lite")

    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY is missing"):
        generator.generate_answer(_sufficient_retrieval())
