"""Unit tests for src.retriever using mocked embedding and vector store dependencies."""

import numpy as np
import pytest

from src.config import AppConfig
from src.retriever import AcademicRetriever
from src.schemas import TextChunk


def _make_chunk(
    chunk_id: str,
    doc_name: str,
    page_number: int,
    text: str,
    chunk_index: int = 0,
) -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        doc_name=doc_name,
        doc_hash=f"hash_{doc_name}",
        page_number=page_number,
        text=text,
        chunk_index=chunk_index,
        char_count=len(text),
        section_hint="Section 1",
    )


class _FakeEmbeddingGenerator:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, query: str) -> np.ndarray:
        self.queries.append(query)
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


class _FakeVectorStore:
    def __init__(
        self,
        hits: list[tuple[TextChunk, float]],
        *,
        empty: bool = False,
    ) -> None:
        self._hits = hits
        self._empty = empty
        self.search_calls: list[int | None] = []

    @property
    def is_empty(self) -> bool:
        return self._empty

    def search(
        self, query_embedding: object, top_k: int | None = None
    ) -> list[tuple[TextChunk, float]]:
        self.search_calls.append(top_k)
        limit = top_k if top_k is not None else len(self._hits)
        return self._hits[:limit]


def test_empty_query_raises_value_error() -> None:
    retriever = AcademicRetriever(_FakeEmbeddingGenerator(), _FakeVectorStore([]))

    with pytest.raises(ValueError, match="non-empty"):
        retriever.retrieve("   ")


def test_successful_retrieval_formatting_and_metadata() -> None:
    chunk_a = _make_chunk(
        "abc123",
        "Academic_Regulations.pdf",
        12,
        "Students must maintain the minimum attendance requirement of 75%.",
        chunk_index=0,
    )
    chunk_b = _make_chunk(
        "xyz456",
        "Examination_Policy.pdf",
        8,
        "Students must clear all outstanding dues before examinations.",
        chunk_index=1,
    )
    embedder = _FakeEmbeddingGenerator()
    store = _FakeVectorStore([(chunk_b, 0.62), (chunk_a, 0.88)])
    config = AppConfig(top_k=5, min_similarity_threshold=0.40)

    retriever = AcademicRetriever(embedder, store, config=config)
    result = retriever.retrieve("What is the minimum attendance requirement?")

    assert embedder.queries == ["What is the minimum attendance requirement?"]
    assert store.search_calls == [5]
    assert result.has_sufficient_context is True
    assert result.abstain_reason is None
    assert result.threshold_used == 0.40
    assert result.top_score == pytest.approx(0.88)
    assert result.mean_score == pytest.approx((0.88 + 0.62) / 2.0)

    # Sorted highest-to-lowest similarity with preserved metadata.
    assert [c.chunk_id for c, _ in result.scored_chunks] == ["abc123", "xyz456"]
    assert result.scored_chunks[0][0].doc_name == "Academic_Regulations.pdf"
    assert result.scored_chunks[0][0].page_number == 12
    assert result.scored_chunks[1][0].doc_name == "Examination_Policy.pdf"
    assert result.scored_chunks[1][0].page_number == 8

    expected_source_1 = (
        "[SOURCE 1]\n"
        "Document: Academic_Regulations.pdf\n"
        "Page: 12\n"
        "Chunk ID: abc123\n"
        "Content:\n"
        "Students must maintain the minimum attendance requirement of 75%."
    )
    expected_source_2 = (
        "[SOURCE 2]\n"
        "Document: Examination_Policy.pdf\n"
        "Page: 8\n"
        "Chunk ID: xyz456\n"
        "Content:\n"
        "Students must clear all outstanding dues before examinations."
    )
    assert expected_source_1 in result.context_text
    assert expected_source_2 in result.context_text


def test_top_k_and_threshold_filtering() -> None:
    hits = [
        (_make_chunk("c1", "a.pdf", 1, "High relevance passage."), 0.85),
        (_make_chunk("c2", "a.pdf", 2, "Moderate relevance passage."), 0.50),
        (_make_chunk("c3", "a.pdf", 3, "Low relevance passage."), 0.20),
    ]
    embedder = _FakeEmbeddingGenerator()
    store = _FakeVectorStore(hits)
    retriever = AcademicRetriever(embedder, store, top_k=3, min_similarity_threshold=0.45)

    result = retriever.retrieve("attendance policy")

    assert store.search_calls == [3]
    assert result.has_sufficient_context is True
    assert [c.chunk_id for c, _ in result.scored_chunks] == ["c1", "c2"]
    assert "c3" not in result.context_text
    assert "[SOURCE 3]" not in result.context_text


def test_duplicate_results_are_removed() -> None:
    chunk = _make_chunk("dup_id", "handbook.pdf", 4, "Repeated policy clause.")
    embedder = _FakeEmbeddingGenerator()
    store = _FakeVectorStore([(chunk, 0.90), (chunk, 0.70)])
    retriever = AcademicRetriever(embedder, store, top_k=4, min_similarity_threshold=0.35)

    result = retriever.retrieve("repeated rule")

    assert result.has_sufficient_context is True
    assert len(result.scored_chunks) == 1
    assert result.scored_chunks[0][0].chunk_id == "dup_id"
    assert result.context_text.count("[SOURCE 1]") == 1
    assert "[SOURCE 2]" not in result.context_text


def test_empty_vector_store_abstains_without_embedding_call() -> None:
    embedder = _FakeEmbeddingGenerator()
    store = _FakeVectorStore([], empty=True)
    retriever = AcademicRetriever(embedder, store)

    result = retriever.retrieve("What is the grading scale?")

    assert embedder.queries == []
    assert store.search_calls == []
    assert result.has_sufficient_context is False
    assert result.scored_chunks == []
    assert result.context_text == ""
    assert result.abstain_reason is not None


def test_no_relevant_chunks_and_below_threshold_abstain() -> None:
    embedder = _FakeEmbeddingGenerator()

    empty_hits_retriever = AcademicRetriever(embedder, _FakeVectorStore([]))
    no_hit_result = empty_hits_retriever.retrieve("library hours")
    assert no_hit_result.has_sufficient_context is False
    assert no_hit_result.context_text == ""
    assert no_hit_result.abstain_reason is not None

    low_chunk = _make_chunk("low1", "rules.pdf", 2, "Unrelated cafeteria menu.")
    low_retriever = AcademicRetriever(
        embedder,
        _FakeVectorStore([(low_chunk, 0.21)]),
        min_similarity_threshold=0.45,
    )
    low_result = low_retriever.retrieve("scholarship deadline")
    assert low_result.has_sufficient_context is False
    assert low_result.scored_chunks == []
    assert low_result.context_text == ""
    assert low_result.top_score == pytest.approx(0.21)
    assert low_result.mean_score == 0.0
    assert "below threshold" in (low_result.abstain_reason or "").lower()
