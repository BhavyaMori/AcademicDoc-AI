"""Semantic retrieval and context assembly for AcademicDoc AI."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from src.config import (
    AppConfig,
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MIN_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
)
from src.schemas import RetrievalResult, TextChunk


class EmbeddingProvider(Protocol):
    """Minimal protocol for query embedding generation."""

    def embed_query(self, query: str) -> object:
        """Return a normalized embedding vector for the query string."""


class VectorStoreProvider(Protocol):
    """Minimal protocol for FAISS vector search."""

    @property
    def is_empty(self) -> bool:
        """Return True when no vectors are indexed."""

    def search(self, query_embedding: object, top_k: int | None = None) -> list[tuple[TextChunk, float]]:
        """Return top-k (TextChunk, similarity_score) pairs."""


def format_source_block(source_number: int, chunk: TextChunk) -> str:
    """Format a single retrieved chunk with its authoritative source identifier."""
    return (
        f"[SOURCE {source_number}]\n"
        f"Document: {chunk.doc_name}\n"
        f"Page: {chunk.page_number}\n"
        f"Chunk ID: {chunk.chunk_id}\n"
        f"Content:\n"
        f"{chunk.text.strip()}"
    )


def format_context(
    scored_chunks: Sequence[tuple[TextChunk, float]],
    *,
    max_context_chars: int,
) -> tuple[str, list[tuple[TextChunk, float]]]:
    """Build a numbered context string while respecting the character budget.

    Only complete source blocks are included so policy clauses are never truncated
    mid-sentence. Returned chunks match the exact ``[SOURCE N]`` numbering in order.
    """
    if max_context_chars <= 0:
        raise ValueError(f"max_context_chars must be greater than 0 (got {max_context_chars}).")

    blocks: list[str] = []
    included_chunks: list[tuple[TextChunk, float]] = []
    current_length = 0

    for chunk, score in scored_chunks:
        source_number = len(blocks) + 1
        block = format_source_block(source_number, chunk)
        separator_len = 2 if blocks else 0

        if current_length + separator_len + len(block) > max_context_chars:
            break

        blocks.append(block)
        included_chunks.append((chunk, float(score)))
        current_length += separator_len + len(block)

    return "\n\n".join(blocks), included_chunks


class AcademicRetriever:
    """Retrieves relevant academic document chunks and enforces abstention thresholds."""

    def __init__(
        self,
        embedding_generator: EmbeddingProvider,
        vector_store: VectorStoreProvider,
        *,
        config: AppConfig | None = None,
        top_k: int | None = None,
        min_similarity_threshold: float | None = None,
        max_context_chars: int | None = None,
    ) -> None:
        self._embedding_generator = embedding_generator
        self._vector_store = vector_store

        base_config = config or AppConfig()
        self._top_k = top_k if top_k is not None else (
            base_config.top_k if config is not None else DEFAULT_TOP_K
        )
        self._min_similarity_threshold = (
            min_similarity_threshold
            if min_similarity_threshold is not None
            else (
                base_config.min_similarity_threshold
                if config is not None
                else DEFAULT_MIN_SIMILARITY_THRESHOLD
            )
        )
        self._max_context_chars = (
            max_context_chars
            if max_context_chars is not None
            else (
                base_config.max_context_chars
                if config is not None
                else DEFAULT_MAX_CONTEXT_CHARS
            )
        )

        self._validate_params(
            top_k=self._top_k,
            min_similarity_threshold=self._min_similarity_threshold,
            max_context_chars=self._max_context_chars,
        )

    @staticmethod
    def _validate_params(
        *,
        top_k: int,
        min_similarity_threshold: float,
        max_context_chars: int,
    ) -> None:
        if top_k <= 0:
            raise ValueError(f"top_k must be greater than 0 (got {top_k}).")
        if not (0.0 <= min_similarity_threshold <= 1.0):
            raise ValueError(
                "min_similarity_threshold must be between 0.0 and 1.0 "
                f"(got {min_similarity_threshold})."
            )
        if max_context_chars <= 0:
            raise ValueError(f"max_context_chars must be greater than 0 (got {max_context_chars}).")

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_similarity_threshold: float | None = None,
    ) -> RetrievalResult:
        """Retrieve ranked, threshold-filtered academic passages for a student query.

        Returns an abstained ``RetrievalResult`` with ``has_sufficient_context=False``
        and empty ``context_text`` when no usable evidence meets the threshold.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        cleaned_query = query.strip()
        effective_top_k = top_k if top_k is not None else self._top_k
        effective_threshold = (
            min_similarity_threshold
            if min_similarity_threshold is not None
            else self._min_similarity_threshold
        )
        self._validate_params(
            top_k=effective_top_k,
            min_similarity_threshold=effective_threshold,
            max_context_chars=self._max_context_chars,
        )

        if self._vector_store.is_empty:
            return RetrievalResult(
                query=cleaned_query,
                scored_chunks=[],
                has_sufficient_context=False,
                top_score=0.0,
                mean_score=0.0,
                threshold_used=effective_threshold,
                context_text="",
                abstain_reason=(
                    "No indexed academic documents are available. "
                    "Please upload and index PDF documents first."
                ),
            )

        query_embedding = self._embedding_generator.embed_query(cleaned_query)
        raw_hits = self._vector_store.search(query_embedding, top_k=effective_top_k)

        if not raw_hits:
            return RetrievalResult(
                query=cleaned_query,
                scored_chunks=[],
                has_sufficient_context=False,
                top_score=0.0,
                mean_score=0.0,
                threshold_used=effective_threshold,
                context_text="",
                abstain_reason="No relevant document passages were found.",
            )

        # Ensure descending similarity order and remove duplicate chunk IDs.
        sorted_hits = sorted(raw_hits, key=lambda item: float(item[1]), reverse=True)
        deduped_hits: list[tuple[TextChunk, float]] = []
        seen_chunk_ids: set[str] = set()
        for chunk, score in sorted_hits:
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)
            deduped_hits.append((chunk, float(score)))

        if not deduped_hits:
            return RetrievalResult(
                query=cleaned_query,
                scored_chunks=[],
                has_sufficient_context=False,
                top_score=0.0,
                mean_score=0.0,
                threshold_used=effective_threshold,
                context_text="",
                abstain_reason="No relevant document passages were found.",
            )

        top_score = deduped_hits[0][1]
        filtered_hits = [
            (chunk, score)
            for chunk, score in deduped_hits
            if score >= effective_threshold
        ]

        if not filtered_hits or top_score < effective_threshold:
            return RetrievalResult(
                query=cleaned_query,
                scored_chunks=[],
                has_sufficient_context=False,
                top_score=top_score,
                mean_score=0.0,
                threshold_used=effective_threshold,
                context_text="",
                abstain_reason=(
                    f"Insufficient supporting evidence: highest similarity score "
                    f"({top_score:.3f}) is below threshold ({effective_threshold:.3f})."
                ),
            )

        context_text, included_hits = format_context(
            filtered_hits,
            max_context_chars=self._max_context_chars,
        )

        if not included_hits or not context_text.strip():
            return RetrievalResult(
                query=cleaned_query,
                scored_chunks=[],
                has_sufficient_context=False,
                top_score=top_score,
                mean_score=0.0,
                threshold_used=effective_threshold,
                context_text="",
                abstain_reason=(
                    "Retrieved passages exceed the configured maximum context length "
                    f"({self._max_context_chars} characters)."
                ),
            )

        scores = [score for _, score in included_hits]
        return RetrievalResult(
            query=cleaned_query,
            scored_chunks=included_hits,
            has_sufficient_context=True,
            top_score=scores[0],
            mean_score=sum(scores) / len(scores),
            threshold_used=effective_threshold,
            context_text=context_text,
            abstain_reason=None,
        )
