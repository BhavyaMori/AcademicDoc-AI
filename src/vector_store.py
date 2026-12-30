"""FAISS IndexFlatIP vector store with JSON chunk metadata persistence."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.config import AppConfig, DEFAULT_TOP_K
from src.schemas import TextChunk

METADATA_SCHEMA_VERSION = 1
_NORM_EPSILON = 1e-12
_REQUIRED_CHUNK_FIELDS = (
    "chunk_id",
    "doc_name",
    "doc_hash",
    "page_number",
    "text",
    "chunk_index",
    "char_count",
    "section_hint",
)


class VectorStoreError(RuntimeError):
    """Base exception for FAISS vector store operations."""


class VectorStoreNotFoundError(VectorStoreError):
    """Raised when a saved FAISS index or metadata file does not exist."""


class VectorStoreCorruptionError(VectorStoreError):
    """Raised when persisted index/metadata files are corrupted or inconsistent."""


def _validate_embeddings_matrix(
    embeddings: np.ndarray,
    *,
    expected_dim: int | None = None,
) -> np.ndarray:
    """Validate a 2D embedding matrix and return it as C-contiguous float32."""
    raw = np.asarray(embeddings)
    if raw.dtype == bool or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(
            f"Embeddings must contain numeric values, got dtype '{raw.dtype}'."
        )

    matrix = np.ascontiguousarray(raw, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(
            f"Embeddings must be a 2D array (n_items, dim), got shape {matrix.shape}."
        )
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(
            f"Embeddings array must be non-empty, got shape {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Embeddings contain NaN or infinite values.")

    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms <= _NORM_EPSILON):
        raise ValueError("Embeddings contain zero-norm vector(s).")

    if expected_dim is not None and matrix.shape[1] != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {matrix.shape[1]}."
        )

    return matrix


def _validate_query_vector(query_embedding: np.ndarray, expected_dim: int) -> np.ndarray:
    """Validate a single query vector (1D or 2D single-row) for FAISS search."""
    raw = np.asarray(query_embedding)
    if raw.dtype == bool or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(
            f"Query embedding must contain numeric values, got dtype '{raw.dtype}'."
        )

    vector = np.asarray(raw, dtype=np.float32)
    if vector.ndim == 1:
        vector = vector.reshape(1, -1)
    elif vector.ndim != 2 or vector.shape[0] != 1:
        raise ValueError(
            "Query embedding must have shape (dim,) or (1, dim), "
            f"got shape {raw.shape}."
        )

    if vector.shape[1] != expected_dim:
        raise ValueError(
            f"Query embedding dimension mismatch: expected {expected_dim}, "
            f"got {vector.shape[1]}."
        )
    if not np.all(np.isfinite(vector)):
        raise ValueError("Query embedding contains NaN or infinite values.")
    if float(np.linalg.norm(vector)) <= _NORM_EPSILON:
        raise ValueError("Query embedding must not be a zero vector.")

    return np.ascontiguousarray(vector, dtype=np.float32)


def _validate_chunks(
    chunks: Sequence[TextChunk],
    *,
    expected_count: int,
    existing_ids: set[str] | None = None,
) -> list[TextChunk]:
    """Validate TextChunk instances, count alignment, and chunk_id uniqueness."""
    chunk_list = list(chunks)
    if len(chunk_list) != expected_count:
        raise ValueError(
            f"Number of chunks ({len(chunk_list)}) does not match number of "
            f"embedding vectors ({expected_count})."
        )

    seen_ids = set(existing_ids) if existing_ids else set()
    for idx, chunk in enumerate(chunk_list):
        if not isinstance(chunk, TextChunk):
            raise TypeError(
                f"Expected TextChunk at index {idx}, got {type(chunk).__name__}."
            )
        if not chunk.chunk_id or not chunk.chunk_id.strip():
            raise ValueError(f"TextChunk at index {idx} must have a non-empty chunk_id.")
        if chunk.chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id detected: '{chunk.chunk_id}'.")
        seen_ids.add(chunk.chunk_id)

    return chunk_list


def _chunk_to_dict(chunk: TextChunk) -> dict[str, Any]:
    """Serialize a TextChunk dataclass into a JSON-compatible dictionary."""
    return {
        "chunk_id": chunk.chunk_id,
        "doc_name": chunk.doc_name,
        "doc_hash": chunk.doc_hash,
        "page_number": chunk.page_number,
        "text": chunk.text,
        "chunk_index": chunk.chunk_index,
        "char_count": chunk.char_count,
        "section_hint": chunk.section_hint,
    }


def _chunk_from_dict(payload: Any, idx: int) -> TextChunk:
    """Deserialize and validate a single chunk metadata record from JSON."""
    if not isinstance(payload, dict):
        raise VectorStoreCorruptionError(
            f"Chunk metadata entry at index {idx} must be a JSON object."
        )

    missing_fields = [field for field in _REQUIRED_CHUNK_FIELDS if field not in payload]
    if missing_fields:
        raise VectorStoreCorruptionError(
            f"Chunk metadata entry at index {idx} is missing fields: {missing_fields}."
        )

    return TextChunk(
        chunk_id=str(payload["chunk_id"]),
        doc_name=str(payload["doc_name"]),
        doc_hash=str(payload["doc_hash"]),
        page_number=int(payload["page_number"]),
        text=str(payload["text"]),
        chunk_index=int(payload["chunk_index"]),
        char_count=int(payload["char_count"]),
        section_hint=(
            str(payload["section_hint"]) if payload["section_hint"] is not None else None
        ),
    )


class FAISSVectorStore:
    """Manages an exact cosine-similarity FAISS ``IndexFlatIP`` and JSON metadata.

    Callers should supply L2-normalized embeddings so inner-product scores directly
    represent cosine similarity.
    """

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        index_path: Path | str | None = None,
        metadata_path: Path | str | None = None,
        default_top_k: int | None = None,
    ) -> None:
        base_config = config or AppConfig()
        self._index_path = Path(index_path) if index_path is not None else base_config.faiss_index_path
        self._metadata_path = (
            Path(metadata_path) if metadata_path is not None else base_config.metadata_path
        )
        self._default_top_k = default_top_k if default_top_k is not None else base_config.top_k
        if self._default_top_k <= 0:
            raise ValueError(f"default_top_k must be greater than 0 (got {self._default_top_k}).")

        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[TextChunk] = []
        self._dimension: int | None = None

    @property
    def index_path(self) -> Path:
        """Return default persistence path for the FAISS index file."""
        return self._index_path

    @property
    def metadata_path(self) -> Path:
        """Return default persistence path for the JSON metadata file."""
        return self._metadata_path

    @property
    def is_empty(self) -> bool:
        """Return True when the store contains no indexed vectors."""
        return self._index is None or self._index.ntotal == 0

    @property
    def count(self) -> int:
        """Return the total number of indexed vectors/chunks."""
        return int(self._index.ntotal) if self._index is not None else 0

    @property
    def dimension(self) -> int | None:
        """Return embedding vector dimension, or None if the store is empty."""
        return self._dimension

    @property
    def chunks(self) -> list[TextChunk]:
        """Return a shallow copy of stored TextChunk metadata in index order."""
        return list(self._chunks)

    def clear(self) -> None:
        """Remove all indexed vectors and metadata from memory."""
        self._index = None
        self._chunks = []
        self._dimension = None

    def build(self, embeddings: np.ndarray, chunks: Sequence[TextChunk]) -> None:
        """Create a fresh ``IndexFlatIP`` index from embeddings and matching chunks.

        Row ``i`` of ``embeddings`` is strictly mapped to ``chunks[i]``.
        """
        matrix = _validate_embeddings_matrix(embeddings)
        chunk_list = _validate_chunks(chunks, expected_count=matrix.shape[0])

        dimension = int(matrix.shape[1])
        index = faiss.IndexFlatIP(dimension)
        index.add(matrix)

        self._index = index
        self._chunks = chunk_list
        self._dimension = dimension

    def add(self, embeddings: np.ndarray, chunks: Sequence[TextChunk]) -> None:
        """Append new embeddings and matching chunks to the existing index."""
        if self.is_empty:
            self.build(embeddings, chunks)
            return

        assert self._index is not None and self._dimension is not None
        matrix = _validate_embeddings_matrix(embeddings, expected_dim=self._dimension)
        existing_ids = {chunk.chunk_id for chunk in self._chunks}
        chunk_list = _validate_chunks(
            chunks,
            expected_count=matrix.shape[0],
            existing_ids=existing_ids,
        )

        self._index.add(matrix)
        self._chunks.extend(chunk_list)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int | None = None,
    ) -> list[tuple[TextChunk, float]]:
        """Return the top-k matching chunks paired with their inner-product similarity scores.

        Results are ordered from highest to lowest similarity score.
        """
        if self.is_empty or self._index is None or self._dimension is None:
            raise VectorStoreError("Cannot search an empty vector store.")

        resolved_k = top_k if top_k is not None else self._default_top_k
        if resolved_k <= 0:
            raise ValueError(f"top_k must be greater than 0 (got {resolved_k}).")

        query_matrix = _validate_query_vector(query_embedding, expected_dim=self._dimension)
        k = min(resolved_k, self.count)

        scores, indices = self._index.search(query_matrix, k)

        results: list[tuple[TextChunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            results.append((self._chunks[int(idx)], float(score)))

        return results

    def save(
        self,
        *,
        index_path: Path | str | None = None,
        metadata_path: Path | str | None = None,
    ) -> tuple[Path, Path]:
        """Persist the FAISS index and JSON chunk metadata to disk atomically."""
        if self.is_empty or self._index is None or self._dimension is None:
            raise VectorStoreError("Cannot save an empty vector store.")

        if self._index.ntotal != len(self._chunks):
            raise VectorStoreCorruptionError(
                f"Cannot save inconsistent vector store: index has {self._index.ntotal} "
                f"vectors but metadata has {len(self._chunks)} chunks."
            )

        target_index = Path(index_path) if index_path is not None else self._index_path
        target_metadata = Path(metadata_path) if metadata_path is not None else self._metadata_path

        target_index.parent.mkdir(parents=True, exist_ok=True)
        target_metadata.parent.mkdir(parents=True, exist_ok=True)

        tmp_index = target_index.with_suffix(target_index.suffix + ".tmp")
        tmp_metadata = target_metadata.with_suffix(target_metadata.suffix + ".tmp")

        metadata_payload = {
            "schema_version": METADATA_SCHEMA_VERSION,
            "index_type": "IndexFlatIP",
            "dimension": self._dimension,
            "vector_count": int(self._index.ntotal),
            "chunks": [_chunk_to_dict(chunk) for chunk in self._chunks],
        }

        try:
            faiss.write_index(self._index, str(tmp_index))
            tmp_metadata.write_text(
                json.dumps(metadata_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_index.replace(target_index)
            tmp_metadata.replace(target_metadata)
        except Exception as exc:
            for temp_file in (tmp_index, tmp_metadata):
                if temp_file.exists():
                    temp_file.unlink(missing_ok=True)
            raise VectorStoreError(f"Failed to save vector store: {exc}") from exc

        return target_index, target_metadata

    @classmethod
    def load(
        cls,
        *,
        config: AppConfig | None = None,
        index_path: Path | str | None = None,
        metadata_path: Path | str | None = None,
        default_top_k: int | None = None,
    ) -> FAISSVectorStore:
        """Load and validate a persisted FAISS index and its JSON metadata."""
        store = cls(
            config=config,
            index_path=index_path,
            metadata_path=metadata_path,
            default_top_k=default_top_k,
        )

        if not store._index_path.is_file():
            raise VectorStoreNotFoundError(
                f"FAISS index file not found: '{store._index_path}'."
            )
        if not store._metadata_path.is_file():
            raise VectorStoreNotFoundError(
                f"Vector store metadata file not found: '{store._metadata_path}'."
            )

        try:
            loaded_index = faiss.read_index(str(store._index_path))
        except Exception as exc:
            raise VectorStoreCorruptionError(
                f"Failed to read FAISS index '{store._index_path}': {exc}"
            ) from exc

        if getattr(loaded_index, "metric_type", None) != faiss.METRIC_INNER_PRODUCT:
            raise VectorStoreCorruptionError(
                "Loaded FAISS index must use inner-product similarity (IndexFlatIP)."
            )

        try:
            raw_metadata = json.loads(store._metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise VectorStoreCorruptionError(
                f"Failed to parse metadata file '{store._metadata_path}': {exc}"
            ) from exc

        if not isinstance(raw_metadata, dict):
            raise VectorStoreCorruptionError("Vector store metadata root must be a JSON object.")

        raw_chunks = raw_metadata.get("chunks")
        if not isinstance(raw_chunks, list):
            raise VectorStoreCorruptionError("Vector store metadata must contain a 'chunks' list.")

        index_dim = int(loaded_index.d)
        index_count = int(loaded_index.ntotal)

        if index_count == 0 or len(raw_chunks) == 0:
            raise VectorStoreCorruptionError("Loaded vector store is empty.")

        meta_dim = raw_metadata.get("dimension")
        if meta_dim is not None and int(meta_dim) != index_dim:
            raise VectorStoreCorruptionError(
                f"Dimension mismatch between FAISS index ({index_dim}) "
                f"and metadata ({meta_dim})."
            )

        meta_count = raw_metadata.get("vector_count")
        if meta_count is not None and int(meta_count) != index_count:
            raise VectorStoreCorruptionError(
                f"Vector count mismatch between FAISS index ({index_count}) "
                f"and metadata header ({meta_count})."
            )

        if len(raw_chunks) != index_count:
            raise VectorStoreCorruptionError(
                f"Vector count mismatch: FAISS index has {index_count} vectors "
                f"but metadata contains {len(raw_chunks)} chunks."
            )

        loaded_chunks: list[TextChunk] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw_chunks):
            chunk = _chunk_from_dict(item, idx)
            if not chunk.chunk_id.strip():
                raise VectorStoreCorruptionError(
                    f"Chunk metadata entry at index {idx} has an empty chunk_id."
                )
            if chunk.chunk_id in seen_ids:
                raise VectorStoreCorruptionError(
                    f"Duplicate chunk_id '{chunk.chunk_id}' in metadata file."
                )
            seen_ids.add(chunk.chunk_id)
            loaded_chunks.append(chunk)

        store._index = loaded_index
        store._chunks = loaded_chunks
        store._dimension = index_dim
        return store
