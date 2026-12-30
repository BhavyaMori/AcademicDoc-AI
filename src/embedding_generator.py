"""Sentence Transformers embedding generation for AcademicDoc AI."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from src.config import AppConfig, DEFAULT_EMBEDDING_MODEL
from src.schemas import TextChunk

DEFAULT_BATCH_SIZE = 32
_NORM_EPSILON = 1e-12


class EmbeddingError(RuntimeError):
    """Raised when embedding model loading, encoding, or normalization fails."""


def normalize_embeddings(vectors: np.ndarray) -> np.ndarray:
    """Validate and L2-normalize a 2D array of embeddings to float32.

    L2-normalized vectors allow FAISS ``IndexFlatIP`` inner-product search to compute
    exact cosine similarity.

    Args:
        vectors: 2D numeric array of shape ``(n_items, embedding_dim)``.

    Returns:
        C-contiguous ``float32`` array of unit-length vectors with identical shape.

    Raises:
        EmbeddingError: If the array shape is invalid, contains NaN/Inf, or has zero norm.
    """
    try:
        array = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EmbeddingError(f"Embeddings could not be converted to float32: {exc}") from exc

    if array.ndim != 2:
        raise EmbeddingError(
            f"Expected a 2D embedding array (n_items, dim), got shape {array.shape}."
        )

    if array.shape[0] == 0 or array.shape[1] == 0:
        raise EmbeddingError(
            f"Embedding array must be non-empty in both dimensions, got shape {array.shape}."
        )

    if not np.all(np.isfinite(array)):
        raise EmbeddingError("Generated embeddings contain NaN or infinite values.")

    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= _NORM_EPSILON):
        zero_indices = np.where(norms.squeeze(axis=1) <= _NORM_EPSILON)[0].tolist()
        raise EmbeddingError(
            f"Cannot L2-normalize zero-norm embedding vector(s) at index {zero_indices}."
        )

    normalized = array / norms
    return np.ascontiguousarray(normalized, dtype=np.float32)


def _default_model_loader(model_name: str) -> Any:
    """Load a Hugging Face SentenceTransformer model by name."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class EmbeddingGenerator:
    """Generates L2-normalized float32 embeddings using Sentence Transformers.

    The underlying model is loaded lazily on first use and cached on the instance to
    avoid repeated initialization costs.
    """

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        model_name: str | None = None,
        model: Any | None = None,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        resolved_name = (
            model_name
            if model_name is not None
            else (config.embedding_model if config is not None else DEFAULT_EMBEDDING_MODEL)
        )
        if not isinstance(resolved_name, str) or not resolved_name.strip():
            raise ValueError("embedding model_name must be a non-empty string.")

        self._model_name = resolved_name.strip()
        self._model: Any | None = model
        self._model_loader = model_loader or _default_model_loader

    @property
    def model_name(self) -> str:
        """Return the configured Sentence Transformers model identifier."""
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        """Return True if the embedding model has already been initialized."""
        return self._model is not None

    def _get_model(self) -> Any:
        """Return the cached embedding model, loading it lazily if needed."""
        if self._model is None:
            try:
                self._model = self._model_loader(self._model_name)
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self._model_name}': {exc}"
                ) from exc
        return self._model

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> np.ndarray:
        """Encode an ordered sequence of texts into L2-normalized float32 embeddings.

        Args:
            texts: Non-empty sequence of non-blank strings to encode.
            batch_size: Number of items encoded per batch (must be > 0).

        Returns:
            2D C-contiguous ``float32`` NumPy array of shape ``(len(texts), dim)``
            preserving the exact input order.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be greater than 0 (got {batch_size}).")

        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not a single string or bytes.")

        text_list = list(texts)
        if not text_list:
            raise ValueError("Cannot generate embeddings for an empty sequence of texts.")

        for idx, text in enumerate(text_list):
            if not isinstance(text, str):
                raise TypeError(
                    f"Expected str at index {idx}, got {type(text).__name__}."
                )
            if not text.strip():
                raise ValueError(f"Text at index {idx} is empty or whitespace-only.")

        model = self._get_model()
        batches: list[np.ndarray] = []

        for start in range(0, len(text_list), batch_size):
            batch = text_list[start : start + batch_size]
            try:
                raw_batch = model.encode(
                    batch,
                    batch_size=len(batch),
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to encode text batch starting at index {start}: {exc}"
                ) from exc

            batch_array = np.asarray(raw_batch, dtype=np.float32)
            if batch_array.ndim == 1:
                batch_array = batch_array.reshape(1, -1)
            if batch_array.shape[0] != len(batch):
                raise EmbeddingError(
                    f"Embedding model returned {batch_array.shape[0]} vectors "
                    f"for a batch of {len(batch)} texts."
                )
            batches.append(batch_array)

        combined = np.vstack(batches) if len(batches) > 1 else batches[0]
        return normalize_embeddings(combined)

    def embed_chunks(
        self,
        chunks: Sequence[TextChunk],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> np.ndarray:
        """Encode TextChunk objects into L2-normalized float32 embeddings.

        Preserves the exact order of ``chunks`` so embedding row ``i`` always
        corresponds to ``chunks[i]``.

        Args:
            chunks: Non-empty sequence of TextChunk instances.
            batch_size: Number of chunks encoded per batch.

        Returns:
            2D C-contiguous ``float32`` NumPy array of shape ``(len(chunks), dim)``.
        """
        chunk_list = list(chunks)
        if not chunk_list:
            raise ValueError("Cannot generate embeddings for an empty sequence of chunks.")

        texts: list[str] = []
        for idx, chunk in enumerate(chunk_list):
            if not isinstance(chunk, TextChunk):
                raise TypeError(
                    f"Expected TextChunk at index {idx}, got {type(chunk).__name__}."
                )
            if not isinstance(chunk.text, str) or not chunk.text.strip():
                raise ValueError(
                    f"TextChunk '{chunk.chunk_id}' at index {idx} has empty or invalid text."
                )
            texts.append(chunk.text)

        return self.embed_texts(texts, batch_size=batch_size)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 1D L2-normalized float32 vector."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        return self.embed_texts([query], batch_size=1)[0]
