"""Unit tests for src.embedding_generator using mocked SentenceTransformer models."""

import numpy as np
import pytest

from src.config import AppConfig
from src.embedding_generator import EmbeddingError, EmbeddingGenerator, normalize_embeddings
from src.schemas import TextChunk


class _FakeEmbeddingModel:
    """Deterministic mock matching SentenceTransformer.encode() interface."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.batch_calls: list[list[str]] = []

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.batch_calls.append(list(texts))
        rows = []
        for text in texts:
            length = float(len(text))
            marker = float(sum(ord(ch) for ch in text) % 100) + 1.0
            rows.append([length, marker, length * 0.5, 2.0][: self.dim])
        return np.array(rows, dtype=np.float64)


def _make_chunk(idx: int, text: str) -> TextChunk:
    return TextChunk(
        chunk_id=f"doc_p0001_c{idx:04d}",
        doc_name="handbook.pdf",
        doc_hash="abc123def456",
        page_number=1,
        text=text,
        chunk_index=idx,
        char_count=len(text),
        section_hint=f"1.{idx + 1}",
    )


def test_embed_chunks_shape_dtype_normalization_and_order() -> None:
    fake_model = _FakeEmbeddingModel(dim=4)
    generator = EmbeddingGenerator(model=fake_model)
    chunks = [
        _make_chunk(0, "Minimum attendance is 75 percent."),
        _make_chunk(1, "Medical condonation allows 65 percent."),
        _make_chunk(2, "Final exams start in May."),
    ]

    embeddings = generator.embed_chunks(chunks)

    assert embeddings.shape == (3, 4)
    assert embeddings.dtype == np.float32
    assert embeddings.flags["C_CONTIGUOUS"] is True

    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)

    # Confirm order matches input text order exactly.
    single_second = generator.embed_query(chunks[1].text)
    assert single_second.shape == (4,)
    assert np.allclose(embeddings[1], single_second, atol=1e-6)


def test_batch_processing_and_model_loaded_once() -> None:
    load_count = 0
    fake_model = _FakeEmbeddingModel(dim=4)

    def fake_loader(model_name: str) -> _FakeEmbeddingModel:
        nonlocal load_count
        load_count += 1
        assert model_name == "sentence-transformers/all-MiniLM-L6-v2"
        return fake_model

    config = AppConfig()
    generator = EmbeddingGenerator(config=config, model_loader=fake_loader)
    chunks = [_make_chunk(i, f"Academic rule clause number {i}.") for i in range(5)]

    assert generator.is_loaded is False
    embeddings = generator.embed_chunks(chunks, batch_size=2)
    _ = generator.embed_query("What is rule 1?")

    assert generator.is_loaded is True
    assert load_count == 1
    assert embeddings.shape == (5, 4)
    assert [len(batch) for batch in fake_model.batch_calls] == [2, 2, 1, 1]


def test_empty_and_invalid_inputs_raise_errors() -> None:
    generator = EmbeddingGenerator(model=_FakeEmbeddingModel())

    with pytest.raises(ValueError, match="empty"):
        generator.embed_chunks([])

    with pytest.raises(ValueError, match="empty"):
        generator.embed_texts([])

    with pytest.raises(ValueError, match="Query"):
        generator.embed_query("   ")

    with pytest.raises(ValueError, match="batch_size"):
        generator.embed_chunks([_make_chunk(0, "Valid text")], batch_size=0)

    with pytest.raises(TypeError, match="TextChunk"):
        generator.embed_chunks(["not a chunk"])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="empty or invalid"):
        generator.embed_chunks([_make_chunk(0, "   ")])


def test_normalize_embeddings_rejects_nan_and_zero_norm() -> None:
    with pytest.raises(EmbeddingError, match="NaN or infinite"):
        normalize_embeddings(np.array([[1.0, np.nan]], dtype=np.float32))

    with pytest.raises(EmbeddingError, match="zero-norm"):
        normalize_embeddings(np.array([[0.0, 0.0, 0.0]], dtype=np.float32))

    with pytest.raises(EmbeddingError, match="2D"):
        normalize_embeddings(np.array([1.0, 2.0, 3.0], dtype=np.float32))
