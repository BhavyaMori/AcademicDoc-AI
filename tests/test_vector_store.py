"""Unit tests for src.vector_store."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.schemas import TextChunk
from src.vector_store import (
    FAISSVectorStore,
    VectorStoreCorruptionError,
    VectorStoreError,
    VectorStoreNotFoundError,
)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def _sample_chunks_and_vectors() -> tuple[list[TextChunk], np.ndarray]:
    chunks = [
        TextChunk(
            chunk_id="doc1_p0001_c0000",
            doc_name="attendance_policy.pdf",
            doc_hash="hash_aaa",
            page_number=2,
            text="Minimum attendance required is 75%.",
            chunk_index=0,
            char_count=35,
            section_hint="2.1 Attendance",
        ),
        TextChunk(
            chunk_id="doc1_p0003_c0001",
            doc_name="exam_policy.pdf",
            doc_hash="hash_bbb",
            page_number=5,
            text="Final exams require cleared library dues.",
            chunk_index=1,
            char_count=41,
            section_hint="3.2 Eligibility",
        ),
        TextChunk(
            chunk_id="doc2_p0001_c0002",
            doc_name="handbook.pdf",
            doc_hash="hash_ccc",
            page_number=1,
            text="Hostel curfew is 10:00 PM on weekdays.",
            chunk_index=2,
            char_count=38,
            section_hint="1.4 Residence",
        ),
    ]
    vectors = _normalize(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.6, 0.8, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    return chunks, vectors


def test_build_search_ordering_and_metadata_preservation(tmp_path: Path) -> None:
    chunks, vectors = _sample_chunks_and_vectors()
    store = FAISSVectorStore(
        index_path=tmp_path / "docs.index",
        metadata_path=tmp_path / "docs.json",
    )
    store.build(vectors, chunks)

    assert store.is_empty is False
    assert store.count == 3
    assert store.dimension == 4

    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = store.search(query, top_k=3)

    assert len(results) == 3
    assert [chunk.chunk_id for chunk, _ in results] == [
        "doc1_p0001_c0000",
        "doc1_p0003_c0001",
        "doc2_p0001_c0002",
    ]
    scores = [score for _, score in results]
    assert scores[0] == pytest.approx(1.0, abs=1e-5)
    assert scores[1] == pytest.approx(0.6, abs=1e-5)
    assert scores[2] == pytest.approx(0.0, abs=1e-5)
    assert scores == sorted(scores, reverse=True)

    best_chunk = results[0][0]
    assert best_chunk.doc_name == "attendance_policy.pdf"
    assert best_chunk.doc_hash == "hash_aaa"
    assert best_chunk.page_number == 2
    assert best_chunk.chunk_index == 0
    assert best_chunk.section_hint == "2.1 Attendance"


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    chunks, vectors = _sample_chunks_and_vectors()
    index_path = tmp_path / "vector_store" / "academic.index"
    metadata_path = tmp_path / "vector_store" / "academic_meta.json"

    store = FAISSVectorStore(index_path=index_path, metadata_path=metadata_path)
    store.build(vectors, chunks)
    saved_idx, saved_meta = store.save()

    assert saved_idx == index_path and saved_idx.is_file()
    assert saved_meta == metadata_path and saved_meta.is_file()

    reloaded = FAISSVectorStore.load(index_path=index_path, metadata_path=metadata_path)

    assert reloaded.count == 3
    assert reloaded.dimension == 4
    assert reloaded.chunks == chunks

    results = reloaded.search(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), top_k=1)
    assert results[0][0].chunk_id == "doc2_p0001_c0002"
    assert results[0][0].doc_name == "handbook.pdf"
    assert results[0][0].page_number == 1
    assert results[0][1] == pytest.approx(1.0, abs=1e-5)


def test_empty_store_and_validation_errors(tmp_path: Path) -> None:
    chunks, vectors = _sample_chunks_and_vectors()
    store = FAISSVectorStore(
        index_path=tmp_path / "empty.index",
        metadata_path=tmp_path / "empty.json",
    )

    assert store.is_empty is True
    assert store.count == 0

    with pytest.raises(VectorStoreError, match="empty"):
        store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    with pytest.raises(VectorStoreError, match="empty"):
        store.save()

    with pytest.raises(ValueError, match="does not match"):
        store.build(vectors, chunks[:2])

    with pytest.raises(ValueError, match="NaN or infinite"):
        bad = vectors.copy()
        bad[0, 0] = np.nan
        store.build(bad, chunks)

    store.build(vectors, chunks)
    with pytest.raises(ValueError, match="dimension mismatch"):
        store.search(np.array([1.0, 0.0], dtype=np.float32))


def test_add_appends_and_checks_dimension_and_duplicates(tmp_path: Path) -> None:
    chunks, vectors = _sample_chunks_and_vectors()
    store = FAISSVectorStore(
        index_path=tmp_path / "add.index",
        metadata_path=tmp_path / "add.json",
    )
    store.build(vectors[:2], chunks[:2])
    store.add(vectors[2:], chunks[2:])

    assert store.count == 3

    with pytest.raises(ValueError, match="dimension mismatch"):
        store.add(np.array([[1.0, 0.0]], dtype=np.float32), chunks[:1])

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        store.add(vectors[:1], chunks[:1])


def test_load_missing_corrupted_and_mismatched_files(tmp_path: Path) -> None:
    index_path = tmp_path / "test.index"
    metadata_path = tmp_path / "test.json"

    with pytest.raises(VectorStoreNotFoundError, match="index file not found"):
        FAISSVectorStore.load(index_path=index_path, metadata_path=metadata_path)

    chunks, vectors = _sample_chunks_and_vectors()
    store = FAISSVectorStore(index_path=index_path, metadata_path=metadata_path)
    store.build(vectors, chunks)
    store.save()

    # Corrupt metadata count (index has 3 vectors, metadata has 2 chunks)
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload["chunks"] = payload["chunks"][:2]
    metadata_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(VectorStoreCorruptionError, match="mismatch"):
        FAISSVectorStore.load(index_path=index_path, metadata_path=metadata_path)

    # Restore metadata and corrupt the FAISS index file
    store.save()
    index_path.write_bytes(b"corrupted faiss bytes")

    with pytest.raises(VectorStoreCorruptionError, match="Failed to read FAISS index"):
        FAISSVectorStore.load(index_path=index_path, metadata_path=metadata_path)

    # Restore valid index and write invalid JSON
    store.save()
    metadata_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(VectorStoreCorruptionError, match="Failed to parse metadata"):
        FAISSVectorStore.load(index_path=index_path, metadata_path=metadata_path)

    # Missing metadata file alone
    metadata_path.unlink()
    with pytest.raises(VectorStoreNotFoundError, match="metadata file not found"):
        FAISSVectorStore.load(index_path=index_path, metadata_path=metadata_path)
