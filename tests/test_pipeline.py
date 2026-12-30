"""Unit and integration tests for src.pipeline using mocks and temporary storage."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from src.config import AppConfig
from src.llm_generator import LLMConfigurationError
from src.pipeline import AcademicDocPipeline, save_uploaded_pdf
from src.schemas import AnswerResponse, RetrievalResult, TextChunk
from src.vector_store import FAISSVectorStore


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf(pages_lines: list[list[str]]) -> bytes:
    """Create a real selectable-text PDF 1.4 byte payload for temp test fixtures."""
    objects: dict[int, bytes] = {}
    font_obj_id = 3
    page_ids: list[int] = []
    next_id = 4

    for lines in pages_lines:
        ops = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
        for idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line)
            ops.append(f"({escaped}) Tj" if idx == 0 else f"T* ({escaped}) Tj")
        ops.append("ET")
        stream_data = "\n".join(ops).encode("latin-1")

        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        objects[content_id] = (
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream"
        )
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    objects[font_obj_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    header = b"%PDF-1.4\n"
    body = bytearray()
    offsets: dict[int, int] = {}
    for obj_id in sorted(objects):
        offsets[obj_id] = len(header) + len(body)
        body.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        body.extend(objects[obj_id])
        body.extend(b"\nendobj\n")

    xref_offset = len(header) + len(body)
    max_id = max(objects)
    xref = [f"xref\n0 {max_id + 1}\n", "0000000000 65535 f \n"]
    for obj_id in range(1, max_id + 1):
        xref.append(f"{offsets[obj_id]:010d} 00000 n \n")
    trailer = (
        f"trailer\n<< /Size {max_id + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )
    return header + bytes(body) + "".join(xref).encode("ascii") + trailer.encode("ascii")


class _DeterministicEmbedder:
    """Keyword-based normalized float32 mock embedder shared across RAG & evaluation."""

    def _encode_one(self, text: str) -> list[float]:
        lower = text.lower()
        if "attendance" in lower or "75%" in lower:
            return [1.0, 0.0, 0.0, 0.0]
        if "examination" in lower or "dues" in lower or "library" in lower:
            return [0.0, 1.0, 0.0, 0.0]
        if "re-evaluation" in lower or "10 working days" in lower:
            return [0.0, 0.0, 1.0, 0.0]
        return [0.0, 0.0, 0.0, 1.0]

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        return np.array([self._encode_one(t) for t in texts], dtype=np.float32)

    def embed_chunks(self, chunks: Sequence[TextChunk], *, batch_size: int = 32) -> np.ndarray:
        return self.embed_texts([c.text for c in chunks], batch_size=batch_size)

    def embed_query(self, query: str) -> np.ndarray:
        return np.array(self._encode_one(query), dtype=np.float32)


class _SpyLLMGenerator:
    """Mock Gemini generator recording calls and returning controlled responses."""

    def __init__(self, exc: Exception | None = None) -> None:
        self.calls: list[RetrievalResult] = []
        self._exc = exc

    def generate_answer(self, retrieval_result: RetrievalResult) -> AnswerResponse:
        self.calls.append(retrieval_result)
        if self._exc is not None:
            raise self._exc
        top_chunk = retrieval_result.scored_chunks[0][0]
        return AnswerResponse(
            query=retrieval_result.query,
            answer="Students must maintain 75% attendance in registered courses [SOURCE 1].",
            is_abstained=False,
            cited_chunk_ids=[top_chunk.chunk_id],
            model_name="gemini-3.5-flash-lite",
            latency_ms=12.5,
        )


def _make_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        gemini_api_key="",
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        vector_store_dir=tmp_path / "data" / "vector_store",
        evaluation_dir=tmp_path / "data" / "evaluation",
        min_similarity_threshold=0.50,
        grounding_sentence_threshold=0.50,
        top_k=4,
    )


def _create_pipeline(
    tmp_path: Path,
    *,
    llm_generator: _SpyLLMGenerator | None = None,
    auto_load: bool = True,
) -> AcademicDocPipeline:
    config = _make_config(tmp_path)
    return AcademicDocPipeline(
        config=config,
        embedding_generator=_DeterministicEmbedder(),
        llm_generator=llm_generator if llm_generator is not None else _SpyLLMGenerator(),
        auto_load=auto_load,
    )


def test_index_single_and_multiple_pdfs_and_metadata_preservation(tmp_path: Path) -> None:
    pdf_a = tmp_path / "attendance.pdf"
    pdf_a.write_bytes(
        _build_minimal_pdf(
            [
                ["2.1 Attendance Policy", "Students must maintain 75% attendance in lectures."],
                ["2.2 Condonation", "Medical condonation applies to prolonged illness."],
            ]
        )
    )
    pdf_b = tmp_path / "exams.pdf"
    pdf_b.write_bytes(
        _build_minimal_pdf(
            [["3.1 Examination Dues", "All library dues must be cleared before examinations."]]
        )
    )

    pipeline = _create_pipeline(tmp_path)
    summary = pipeline.index_documents([pdf_a, pdf_b])

    assert summary.errors == []
    assert summary.documents_processed == 2
    assert summary.documents_indexed == 2
    assert summary.duplicates_skipped == 0
    assert summary.pages_processed == 3
    assert summary.chunks_created == 3
    assert pipeline.indexed_document_count == 2
    assert pipeline.total_chunks == 3
    assert pipeline.config.faiss_index_path.is_file()
    assert pipeline.config.metadata_path.is_file()

    # Confirm document names and page numbers survived end-to-end.
    doc_pages = {(c.doc_name, c.page_number) for c in pipeline._vector_store.chunks}
    assert doc_pages == {("attendance.pdf", 1), ("attendance.pdf", 2), ("exams.pdf", 1)}


def test_duplicate_detection_by_content_hash_across_filenames_and_batches(tmp_path: Path) -> None:
    content = _build_minimal_pdf(
        [["2.1 Attendance Policy", "Students must maintain 75% attendance in all courses."]]
    )
    first_pdf = tmp_path / "attendance_v1.pdf"
    renamed_copy = tmp_path / "attendance_copy.pdf"
    first_pdf.write_bytes(content)
    renamed_copy.write_bytes(content)

    pipeline = _create_pipeline(tmp_path)
    first_summary = pipeline.index_documents([first_pdf, renamed_copy])

    assert first_summary.documents_indexed == 1
    assert first_summary.duplicates_skipped == 1
    assert first_summary.duplicate_doc_names == ["attendance_copy.pdf"]
    assert pipeline.total_chunks == 1

    # Re-indexing after reloading persisted store still detects duplicate by hash.
    reloaded = _create_pipeline(tmp_path, auto_load=True)
    second_summary = reloaded.index_documents([renamed_copy])
    assert second_summary.documents_indexed == 0
    assert second_summary.duplicates_skipped == 1
    assert reloaded.total_chunks == 1


def test_empty_extracted_text_and_pdf_errors_are_handled(tmp_path: Path) -> None:
    blank_pdf = tmp_path / "scanned_blank.pdf"
    blank_pdf.write_bytes(_build_minimal_pdf([[""]]))
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nbad data")
    invalid_ext = tmp_path / "notes.txt"
    invalid_ext.write_text("Not a PDF", encoding="utf-8")

    pipeline = _create_pipeline(tmp_path)
    summary = pipeline.index_documents([blank_pdf, corrupt_pdf, invalid_ext])

    assert summary.documents_indexed == 0
    assert summary.chunks_created == 0
    assert len(summary.errors) == 2
    assert any("corrupted" in err.lower() for err in summary.errors)
    assert any("extension" in err.lower() for err in summary.errors)
    assert any("no extractable text chunks" in w.lower() for w in summary.warnings)


def test_ask_question_full_flow_and_evaluation(tmp_path: Path) -> None:
    pdf_a = tmp_path / "attendance.pdf"
    pdf_a.write_bytes(
        _build_minimal_pdf(
            [["2.1 Attendance Policy", "Students must maintain 75% attendance in all courses."]]
        )
    )
    spy_llm = _SpyLLMGenerator()
    pipeline = _create_pipeline(tmp_path, llm_generator=spy_llm)
    pipeline.index_documents([pdf_a])

    result = pipeline.ask_question("What is the attendance requirement?")

    assert len(spy_llm.calls) == 1
    assert result.retrieval.has_sufficient_context is True
    assert result.answer.is_abstained is False
    assert result.evaluation.is_abstained is False
    assert result.evaluation.risk_level == "Low"
    assert result.retrieval.scored_chunks[0][0].doc_name == "attendance.pdf"
    assert result.retrieval.scored_chunks[0][0].page_number == 1


def test_abstention_skips_gemini_on_empty_store_and_insufficient_evidence(tmp_path: Path) -> None:
    spy_llm = _SpyLLMGenerator()
    pipeline = _create_pipeline(tmp_path, llm_generator=spy_llm)

    # Empty store
    empty_res = pipeline.ask_question("What is the attendance requirement?")
    assert empty_res.answer.is_abstained is True
    assert empty_res.retrieval.has_sufficient_context is False
    assert empty_res.evaluation.is_abstained is True
    assert spy_llm.calls == []

    # Index unrelated topic and ask an off-topic question
    exam_pdf = tmp_path / "exams.pdf"
    exam_pdf.write_bytes(
        _build_minimal_pdf([["3.1 Examination Dues", "Library dues must be cleared first."]])
    )
    pipeline.index_documents([exam_pdf])

    low_res = pipeline.ask_question("Where is the campus swimming pool?")
    assert low_res.retrieval.has_sufficient_context is False
    assert low_res.answer.is_abstained is True
    assert low_res.evaluation.is_abstained is True
    assert spy_llm.calls == []

    with pytest.raises(ValueError, match="non-empty"):
        pipeline.ask_question("   ")


def test_gemini_config_and_runtime_errors_are_handled_safely(tmp_path: Path) -> None:
    pdf_a = tmp_path / "attendance.pdf"
    pdf_a.write_bytes(
        _build_minimal_pdf([["2.1 Attendance Policy", "Students must maintain 75% attendance."]])
    )

    cfg_err_pipeline = _create_pipeline(
        tmp_path,
        llm_generator=_SpyLLMGenerator(exc=LLMConfigurationError("GEMINI_API_KEY is missing.")),
    )
    cfg_err_pipeline.index_documents([pdf_a])
    cfg_result = cfg_err_pipeline.ask_question("What is the attendance rule?")
    assert cfg_result.answer.is_abstained is True
    assert "GEMINI_API_KEY" in (cfg_result.answer.error or "")
    assert cfg_result.evaluation.risk_level == "High"

    runtime_err_pipeline = _create_pipeline(
        tmp_path,
        llm_generator=_SpyLLMGenerator(exc=RuntimeError("internal secret traceback")),
    )
    runtime_result = runtime_err_pipeline.ask_question("What is the attendance rule?")
    assert runtime_result.answer.is_abstained is True
    assert runtime_result.answer.error is not None
    assert "traceback" not in runtime_result.answer.error.lower()
    assert runtime_result.evaluation.risk_level == "High"


def test_persistence_reload_append_and_corrupted_index_protection(tmp_path: Path) -> None:
    pdf_1 = tmp_path / "attendance.pdf"
    pdf_1.write_bytes(
        _build_minimal_pdf([["2.1 Attendance Policy", "Students must maintain 75% attendance."]])
    )
    pdf_2 = tmp_path / "exams.pdf"
    pdf_2.write_bytes(
        _build_minimal_pdf([["3.1 Examination Dues", "Clear library dues before examinations."]])
    )

    p1 = _create_pipeline(tmp_path)
    p1.index_documents([pdf_1])
    assert p1.total_chunks == 1

    # Reload into a new pipeline and append a second document without losing the first.
    p2 = _create_pipeline(tmp_path, auto_load=True)
    assert p2.total_chunks == 1
    assert p2.indexed_document_count == 1
    p2.index_documents([pdf_2])
    assert p2.total_chunks == 2
    assert p2.indexed_document_count == 2

    # Corrupt saved FAISS file and confirm it is NOT overwritten or deleted automatically.
    p2.config.faiss_index_path.write_bytes(b"corrupted-faiss-payload")
    p3 = _create_pipeline(tmp_path, auto_load=True)
    assert p3.is_index_corrupted is True
    assert p3.load_error is not None
    assert p3.config.faiss_index_path.read_bytes() == b"corrupted-faiss-payload"

    blocked_summary = p3.index_documents([pdf_1])
    assert blocked_summary.documents_indexed == 0
    assert any("corrupted" in err.lower() for err in blocked_summary.errors)

    # Explicit recovery clears files and allows indexing again.
    p3.rebuild_store(remove_persisted_files=True)
    assert p3.is_index_corrupted is False
    recovered = p3.index_documents([pdf_1])
    assert recovered.documents_indexed == 1
    assert FAISSVectorStore.load(config=p3.config).count == 1


def test_save_uploaded_pdf_avoids_collisions_and_rejects_non_pdf(tmp_path: Path) -> None:
    uploads_dir = tmp_path / "uploads"
    path_a = save_uploaded_pdf("handbook.pdf", b"PDF content A", uploads_dir)
    path_b = save_uploaded_pdf("handbook.pdf", b"PDF content B", uploads_dir)

    assert path_a != path_b
    assert path_a.name == "handbook.pdf"
    assert path_b.name == "handbook.pdf"
    assert path_a.read_bytes() == b"PDF content A"
    assert path_b.read_bytes() == b"PDF content B"

    with pytest.raises(ValueError, match="Only '.pdf'"):
        save_uploaded_pdf("notes.txt", b"hello", uploads_dir)


def test_save_failure_rolls_back_in_memory_store_without_losing_previous_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_1 = tmp_path / "attendance.pdf"
    pdf_1.write_bytes(
        _build_minimal_pdf([["2.1 Attendance Policy", "Students must maintain 75% attendance."]])
    )
    pdf_2 = tmp_path / "exams.pdf"
    pdf_2.write_bytes(
        _build_minimal_pdf([["3.1 Examination Dues", "Clear library dues before examinations."]])
    )

    # Case 1: save() fails during initial indexing from an empty store.
    p_empty = _create_pipeline(tmp_path)

    def _fail_save(*args: object, **kwargs: object) -> None:
        raise OSError("Simulated disk full error")

    monkeypatch.setattr(p_empty._vector_store, "save", _fail_save)
    first_fail = p_empty.index_documents([pdf_1])

    assert first_fail.documents_indexed == 0
    assert first_fail.errors
    assert p_empty.total_chunks == 0
    assert p_empty.has_documents is False

    # Case 2: persist pdf_1 cleanly, then fail save() when appending pdf_2.
    monkeypatch.undo()
    p_valid = _create_pipeline(tmp_path)
    ok_summary = p_valid.index_documents([pdf_1])
    assert ok_summary.documents_indexed == 1
    assert p_valid.total_chunks == 1

    monkeypatch.setattr(p_valid._vector_store, "save", _fail_save)
    append_fail = p_valid.index_documents([pdf_2])

    assert append_fail.documents_indexed == 0
    assert append_fail.errors
    assert p_valid.total_chunks == 1
    assert p_valid.indexed_document_count == 1
    assert [name for _, name in p_valid.indexed_documents] == ["attendance.pdf"]

    # Confirm persisted store on disk still has only pdf_1 and retriever stays aligned.
    persisted = FAISSVectorStore.load(config=p_valid.config)
    assert persisted.count == 1
    assert persisted.chunks[0].doc_name == "attendance.pdf"

    # Retrying pdf_2 once saving works again succeeds (no false duplicate skip).
    monkeypatch.undo()
    retry_pipeline = _create_pipeline(tmp_path, auto_load=True)
    retry_summary = retry_pipeline.index_documents([pdf_2])
    assert retry_summary.documents_indexed == 1
    assert retry_summary.duplicates_skipped == 0
    assert retry_pipeline.total_chunks == 2


def test_save_uploaded_pdf_rejects_oversized_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exceeds"):
        save_uploaded_pdf(
            "huge.pdf",
            b"x" * 2048,
            tmp_path / "uploads",
            max_bytes=1024,
        )


def test_session_storage_isolation_prevents_cross_session_leakage(tmp_path: Path) -> None:
    shared_embedder = _DeterministicEmbedder()
    pdf_a = tmp_path / "user_a_secret.pdf"
    pdf_a.write_bytes(
        _build_minimal_pdf([["2.1 Attendance Policy", "User A private attendance record 75%."]])
    )

    session_a_root = tmp_path / "session_a"
    session_b_root = tmp_path / "session_b"

    cfg_a = AppConfig(
        storage_mode="session",
        uploads_dir=session_a_root / "uploads",
        vector_store_dir=session_a_root / "vector_store",
        evaluation_dir=tmp_path / "eval",
    )
    cfg_b = AppConfig(
        storage_mode="session",
        uploads_dir=session_b_root / "uploads",
        vector_store_dir=session_b_root / "vector_store",
        evaluation_dir=tmp_path / "eval",
    )

    pipeline_a = AcademicDocPipeline(
        config=cfg_a,
        embedding_generator=shared_embedder,
        llm_generator=_SpyLLMGenerator(),
        auto_load=False,
    )
    pipeline_b = AcademicDocPipeline(
        config=cfg_b,
        embedding_generator=shared_embedder,
        llm_generator=_SpyLLMGenerator(),
        auto_load=False,
    )

    summary_a = pipeline_a.index_documents([pdf_a])
    assert summary_a.documents_indexed == 1
    assert pipeline_a.total_chunks == 1

    # Session B shares the stateless embedder but cannot see Session A's documents.
    assert pipeline_b.total_chunks == 0
    assert pipeline_b.indexed_documents == []
    res_b = pipeline_b.ask_question("What is the attendance rule?")
    assert res_b.answer.is_abstained is True
    assert res_b.retrieval.scored_chunks == []
