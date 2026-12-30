"""Central orchestration pipeline for AcademicDoc AI."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import AppConfig, load_config
from src.embedding_generator import EmbeddingError, EmbeddingGenerator
from src.llm_generator import (
    DEFAULT_ABSTENTION_MESSAGE,
    GeminiAnswerGenerator,
    LLMConfigurationError,
)
from src.pdf_processor import (
    PDFProcessingError,
    calculate_file_hash,
    extract_document_pages,
    validate_pdf_path,
)
from src.reliability_evaluator import ReliabilityEvaluator
from src.retriever import AcademicRetriever
from src.schemas import (
    AnswerResponse,
    DocumentPage,
    EvaluationReport,
    RetrievalResult,
    TextChunk,
)
from src.text_chunker import chunk_document_pages
from src.vector_store import (
    FAISSVectorStore,
    VectorStoreCorruptionError,
    VectorStoreError,
    VectorStoreNotFoundError,
)

logger = logging.getLogger(__name__)
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@dataclass
class IndexingSummary:
    """Summary returned after indexing one or more academic PDF documents."""

    documents_processed: int = 0
    documents_indexed: int = 0
    duplicates_skipped: int = 0
    pages_processed: int = 0
    chunks_created: int = 0
    indexed_doc_names: list[str] = field(default_factory=list)
    duplicate_doc_names: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class QueryResult:
    """Combined retrieval, answer, and evaluation output for a user question."""

    query: str
    retrieval: RetrievalResult
    answer: AnswerResponse
    evaluation: EvaluationReport


def save_uploaded_pdf(
    filename: str,
    data: bytes,
    uploads_dir: Path,
    *,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> Path:
    """Persist an uploaded PDF safely while avoiding filename collisions.

    Each upload is stored under ``<uploads_dir>/<sha256[:12]>/<safe_filename>`` so the
    original basename is preserved for ``doc_name`` citations without overwriting
    distinct files that share a filename.
    """
    safe_name = Path(filename).name.strip()
    if not safe_name or Path(safe_name).suffix.lower() != ".pdf":
        raise ValueError(f"Only '.pdf' files are supported (got '{filename}').")
    if not data:
        raise ValueError(f"Uploaded file '{safe_name}' is empty.")
    if len(data) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ValueError(
            f"Uploaded file '{safe_name}' exceeds the {max_mb:.0f} MB upload limit."
        )

    content_hash = hashlib.sha256(data).hexdigest()
    target_dir = uploads_dir / content_hash[:12]
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name

    if not target_path.exists():
        target_path.write_bytes(data)

    return target_path


class AcademicDocPipeline:
    """Coordinates ingestion, FAISS persistence, retrieval, generation, and evaluation."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        embedding_generator: Any | None = None,
        vector_store: FAISSVectorStore | None = None,
        retriever: AcademicRetriever | None = None,
        llm_generator: Any | None = None,
        evaluator: ReliabilityEvaluator | None = None,
        pdf_extractor: Callable[[str | Path], list[DocumentPage]] | None = None,
        chunker: Callable[..., list[TextChunk]] | None = None,
        hash_calculator: Callable[[Path], str] | None = None,
        auto_load: bool = True,
    ) -> None:
        self._config = config if config is not None else load_config(require_api_key=False)
        self._pdf_extractor = pdf_extractor or extract_document_pages
        self._chunker = chunker or chunk_document_pages
        self._hash_calculator = hash_calculator or calculate_file_hash

        # Reuse one EmbeddingGenerator across retrieval and evaluation to avoid double loading.
        self._embedding_generator = (
            embedding_generator
            if embedding_generator is not None
            else EmbeddingGenerator(config=self._config)
        )

        self._vector_store = (
            vector_store
            if vector_store is not None
            else FAISSVectorStore(config=self._config)
        )
        self._custom_retriever = retriever is not None
        self._retriever = (
            retriever
            if retriever is not None
            else AcademicRetriever(
                self._embedding_generator,
                self._vector_store,
                config=self._config,
            )
        )

        # Keep Gemini client lazy so startup/indexing/abstention never require an API call.
        self._llm_generator = llm_generator
        self._evaluator = (
            evaluator
            if evaluator is not None
            else ReliabilityEvaluator(
                self._embedding_generator,
                config=self._config,
            )
        )

        self._index_corrupted = False
        self._load_error: str | None = None

        if auto_load and vector_store is None:
            self.load_index()

    @property
    def config(self) -> AppConfig:
        """Return the active AppConfig instance."""
        return self._config

    @property
    def is_index_corrupted(self) -> bool:
        """Return True if loading the persisted FAISS index failed due to corruption."""
        return self._index_corrupted

    @property
    def load_error(self) -> str | None:
        """Return the user-safe load error message when index loading failed."""
        return self._load_error

    @property
    def total_chunks(self) -> int:
        """Return the number of chunks currently stored in FAISS."""
        return self._vector_store.count

    @property
    def has_documents(self) -> bool:
        """Return True when at least one chunk is indexed."""
        return not self._vector_store.is_empty

    @property
    def indexed_doc_hashes(self) -> set[str]:
        """Return unique SHA-256 document hashes present in the vector store."""
        return {chunk.doc_hash for chunk in self._vector_store.chunks if chunk.doc_hash}

    @property
    def indexed_documents(self) -> list[tuple[str, str]]:
        """Return ordered unique ``(doc_hash, doc_name)`` pairs currently indexed."""
        seen: set[str] = set()
        docs: list[tuple[str, str]] = []
        for chunk in self._vector_store.chunks:
            if chunk.doc_hash not in seen:
                seen.add(chunk.doc_hash)
                docs.append((chunk.doc_hash, chunk.doc_name))
        return docs

    @property
    def indexed_document_count(self) -> int:
        """Return the number of unique documents currently indexed."""
        return len(self.indexed_doc_hashes)

    def _refresh_retriever(self) -> None:
        """Ensure the default retriever references the current vector store instance."""
        if not self._custom_retriever:
            self._retriever = AcademicRetriever(
                self._embedding_generator,
                self._vector_store,
                config=self._config,
            )

    def _get_llm_generator(self) -> Any:
        """Lazily create GeminiAnswerGenerator only when generation is actually needed."""
        if self._llm_generator is None:
            self._llm_generator = GeminiAnswerGenerator(config=self._config)
        return self._llm_generator

    def load_index(self) -> bool:
        """Load a persisted FAISS index from configured storage paths.

        Missing files leave an empty store without error. Corrupted files are NEVER
        overwritten or deleted automatically.

        Returns:
            True if an existing index was loaded successfully, False otherwise.
        """
        try:
            loaded_store = FAISSVectorStore.load(
                config=self._config,
                index_path=self._vector_store.index_path,
                metadata_path=self._vector_store.metadata_path,
            )
        except VectorStoreNotFoundError:
            self._index_corrupted = False
            self._load_error = None
            return False
        except (VectorStoreCorruptionError, VectorStoreError):
            logger.exception("Failed to load persisted FAISS index.")
            self._index_corrupted = True
            self._load_error = (
                "Stored vector index appears corrupted or inconsistent and was left untouched. "
                "Use the explicit index reset option to start fresh."
            )
            return False
        except Exception:
            logger.exception("Unexpected error loading persisted FAISS index.")
            self._index_corrupted = True
            self._load_error = (
                "Stored vector index could not be loaded due to an unexpected error. "
                "Existing files were left untouched."
            )
            return False

        self._vector_store = loaded_store
        self._refresh_retriever()
        self._index_corrupted = False
        self._load_error = None
        return True

    def rebuild_store(self, *, remove_persisted_files: bool = False) -> None:
        """Explicitly clear the in-memory store and optionally delete saved index files.

        This method should only be invoked by an explicit user action (for example,
        confirming recovery from a corrupted index).
        """
        if remove_persisted_files:
            for path in (self._vector_store.index_path, self._vector_store.metadata_path):
                if path.exists():
                    path.unlink(missing_ok=True)

        self._vector_store.clear()
        self._refresh_retriever()
        self._index_corrupted = False
        self._load_error = None

    def index_documents(
        self,
        pdf_paths: Sequence[str | Path],
        *,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> IndexingSummary:
        """Extract, chunk, embed, index, and persist one or more academic PDFs."""
        summary = IndexingSummary()

        if self._index_corrupted:
            summary.errors.append(
                "Indexing is paused because the existing vector index is corrupted. "
                "Use the explicit index reset option before indexing new documents."
            )
            return summary

        paths = list(pdf_paths)
        if not paths:
            summary.errors.append("No PDF files were provided for indexing.")
            return summary

        known_hashes = set(self.indexed_doc_hashes)
        all_new_chunks: list[TextChunk] = []
        pending_doc_names: list[str] = []
        total_files = len(paths)

        for idx, raw_path in enumerate(paths, start=1):
            path = Path(raw_path)
            if progress_callback is not None:
                progress_callback(idx, total_files, f"Processing {path.name}...")

            try:
                validated_path = validate_pdf_path(path)
                file_hash = self._hash_calculator(validated_path)
            except PDFProcessingError as exc:
                summary.errors.append(str(exc))
                continue
            except OSError as exc:
                summary.errors.append(f"Unable to read '{path.name}': {exc}")
                continue

            if file_hash in known_hashes:
                summary.duplicates_skipped += 1
                summary.duplicate_doc_names.append(validated_path.name)
                summary.warnings.append(
                    f"Skipped duplicate document '{validated_path.name}' "
                    "(identical content is already indexed)."
                )
                continue

            try:
                pages = self._pdf_extractor(validated_path)
            except PDFProcessingError as exc:
                summary.errors.append(str(exc))
                continue
            except Exception:
                logger.exception("Unexpected error extracting PDF '%s'.", validated_path.name)
                summary.errors.append(
                    f"Unexpected error while extracting text from '{validated_path.name}'."
                )
                continue

            if not pages:
                summary.warnings.append(
                    f"No pages were extracted from '{validated_path.name}'."
                )
                continue

            # Re-check hash from extracted pages in case a custom extractor supplied it.
            doc_hash = pages[0].doc_hash or file_hash
            if doc_hash in known_hashes:
                summary.duplicates_skipped += 1
                summary.duplicate_doc_names.append(validated_path.name)
                summary.warnings.append(
                    f"Skipped duplicate document '{validated_path.name}' "
                    "(identical content is already indexed)."
                )
                continue

            summary.documents_processed += 1
            summary.pages_processed += len(pages)
            for page in pages:
                summary.warnings.extend(page.warnings)

            chunks = self._chunker(pages, config=self._config)
            if not chunks:
                summary.warnings.append(
                    f"No extractable text chunks were created from '{validated_path.name}'. "
                    "The document may be blank or scanned/image-only (OCR is not enabled)."
                )
                continue

            known_hashes.add(doc_hash)
            all_new_chunks.extend(chunks)
            pending_doc_names.append(validated_path.name)

        if not all_new_chunks:
            return summary

        if progress_callback is not None:
            progress_callback(total_files, total_files, "Generating embeddings and saving index...")

        try:
            embeddings = self._embedding_generator.embed_chunks(all_new_chunks)
        except (EmbeddingError, ValueError, TypeError) as exc:
            summary.errors.append(f"Embedding generation failed: {exc}")
            return summary
        except Exception:
            logger.exception("Unexpected error generating embeddings.")
            summary.errors.append("Unexpected error occurred while generating embeddings.")
            return summary

        # Capture recovery state before mutating FAISS so a save() failure can roll back cleanly.
        was_empty = self._vector_store.is_empty
        previous_index_persisted = (
            self._vector_store.index_path.is_file()
            and self._vector_store.metadata_path.is_file()
        )
        added_in_memory = False
        try:
            self._vector_store.add(embeddings, all_new_chunks)
            added_in_memory = True
            self._vector_store.save()
        except (VectorStoreError, ValueError, TypeError) as exc:
            logger.exception("Failed to update or persist FAISS vector store.")
            if added_in_memory:
                self._rollback_unsaved_addition(
                    was_empty=was_empty,
                    previous_index_persisted=previous_index_persisted,
                )
            summary.errors.append(f"Vector store update failed: {exc}")
            return summary
        except Exception:
            logger.exception("Unexpected error updating FAISS vector store.")
            if added_in_memory:
                self._rollback_unsaved_addition(
                    was_empty=was_empty,
                    previous_index_persisted=previous_index_persisted,
                )
            summary.errors.append("Unexpected error occurred while saving the vector index.")
            return summary

        summary.documents_indexed = len(pending_doc_names)
        summary.indexed_doc_names.extend(pending_doc_names)
        summary.chunks_created = len(all_new_chunks)
        return summary

    def ask_question(self, query: str) -> QueryResult:
        """Run retrieval, strict abstention, grounded generation, and reliability evaluation."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Please enter a non-empty academic question.")

        cleaned_query = query.strip()

        try:
            retrieval = self._retriever.retrieve(cleaned_query)
        except Exception:
            logger.exception("Unexpected error during retrieval.")
            retrieval = RetrievalResult(
                query=cleaned_query,
                scored_chunks=[],
                has_sufficient_context=False,
                top_score=0.0,
                mean_score=0.0,
                threshold_used=self._config.min_similarity_threshold,
                context_text="",
                abstain_reason="Document retrieval failed due to an unexpected error.",
            )
            answer = AnswerResponse(
                query=cleaned_query,
                answer=DEFAULT_ABSTENTION_MESSAGE,
                is_abstained=True,
                cited_chunk_ids=[],
                model_name=self._config.gemini_model,
                abstention_reason=retrieval.abstain_reason,
                error="Retrieval error occurred while searching indexed documents.",
                latency_ms=None,
            )
            evaluation = self._safe_evaluate(cleaned_query, answer, retrieval)
            return QueryResult(
                query=cleaned_query,
                retrieval=retrieval,
                answer=answer,
                evaluation=evaluation,
            )

        # Core AcademicDoc AI guarantee: never call Gemini without sufficient evidence.
        if not retrieval.has_sufficient_context:
            answer = AnswerResponse(
                query=cleaned_query,
                answer=DEFAULT_ABSTENTION_MESSAGE,
                is_abstained=True,
                cited_chunk_ids=[],
                model_name=self._config.gemini_model,
                abstention_reason=(
                    retrieval.abstain_reason
                    or "Insufficient supporting evidence in the uploaded academic documents."
                ),
                error=None,
                latency_ms=None,
            )
        else:
            try:
                generator = self._get_llm_generator()
                answer = generator.generate_answer(retrieval)
            except LLMConfigurationError as exc:
                answer = AnswerResponse(
                    query=cleaned_query,
                    answer=DEFAULT_ABSTENTION_MESSAGE,
                    is_abstained=True,
                    cited_chunk_ids=[],
                    model_name=self._config.gemini_model,
                    abstention_reason="Gemini API is not configured.",
                    error=str(exc),
                    latency_ms=None,
                )
            except Exception:
                logger.exception("Unexpected error during Gemini answer generation.")
                answer = AnswerResponse(
                    query=cleaned_query,
                    answer=DEFAULT_ABSTENTION_MESSAGE,
                    is_abstained=True,
                    cited_chunk_ids=[],
                    model_name=self._config.gemini_model,
                    abstention_reason="Answer generation failed due to an unexpected error.",
                    error="Unable to generate an answer at this time. Please check your configuration.",
                    latency_ms=None,
                )

        evaluation = self._safe_evaluate(cleaned_query, answer, retrieval)
        return QueryResult(
            query=cleaned_query,
            retrieval=retrieval,
            answer=answer,
            evaluation=evaluation,
        )

    def _rollback_unsaved_addition(
        self,
        *,
        was_empty: bool,
        previous_index_persisted: bool,
    ) -> None:
        """Restore in-memory vector store state after a failed save()."""
        if was_empty:
            self._vector_store.clear()
            self._refresh_retriever()
            return

        if previous_index_persisted:
            try:
                reloaded = FAISSVectorStore.load(
                    config=self._config,
                    index_path=self._vector_store.index_path,
                    metadata_path=self._vector_store.metadata_path,
                )
            except Exception:
                logger.exception(
                    "Failed to reload persisted FAISS index during save-failure rollback."
                )
                self._load_error = (
                    "Failed to roll back in-memory vector store after a save error. "
                    "Please restart the application to reload the last saved index."
                )
                return

            self._vector_store = reloaded
            self._refresh_retriever()

    def _safe_evaluate(
        self,
        query: str,
        answer: AnswerResponse,
        retrieval: RetrievalResult,
    ) -> EvaluationReport:
        """Evaluate reliability while guaranteeing a safe report if evaluation errors."""
        try:
            return self._evaluator.evaluate(query, answer, retrieval)
        except Exception:
            logger.exception("Unexpected error during reliability evaluation.")
            return EvaluationReport(
                query=query,
                is_abstained=answer.is_abstained,
                retrieval_confidence=0.0,
                mean_retrieval_score=0.0,
                groundedness_score=0.0,
                unsupported_claim_rate=1.0 if not answer.is_abstained else 0.0,
                citation_validity_rate=0.0,
                numeric_consistency_rate=0.0,
                risk_level="High",
                flags=["Reliability evaluation failed due to an unexpected error."],
            )
