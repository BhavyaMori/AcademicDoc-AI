"""Sidebar UI for document upload, indexing, and corpus status."""

from __future__ import annotations

import streamlit as st

from src.pipeline import AcademicDocPipeline, IndexingSummary, save_uploaded_pdf

_SAMPLE_HANDBOOK_FILENAME = "academicdoc_ai_sample_student_handbook.pdf"


def _render_index_summary(summary: IndexingSummary) -> None:
    """Display the outcome of the most recent document indexing run."""
    if summary.documents_indexed > 0:
        st.success(
            f"Indexed {summary.documents_indexed} document(s) "
            f"({summary.chunks_created} chunk(s) from {summary.pages_processed} page(s))."
        )
    elif summary.duplicates_skipped > 0 and not summary.errors:
        st.info(
            f"Skipped {summary.duplicates_skipped} duplicate document(s). "
            "No new content was added."
        )

    if summary.duplicates_skipped > 0:
        st.caption(
            f"Duplicates skipped: {', '.join(summary.duplicate_doc_names)}"
        )

    if summary.warnings:
        with st.expander(f"Processing Warnings ({len(summary.warnings)})", expanded=False):
            for warning in summary.warnings:
                st.warning(warning)

    if summary.errors:
        with st.expander(f"Indexing Errors ({len(summary.errors)})", expanded=True):
            for error in summary.errors:
                st.error(error)


def render_sidebar(pipeline: AcademicDocPipeline) -> None:
    """Render the Streamlit sidebar for academic PDF management."""
    with st.sidebar:
        st.markdown("### AcademicDoc AI")
        st.caption("Document Corpus & Index Manager")
        st.divider()

        col_docs, col_chunks = st.columns(2)
        col_docs.metric("Documents", pipeline.indexed_document_count)
        col_chunks.metric("Chunks", pipeline.total_chunks)

        if pipeline.has_documents:
            with st.expander("Indexed Documents", expanded=False):
                for _, doc_name in pipeline.indexed_documents:
                    st.write(f"- {doc_name}")
        else:
            st.info("No documents indexed yet. Upload academic PDFs below to begin.")

        if pipeline.is_index_corrupted:
            st.error(pipeline.load_error or "The saved vector index is corrupted.")
            st.caption("Existing index files have not been overwritten.")
            confirm_reset = st.checkbox(
                "I confirm resetting the corrupted index",
                key="confirm_corrupted_reset",
            )
            if st.button(
                "Reset Corrupted Index",
                disabled=not confirm_reset,
                use_container_width=True,
            ):
                pipeline.rebuild_store(remove_persisted_files=True)
                st.session_state["last_index_summary"] = None
                st.session_state["chat_history"] = []
                st.session_state["latest_result"] = None
                st.rerun()

        st.divider()
        if pipeline.config.storage_mode == "session":
            st.caption(
                "Session mode: uploaded documents are isolated to your browser session "
                "and are not permanently stored after restart."
            )
        st.caption("Do not upload confidential or private documents to a public demo.")

        if not pipeline.config.has_gemini_api_key:
            st.warning(
                "Gemini API key is not configured. PDF indexing works, but answer "
                "generation requires GEMINI_API_KEY in `.env` or Streamlit secrets."
            )

        sample_pdf_path = pipeline.config.data_dir / "sample" / _SAMPLE_HANDBOOK_FILENAME
        if sample_pdf_path.is_file():
            st.markdown("#### Quick Demo")
            if st.button(
                "Load Sample Handbook (Fictional)",
                use_container_width=True,
                disabled=pipeline.is_index_corrupted,
                help="Indexes the bundled fictional Northstar Institute student handbook.",
            ):
                with st.spinner("Indexing fictional sample student handbook..."):
                    summary = pipeline.index_documents([sample_pdf_path])
                st.session_state["last_index_summary"] = summary
                st.rerun()

        st.markdown("#### Upload Academic PDFs")
        max_mb = pipeline.config.max_upload_size_mb
        uploaded_files = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploader",
            help=f"Upload regulations, handbooks, exam or attendance policies (max {max_mb} MB each).",
        )

        index_clicked = st.button(
            "Index Documents",
            type="primary",
            use_container_width=True,
            disabled=pipeline.is_index_corrupted,
        )

        if index_clicked:
            if not uploaded_files:
                st.warning("Please upload at least one PDF file before clicking Index Documents.")
            else:
                progress_bar = st.progress(0.0, text="Preparing documents...")
                saved_paths = []
                upload_errors: list[str] = []

                for uploaded in uploaded_files:
                    try:
                        saved_path = save_uploaded_pdf(
                            filename=uploaded.name,
                            data=uploaded.getvalue(),
                            uploads_dir=pipeline.config.uploads_dir,
                            max_bytes=pipeline.config.max_upload_size_mb * 1024 * 1024,
                        )
                        saved_paths.append(saved_path)
                    except ValueError as exc:
                        upload_errors.append(str(exc))
                    except OSError:
                        upload_errors.append(
                            f"Could not save uploaded file '{uploaded.name}'."
                        )

                def _on_progress(current: int, total: int, message: str) -> None:
                    fraction = min(max(current / max(total, 1), 0.0), 1.0)
                    progress_bar.progress(fraction, text=message)

                if saved_paths:
                    summary = pipeline.index_documents(
                        saved_paths,
                        progress_callback=_on_progress,
                    )
                else:
                    summary = IndexingSummary()

                summary.errors.extend(upload_errors)
                progress_bar.empty()
                st.session_state["last_index_summary"] = summary
                st.rerun()

        last_summary = st.session_state.get("last_index_summary")
        if isinstance(last_summary, IndexingSummary):
            st.divider()
            st.markdown("#### Last Indexing Summary")
            _render_index_summary(last_summary)
